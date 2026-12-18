//! Continuous-batching scheduler over [`PagedKvPool`].
//!
//! Each call to [`ContinuousBatchScheduler::step`] mixes prefill chunks and
//! single-token decode steps across active sequences into **one** batched
//! forward pass through [`ojas_model::block_with`] using
//! `paged_kv_cache_write` and `paged_attention_forward`. Finished sequences
//! immediately return their physical KV blocks to the pool so newly admitted
//! requests can reuse them.

use std::collections::VecDeque;

use ojas_core::{Backend, DType, OjasError, Tensor};
use ojas_model::{bind, block_with, Eval, Graph, ModelParams, ModelSpec, Rope};

use crate::gpt::{argmax_token, check_params};
use crate::paged::{BlockTable, PagedKvConfig, PagedKvPool};
use crate::sample::{sample_token, SamplingConfig, SplitMix64};

/// Identifier assigned to a submitted sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SequenceId(pub u64);

/// Configuration for [`ContinuousBatchScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Paged KV-cache pool configuration.
    pub kv: PagedKvConfig,
    /// Maximum total tokens (prefill + decode combined) processed in one
    /// forward iteration (must be `>= 1`).
    pub max_batch_tokens: usize,
    /// Maximum number of concurrently active sequences (must be `>= 1`).
    pub max_active_sequences: usize,
}

impl SchedulerConfig {
    /// Create a scheduler config with default token/sequence limits.
    pub const fn new(
        kv: PagedKvConfig,
        max_batch_tokens: usize,
        max_active_sequences: usize,
    ) -> Self {
        Self {
            kv,
            max_batch_tokens,
            max_active_sequences,
        }
    }
}

/// A generation request submitted to [`ContinuousBatchScheduler`].
#[derive(Clone, Debug)]
pub struct SequenceRequest {
    /// Prompt token ids (must be non-empty, every id `< vocab`).
    pub prompt: Vec<u32>,
    /// Maximum new tokens to generate (`>= 1`).
    pub max_new_tokens: usize,
    /// Optional stop token id.
    pub eos_token: Option<u32>,
    /// Sampling parameters (`None` = greedy argmax).
    pub sampling: Option<SamplingConfig>,
    /// PRNG seed used when `sampling` is `Some(_)`.
    pub seed: u64,
}

impl SequenceRequest {
    /// Greedy generation request for `prompt` producing up to `max_new_tokens`.
    pub fn greedy(prompt: Vec<u32>, max_new_tokens: usize) -> Self {
        Self {
            prompt,
            max_new_tokens,
            eos_token: None,
            sampling: None,
            seed: 0,
        }
    }
}

/// Output of a completed sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceOutput {
    /// Identifier assigned when the sequence was submitted.
    pub id: SequenceId,
    /// Generated token ids in emission order.
    pub generated: Vec<u32>,
    /// Whether the sequence reached its stop condition (`eos` or `max_new_tokens`).
    pub finished: bool,
}

/// Summary of one [`ContinuousBatchScheduler::step`] iteration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// Number of prompt prefill tokens processed in this step.
    pub prefill_tokens: usize,
    /// Number of autoregressive decode tokens processed in this step.
    pub decode_tokens: usize,
    /// Number of sequences still active after this step.
    pub active_sequences: usize,
    /// Sequences that completed during this step.
    pub completed: Vec<SequenceOutput>,
}

struct ActiveSequence {
    id: SequenceId,
    prompt: Vec<u32>,
    prompt_cursor: usize,
    pending_decode_token: Option<u32>,
    generated: Vec<u32>,
    max_new_tokens: usize,
    eos_token: Option<u32>,
    sampling: Option<SamplingConfig>,
    rng: SplitMix64,
    table: BlockTable,
}

impl ActiveSequence {
    fn is_prefilling(&self) -> bool {
        self.prompt_cursor < self.prompt.len()
    }
}

/// Continuous-batching decoder serving variable-length requests over a shared
/// [`PagedKvPool`].
pub struct ContinuousBatchScheduler<B: Backend> {
    eval: Eval<B>,
    spec: ModelSpec,
    params: ModelParams<Tensor>,
    pool: PagedKvPool,
    /// Host copy of the full RoPE table (`[max_seq, head_dim]`) used to gather
    /// per-token positions for ragged mixed batches.
    rope_cos_host: Vec<f32>,
    rope_sin_host: Vec<f32>,
    rope_width: usize,
    config: SchedulerConfig,
    next_id: u64,
    waiting: VecDeque<(SequenceId, SequenceRequest)>,
    active: Vec<ActiveSequence>,
}

impl<B: Backend> ContinuousBatchScheduler<B> {
    /// Validate `params`, upload weights to `backend`, allocate the shared
    /// [`PagedKvPool`], and precompute the RoPE table.
    pub fn new(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        config: SchedulerConfig,
    ) -> Result<Self, OjasError> {
        const OP: &str = "ContinuousBatchScheduler::new";
        check_params(OP, spec, params)?;
        if config.max_batch_tokens == 0 || config.max_active_sequences == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "max_batch_tokens and max_active_sequences must be >= 1".into(),
            });
        }
        let mut eval = Eval::new(backend);
        let bound_params = bind(&mut eval, spec, &params.clone().into_flat())?;
        let pool = PagedKvPool::new(eval.backend(), spec, config.kv)?;
        let rope_host = Rope::new(spec, spec.max_seq, eval.backend().budget())?;
        let rope_width = rope_host.cos.shape()[1];
        let rope_cos_host = rope_host.cos.f32_slice()?.to_vec();
        let rope_sin_host = rope_host.sin.f32_slice()?.to_vec();
        drop(rope_host);

        Ok(Self {
            eval,
            spec: *spec,
            params: bound_params,
            pool,
            rope_cos_host,
            rope_sin_host,
            rope_width,
            config,
            next_id: 0,
            waiting: VecDeque::new(),
            active: Vec::new(),
        })
    }

    /// Submit a new request to the waiting queue.
    pub fn submit(&mut self, request: SequenceRequest) -> Result<SequenceId, OjasError> {
        const OP: &str = "ContinuousBatchScheduler::submit";
        if request.prompt.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "prompt must be non-empty".into(),
            });
        }
        if request.max_new_tokens == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "max_new_tokens must be >= 1".into(),
            });
        }
        let total_len = request
            .prompt
            .len()
            .checked_add(request.max_new_tokens)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "prompt + max_new_tokens overflows".into(),
            })?;
        if total_len > self.spec.max_seq {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "prompt ({}) + max_new_tokens ({}) exceeds max_seq ({})",
                    request.prompt.len(),
                    request.max_new_tokens,
                    self.spec.max_seq
                ),
            });
        }
        for (i, &tok) in request.prompt.iter().enumerate() {
            if tok as usize >= self.spec.vocab {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("prompt[{i}] = {tok} >= vocab {}", self.spec.vocab),
                });
            }
        }
        let id = SequenceId(self.next_id);
        self.next_id += 1;
        self.waiting.push_back((id, request));
        Ok(id)
    }

    /// Underlying paged KV-cache pool.
    pub fn pool(&self) -> &PagedKvPool {
        &self.pool
    }

    /// Number of currently active sequences.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Number of queued sequences waiting for admission.
    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Backend executing model forward passes.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    /// Execute one continuous-batching iteration mixing active decode tokens
    /// and prefill chunks into a single batched forward pass.
    pub fn step(&mut self) -> Result<StepReport, OjasError> {
        const OP: &str = "ContinuousBatchScheduler::step";

        // 1. Admit waiting sequences while we have active slots and at least 1 free block.
        while self.active.len() < self.config.max_active_sequences && self.pool.free_blocks() > 0 {
            let Some((id, req)) = self.waiting.pop_front() else {
                break;
            };
            self.active.push(ActiveSequence {
                id,
                prompt: req.prompt,
                prompt_cursor: 0,
                pending_decode_token: None,
                generated: Vec::with_capacity(req.max_new_tokens),
                max_new_tokens: req.max_new_tokens,
                eos_token: req.eos_token,
                sampling: req.sampling,
                rng: SplitMix64::new(req.seed),
                table: BlockTable::default(),
            });
        }

        if self.active.is_empty() {
            if !self.waiting.is_empty() && self.pool.free_blocks() == 0 {
                let bb = self.pool.block_bytes();
                let cap = (self.pool.num_blocks() as u64).saturating_mul(bb);
                return Err(OjasError::CapacityExceeded {
                    requested: cap.saturating_add(bb),
                    cap,
                    live: cap,
                });
            }
            return Ok(StepReport::default());
        }

        // 2. Plan the mixed batch: decode tokens first, then prefill chunks up to max_batch_tokens.
        struct ScheduledItem {
            active_idx: usize,
            tokens: Vec<u32>,
            start_pos: usize,
            is_decode: bool,
            emits_logit: bool,
            newly_allocated: usize,
        }

        let mut remaining_budget = self.config.max_batch_tokens;
        let mut scheduled: Vec<ScheduledItem> = Vec::new();
        let mut all_tokens: Vec<u32> = Vec::new();
        let mut all_positions: Vec<usize> = Vec::new();
        let mut all_slots: Vec<u32> = Vec::new();
        let mut prefill_tokens = 0usize;
        let mut decode_tokens = 0usize;

        // Pass A: single-token decode steps.
        for idx in 0..self.active.len() {
            if remaining_budget == 0 {
                break;
            }
            if self.active[idx].is_prefilling() {
                continue;
            }
            let tok = match self.active[idx].pending_decode_token {
                Some(t) => t,
                None => continue,
            };
            let need = self.pool.blocks_needed_for(&self.active[idx].table, 1);
            if need > self.pool.free_blocks() {
                // If we already scheduled some work this step, defer this sequence until blocks free;
                // if nothing can be scheduled at all, report CapacityExceeded.
                continue;
            }
            let start_pos = self.active[idx].table.len();
            let (slots, newly_allocated) =
                self.pool.reserve_slots(&mut self.active[idx].table, 1)?;
            all_tokens.push(tok);
            all_positions.push(start_pos);
            all_slots.extend_from_slice(&slots);
            decode_tokens += 1;
            remaining_budget -= 1;
            scheduled.push(ScheduledItem {
                active_idx: idx,
                tokens: vec![tok],
                start_pos,
                is_decode: true,
                emits_logit: true,
                newly_allocated,
            });
        }

        // Pass B: prefill chunks (can run in the same forward pass as decode tokens!).
        for idx in 0..self.active.len() {
            if remaining_budget == 0 {
                break;
            }
            if !self.active[idx].is_prefilling() {
                continue;
            }
            let remaining_prompt = self.active[idx].prompt.len() - self.active[idx].prompt_cursor;
            let max_chunk = remaining_prompt.min(remaining_budget);
            // Fit within available free blocks.
            let bs = self.pool.block_size();
            let free_slots_in_last =
                self.active[idx].table.num_blocks() * bs - self.active[idx].table.len();
            let max_by_pool = free_slots_in_last + self.pool.free_blocks() * bs;
            let chunk_len = max_chunk.min(max_by_pool);
            if chunk_len == 0 {
                continue;
            }
            let start_pos = self.active[idx].table.len();
            let (slots, newly_allocated) = self
                .pool
                .reserve_slots(&mut self.active[idx].table, chunk_len)?;
            let cursor = self.active[idx].prompt_cursor;
            let chunk_tokens = self.active[idx].prompt[cursor..cursor + chunk_len].to_vec();
            for (k, &t) in chunk_tokens.iter().enumerate() {
                all_tokens.push(t);
                all_positions.push(start_pos + k);
            }
            all_slots.extend_from_slice(&slots);
            let emits_logit = cursor + chunk_len == self.active[idx].prompt.len();
            prefill_tokens += chunk_len;
            remaining_budget -= chunk_len;
            scheduled.push(ScheduledItem {
                active_idx: idx,
                tokens: chunk_tokens,
                start_pos,
                is_decode: false,
                emits_logit,
                newly_allocated,
            });
        }

        if scheduled.is_empty() {
            let bb = self.pool.block_bytes();
            let live = (self.pool.used_blocks() as u64).saturating_mul(bb);
            return Err(OjasError::CapacityExceeded {
                requested: live.saturating_add(bb),
                cap: (self.pool.num_blocks() as u64).saturating_mul(bb),
                live,
            });
        }

        // Helper to roll back newly allocated blocks on any forward error.
        let run_result: Result<Vec<(usize, Vec<f32>)>, OjasError> = (|| {
            let total_q = all_tokens.len();
            let num_seqs = scheduled.len();
            let max_blocks = scheduled
                .iter()
                .map(|item| self.active[item.active_idx].table.num_blocks())
                .max()
                .unwrap_or(1)
                .max(1);

            let mut bt_flat = vec![0u32; num_seqs * max_blocks];
            let mut ctx_lens = Vec::with_capacity(num_seqs);
            let mut q_offsets = Vec::with_capacity(num_seqs + 1);
            let mut cursor_q = 0u32;
            q_offsets.push(0);
            for (s, item) in scheduled.iter().enumerate() {
                let seq = &self.active[item.active_idx];
                let blks = seq.table.blocks();
                bt_flat[s * max_blocks..s * max_blocks + blks.len()].copy_from_slice(blks);
                ctx_lens.push((item.start_pos + item.tokens.len()) as u32);
                cursor_q += item.tokens.len() as u32;
                q_offsets.push(cursor_q);
            }

            // Build per-token RoPE rows and upload batch metadata.
            let mut cos_step = Vec::with_capacity(total_q * self.rope_width);
            let mut sin_step = Vec::with_capacity(total_q * self.rope_width);
            for &pos in &all_positions {
                let off = pos * self.rope_width;
                cos_step.extend_from_slice(&self.rope_cos_host[off..off + self.rope_width]);
                sin_step.extend_from_slice(&self.rope_sin_host[off..off + self.rope_width]);
            }

            let backend = self.eval.backend();
            let budget = backend.budget();
            let ids_dev = backend.upload(&Tensor::from_u32(&all_tokens, &[1, total_q], budget)?)?;
            let slot_dev = backend.upload(&Tensor::from_u32(&all_slots, &[total_q], budget)?)?;
            let bt_dev = backend.upload(&Tensor::from_u32(
                &bt_flat,
                &[num_seqs, max_blocks],
                budget,
            )?)?;
            let cl_dev = backend.upload(&Tensor::from_u32(&ctx_lens, &[num_seqs], budget)?)?;
            let qo_dev = backend.upload(&Tensor::from_u32(&q_offsets, &[num_seqs + 1], budget)?)?;
            let cos_dev = backend.upload(&Tensor::from_f32(
                &cos_step,
                &[total_q, self.rope_width],
                budget,
            )?)?;
            let sin_dev = backend.upload(&Tensor::from_f32(
                &sin_step,
                &[total_q, self.rope_width],
                budget,
            )?)?;
            let step_rope = Rope::from_tables(cos_dev, sin_dev)?;

            // 3. Run all transformer layers in one batched pass.
            let mut x = self.eval.embedding(&self.params.tok_emb, &ids_dev)?;
            let mut v0: Option<Tensor> = None;
            let window = self.spec.attention_window();
            let n_head = self.spec.n_head;
            let n_kv_head = self.spec.n_kv_head;
            let head_dim = self.spec.head_dim;

            for (layer_idx, p) in self.params.blocks.iter().enumerate() {
                let k_pool = &mut self.pool.keys[layer_idx];
                let v_pool = &mut self.pool.values[layer_idx];
                let attend = |g: &mut Eval<B>, q: &Tensor, k: &Tensor, v: &Tensor| {
                    let q_flat = g.reshape(q, &[total_q, n_head, head_dim])?;
                    let k_flat = g.reshape(k, &[total_q, n_kv_head, head_dim])?;
                    let v_flat = g.reshape(v, &[total_q, n_kv_head, head_dim])?;
                    g.backend()
                        .paged_kv_cache_write(k_pool, &k_flat, &slot_dev)?;
                    g.backend()
                        .paged_kv_cache_write(v_pool, &v_flat, &slot_dev)?;
                    let y_flat = g.backend().paged_attention_forward(
                        &q_flat, k_pool, v_pool, &bt_dev, &cl_dev, &qo_dev, window,
                    )?;
                    g.reshape(&y_flat, &[1, total_q, n_head, head_dim])
                };
                let out = block_with(
                    &mut self.eval,
                    &self.spec,
                    p,
                    &x,
                    v0.as_ref(),
                    &step_rope,
                    1,
                    attend,
                )?;
                if self.spec.value_residual && v0.is_none() {
                    v0 = Some(out.raw_v);
                }
                x = out.x;
            }

            // 4. Compute logits only for sequences that emit a token on this step.
            let d = self.spec.n_embd;
            let row_bytes = d * DType::F32.size();
            let mut emitted_logits: Vec<(usize, Tensor)> = Vec::new();
            for (s, item) in scheduled.iter().enumerate() {
                if !item.emits_logit {
                    continue;
                }
                let last_idx = (q_offsets[s + 1] as usize) - 1;
                let last_row = x.narrow(last_idx * row_bytes, &[1, d], &[d, 1])?;
                let h = self
                    .eval
                    .rms_norm(&last_row, &self.params.norm_f, self.spec.eps())?;
                let logits = self.eval.linear(&h, self.params.head())?;
                emitted_logits.push((s, logits));
            }

            self.eval.backend().sync()?;
            let mut host_logits = Vec::with_capacity(emitted_logits.len());
            for (s, logits) in emitted_logits {
                let h = self.eval.backend().download(&logits)?;
                let row = h.f32_slice()?.to_vec();
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(OjasError::NonFinite { op: OP });
                }
                host_logits.push((s, row));
            }
            Ok(host_logits)
        })();

        let host_logits = match run_result {
            Ok(v) => v,
            Err(e) => {
                // Roll back newly allocated blocks on failure.
                for item in scheduled.iter().rev() {
                    self.pool.rollback(
                        &mut self.active[item.active_idx].table,
                        item.newly_allocated,
                    );
                }
                return Err(e);
            }
        };

        // 5. Commit positions and sample next tokens.
        for item in &scheduled {
            let seq = &mut self.active[item.active_idx];
            self.pool.commit(&mut seq.table, item.tokens.len());
            if !item.is_decode {
                seq.prompt_cursor += item.tokens.len();
            }
        }

        let mut finished_indices: Vec<usize> = Vec::new();
        for (sched_idx, row) in host_logits {
            let active_idx = scheduled[sched_idx].active_idx;
            let seq = &mut self.active[active_idx];
            let next_tok = match seq.sampling {
                None => argmax_token(&row)?,
                Some(ref cfg) => sample_token(&row, cfg, &mut seq.rng)?,
            };
            seq.generated.push(next_tok);
            let done = seq.generated.len() >= seq.max_new_tokens || seq.eos_token == Some(next_tok);
            if done {
                seq.pending_decode_token = None;
                finished_indices.push(active_idx);
            } else {
                seq.pending_decode_token = Some(next_tok);
            }
        }

        // 6. Immediately reclaim KV blocks of completed sequences.
        finished_indices.sort_unstable();
        finished_indices.dedup();
        let mut completed = Vec::with_capacity(finished_indices.len());
        for &idx in finished_indices.iter().rev() {
            let mut seq = self.active.remove(idx);
            self.pool.free_sequence(&mut seq.table);
            completed.push(SequenceOutput {
                id: seq.id,
                generated: seq.generated,
                finished: true,
            });
        }
        completed.reverse();

        Ok(StepReport {
            prefill_tokens,
            decode_tokens,
            active_sequences: self.active.len(),
            completed,
        })
    }

    /// Run [`Self::step`] until all waiting and active sequences complete,
    /// returning outputs sorted by [`SequenceId`].
    pub fn run_to_completion(&mut self) -> Result<Vec<SequenceOutput>, OjasError> {
        let mut all = Vec::new();
        while !self.waiting.is_empty() || !self.active.is_empty() {
            let report = self.step()?;
            all.extend(report.completed);
        }
        all.sort_by_key(|o| o.id);
        Ok(all)
    }
}
