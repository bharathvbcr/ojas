//! Continuous-batching scheduler (`BatchScheduler`) over a paged [`KvBlockPool`].
//!
//! Interleaves chunked prompt prefill and batched single-token decode steps across
//! active variable-length sequences on any [`Backend`] implementing
//! `paged_kv_write` and `paged_kv_attention_forward`.
//!
//! Safety guarantees:
//! - **Upfront KV reservation**: the entire [`KvBlockPool`] is allocated once in
//!   [`BatchScheduler::new`] against the backend's [`ojas_core::Budget`].
//! - **Bounded concurrency**: [`BatchSchedulerConfig::max_concurrent_requests`]
//!   caps active sequences; excess submissions fail closed with
//!   [`OjasError::CapacityExceeded`].
//! - **Per-request deadlines**: expired sequences are evicted at the start of
//!   each [`BatchScheduler::step`], immediately recycling their physical KV
//!   blocks without disturbing sibling sequences.

use std::time::Instant;

use ojas_core::{Backend, BlockTable, DType, KvBlockPool, KvPageDType, OjasError, Tensor};
use ojas_model::{bind, block_with, BlockParams, Eval, Graph, ModelParams, ModelSpec, Rope};

use crate::decode::check_token;
use crate::gpt::check_params;
use crate::sample::{sample_token, GenerateConfig, SplitMix64};

const OP: &str = "BatchScheduler";

/// Unique identifier for a request submitted to [`BatchScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

/// Configuration for [`BatchScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchSchedulerConfig {
    /// Total physical KV blocks in the pool (allocated upfront).
    pub num_blocks: usize,
    /// Tokens per physical KV block (must be > 0).
    pub block_size: usize,
    /// Storage precision for paged KV blocks (`F32`, `Bf16`, or `Q8`).
    pub page_dtype: KvPageDType,
    /// Hard cap on simultaneously active sequences.
    pub max_concurrent_requests: usize,
    /// Maximum prompt tokens prefilled for a single sequence in one scheduler step.
    pub prefill_chunk_size: usize,
    /// Maximum total sequence length (prompt + generated tokens) per request.
    pub max_seq_len: usize,
}

/// Reason a sequence finished normally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// Reached `max_new_tokens` configured for the request.
    MaxNewTokens,
    /// Emitted one of the configured stop tokens.
    StopToken(u32),
    /// Reached the model's maximum sequence length.
    MaxSeqLen,
}

/// Reason a sequence was cancelled before completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelReason {
    /// Request exceeded its configured deadline.
    DeadlineExceeded,
    /// Caller explicitly cancelled the request.
    CallerCancelled,
}

/// A generation request submitted to [`BatchScheduler`].
#[derive(Clone, Debug)]
pub struct BatchSequenceRequest {
    /// Initial prompt token ids.
    pub prompt: Vec<u32>,
    /// Generation and sampling parameters.
    pub config: GenerateConfig,
    /// Optional wall-clock deadline after which the request is cancelled.
    pub deadline: Option<Instant>,
}

/// Events emitted by a single [`BatchScheduler::step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepEvent {
    /// A newly generated token for an active request.
    Token {
        /// Request identifier.
        id: RequestId,
        /// Emitted token id.
        token: u32,
    },
    /// A request completed generation and released its KV pages.
    Finished {
        /// Request identifier.
        id: RequestId,
        /// All generated tokens (excluding the prompt).
        tokens: Vec<u32>,
        /// Completion reason.
        reason: FinishReason,
    },
    /// A request was cancelled and its KV pages were reclaimed.
    Cancelled {
        /// Request identifier.
        id: RequestId,
        /// Cancellation reason.
        reason: CancelReason,
    },
}

/// Snapshot of KV pool and concurrency utilization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolStats {
    /// Total physical KV blocks in the pool.
    pub total_blocks: usize,
    /// Currently free physical KV blocks.
    pub free_blocks: usize,
    /// Currently allocated physical KV blocks.
    pub allocated_blocks: usize,
    /// Number of currently active requests.
    pub active_requests: usize,
    /// Configured maximum concurrent requests.
    pub max_concurrent_requests: usize,
    /// Storage dtype of the paged KV pool.
    pub page_dtype: KvPageDType,
    /// Tokens per physical KV block.
    pub block_size: usize,
}

enum SeqPhase {
    /// Prefilling `prompt[prefilled..]`.
    Prefill { prefilled: usize },
    /// Ready to decode `pending_token` at position `table.seq_len()`.
    Decode { pending_token: u32 },
}

struct ActiveSeq {
    id: RequestId,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    config: GenerateConfig,
    rng: SplitMix64,
    deadline: Option<Instant>,
    table: BlockTable,
    phase: SeqPhase,
}

/// Continuous-batching paged-KV inference scheduler on any [`Backend`].
pub struct BatchScheduler<B: Backend> {
    eval: Eval<B>,
    spec: ModelSpec,
    params: ModelParams<Tensor>,
    pool: KvBlockPool,
    rope: Rope,
    config: BatchSchedulerConfig,
    active: Vec<ActiveSeq>,
    next_id: u64,
}

impl<B: Backend> BatchScheduler<B> {
    /// Validate `spec`, `params`, and `config`, upload weights and RoPE tables once,
    /// and reserve the entire [`KvBlockPool`] upfront against `backend.budget()`.
    pub fn new(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        config: BatchSchedulerConfig,
    ) -> Result<Self, OjasError> {
        const NEW: &str = "BatchScheduler::new";
        check_params(NEW, spec, params)?;
        if config.num_blocks == 0
            || config.block_size == 0
            || config.max_concurrent_requests == 0
            || config.prefill_chunk_size == 0
            || config.max_seq_len == 0
            || config.max_seq_len > spec.max_seq
        {
            return Err(OjasError::Shape {
                op: NEW,
                detail: format!(
                    "invalid scheduler config {config:?} for max_seq {}",
                    spec.max_seq
                ),
            });
        }

        let mut eval = Eval::new(backend);
        let params = bind(&mut eval, spec, &params.clone().into_flat())?;
        let pool = KvBlockPool::new(
            eval.backend(),
            spec.n_layer,
            config.num_blocks,
            config.block_size,
            spec.n_kv_head,
            spec.head_dim,
            config.page_dtype,
        )?;
        let rope = {
            let b = eval.backend();
            Rope::new(spec, config.max_seq_len, b.budget())?.upload(b)?
        };
        Ok(Self {
            eval,
            spec: *spec,
            params,
            pool,
            rope,
            config,
            active: Vec::with_capacity(config.max_concurrent_requests),
            next_id: 1,
        })
    }

    /// Model specification served by this scheduler.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Scheduler configuration.
    pub fn config(&self) -> BatchSchedulerConfig {
        self.config
    }

    /// Borrow the underlying backend.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    /// Number of currently active requests.
    pub fn active_count(&self) -> usize {
        self.active.len()
    }

    /// Return whether at least one request is active.
    pub fn has_active(&self) -> bool {
        !self.active.is_empty()
    }

    /// Snapshot current KV block pool and concurrency statistics.
    pub fn pool_stats(&self) -> PoolStats {
        let total = self.pool.num_blocks();
        let free = self.pool.free_blocks();
        PoolStats {
            total_blocks: total,
            free_blocks: free,
            allocated_blocks: total - free,
            active_requests: self.active.len(),
            max_concurrent_requests: self.config.max_concurrent_requests,
            page_dtype: self.pool.page_dtype(),
            block_size: self.pool.block_size(),
        }
    }

    /// Submit a new sequence request. Fails closed with `CapacityExceeded` if
    /// `active_count() >= max_concurrent_requests` or if the pool cannot reserve
    /// the initial block(s) for the first prefill chunk.
    pub fn submit(&mut self, req: BatchSequenceRequest) -> Result<RequestId, OjasError> {
        const SUBMIT: &str = "BatchScheduler::submit";
        if self.active.len() >= self.config.max_concurrent_requests {
            return Err(OjasError::CapacityExceeded {
                requested: (self.active.len() + 1) as u64,
                cap: self.config.max_concurrent_requests as u64,
                live: self.active.len() as u64,
                detail: None,
            });
        }
        if req.prompt.is_empty() {
            return Err(OjasError::Shape {
                op: SUBMIT,
                detail: "prompt must be non-empty".to_string(),
            });
        }
        if req.prompt.len() > self.config.max_seq_len {
            return Err(OjasError::Shape {
                op: SUBMIT,
                detail: format!(
                    "prompt length {} exceeds max_seq_len {}",
                    req.prompt.len(),
                    self.config.max_seq_len
                ),
            });
        }
        req.config.sampling.validate()?;
        for &tok in &req.prompt {
            check_token(SUBMIT, tok, self.spec.vocab)?;
        }
        for &tok in &req.config.stop_tokens {
            check_token(SUBMIT, tok, self.spec.vocab)?;
        }

        let mut table = BlockTable::new(self.config.block_size)?;
        let initial_len = req.prompt.len().min(self.config.prefill_chunk_size);
        if let Err(e) = self.pool.ensure_blocks_for(&mut table, initial_len) {
            let _ = self.pool.free_table(&mut table);
            return Err(e);
        }

        let id = RequestId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let rng = SplitMix64::new(req.config.seed);
        self.active.push(ActiveSeq {
            id,
            prompt: req.prompt,
            generated: Vec::new(),
            config: req.config,
            rng,
            deadline: req.deadline,
            table,
            phase: SeqPhase::Prefill { prefilled: 0 },
        });
        Ok(id)
    }

    /// Cancel an active request and immediately recycle its KV blocks.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        if let Some(pos) = self.active.iter().position(|s| s.id == id) {
            let mut seq = self.active.remove(pos);
            let _ = self.pool.free_table(&mut seq.table);
            true
        } else {
            false
        }
    }

    /// Run one continuous-batching scheduler step:
    /// 1. Evict any requests whose deadline has expired and recycle their KV blocks.
    /// 2. Advance one chunk (up to `prefill_chunk_size`) for prefilling requests.
    /// 3. Execute a batched single-token decode step across all decoding requests.
    pub fn step(&mut self) -> Result<Vec<StepEvent>, OjasError> {
        let mut events = Vec::new();
        let now = Instant::now();

        // 1. Deadline eviction (immediate block recycling, sibling-safe).
        let mut idx = 0;
        while idx < self.active.len() {
            if self.active[idx].deadline.is_some_and(|dl| now >= dl) {
                let mut seq = self.active.remove(idx);
                self.pool.free_table(&mut seq.table)?;
                events.push(StepEvent::Cancelled {
                    id: seq.id,
                    reason: CancelReason::DeadlineExceeded,
                });
            } else {
                idx += 1;
            }
        }

        if self.active.is_empty() {
            return Ok(events);
        }

        // 2. Chunked prefill pass (sequences still in Prefill phase).
        let mut decode_candidates: Vec<usize> = Vec::new();
        let mut finished_indices: Vec<(usize, FinishReason)> = Vec::new();

        for i in 0..self.active.len() {
            match self.active[i].phase {
                SeqPhase::Decode { .. } => decode_candidates.push(i),
                SeqPhase::Prefill { prefilled } => {
                    let remaining_prompt = self.active[i].prompt.len() - prefilled;
                    let chunk_len = remaining_prompt.min(self.config.prefill_chunk_size);
                    let target_len = prefilled + chunk_len;

                    // Reserve blocks for this chunk; if pool is temporarily full, skip this step.
                    if self
                        .pool
                        .ensure_blocks_for(&mut self.active[i].table, target_len)
                        .is_err()
                    {
                        continue;
                    }

                    let chunk_tokens: Vec<u32> =
                        self.active[i].prompt[prefilled..target_len].to_vec();
                    let slots: Vec<u32> = (prefilled..target_len)
                        .map(|p| self.active[i].table.physical_slot(p))
                        .collect::<Result<Vec<_>, _>>()?;

                    let blocks_snapshot: Vec<u32> = self.active[i].table.blocks().to_vec();
                    let need_logits = target_len == self.active[i].prompt.len()
                        && self.active[i].config.max_new_tokens > 0;
                    let logits_dev = self.run_prefill_chunk(
                        &chunk_tokens,
                        prefilled,
                        &slots,
                        &blocks_snapshot,
                        target_len,
                        need_logits,
                    )?;
                    self.active[i].table.advance(chunk_len)?;

                    if target_len == self.active[i].prompt.len() {
                        // Prompt complete: sample first token (or finish if max_new_tokens == 0).
                        if let Some(logits_dev) = logits_dev {
                            let tok = self.sample_batch_from_device(&[i], &logits_dev)?[0];
                            let id = self.active[i].id;
                            self.active[i].generated.push(tok);
                            events.push(StepEvent::Token { id, token: tok });
                            if let Some(reason) = self.check_finish(i, tok) {
                                finished_indices.push((i, reason));
                            } else {
                                self.active[i].phase = SeqPhase::Decode { pending_token: tok };
                            }
                        } else {
                            finished_indices.push((i, FinishReason::MaxNewTokens));
                        }
                    } else {
                        self.active[i].phase = SeqPhase::Prefill {
                            prefilled: target_len,
                        };
                    }
                }
            }
        }

        // 3. Batched single-token decode pass across all sequences that were already in Decode.
        if !decode_candidates.is_empty() {
            let mut batch_indices = Vec::with_capacity(decode_candidates.len());
            let mut batch_tokens = Vec::with_capacity(decode_candidates.len());
            let mut batch_positions = Vec::with_capacity(decode_candidates.len());
            let mut batch_slots = Vec::with_capacity(decode_candidates.len());

            for &i in &decode_candidates {
                let SeqPhase::Decode { pending_token } = self.active[i].phase else {
                    continue;
                };
                let pos = self.active[i].table.seq_len();
                if pos >= self.config.max_seq_len {
                    finished_indices.push((i, FinishReason::MaxSeqLen));
                    continue;
                }
                if self
                    .pool
                    .ensure_blocks_for(&mut self.active[i].table, pos + 1)
                    .is_err()
                {
                    // Pool temporarily full; wait for sibling completion to free blocks.
                    continue;
                }
                let slot = self.active[i].table.physical_slot(pos)?;
                batch_indices.push(i);
                batch_tokens.push(pending_token);
                batch_positions.push(pos);
                batch_slots.push(slot);
            }

            if !batch_indices.is_empty() {
                let logits_dev = self.run_batched_decode(
                    &batch_indices,
                    &batch_tokens,
                    &batch_positions,
                    &batch_slots,
                )?;
                let sampled = self.sample_batch_from_device(&batch_indices, &logits_dev)?;
                for (&i, tok) in batch_indices.iter().zip(sampled) {
                    self.active[i].table.advance(1)?;
                    let id = self.active[i].id;
                    self.active[i].generated.push(tok);
                    events.push(StepEvent::Token { id, token: tok });
                    if let Some(reason) = self.check_finish(i, tok) {
                        finished_indices.push((i, reason));
                    } else {
                        self.active[i].phase = SeqPhase::Decode { pending_token: tok };
                    }
                }
            }
        }

        // 4. Recycle finished sequences in reverse index order.
        finished_indices.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        finished_indices.dedup_by_key(|a| a.0);
        for (i, reason) in finished_indices {
            let mut seq = self.active.remove(i);
            self.pool.free_table(&mut seq.table)?;
            events.push(StepEvent::Finished {
                id: seq.id,
                tokens: seq.generated,
                reason,
            });
        }

        Ok(events)
    }

    fn sample_batch_from_device(
        &mut self,
        indices: &[usize],
        logits_dev: &Tensor,
    ) -> Result<Vec<u32>, OjasError> {
        let all_greedy = indices.iter().all(|&idx| {
            let s = &self.active[idx].config.sampling;
            s.temperature == 0.0 || s.top_k == Some(1)
        });
        if all_greedy {
            let (values, ids) = self.eval.backend().topk_rows(logits_dev, 1)?;
            let host_values = self.eval.backend().download(&values)?;
            let host_ids = self.eval.backend().download(&ids)?;
            self.eval.backend().sync()?;
            let vals = host_values.to_f32_vec()?;
            let id_slice = host_ids.u32_slice()?;
            let mut out = Vec::with_capacity(indices.len());
            for b in 0..indices.len() {
                if !vals[b].is_finite() {
                    return Err(OjasError::NonFinite { op: OP });
                }
                let tok = id_slice[b];
                check_token(OP, tok, self.spec.vocab)?;
                out.push(tok);
            }
            return Ok(out);
        }

        let logits_host = self.eval.backend().download(logits_dev)?;
        self.eval.backend().sync()?;
        let flat = logits_host.to_f32_vec()?;
        let vocab = self.spec.vocab;
        let mut out = Vec::with_capacity(indices.len());
        for (b, &idx) in indices.iter().enumerate() {
            let row = &flat[b * vocab..(b + 1) * vocab];
            let seq = &mut self.active[idx];
            let tok = sample_token(row, &seq.config.sampling, &mut seq.rng)?;
            check_token(OP, tok, self.spec.vocab)?;
            out.push(tok);
        }
        Ok(out)
    }

    fn check_finish(&self, idx: usize, tok: u32) -> Option<FinishReason> {
        let seq = &self.active[idx];
        if seq.config.stop_tokens.contains(&tok) {
            return Some(FinishReason::StopToken(tok));
        }
        if seq.generated.len() >= seq.config.max_new_tokens {
            return Some(FinishReason::MaxNewTokens);
        }
        if seq.table.seq_len() >= self.config.max_seq_len {
            return Some(FinishReason::MaxSeqLen);
        }
        None
    }

    /// Run one prefill chunk `[1, chunk_len]` for a single sequence and
    /// optionally return the last token's `[1, vocab]` logits on the device.
    fn run_prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        slots: &[u32],
        blocks: &[u32],
        new_seq_len: usize,
        need_logits: bool,
    ) -> Result<Option<Tensor>, OjasError> {
        let budget = self.eval.backend().budget().clone();
        let tn = tokens.len();
        let ids_host = Tensor::from_u32(tokens, &[1, tn], &budget)?;
        let ids = self.eval.backend().upload(&ids_host)?;
        let slot_host = Tensor::from_u32(slots, &[tn], &budget)?;
        let slot_dev = self.eval.backend().upload(&slot_host)?;

        // Pack block table with the post-write length `new_seq_len`.
        let mut temp_table = BlockTable::new(self.config.block_size)?;
        for &blk in blocks {
            temp_table.push_block(blk);
        }
        temp_table.advance(new_seq_len)?;
        let (bt_host, sl_host) = BlockTable::pack_batch(&[&temp_table], &budget)?;
        let bt_dev = self.eval.backend().upload(&bt_host)?;
        let sl_dev = self.eval.backend().upload(&sl_host)?;

        let rope_slice = self.rope.slice(start_pos, tn)?;
        let window = self.spec.attention_window();
        let block_size = self.config.block_size;
        let page_dtype = self.config.page_dtype;

        let mut x = self.eval.embedding(&self.params.tok_emb, &ids)?;
        let mut v0: Option<Tensor> = None;

        for (layer_idx, p) in self.params.blocks.iter().enumerate() {
            let pool = &mut self.pool;
            let attend = |g: &mut Eval<B>, q: &Tensor, k: &Tensor, v: &Tensor| {
                let k_flat = k.reshape(&[tn, self.spec.n_kv_head, self.spec.head_dim])?;
                let v_flat = v.reshape(&[tn, self.spec.n_kv_head, self.spec.head_dim])?;
                let (k_pool, v_pool) = pool.layer_mut(layer_idx)?;
                g.backend()
                    .paged_kv_write(k_pool, &k_flat, &slot_dev, block_size, page_dtype)?;
                g.backend()
                    .paged_kv_write(v_pool, &v_flat, &slot_dev, block_size, page_dtype)?;
                let (k_pool, v_pool) = pool.layer(layer_idx)?;
                g.backend().paged_kv_attention_forward(
                    q, k_pool, v_pool, &bt_dev, &sl_dev, block_size, page_dtype, window,
                )
            };
            let out = block_with(
                &mut self.eval,
                &self.spec,
                p,
                &x,
                v0.as_ref(),
                &rope_slice,
                1,
                attend,
            )?;
            if v0.is_none() {
                v0 = Some(out.raw_v);
            }
            x = out.x;
        }

        if !need_logits {
            return Ok(None);
        }
        // Project only the last position's hidden state.
        let d = self.spec.n_embd;
        let row_bytes = d * DType::F32.size();
        let last = x.narrow((tn - 1) * row_bytes, &[1, d], &[d, 1])?;
        let h = self
            .eval
            .rms_norm(&last, &self.params.norm_f, self.spec.eps())?;
        let logits_dev = self.eval.linear(&h, self.params.head())?;
        Ok(Some(logits_dev))
    }

    /// Run one batched single-token decode step across `batch_indices` simultaneously.
    /// Returns `[B, vocab]` logits on the device.
    fn run_batched_decode(
        &mut self,
        batch_indices: &[usize],
        tokens: &[u32],
        positions: &[usize],
        slots: &[u32],
    ) -> Result<Tensor, OjasError> {
        let bsz = batch_indices.len();
        let budget = self.eval.backend().budget().clone();
        let ids_host = Tensor::from_u32(tokens, &[bsz, 1], &budget)?;
        let ids = self.eval.backend().upload(&ids_host)?;
        let slot_host = Tensor::from_u32(slots, &[bsz], &budget)?;
        let slot_dev = self.eval.backend().upload(&slot_host)?;

        // Build post-write block tables (seq_len = pos + 1 for each sequence).
        let mut temp_tables = Vec::with_capacity(bsz);
        for (&idx, &pos) in batch_indices.iter().zip(positions.iter()) {
            let mut tt = BlockTable::new(self.config.block_size)?;
            for &blk in self.active[idx].table.blocks() {
                tt.push_block(blk);
            }
            tt.advance(pos + 1)?;
            temp_tables.push(tt);
        }
        let table_refs: Vec<&BlockTable> = temp_tables.iter().collect();
        let (bt_host, sl_host) = BlockTable::pack_batch(&table_refs, &budget)?;
        let bt_dev = self.eval.backend().upload(&bt_host)?;
        let sl_dev = self.eval.backend().upload(&sl_host)?;

        let all_same_pos = positions.windows(2).all(|w| w[0] == w[1]);
        let window = self.spec.attention_window();
        let block_size = self.config.block_size;
        let page_dtype = self.config.page_dtype;

        let mut x = self.eval.embedding(&self.params.tok_emb, &ids)?;
        let mut v0: Option<Tensor> = None;

        for (layer_idx, p) in self.params.blocks.iter().enumerate() {
            if all_same_pos {
                let rope_slice = self.rope.slice(positions[0], 1)?;
                let pool = &mut self.pool;
                let attend = |g: &mut Eval<B>, q: &Tensor, k: &Tensor, v: &Tensor| {
                    let k_flat = k.reshape(&[bsz, self.spec.n_kv_head, self.spec.head_dim])?;
                    let v_flat = v.reshape(&[bsz, self.spec.n_kv_head, self.spec.head_dim])?;
                    let (k_pool, v_pool) = pool.layer_mut(layer_idx)?;
                    g.backend()
                        .paged_kv_write(k_pool, &k_flat, &slot_dev, block_size, page_dtype)?;
                    g.backend()
                        .paged_kv_write(v_pool, &v_flat, &slot_dev, block_size, page_dtype)?;
                    let (k_pool, v_pool) = pool.layer(layer_idx)?;
                    g.backend().paged_kv_attention_forward(
                        q, k_pool, v_pool, &bt_dev, &sl_dev, block_size, page_dtype, window,
                    )
                };
                let out = block_with(
                    &mut self.eval,
                    &self.spec,
                    p,
                    &x,
                    v0.as_ref(),
                    &rope_slice,
                    bsz,
                    attend,
                )?;
                if self.spec.value_residual && v0.is_none() {
                    v0 = Some(out.raw_v);
                }
                x = out.x;
            } else {
                // Variable-position continuous batching: batched projections, per-seq RoPE,
                // single batched paged_kv_write + single batched paged_kv_attention_forward.
                let (next_x, raw_v) = run_varpos_decode_block(
                    &mut self.eval,
                    &self.spec,
                    &mut self.pool,
                    &self.rope,
                    self.config,
                    layer_idx,
                    p,
                    &x,
                    v0.as_ref(),
                    positions,
                    &slot_dev,
                    &bt_dev,
                    &sl_dev,
                )?;
                if self.spec.value_residual && v0.is_none() {
                    v0 = Some(raw_v);
                }
                x = next_x;
            }
        }

        // Batched final norm + lm_head over [B, n_embd].
        let x2d = x.reshape(&[bsz, self.spec.n_embd])?;
        let h = self
            .eval
            .rms_norm(&x2d, &self.params.norm_f, self.spec.eps())?;
        self.eval.linear(&h, self.params.head())
    }
}

fn require_block_param<'a>(opt: &'a Option<Tensor>, name: &str) -> Result<&'a Tensor, OjasError> {
    opt.as_ref().ok_or_else(|| OjasError::Shape {
        op: "run_varpos_decode_block",
        detail: format!("spec enables {name}, but BlockParams::{name} is None"),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_varpos_decode_block<B: Backend>(
    eval: &mut Eval<B>,
    spec: &ModelSpec,
    pool: &mut KvBlockPool,
    rope: &Rope,
    config: BatchSchedulerConfig,
    layer_idx: usize,
    p: &BlockParams<Tensor>,
    x: &Tensor,
    v0: Option<&Tensor>,
    positions: &[usize],
    slot_dev: &Tensor,
    bt_dev: &Tensor,
    sl_dev: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let bsz = positions.len();
    let (nh, nkv, dh) = (spec.n_head, spec.n_kv_head, spec.head_dim);
    let eps = spec.eps();

    // 1. Batched norm1 & QKV projections (with optional QKV bias).
    let h = eval.rms_norm(x, &p.norm1, eps)?;
    let (q_lin, k_lin, v_lin) = if spec.qkv_bias {
        let qb = require_block_param(&p.q_bias, "q_bias")?;
        let kb = require_block_param(&p.k_bias, "k_bias")?;
        let vb = require_block_param(&p.v_bias, "v_bias")?;
        (
            eval.linear_bias(&h, &p.q_proj, qb)?,
            eval.linear_bias(&h, &p.k_proj, kb)?,
            eval.linear_bias(&h, &p.v_proj, vb)?,
        )
    } else {
        (
            eval.linear(&h, &p.q_proj)?,
            eval.linear(&h, &p.k_proj)?,
            eval.linear(&h, &p.v_proj)?,
        )
    };
    let q = q_lin.reshape(&[bsz, 1, nh, dh])?;
    let k = k_lin.reshape(&[bsz, 1, nkv, dh])?;
    let raw_v = v_lin.reshape(&[bsz, 1, nkv, dh])?;

    // 2. Optional batched QK-norm, per-sequence RoPE at each sequence's own position.
    let (q, k) = if spec.qk_norm {
        let qn = require_block_param(&p.q_norm, "q_norm")?;
        let kn = require_block_param(&p.k_norm, "k_norm")?;
        (eval.rms_norm(&q, qn, eps)?, eval.rms_norm(&k, kn, eps)?)
    } else {
        (q, k)
    };

    let mut q_parts = Vec::with_capacity(bsz);
    let mut k_parts = Vec::with_capacity(bsz);
    for (b, &pos) in positions.iter().enumerate() {
        let rope_slice = rope.slice(pos, 1)?;
        let qb = eval.backend().slice(&q, 0, b, 1)?;
        let kb = eval.backend().slice(&k, 0, b, 1)?;
        q_parts.push(eval.rope(&qb, &rope_slice.cos, &rope_slice.sin)?);
        k_parts.push(eval.rope(&kb, &rope_slice.cos, &rope_slice.sin)?);
    }
    let q_refs: Vec<&Tensor> = q_parts.iter().collect();
    let k_refs: Vec<&Tensor> = k_parts.iter().collect();
    let q = eval.backend().concat(&q_refs, 0)?;
    let k = eval.backend().concat(&k_refs, 0)?;

    // 3. Optional batched value residual blend.
    let v = if spec.value_residual {
        match v0 {
            Some(v0) => {
                let vr = require_block_param(&p.vr_lambda, "vr_lambda")?;
                eval.vres(&raw_v, v0, vr)?
            }
            None => raw_v.clone(),
        }
    } else {
        raw_v.clone()
    };

    // 4. Single batched paged_kv_write + single batched paged_kv_attention_forward.
    let k_flat = k.reshape(&[bsz, nkv, dh])?;
    let v_flat = v.reshape(&[bsz, nkv, dh])?;
    {
        let (k_pool, v_pool) = pool.layer_mut(layer_idx)?;
        eval.backend().paged_kv_write(
            k_pool,
            &k_flat,
            slot_dev,
            config.block_size,
            config.page_dtype,
        )?;
        eval.backend().paged_kv_write(
            v_pool,
            &v_flat,
            slot_dev,
            config.block_size,
            config.page_dtype,
        )?;
    }
    let (k_pool, v_pool) = pool.layer(layer_idx)?;
    let y = eval.backend().paged_kv_attention_forward(
        &q,
        k_pool,
        v_pool,
        bt_dev,
        sl_dev,
        config.block_size,
        config.page_dtype,
        spec.attention_window(),
    )?;

    // 5. Optional batched gate, o_proj, residual.
    let y = if spec.gated_attention {
        let gw = require_block_param(&p.gate_w, "gate_w")?;
        let gb = require_block_param(&p.gate_b, "gate_b")?;
        eval.gate(&h, gw, gb, &y)?
    } else {
        y
    };
    let y = y.reshape(&[bsz, 1, spec.q_width()])?;
    let o = eval.linear(&y, &p.o_proj)?;
    let x = eval.add(x, &o)?;

    // 6. Batched norm2, SwiGLU MLP, residual.
    let h2 = eval.rms_norm(&x, &p.norm2, eps)?;
    let a = eval.linear(&h2, &p.ffn_gate)?;
    let a = eval.silu(&a)?;
    let u = eval.linear(&h2, &p.ffn_up)?;
    let m = eval.mul(&a, &u)?;
    let down = eval.linear(&m, &p.ffn_down)?;
    let x = eval.add(&x, &down)?;
    Ok((x, raw_v))
}
