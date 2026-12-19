//! `Eval`-backed Qwen3.5 text generator with a device-resident hybrid cache.
//!
//! Each `Attention` layer keeps `[1, max_seq, kv_heads, head_dim]` K and V
//! caches updated via `kv_cache_write` and read via `cached_attention_forward`.
//! Each `GatedDeltaNet` layer keeps its `[1, gdn_heads, gdn_key_dim,
//! gdn_value_dim]` recurrent state and `[1, conv_width - 1, C]` rolling
//! pre-convolution input histories for `q`, `k`, and `v`. All `1 + w` RMSNorm
//! weights are precomputed once at decoder construction.
//!
//! Logits are projected for the last position only (`[1, vocab]`). Greedy
//! decoding (`forward_greedy`) selects the winner on the device via
//! `argmax_rows` (4-byte readback), `forward_top` with `k == 1` uses
//! `topk_rows` (8-byte readback), and both keep the `[1, 1]` U32 device tensor
//! pending so the next step feeds the token ID from the device with zero host
//! upload.

use std::path::Path;
use std::sync::Arc;

use ojas_core::{Backend, DType, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_model::qwen35::{
    bind, forward_hidden_cached, place_hf, precompute_norms_for_spec, Qwen35CacheSnapshot,
    Qwen35CacheStep, Qwen35HybridCache, Qwen35Norms, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{Eval, Graph};

use crate::decode::{self, check_token, Forward, Pick};
use crate::device::HostTraffic;
use crate::readback;
use crate::sample::GenerateConfig;
use crate::scheduler::token_logprob;

const OP: &str = "Qwen35Decoder::forward";
const TOP_OP: &str = "Qwen35Decoder::forward_top";

/// An `Eval`-backed Qwen3.5 text decoder with a device-resident hybrid cache
/// on any [`Backend`].
pub struct Qwen35Decoder<B: Backend> {
    eval: Eval<B>,
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    norms: Qwen35Norms<Tensor>,
    tables: Qwen35Tables,
    cache: Qwen35HybridCache,
    traffic: HostTraffic,
    /// The id the last [`Self::forward_greedy`] or `k == 1`
    /// [`Self::forward_top`] returned and its `[1, 1]` U32 tensor on `B`,
    /// fed back on the next step with zero host upload.
    pending: Option<(u32, Tensor)>,
}

impl<B: Backend> Qwen35Decoder<B> {
    /// Construct a decoder from already-loaded Qwen3.5 parameters, uploading
    /// them to `backend`, precomputing all `1 + w` RMSNorm weights, allocating
    /// the hybrid cache, and building the partial-RoPE tables for `max_seq`
    /// positions.
    pub fn new(
        backend: B,
        spec: &Qwen35Spec,
        params: &Qwen35Params<Tensor>,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        check_max_seq("Qwen35Decoder::new", spec, max_seq)?;
        let mut eval = Eval::new(backend);
        let params = bind(&mut eval, params)?;
        Self::from_bound(eval, spec, params, max_seq)
    }

    /// Open a single-file or sharded Hugging Face Qwen3.5 checkpoint at `path`
    /// through [`CheckpointView`], place its weights directly onto `backend`
    /// via [`place_hf`], precompute all `1 + w` RMSNorm weights, allocate the
    /// hybrid cache, and build the partial-RoPE tables for `max_seq`
    /// positions.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        backend: B,
        path: &Path,
        spec: &Qwen35Spec,
        prefix: &str,
        linears: DType,
        table: DType,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        check_max_seq("Qwen35Decoder::from_checkpoint", spec, max_seq)?;
        let view = CheckpointView::open(path).map_err(|e| OjasError::Shape {
            op: "Qwen35Decoder::from_checkpoint",
            detail: format!("open checkpoint {}: {}", path.display(), e.detail()),
        })?;
        let params = place_hf(&backend, spec, &Arc::new(view), prefix, linears, table)?;
        Self::from_bound(Eval::new(backend), spec, params, max_seq)
    }

    fn from_bound(
        mut eval: Eval<B>,
        spec: &Qwen35Spec,
        params: Qwen35Params<Tensor>,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        let tables = Qwen35Tables::new_on(spec, max_seq, eval.backend())?;
        let norms = precompute_norms_for_spec(&mut eval, spec, &params.frozen_view(), &tables)?;
        let cache = Qwen35HybridCache::new(eval.backend(), spec, max_seq)?;
        Ok(Self {
            eval,
            spec: spec.clone(),
            params,
            norms,
            tables,
            cache,
            traffic: HostTraffic::default(),
            pending: None,
        })
    }

    /// The model specification.
    pub fn spec(&self) -> &Qwen35Spec {
        &self.spec
    }

    /// Maximum sequence length supported by this decoder's RoPE tables and
    /// hybrid cache.
    pub fn max_seq(&self) -> usize {
        self.cache.max_seq()
    }

    /// Number of positions currently filled in the hybrid cache.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Whether the hybrid cache has zero filled positions.
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Number of free positions remaining in the hybrid cache.
    pub fn remaining(&self) -> usize {
        self.cache.remaining()
    }

    /// Clear all cached positions and GDN recurrent/convolution states while
    /// keeping model weights, precomputed norms, RoPE tables, and Attention KV
    /// buffers resident on the device.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.pending = None;
    }

    /// Capture an immutable, device-resident prefix snapshot of the hybrid
    /// cache, charged to `backend.budget()`.
    pub fn snapshot(&self) -> Result<Qwen35CacheSnapshot, OjasError> {
        self.cache.snapshot(self.eval.backend())
    }

    /// Restore the hybrid cache to a previously captured [`Qwen35CacheSnapshot`]
    /// without mutating the snapshot.
    pub fn restore(&mut self, snapshot: &Qwen35CacheSnapshot) -> Result<(), OjasError> {
        self.cache.restore(self.eval.backend(), snapshot)?;
        self.pending = None;
        Ok(())
    }

    /// Reset the cache, prefill `prompt`, and return `(snapshot, last_logits)`
    /// for multi-candidate scoring without re-prefilling the shared prompt.
    pub fn prefill_for_scoring(
        &mut self,
        prompt: &[u32],
    ) -> Result<(Qwen35CacheSnapshot, Vec<f32>), OjasError> {
        self.reset();
        let last_logits = self.forward(prompt)?;
        let snapshot = self.snapshot()?;
        Ok((snapshot, last_logits))
    }

    /// Forward `tokens` at positions `len..len + tokens.len()`, project logits
    /// for **every** token position (`[tokens.len(), vocab]`), update the
    /// hybrid cache once synced, and return one `[vocab]` logit vector per
    /// input token.
    pub fn forward_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, OjasError> {
        const ALL_OP: &str = "Qwen35Decoder::forward_all_logits";
        let (h, step) = self.run_hidden(ALL_OP, tokens)?;
        let d = self.spec.hidden;
        let rows = h.reshape(&[tokens.len(), d])?;
        let head = self.params.lm_head.as_ref().unwrap_or(&self.params.embed);
        let logits = self.eval.linear(&rows, head)?;
        self.eval.backend().sync()?;
        let host = self.eval.backend().download(&logits)?;
        self.traffic.readback(&host)?;
        let flat = host.f32_slice()?;
        if flat.iter().any(|v| !v.is_finite()) {
            return Err(OjasError::NonFinite { op: ALL_OP });
        }
        let vocab = self.spec.vocab;
        let mut out = Vec::with_capacity(tokens.len());
        for i in 0..tokens.len() {
            out.push(flat[i * vocab..(i + 1) * vocab].to_vec());
        }
        self.cache.commit(step);
        Ok(out)
    }

    /// Score all tokens of `candidate` starting from an immutable prefix
    /// `snapshot` and its final-position logits `prefix_last_logits`, without
    /// mutating `snapshot` or re-prefilling the shared prompt.
    ///
    /// Returns per-token log-probabilities `[log P(c_0 | prefix),
    /// log P(c_1 | prefix, c_0), ...]`.
    pub fn score_candidate_from_snapshot(
        &mut self,
        snapshot: &Qwen35CacheSnapshot,
        prefix_last_logits: &[f32],
        candidate: &[u32],
    ) -> Result<Vec<f32>, OjasError> {
        const SCORE_OP: &str = "Qwen35Decoder::score_candidate_from_snapshot";
        if candidate.is_empty() {
            return Err(OjasError::Shape {
                op: SCORE_OP,
                detail: "candidate must be non-empty".into(),
            });
        }
        if prefix_last_logits.len() != self.spec.vocab {
            return Err(OjasError::Shape {
                op: SCORE_OP,
                detail: format!(
                    "prefix_last_logits len {} != vocab {}",
                    prefix_last_logits.len(),
                    self.spec.vocab
                ),
            });
        }
        for &tok in candidate {
            check_token(SCORE_OP, tok, self.spec.vocab)?;
        }
        let total =
            snapshot
                .len()
                .checked_add(candidate.len())
                .ok_or_else(|| OjasError::OutOfRange {
                    op: SCORE_OP,
                    detail: "snapshot.len() + candidate.len() overflows".into(),
                })?;
        if total > self.max_seq() {
            return Err(OjasError::CapacityExceeded {
                requested: total as u64,
                cap: self.max_seq() as u64,
                live: snapshot.len() as u64,
                detail: None,
            });
        }

        self.restore(snapshot)?;
        let all_logits = self.forward_all_logits(candidate)?;
        let mut logprobs = Vec::with_capacity(candidate.len());
        for (k, &tok) in candidate.iter().enumerate() {
            let row = if k == 0 {
                prefix_last_logits
            } else {
                all_logits[k - 1].as_slice()
            };
            logprobs.push(token_logprob(row, tok)?);
        }
        Ok(logprobs)
    }

    /// Host-to-device and device-to-host transfer counters recorded by forwards
    /// since construction.
    pub fn traffic(&self) -> HostTraffic {
        self.traffic
    }

    /// The backend every op runs on.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        OjasError::capacity_exceeded(
            self.cache.len().saturating_add(needed) as u64,
            self.cache.max_seq() as u64,
            self.cache.len() as u64,
        )
    }

    /// Forward `tokens` at positions `len..len + tokens.len()`, update the
    /// hybrid cache once synced, and return the last position's `[vocab]`
    /// logits on the host.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        let (logits, step) = self.run(tokens)?;
        let row = readback::readback_logits(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            OP,
        )?;
        self.cache.commit(step);
        Ok(row)
    }

    /// Incremental forward with device-side `argmax_rows`: reads back only the
    /// 4-byte winning token ID and keeps its `[1, 1]` U32 device tensor pending
    /// for the next step.
    pub fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        let (logits, step) = self.run(tokens)?;
        let (id, next) = readback::readback_greedy(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            OP,
        )?;
        self.cache.commit(step);
        self.pending = Some((id, next.reshape(&[1, 1])?));
        Ok(id)
    }

    /// Incremental forward returning the `k` finite `(id, logit)` leaders
    /// ranked by `(logit desc, id asc)`. For `k == 1`, selects on device via
    /// `topk_rows` (8-byte readback) and keeps the winning token ID pending on
    /// device; for `k > 1`, ranks the lent `[1, vocab]` row via
    /// [`ojas_core::lend`].
    pub fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        let (logits, step) = self.run(tokens)?;
        let (leaders, kept) = readback::readback_top(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            k,
            OP,
            TOP_OP,
        )?;
        self.cache.commit(step);
        if let (Some(ids), &[(id, _)]) = (kept, leaders.as_slice()) {
            self.pending = Some((id, ids.reshape(&[1, 1])?));
        }
        Ok(leaders)
    }

    fn run_hidden(
        &mut self,
        op: &'static str,
        tokens: &[u32],
    ) -> Result<(Tensor, Qwen35CacheStep), OjasError> {
        let pending = self.pending.take();
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op,
                detail: "tokens is empty".into(),
            });
        }
        if tokens.len() > self.remaining() {
            return Err(self.refusal(tokens.len()));
        }
        for &id in tokens {
            check_token(op, id, self.spec.vocab)?;
        }
        let ids = match pending {
            Some((id, resident)) if tokens == [id] => resident,
            _ => {
                let budget = self.eval.backend().budget().clone();
                let host_ids = Tensor::from_u32(tokens, &[1, tokens.len()], &budget)?;
                self.traffic.upload(&host_ids)?;
                host_ids
            }
        };
        forward_hidden_cached(
            &mut self.eval,
            &self.spec,
            &self.params,
            &self.norms,
            &ids,
            &self.tables,
            &mut self.cache,
        )
    }

    fn run(&mut self, tokens: &[u32]) -> Result<(Tensor, Qwen35CacheStep), OjasError> {
        let (h, step) = self.run_hidden(OP, tokens)?;
        let d = self.spec.hidden;
        let row_bytes = d * h.dtype().size();
        let last = h.narrow((tokens.len() - 1) * row_bytes, &[1, d], &[d, 1])?;
        let head = self.params.lm_head.as_ref().unwrap_or(&self.params.embed);
        let logits = self.eval.linear(&last, head)?;
        Ok((logits, step))
    }

    /// Greedy continuation of `prompt` up to `max_new_tokens`, stopping early
    /// if any token in `stop_tokens` is emitted (the stop token is included).
    pub fn greedy_decode(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<Vec<u32>, OjasError> {
        decode::decode(
            self,
            "Qwen35Decoder::greedy_decode",
            prompt,
            max_new_tokens,
            stop_tokens,
            Pick::Greedy,
        )
    }

    /// Sampled continuation of `prompt` under `cfg`, using `ojas-infer`'s
    /// shared sampling loop (`sample_token` + `SplitMix64`).
    pub fn generate(
        &mut self,
        prompt: &[u32],
        cfg: &GenerateConfig,
    ) -> Result<Vec<u32>, OjasError> {
        decode::generate(self, "Qwen35Decoder::generate", prompt, cfg)
    }
}

fn check_max_seq(op: &'static str, spec: &Qwen35Spec, max_seq: usize) -> Result<(), OjasError> {
    spec.validate()?;
    if max_seq == 0 {
        return Err(OjasError::Shape {
            op,
            detail: "max_seq must be at least 1".into(),
        });
    }
    if let Some(limit) = spec.max_positions {
        if max_seq > limit {
            return Err(OjasError::Shape {
                op,
                detail: format!("max_seq {max_seq} exceeds max_position_embeddings {limit}"),
            });
        }
    }
    Ok(())
}

impl<B: Backend> Forward for Qwen35Decoder<B> {
    fn room(&self) -> usize {
        self.remaining()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        Qwen35Decoder::refusal(self, needed)
    }

    fn vocab(&self) -> usize {
        self.spec.vocab
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        Qwen35Decoder::forward(self, tokens)
    }

    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        Qwen35Decoder::forward_greedy(self, tokens)
    }

    fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        Qwen35Decoder::forward_top(self, tokens, k)
    }
}
