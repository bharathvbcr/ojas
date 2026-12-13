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
    bind, forward_hidden_cached, place_hf, precompute_norms, Qwen35CacheStep, Qwen35HybridCache,
    Qwen35Norms, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{Eval, Graph};

use crate::decode::{self, check_token, Forward, Pick};
use crate::device::HostTraffic;
use crate::sample::{leading_candidates, ranked_candidates, GenerateConfig};

const OP: &str = "Qwen35Decoder::forward";

/// [`Qwen35Decoder::forward`]'s fold: copy the lent `[1, vocab]` logits row
/// into a pre-reserved vector.
struct CopyOut(Vec<f32>);

impl ojas_core::HostFold for CopyOut {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSlice::F32(v) = window else {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        if v.len() > self.0.capacity() - self.0.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{} logits for a row of {}", v.len(), self.0.capacity()),
            });
        }
        self.0.extend_from_slice(v);
        Ok(())
    }
}

/// [`Qwen35Decoder::forward_top`]'s fold for `k > 1`: rank the lent row in
/// place with [`ranked_candidates`].
struct Ranked {
    k: usize,
    ranked: Vec<(u32, f32)>,
}

impl ojas_core::HostFold for Ranked {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSlice::F32(row) = window else {
            return Err(OjasError::Dtype {
                op: "Qwen35Decoder::forward_top",
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        self.ranked = ranked_candidates(row, Some(self.k))?;
        Ok(())
    }
}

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
        let tables =
            Qwen35Tables::new(spec, max_seq, eval.backend().budget())?.upload(eval.backend())?;
        let norms = precompute_norms(&mut eval, &params.frozen_view(), &tables)?;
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
        OjasError::CapacityExceeded {
            requested: self.cache.len().saturating_add(needed) as u64,
            cap: self.cache.max_seq() as u64,
            live: self.cache.len() as u64,
        }
    }

    /// Forward `tokens` at positions `len..len + tokens.len()`, update the
    /// hybrid cache once synced, and return the last position's `[vocab]`
    /// logits on the host.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        let (logits, step) = self.run(tokens)?;
        self.traffic.readback(&logits)?;
        let mut row = Vec::new();
        row.try_reserve_exact(self.spec.vocab)
            .map_err(|_| OjasError::CapacityExceeded {
                requested: (self.spec.vocab * 4) as u64,
                cap: 0,
                live: 0,
            })?;
        let (CopyOut(row), _) = ojas_core::lend(self.eval.backend(), &[&logits], CopyOut(row))?;
        self.eval.backend().sync()?;
        if row.len() != self.spec.vocab {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{} logits for vocab {}", row.len(), self.spec.vocab),
            });
        }
        self.cache.commit(step);
        Ok(row)
    }

    /// Incremental forward with device-side `argmax_rows`: reads back only the
    /// 4-byte winning token ID and keeps its `[1, 1]` U32 device tensor pending
    /// for the next step.
    pub fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        let (logits, step) = self.run(tokens)?;
        let next = self.eval.backend().argmax_rows(&logits)?;
        let host = self.read_back(&next)?;
        self.eval.backend().sync()?;
        let id = match host.u32_slice()? {
            &[id] => id,
            other => {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!("argmax_rows returned {} ids for one row", other.len()),
                })
            }
        };
        check_token(OP, id, self.spec.vocab)?;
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
        let (leaders, kept) = if k == 1 {
            let (values, ids) = self.eval.backend().topk_rows(&logits, 1)?;
            let host_values = self.read_back(&values)?;
            let host_ids = self.read_back(&ids)?;
            self.eval.backend().sync()?;
            let leaders = leading_candidates(&host_values.to_f32_vec()?, host_ids.u32_slice()?)?;
            (leaders, Some(ids))
        } else {
            if logits.device().is_some() {
                self.traffic.readback(&logits)?;
            }
            let fold = Ranked {
                k,
                ranked: Vec::new(),
            };
            let (Ranked { ranked, .. }, _) =
                ojas_core::lend(self.eval.backend(), &[&logits], fold)?;
            self.eval.backend().sync()?;
            (ranked, None)
        };
        for &(id, _) in &leaders {
            check_token(OP, id, self.spec.vocab)?;
        }
        self.cache.commit(step);
        if let (Some(ids), &[(id, _)]) = (kept, leaders.as_slice()) {
            self.pending = Some((id, ids.reshape(&[1, 1])?));
        }
        Ok(leaders)
    }

    fn read_back(&mut self, t: &Tensor) -> Result<Tensor, OjasError> {
        if t.device().is_none() {
            return Ok(t.clone());
        }
        self.traffic.readback(t)?;
        self.eval.backend().download(t)
    }

    fn run(&mut self, tokens: &[u32]) -> Result<(Tensor, Qwen35CacheStep), OjasError> {
        let pending = self.pending.take();
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "tokens is empty".into(),
            });
        }
        if tokens.len() > self.remaining() {
            return Err(self.refusal(tokens.len()));
        }
        for &id in tokens {
            check_token(OP, id, self.spec.vocab)?;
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
        let (h, step) = forward_hidden_cached(
            &mut self.eval,
            &self.spec,
            &self.params,
            &self.norms,
            &ids,
            &self.tables,
            &mut self.cache,
        )?;
        let d = self.spec.hidden;
        let row_bytes = d * h.dtype().size();
        let last = h.narrow((tokens.len() - 1) * row_bytes, &[1, d], &[d, 1])?;
        let logits = self.eval.linear(&last, &self.params.embed)?;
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
