//! `Eval`-backed Qwen3.5 text generator with device-resident hybrid caching.
//!
//! Each `GatedDeltaNet` layer maintains its `[1, K - 1, C]` causal convolution
//! buffers and `[1, H, Dk, Dv]` recurrent state on the device, updated in place
//! via [`ojas_core::BackendModule::causal_conv1d_silu_stateful_forward`] and
//! [`ojas_core::BackendModule::gdn_step_forward`] (with zero training
//! checkpoint allocations). Each `Attention` layer maintains its
//! `[1, max_seq, Hkv, D]` key/value cache via
//! [`ojas_core::BackendModule::kv_cache_write`] and
//! [`ojas_core::BackendModule::cached_attention_forward`]. All `1 + w` RMSNorm
//! weights are precomputed once at initialization.
//!
//! Greedy and `top_k = 1` decoding select winners on the device via
//! `argmax_rows` / `topk_rows` and reuse the resulting device token id on the
//! next step without re-uploading it, matching [`crate::DeviceDecoder`].

use std::path::Path;
use std::sync::Arc;

use ojas_core::{Backend, DType, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_model::qwen35::{
    bind, forward_hidden_cached, place_hf, Qwen35Cache, Qwen35Norms, Qwen35Params, Qwen35Spec,
    Qwen35Tables,
};
use ojas_model::{Eval, Graph};

use crate::decode::{self, check_token, Forward, Pick};
use crate::device::{CopyOut, HostTraffic, Ranked};
use crate::sample::{leading_candidates, GenerateConfig};

const OP: &str = "Qwen35Decoder::forward";

/// An `Eval`-backed Qwen3.5 text decoder on any [`Backend`] with a
/// device-resident hybrid cache (GDN recurrent/conv states + Attention KV
/// caches).
pub struct Qwen35Decoder<B: Backend> {
    eval: Eval<B>,
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    norms: Qwen35Norms,
    tables: Qwen35Tables,
    cache: Qwen35Cache,
    traffic: HostTraffic,
    pending: Option<(u32, Tensor)>,
}

impl<B: Backend> Qwen35Decoder<B> {
    /// Construct a decoder from already-loaded Qwen3.5 parameters, uploading
    /// them to `backend`, precomputing `1 + w` RMSNorm weights, building the
    /// partial-RoPE tables, and allocating the hybrid cache for `max_seq`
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
        let tables =
            Qwen35Tables::new(spec, max_seq, eval.backend().budget())?.upload(eval.backend())?;
        let norms = Qwen35Norms::new(&mut eval, &params, &tables)?;
        let cache = Qwen35Cache::new(eval.backend(), spec, max_seq)?;
        eval.backend().sync()?;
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

    /// Open a single-file or sharded Hugging Face Qwen3.5 checkpoint at `path`
    /// through [`CheckpointView`], place its weights directly onto `backend`
    /// via [`place_hf`], precompute `1 + w` RMSNorm weights, build the
    /// partial-RoPE tables, and allocate the hybrid cache for `max_seq`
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
        let tables = Qwen35Tables::new(spec, max_seq, backend.budget())?.upload(&backend)?;
        let mut eval = Eval::new(backend);
        let norms = Qwen35Norms::new(&mut eval, &params, &tables)?;
        let cache = Qwen35Cache::new(eval.backend(), spec, max_seq)?;
        eval.backend().sync()?;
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

    /// Maximum sequence length supported by this decoder's cache and RoPE
    /// tables.
    pub fn max_seq(&self) -> usize {
        self.cache.max_seq()
    }

    /// The backend every op runs on.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    /// Number of positions currently committed in the cache.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// True when no positions are committed in the cache.
    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Remaining free positions in the cache.
    pub fn remaining(&self) -> usize {
        self.cache.remaining()
    }

    /// Reset the cache to position 0 and clear any pending device token id.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.pending = None;
    }

    /// Host-device traffic counted across forwards since initialization.
    pub fn traffic(&self) -> HostTraffic {
        self.traffic
    }

    fn refusal(&self, needed: usize) -> OjasError {
        OjasError::CapacityExceeded {
            requested: self.cache.len().saturating_add(needed) as u64,
            cap: self.cache.max_seq() as u64,
            live: self.cache.len() as u64,
        }
    }

    fn read_back(&mut self, t: &Tensor) -> Result<Tensor, OjasError> {
        if t.device().is_none() {
            return Ok(t.clone());
        }
        self.traffic.readback(t)?;
        self.eval.backend().download(t)
    }

    /// Validate `tokens`, run the incremental cached forward over positions
    /// `len..len + tokens.len()`, and return the last position's `[1, vocab]`
    /// logits on the device along with `tokens.len()` for the caller to
    /// advance after syncing.
    fn run(&mut self, tokens: &[u32]) -> Result<(Tensor, usize), OjasError> {
        let pending = self.pending.take();
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "tokens is empty".into(),
            });
        }
        for &id in tokens {
            check_token(OP, id, self.spec.vocab)?;
        }
        if tokens.len() > self.remaining() {
            return Err(self.refusal(tokens.len()));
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
        let h = forward_hidden_cached(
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
        Ok((logits, tokens.len()))
    }

    /// Forward `tokens` at positions `len..len + tokens.len()`, update the
    /// hybrid cache, and return the last position's `[vocab]` logits on the
    /// host via [`ojas_core::lend`]. `len` advances only after the backend
    /// syncs cleanly.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        let (logits, n) = self.run(tokens)?;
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
        self.cache.advance(n);
        Ok(row)
    }

    /// [`Self::forward`] for greedy decoding: selects argmax on the device
    /// (`argmax_rows`), reads back only the 4-byte token id, and keeps the
    /// device id tensor for the next step.
    pub fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        let (logits, n) = self.run(tokens)?;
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
        self.cache.advance(n);
        self.pending = Some((id, next.reshape(&[1, 1])?));
        Ok(id)
    }

    /// [`Self::forward`] for sampling that needs only the `k` leaders of the
    /// last position's logits. For `k == 1`, selects on device via `topk_rows`
    /// (8-byte readback); for `k > 1`, ranks the lent row in place via
    /// [`ojas_core::lend`].
    pub fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        let (logits, n) = self.run(tokens)?;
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
        self.cache.advance(n);
        if let (Some(ids), &[(id, _)]) = (kept, leaders.as_slice()) {
            self.pending = Some((id, ids.reshape(&[1, 1])?));
        }
        Ok(leaders)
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
