//! Cached Qwen3.5 decoder (`Qwen35Decoder<B>` and `Qwen35Cache`) on any
//! [`Backend`].
//!
//! Each attention layer keeps a `[1, capacity, kv_heads, head_dim]` KV cache
//! written with `kv_cache_write` and read with `cached_attention_forward`.
//! Each Gated DeltaNet layer keeps its recurrent state
//! `[1, gdn_heads, gdn_key_dim, gdn_value_dim]` and three oldest-first causal
//! conv1d tail buffers (`conv_q`, `conv_k` of `[1, gdn_heads * gdn_key_dim,
//! d_conv - 1]` and `conv_v` of `[1, gdn_heads * gdn_value_dim, d_conv - 1]`),
//! updated through `causal_conv1d_silu_step` and `gdn_recurrent_step`.
//!
//! [`Qwen35Cache::new`] computes the exact byte total of all per-layer states
//! and charges them upfront via [`Budget::check_room`], failing closed with
//! [`OjasError::CapacityExceeded`] before allocating any tensor when the budget
//! cannot fit the cache.

use std::path::Path;
use std::sync::Arc;

use ojas_core::{Backend, BackendId, DType, GdnInputs, OjasError, Tensor};
use ojas_io::CheckpointView;
use ojas_model::lora::{LoraConfig, LoraSite};
use ojas_model::qwen35::{
    place_hf_view, AttnParams, GdnParams, LayerLora, LayerParams, MixerLora, MixerParams,
    Qwen35Lora, Qwen35Mixer, Qwen35Params, Qwen35Spec, Qwen35Tables,
};

use crate::decode::{self, check_token, Forward};
use crate::sample::GenerateConfig;

const OP: &str = "Qwen35Decoder::forward";
const DECODE_OP: &str = "Qwen35Decoder::decode";

/// Per-layer cached state for a Qwen3.5 attention layer.
struct AttnLayerState {
    k: Tensor,
    v: Tensor,
}

/// Per-layer cached state for a Qwen3.5 Gated DeltaNet layer.
struct GdnLayerState {
    /// `[1, gdn_heads, gdn_key_dim, gdn_value_dim]`.
    state: Tensor,
    /// `[1, gdn_heads * gdn_key_dim, d_conv - 1]`.
    conv_q: Tensor,
    /// `[1, gdn_heads * gdn_key_dim, d_conv - 1]`.
    conv_k: Tensor,
    /// `[1, gdn_heads * gdn_value_dim, d_conv - 1]`.
    conv_v: Tensor,
}

enum LayerState {
    Attention(AttnLayerState),
    GatedDeltaNet(GdnLayerState),
}

/// Per-layer KV and recurrent/conv1d state for a Qwen3.5 model (batch size 1).
///
/// All layer state tensors are allocated upfront and charged to `backend`'s
/// [`Budget`]. A budget that cannot hold the full cache fails closed with
/// [`OjasError::CapacityExceeded`] before any tensor is allocated.
pub struct Qwen35Cache {
    layers: Vec<LayerState>,
    capacity: usize,
    len: usize,
    bytes: usize,
    has_recurrent: bool,
}

impl Qwen35Cache {
    /// Compute the exact byte footprint of all KV, GDN recurrent, and conv1d
    /// state tensors for `spec` at `capacity` (batch size 1).
    pub fn bytes_for(spec: &Qwen35Spec, capacity: usize) -> Result<usize, OjasError> {
        const NEW: &str = "Qwen35Cache::bytes_for";
        spec.validate()?;
        if capacity == 0 {
            return Err(OjasError::Shape {
                op: NEW,
                detail: "capacity is 0".to_string(),
            });
        }
        if spec.conv_width < 2 {
            return Err(OjasError::Shape {
                op: NEW,
                detail: format!("conv_width {} < 2 (no tail state buffer)", spec.conv_width),
            });
        }
        let f32_bytes = DType::F32.size();
        let overflow = || OjasError::OutOfRange {
            op: NEW,
            detail: "cache byte size overflows usize".to_string(),
        };
        let attn_layer_bytes = 2usize
            .checked_mul(capacity)
            .and_then(|n| n.checked_mul(spec.kv_heads))
            .and_then(|n| n.checked_mul(spec.head_dim))
            .and_then(|n| n.checked_mul(f32_bytes))
            .ok_or_else(overflow)?;
        let gdn_state_elems = spec
            .gdn_heads
            .checked_mul(spec.gdn_key_dim)
            .and_then(|n| n.checked_mul(spec.gdn_value_dim))
            .ok_or_else(overflow)?;
        let [cq, ck, cv] = spec.gdn_qkv_channels();
        let conv_elems = cq
            .checked_add(ck)
            .and_then(|n| n.checked_add(cv))
            .and_then(|n| n.checked_mul(spec.conv_width - 1))
            .ok_or_else(overflow)?;
        let gdn_layer_bytes = gdn_state_elems
            .checked_add(conv_elems)
            .and_then(|n| n.checked_mul(f32_bytes))
            .ok_or_else(overflow)?;

        let mut total = 0usize;
        for &kind in &spec.layers {
            let add = match kind {
                Qwen35Mixer::Attention => attn_layer_bytes,
                Qwen35Mixer::GatedDeltaNet => gdn_layer_bytes,
            };
            total = total.checked_add(add).ok_or_else(overflow)?;
        }
        Ok(total)
    }

    /// Allocate zero-initialized per-layer cache state on `backend`, checking
    /// the full byte footprint against `backend.budget()` upfront.
    pub fn new<B: Backend + ?Sized>(
        backend: &B,
        spec: &Qwen35Spec,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        let total_bytes = Self::bytes_for(spec, capacity)?;
        let total_u64 = u64::try_from(total_bytes).map_err(|_| OjasError::OutOfRange {
            op: "Qwen35Cache::new",
            detail: "cache byte size overflows u64".to_string(),
        })?;
        let budget = backend.budget();
        budget.check_room(total_u64)?;

        let alloc_zeros = |shape: &[usize]| -> Result<Tensor, OjasError> {
            let host = Tensor::zeros(shape, DType::F32, budget)?;
            if backend.id() == BackendId::Cpu {
                Ok(host)
            } else {
                backend.upload(&host)
            }
        };

        let [cq, ck, cv] = spec.gdn_qkv_channels();
        let tail = spec.conv_width - 1;
        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut has_recurrent = false;
        for &kind in &spec.layers {
            match kind {
                Qwen35Mixer::Attention => {
                    let shape = [1, capacity, spec.kv_heads, spec.head_dim];
                    layers.push(LayerState::Attention(AttnLayerState {
                        k: alloc_zeros(&shape)?,
                        v: alloc_zeros(&shape)?,
                    }));
                }
                Qwen35Mixer::GatedDeltaNet => {
                    has_recurrent = true;
                    layers.push(LayerState::GatedDeltaNet(GdnLayerState {
                        state: alloc_zeros(&[
                            1,
                            spec.gdn_heads,
                            spec.gdn_key_dim,
                            spec.gdn_value_dim,
                        ])?,
                        conv_q: alloc_zeros(&[1, cq, tail])?,
                        conv_k: alloc_zeros(&[1, ck, tail])?,
                        conv_v: alloc_zeros(&[1, cv, tail])?,
                    }));
                }
            }
        }
        Ok(Self {
            layers,
            capacity,
            len: 0,
            bytes: total_bytes,
            has_recurrent,
        })
    }

    /// Number of token positions currently cached.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is empty (`len == 0`).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum sequence length this cache can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Total bytes charged for all per-layer KV, GDN, and conv1d state tensors.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether any layer in this cache carries recurrent GDN / conv1d state.
    pub fn has_recurrent_layers(&self) -> bool {
        self.has_recurrent
    }

    /// Reset position to 0. Subsequent forward calls start from a clean zero
    /// recurrent/conv state and overwrite KV slots from position 0.
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Truncate an attention-only cache to `new_len <= self.len`. Refuses
    /// hybrid caches (use [`Qwen35Decoder::truncate`], which replays token
    /// history to reconstruct recurrent GDN and conv1d states).
    pub fn truncate(&mut self, new_len: usize) -> Result<(), OjasError> {
        const TRUNC: &str = "Qwen35Cache::truncate";
        if new_len > self.len {
            return Err(OjasError::OutOfRange {
                op: TRUNC,
                detail: format!("truncate {new_len} > len {}", self.len),
            });
        }
        if new_len == 0 {
            self.reset();
            return Ok(());
        }
        if new_len == self.len {
            return Ok(());
        }
        if self.has_recurrent {
            return Err(OjasError::Unsupported {
                op: TRUNC,
                detail: "hybrid cache with GDN/conv1d layers cannot truncate in place without token replay; use Qwen35Decoder::truncate".to_string(),
            });
        }
        self.len = new_len;
        Ok(())
    }
}

/// Precomputed `1 + w` norm weights resident on the backend.
struct PrecomputedLayerNorms {
    input: Tensor,
    post: Tensor,
    qk: Option<(Tensor, Tensor)>,
}

/// Pre-scaled LoRA adapter site (with `b` already multiplied by `scaling` when
/// `scaling != 1.0`, matching `ojas_model::qwen35::forward_hidden_lora`).
struct ScaledLora {
    layers: Vec<LayerLora<LoraSite<Tensor>>>,
}

/// Cached Qwen3.5 decoder on any [`Backend`] (batch size 1).
pub struct Qwen35Decoder<B: Backend> {
    backend: B,
    spec: Qwen35Spec,
    params: Qwen35Params<Tensor>,
    lora: Option<ScaledLora>,
    norms: Vec<PrecomputedLayerNorms>,
    final_norm: Tensor,
    tables: Qwen35Tables,
    cache: Qwen35Cache,
    /// Accepted token history for exact `truncate` rollback on hybrid models.
    history: Vec<u32>,
}

fn place_tensor<B: Backend + ?Sized>(backend: &B, t: &Tensor) -> Result<Tensor, OjasError> {
    if t.device().unwrap_or(BackendId::Cpu) == backend.id() {
        Ok(t.clone())
    } else {
        backend.upload(t)
    }
}

fn precompute_norms<B: Backend + ?Sized>(
    backend: &B,
    params: &Qwen35Params<Tensor>,
    tables: &Qwen35Tables,
) -> Result<(Vec<PrecomputedLayerNorms>, Tensor), OjasError> {
    let mut norms = Vec::with_capacity(params.layers.len());
    for l in &params.layers {
        let qk = match &l.mixer {
            MixerParams::Attention(m) => Some((
                backend.residual_add_forward(&m.q_norm, &tables.ones_head)?,
                backend.residual_add_forward(&m.k_norm, &tables.ones_head)?,
            )),
            MixerParams::GatedDeltaNet(_) => None,
        };
        norms.push(PrecomputedLayerNorms {
            input: backend.residual_add_forward(&l.input_norm, &tables.ones_hidden)?,
            post: backend.residual_add_forward(&l.post_norm, &tables.ones_hidden)?,
            qk,
        });
    }
    let final_norm = backend.residual_add_forward(&params.norm, &tables.ones_hidden)?;
    Ok((norms, final_norm))
}

fn prepare_lora<B: Backend + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    lora: &Qwen35Lora<LoraSite<Tensor>>,
    config: &LoraConfig,
) -> Result<ScaledLora, OjasError> {
    const OP: &str = "Qwen35Decoder::new_with_lora";
    if lora.layers.len() != spec.layers.len() {
        return Err(OjasError::Shape {
            op: OP,
            detail: format!(
                "{} LoRA layers for spec with {} layers",
                lora.layers.len(),
                spec.layers.len()
            ),
        });
    }
    let scale = config.scaling();
    let placed = lora.try_map(&mut |site| -> Result<LoraSite<Tensor>, OjasError> {
        let a = place_tensor(backend, &site.a)?;
        let mut b = Vec::with_capacity(site.b.len());
        for part in &site.b {
            let p = place_tensor(backend, part)?;
            if scale != 1.0 {
                let s_host =
                    Tensor::from_f32(&vec![scale; p.num_elements()?], p.shape(), backend.budget())?;
                let s = place_tensor(backend, &s_host)?;
                b.push(backend.mul_forward(&p, &s)?);
            } else {
                b.push(p);
            }
        }
        Ok(LoraSite { a, b })
    })?;
    Ok(ScaledLora {
        layers: placed.layers,
    })
}

impl<B: Backend> Qwen35Decoder<B> {
    /// Construct a cached Qwen3.5 decoder on `backend`, uploading any host
    /// parameters, precomputing RoPE tables and `1 + w` norm weights, and
    /// allocating [`Qwen35Cache`] upfront.
    pub fn new(
        backend: B,
        spec: &Qwen35Spec,
        params: &Qwen35Params<Tensor>,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        Self::build(backend, spec, params, None, capacity)
    }

    /// Construct a cached Qwen3.5 decoder with LoRA adapters applied at decode
    /// time (dropout is disabled for inference).
    pub fn new_with_lora(
        backend: B,
        spec: &Qwen35Spec,
        params: &Qwen35Params<Tensor>,
        lora: &Qwen35Lora<LoraSite<Tensor>>,
        config: &LoraConfig,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        Self::build(backend, spec, params, Some((lora, config)), capacity)
    }

    /// Load a single-file or sharded HuggingFace safetensors checkpoint
    /// directly onto `backend` via [`CheckpointView`] and construct a cached
    /// decoder.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint(
        backend: B,
        path: impl AsRef<Path>,
        spec: &Qwen35Spec,
        prefix: &str,
        linears: DType,
        table: DType,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Qwen35Decoder::from_checkpoint";
        let view = Arc::new(
            CheckpointView::open(path.as_ref()).map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("{}: {}", path.as_ref().display(), e.detail()),
            })?,
        );
        let params = place_hf_view(&backend, spec, &view, prefix, linears, table)?;
        Self::build_placed(backend, spec, params, None, capacity)
    }

    /// Load a single-file or sharded HuggingFace safetensors checkpoint onto
    /// `backend` and attach LoRA adapters.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint_with_lora(
        backend: B,
        path: impl AsRef<Path>,
        spec: &Qwen35Spec,
        prefix: &str,
        linears: DType,
        table: DType,
        lora: &Qwen35Lora<LoraSite<Tensor>>,
        config: &LoraConfig,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        const OP: &str = "Qwen35Decoder::from_checkpoint_with_lora";
        let view = Arc::new(
            CheckpointView::open(path.as_ref()).map_err(|e| OjasError::Shape {
                op: OP,
                detail: format!("{}: {}", path.as_ref().display(), e.detail()),
            })?,
        );
        let params = place_hf_view(&backend, spec, &view, prefix, linears, table)?;
        Self::build_placed(backend, spec, params, Some((lora, config)), capacity)
    }

    fn build(
        backend: B,
        spec: &Qwen35Spec,
        params: &Qwen35Params<Tensor>,
        lora: Option<(&Qwen35Lora<LoraSite<Tensor>>, &LoraConfig)>,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        const NEW: &str = "Qwen35Decoder::new";
        spec.validate()?;
        if params.layers.len() != spec.layers.len() {
            return Err(OjasError::Shape {
                op: NEW,
                detail: format!(
                    "{} layers for spec with {} layers",
                    params.layers.len(),
                    spec.layers.len()
                ),
            });
        }
        let placed = params.try_map(&mut |t| place_tensor(&backend, t))?;
        Self::build_placed(backend, spec, placed, lora, capacity)
    }

    fn build_placed(
        backend: B,
        spec: &Qwen35Spec,
        params: Qwen35Params<Tensor>,
        lora: Option<(&Qwen35Lora<LoraSite<Tensor>>, &LoraConfig)>,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        spec.validate()?;
        let cache = Qwen35Cache::new(&backend, spec, capacity)?;
        let tables = Qwen35Tables::new(spec, capacity, backend.budget())?.upload(&backend)?;
        let (norms, final_norm) = precompute_norms(&backend, &params, &tables)?;
        let scaled_lora = match lora {
            Some((l, cfg)) => Some(prepare_lora(&backend, spec, l, cfg)?),
            None => None,
        };
        Ok(Self {
            backend,
            spec: spec.clone(),
            params,
            lora: scaled_lora,
            norms,
            final_norm,
            tables,
            cache,
            history: Vec::new(),
        })
    }

    pub fn spec(&self) -> &Qwen35Spec {
        &self.spec
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn cache(&self) -> &Qwen35Cache {
        &self.cache
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.cache.capacity()
    }

    /// Maximum sequence length supported by this decoder's cache and RoPE tables.
    pub fn max_seq(&self) -> usize {
        self.cache.capacity()
    }

    /// Clear all cached positions and recurrent states.
    pub fn reset(&mut self) {
        self.cache.reset();
        self.history.clear();
    }

    /// Roll the cache back to `new_len <= self.len()`.
    ///
    /// For attention-only models this is O(1). For hybrid models containing
    /// GDN / conv1d layers, this resets state and replays the retained prefix
    /// `history[..new_len]` so recurrent and conv1d states match an uninterrupted
    /// forward of those tokens bit-identically.
    pub fn truncate(&mut self, new_len: usize) -> Result<(), OjasError> {
        const TRUNC: &str = "Qwen35Decoder::truncate";
        if new_len > self.cache.len {
            return Err(OjasError::OutOfRange {
                op: TRUNC,
                detail: format!("truncate {new_len} > len {}", self.cache.len),
            });
        }
        if new_len == self.cache.len {
            return Ok(());
        }
        if new_len == 0 {
            self.reset();
            return Ok(());
        }
        if !self.cache.has_recurrent {
            self.cache.len = new_len;
            self.history.truncate(new_len);
            return Ok(());
        }
        let prefix = self.history[..new_len].to_vec();
        self.cache.reset();
        self.history.clear();
        self.forward_hidden(&prefix)?;
        Ok(())
    }

    /// Forward `tokens` from the cache's current position, advancing the cache
    /// and returning the final normed hidden states `[1, tokens.len(), hidden]`
    /// resident on `self.backend`.
    pub fn forward_hidden(&mut self, tokens: &[u32]) -> Result<Tensor, OjasError> {
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "tokens is empty".to_string(),
            });
        }
        for &tok in tokens {
            check_token(OP, tok, self.spec.vocab)?;
        }
        let seq = tokens.len();
        let pos = self.cache.len;
        let next_len = pos.checked_add(seq).ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "cache position overflows usize".to_string(),
        })?;
        if next_len > self.cache.capacity {
            return Err(OjasError::CapacityExceeded {
                requested: next_len as u64,
                live: pos as u64,
                cap: self.cache.capacity as u64,
            });
        }

        let ids_host = Tensor::from_u32(tokens, &[1, seq], self.backend.budget())?;
        let ids = place_tensor(&self.backend, &ids_host)?;

        let r = self.spec.rotary_dim;
        let cos = self
            .tables
            .cos
            .narrow(pos * r * DType::F32.size(), &[seq, r], &[r, 1])?;
        let sin = self
            .tables
            .sin
            .narrow(pos * r * DType::F32.size(), &[seq, r], &[r, 1])?;

        let mut x = self.backend.embedding_forward(&self.params.embed, &ids)?;
        let mut staged_gdn: Vec<(usize, GdnLayerState)> = Vec::new();
        let use_prev_state = pos > 0;

        for (i, (layer, norm)) in self.params.layers.iter().zip(&self.norms).enumerate() {
            let lc = self.lora.as_ref().map(|l| &l.layers[i]);
            let h = self
                .backend
                .rms_norm_forward(&x, &norm.input, self.spec.eps)?;
            let mixed = match (&layer.mixer, &norm.qk, &mut self.cache.layers[i]) {
                (MixerParams::Attention(m), Some((q_norm, k_norm)), LayerState::Attention(kv)) => {
                    run_attention_layer(
                        &self.backend,
                        &self.spec,
                        m,
                        lc,
                        q_norm,
                        k_norm,
                        &h,
                        seq,
                        pos,
                        &cos,
                        &sin,
                        kv,
                    )?
                }
                (MixerParams::GatedDeltaNet(m), None, LayerState::GatedDeltaNet(gs)) => {
                    let (mixed, next_gs) = run_gdn_layer(
                        &self.backend,
                        &self.spec,
                        m,
                        lc,
                        &h,
                        seq,
                        if use_prev_state { Some(gs) } else { None },
                    )?;
                    staged_gdn.push((i, next_gs));
                    mixed
                }
                _ => {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!("layer {i}: cache state does not match mixer kind"),
                    })
                }
            };
            x = self.backend.residual_add_forward(&x, &mixed)?;
            let h2 = self
                .backend
                .rms_norm_forward(&x, &norm.post, self.spec.eps)?;
            let mlp_out = run_mlp(&self.backend, layer, lc, &h2)?;
            x = self.backend.residual_add_forward(&x, &mlp_out)?;
        }

        let hidden = self
            .backend
            .rms_norm_forward(&x, &self.final_norm, self.spec.eps)?;

        // Commit recurrent state updates and advance cache length only after
        // the entire forward succeeds.
        for (i, next_gs) in staged_gdn {
            if let LayerState::GatedDeltaNet(slot) = &mut self.cache.layers[i] {
                *slot = next_gs;
            }
        }
        self.cache.len = next_len;
        self.history.extend_from_slice(tokens);
        Ok(hidden)
    }

    /// Forward `tokens` and return the last position's `[vocab]` logits on the
    /// host.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        let hidden = self.forward_hidden(tokens)?;
        let seq = tokens.len();
        let d = self.spec.hidden;
        let last_row = hidden.narrow((seq - 1) * d * DType::F32.size(), &[1, d], &[d, 1])?;
        let logits_dev = self.backend.linear_forward(&last_row, &self.params.embed)?;
        let logits_host = self.backend.download(&logits_dev)?;
        Ok(logits_host.f32_slice()?.to_vec())
    }

    /// Greedy continuation of `prompt` for up to `new_tokens` tokens.
    pub fn greedy_decode(
        &mut self,
        prompt: &[u32],
        new_tokens: usize,
        stop_tokens: &[u32],
    ) -> Result<Vec<u32>, OjasError> {
        decode::decode(
            self,
            DECODE_OP,
            prompt,
            new_tokens,
            stop_tokens,
            decode::Pick::Greedy,
        )
    }

    /// Sampled continuation of `prompt` according to `cfg`.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        cfg: &GenerateConfig,
    ) -> Result<Vec<u32>, OjasError> {
        decode::generate(self, DECODE_OP, prompt, cfg)
    }
}

impl<B: Backend> Forward for Qwen35Decoder<B> {
    fn room(&self) -> usize {
        self.cache.capacity.saturating_sub(self.cache.len)
    }

    fn refusal(&self, needed: usize) -> OjasError {
        OjasError::CapacityExceeded {
            requested: self.cache.len.saturating_add(needed) as u64,
            live: self.cache.len as u64,
            cap: self.cache.capacity as u64,
        }
    }

    fn vocab(&self) -> usize {
        self.spec.vocab
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        Qwen35Decoder::forward(self, tokens)
    }
}

fn add_lora_part<B: Backend + ?Sized>(
    backend: &B,
    site: Option<&LoraSite<Tensor>>,
    down: Option<&Tensor>,
    part: usize,
    base: Tensor,
) -> Result<Tensor, OjasError> {
    let (Some(site), Some(down)) = (site, down) else {
        return Ok(base);
    };
    let b = site.b.get(part).ok_or_else(|| OjasError::Shape {
        op: OP,
        detail: format!("LoRA site missing B part {part}"),
    })?;
    let delta = backend.linear_forward(down, b)?;
    backend.residual_add_forward(&base, &delta)
}

#[allow(clippy::too_many_arguments)]
fn run_attention_layer<B: Backend + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    m: &AttnParams<Tensor>,
    lc: Option<&LayerLora<LoraSite<Tensor>>>,
    q_norm: &Tensor,
    k_norm: &Tensor,
    h: &Tensor,
    seq: usize,
    pos: usize,
    cos: &Tensor,
    sin: &Tensor,
    kv: &mut AttnLayerState,
) -> Result<Tensor, OjasError> {
    let hd = spec.head_dim;
    let (qs, ks, vs, os) = match lc.map(|c| &c.mixer) {
        Some(MixerLora::Attention { q, k, v, o }) => {
            (q.as_ref(), k.as_ref(), v.as_ref(), o.as_ref())
        }
        _ => (None, None, None, None),
    };
    let q_down = qs.map(|s| backend.linear_forward(h, &s.a)).transpose()?;
    let k_down = ks.map(|s| backend.linear_forward(h, &s.a)).transpose()?;
    let v_down = vs.map(|s| backend.linear_forward(h, &s.a)).transpose()?;

    let q = backend.linear_forward(h, &m.wq)?;
    let q = add_lora_part(backend, qs, q_down.as_ref(), 0, q)?;
    let q = q.reshape(&[1, seq, spec.q_heads, hd])?;
    let q = backend.rms_norm_forward(&q, q_norm, spec.eps)?;
    let q = backend.rope_partial_forward(&q, cos, sin)?;

    let k = backend.linear_forward(h, &m.wk)?;
    let k = add_lora_part(backend, ks, k_down.as_ref(), 0, k)?;
    let k = k.reshape(&[1, seq, spec.kv_heads, hd])?;
    let k = backend.rms_norm_forward(&k, k_norm, spec.eps)?;
    let k = backend.rope_partial_forward(&k, cos, sin)?;

    let v = backend.linear_forward(h, &m.wv)?;
    let v = add_lora_part(backend, vs, v_down.as_ref(), 0, v)?;
    let v = v.reshape(&[1, seq, spec.kv_heads, hd])?;

    backend.kv_cache_write(&mut kv.k, &k, pos)?;
    backend.kv_cache_write(&mut kv.v, &v, pos)?;

    let a = backend.cached_attention_forward(&q, &kv.k, &kv.v, pos + seq, None)?;
    let a = a.reshape(&[1, seq, spec.q_heads * hd])?;

    let gate = backend.linear_forward(h, &m.wgate)?;
    let gate = add_lora_part(backend, qs, q_down.as_ref(), 1, gate)?;
    let gate = backend.sigmoid_forward(&gate)?;
    let a = backend.mul_forward(&a, &gate)?;

    let y = backend.linear_forward(&a, &m.wo)?;
    let o_down = os.map(|s| backend.linear_forward(&a, &s.a)).transpose()?;
    add_lora_part(backend, os, o_down.as_ref(), 0, y)
}

#[allow(clippy::too_many_arguments)]
fn run_gdn_layer<B: Backend + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    m: &GdnParams<Tensor>,
    lc: Option<&LayerLora<LoraSite<Tensor>>>,
    h: &Tensor,
    seq: usize,
    prev: Option<&GdnLayerState>,
) -> Result<(Tensor, GdnLayerState), OjasError> {
    let heads = spec.gdn_heads;
    let (dk, dv) = (spec.gdn_key_dim, spec.gdn_value_dim);
    let (qkv, z_site, out_site) = match lc.map(|c| &c.mixer) {
        Some(MixerLora::GatedDeltaNet { qkv, z, out }) => (qkv.as_ref(), z.as_ref(), out.as_ref()),
        _ => (None, None, None),
    };
    let qkv_down = qkv.map(|s| backend.linear_forward(h, &s.a)).transpose()?;

    let q_lin = add_lora_part(
        backend,
        qkv,
        qkv_down.as_ref(),
        0,
        backend.linear_forward(h, &m.wq)?,
    )?;
    let (q_conv, next_conv_q) =
        backend.causal_conv1d_silu_step(&q_lin, &m.conv_q, prev.map(|p| &p.conv_q))?;
    let q = q_conv.reshape(&[1, seq, heads, dk])?;

    let k_lin = add_lora_part(
        backend,
        qkv,
        qkv_down.as_ref(),
        1,
        backend.linear_forward(h, &m.wk)?,
    )?;
    let (k_conv, next_conv_k) =
        backend.causal_conv1d_silu_step(&k_lin, &m.conv_k, prev.map(|p| &p.conv_k))?;
    let k = k_conv.reshape(&[1, seq, heads, dk])?;

    let v_lin = add_lora_part(
        backend,
        qkv,
        qkv_down.as_ref(),
        2,
        backend.linear_forward(h, &m.wv)?,
    )?;
    let (v_conv, next_conv_v) =
        backend.causal_conv1d_silu_step(&v_lin, &m.conv_v, prev.map(|p| &p.conv_v))?;
    let v = v_conv.reshape(&[1, seq, heads, dv])?;

    let z_base = backend.linear_forward(h, &m.wz)?;
    let z_down = z_site
        .map(|s| backend.linear_forward(h, &s.a))
        .transpose()?;
    let z = add_lora_part(backend, z_site, z_down.as_ref(), 0, z_base)?;
    let z = z.reshape(&[1, seq, heads, dv])?;

    let beta = backend.linear_forward(h, &m.wb)?;
    let beta = backend.sigmoid_forward(&beta)?;
    let a = backend.linear_forward(h, &m.wa)?;
    let decay = backend.gdn_log_decay_forward(&a, &m.a_log, &m.dt_bias)?;

    let (o, next_state) = backend.gdn_recurrent_step(GdnInputs {
        q: &q,
        k: &k,
        v: &v,
        g: &decay,
        beta: &beta,
        initial_state: prev.map(|p| &p.state),
    })?;
    let o = backend.gated_rms_norm_forward(&o, &z, &m.norm, spec.eps)?;
    let o = o.reshape(&[1, seq, heads * dv])?;

    let y = backend.linear_forward(&o, &m.out)?;
    let out_down = out_site
        .map(|s| backend.linear_forward(&o, &s.a))
        .transpose()?;
    let mixed = add_lora_part(backend, out_site, out_down.as_ref(), 0, y)?;

    Ok((
        mixed,
        GdnLayerState {
            state: next_state,
            conv_q: next_conv_q,
            conv_k: next_conv_k,
            conv_v: next_conv_v,
        },
    ))
}

fn run_mlp<B: Backend + ?Sized>(
    backend: &B,
    layer: &LayerParams<Tensor>,
    lc: Option<&LayerLora<LoraSite<Tensor>>>,
    h: &Tensor,
) -> Result<Tensor, OjasError> {
    let mlp_proj = |input: &Tensor,
                    w: &Tensor,
                    site: Option<&LoraSite<Tensor>>|
     -> Result<Tensor, OjasError> {
        let base = backend.linear_forward(input, w)?;
        let down = site
            .map(|s| backend.linear_forward(input, &s.a))
            .transpose()?;
        add_lora_part(backend, site, down.as_ref(), 0, base)
    };
    let gate = mlp_proj(h, &layer.gate, lc.and_then(|c| c.gate.as_ref()))?;
    let gate = backend.silu_forward(&gate)?;
    let up = mlp_proj(h, &layer.up, lc.and_then(|c| c.up.as_ref()))?;
    let act = backend.mul_forward(&gate, &up)?;
    mlp_proj(&act, &layer.down, lc.and_then(|c| c.down.as_ref()))
}
