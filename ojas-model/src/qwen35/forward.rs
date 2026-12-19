//! The Qwen3.5 text tower over [`Graph`], to the fused tied-head loss.
//!
//! Each layer follows transformers' `Qwen3_5DecoderLayer`:
//! `x += mixer(norm1(x))`, `x += mlp(norm2(x))`, with every `Qwen3_5RMSNorm`
//! (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, the
//! final `norm`) scaling by `1 + w`. That sum is formed on the graph once per
//! weight, before any layer runs ([`Graph::add`] of the weight and a ones
//! constant), so its gradient reaches `w` unchanged and the parameter keeps
//! Hugging Face's value, weight decay and name.
//!
//! The gated delta net (`Qwen3_5GatedDeltaNet`): `q`, `k`, `v` projections
//! each through the depthwise causal conv + SiLU; `beta = sigmoid(b)`, `g =
//! -exp(A_log) softplus(a + dt_bias)`; the gated delta rule (which takes the
//! `l2norm` of `q` and `k` and scales `q` by `Dk^-1/2` itself); the gated
//! RMSNorm with gate `z` (a plain weight); `out_proj`.
//!
//! Gated attention (`Qwen3_5Attention`): query and gate rows of `q_proj`; the
//! per-head `1 + w` RMSNorm of `q` and `k`; partial RoPE on the leading
//! `rotary_dim` of each head (text-only MRoPE is plain partial RoPE); causal
//! grouped-query SDPA; `attn * sigmoid(gate)`; `o_proj`.
//!
//! The MLP is SwiGLU `down(silu(gate(h)) * up(h))`.

use ojas_core::shapes::validate_cu_seqlens;
use ojas_core::{
    mrope_text_tables, Backend, Budget, CeChunk, DType, MropeSection, OjasError, Tensor,
};

use crate::block::ActivationCheckpoint;
use crate::graph::{Eval, Graph};
use crate::lora::{
    dropout_mask, lora_down, lora_up, scale_constant, scaled_b, Entropy, LoraConfig, LoraSite,
};
use crate::qwen35::params::{
    AttnParams, FrozenWeight, GdnParams, LayerLora, LayerParams, MixerLora, MixerParams,
    Qwen35Lora, Qwen35Params,
};
use crate::qwen35::spec::{Qwen35Mixer, Qwen35Spec};

/// `[B, T, H, D]` to `[B, H, T, D]`; it is its own inverse.
const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// Partial-RoPE text table written straight into backend storage via
/// [`ojas_core::upload_from`], bit-identical to [`mrope_text_tables`].
struct MropeTextSource {
    len: usize,
    inv: Vec<f32>,
    is_sin: bool,
}

impl ojas_core::HostSource for MropeTextSource {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "Qwen35Tables::new_on",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        for t in 0..self.len {
            let pos = (t as u32) as f32;
            for _ in 0..2 {
                s.extend(self.inv.iter().map(|&f| {
                    let (sv, cv) = f64::from(pos * f).sin_cos();
                    if self.is_sin {
                        sv as f32
                    } else {
                        cv as f32
                    }
                }));
            }
        }
        Ok(())
    }
}

/// Fills an `F32` tensor with `1.0f32` directly into backend storage.
struct OnesF32;

impl ojas_core::HostSource for OnesF32 {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "Qwen35Tables::new_on",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        s.extend(std::iter::repeat_n(1.0f32, s.capacity()));
        Ok(())
    }
}

/// The host constants a forward reads: the partial RoPE tables for
/// positions `0..len` and the ones the `1 + w` norms add.
#[derive(Clone, Debug)]
pub struct Qwen35Tables {
    /// `[len, rotary_dim]`.
    pub cos: Tensor,
    /// Sin (`sin`).
    pub sin: Tensor,
    /// `[hidden]` and `[head_dim]` ones.
    pub ones_hidden: Tensor,
    /// Ones head (`ones_head`).
    pub ones_head: Tensor,
}

impl Qwen35Tables {
    /// Tables for positions `0..len`. Text-only MRoPE collapses to plain
    /// partial RoPE ([`mrope_text_tables`]), whatever the section, so the
    /// table is built with every frequency on the time stream.
    pub fn new(spec: &Qwen35Spec, len: usize, budget: &Budget) -> Result<Self, OjasError> {
        spec.validate()?;
        let plain = MropeSection {
            section: [spec.rotary_dim / 2, 0, 0],
            interleaved: false,
        };
        let (cos, sin) =
            mrope_text_tables(0, len, plain, spec.rotary_dim, spec.rope_theta, budget)?;
        Ok(Self {
            cos,
            sin,
            ones_hidden: Tensor::from_f32(&vec![1.0; spec.hidden], &[spec.hidden], budget)?,
            ones_head: Tensor::from_f32(&vec![1.0; spec.head_dim], &[spec.head_dim], budget)?,
        })
    }

    /// Tables for positions `0..len`, written straight into `backend`'s storage
    /// via [`ojas_core::upload_from`] with no host staging tensors, bit-identical
    /// to [`Self::new`].
    pub fn new_on<B: Backend + ?Sized>(
        spec: &Qwen35Spec,
        len: usize,
        backend: &B,
    ) -> Result<Self, OjasError> {
        spec.validate()?;
        if len == 0 {
            return Err(OjasError::Shape {
                op: "mrope_tables",
                detail: "position streams of lengths [0, 0, 0] must be equal and non-empty".into(),
            });
        }
        u32::try_from(len).map_err(|_| OjasError::OutOfRange {
            op: "mrope_tables",
            detail: format!("positions 0 + {len} exceed u32"),
        })?;
        let rotary_dim = spec.rotary_dim;
        let half = rotary_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| 1.0 / (spec.rope_theta as f32).powf((2 * i) as f32 / rotary_dim as f32))
            .collect();
        let (cos, _) = ojas_core::upload_from(
            backend,
            &[len, rotary_dim],
            DType::F32,
            MropeTextSource {
                len,
                inv: inv.clone(),
                is_sin: false,
            },
        )?;
        let (sin, _) = ojas_core::upload_from(
            backend,
            &[len, rotary_dim],
            DType::F32,
            MropeTextSource {
                len,
                inv,
                is_sin: true,
            },
        )?;
        let (ones_hidden, _) =
            ojas_core::upload_from(backend, &[spec.hidden], DType::F32, OnesF32)?;
        let (ones_head, _) =
            ojas_core::upload_from(backend, &[spec.head_dim], DType::F32, OnesF32)?;
        Ok(Self {
            cos,
            sin,
            ones_hidden,
            ones_head,
        })
    }

    /// The same tables resident on `backend`, uploaded once.
    pub fn upload<B: Backend + ?Sized>(&self, backend: &B) -> Result<Self, OjasError> {
        Ok(Self {
            cos: crate::upload_host_tensor(backend, &self.cos)?,
            sin: crate::upload_host_tensor(backend, &self.sin)?,
            ones_hidden: crate::upload_host_tensor(backend, &self.ones_hidden)?,
            ones_head: crate::upload_host_tensor(backend, &self.ones_head)?,
        })
    }

    /// Number of position rows in the RoPE tables.
    pub fn len(&self) -> usize {
        self.cos.shape()[0]
    }

    /// Returns `true` if the RoPE tables have zero rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Rows `start..start + len` of `(cos, sin)` as zero-copy views, wherever
    /// the tables live. Refuses `len == 0` or a range outside `0..self.len()`.
    pub fn slice(&self, start: usize, len: usize) -> Result<(Tensor, Tensor), OjasError> {
        let end = start.checked_add(len);
        if len == 0 || end.is_none_or(|e| e > self.len()) {
            return Err(OjasError::OutOfRange {
                op: "Qwen35Tables::slice",
                detail: format!(
                    "positions {start}..{start}+{len} are not inside the tables' 0..{}",
                    self.len()
                ),
            });
        }
        let r = self.cos.shape()[1];
        let row_bytes = |t: &Tensor| {
            start
                .checked_mul(r)
                .and_then(|e| e.checked_mul(t.dtype().size()))
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "Qwen35Tables::slice",
                    detail: "row offset overflows".to_string(),
                })
        };
        let cos = self.cos.narrow(row_bytes(&self.cos)?, &[len, r], &[r, 1])?;
        let sin = self.sin.narrow(row_bytes(&self.sin)?, &[len, r], &[r, 1])?;
        Ok((cos, sin))
    }
}

/// Every `1 + w` norm weight of a layer, formed on the graph.
#[derive(Clone, Debug)]
pub struct Qwen35LayerNorms<V> {
    /// Input layer RMSNorm weight (`1 + w`).
    pub input: V,
    /// Post-attention/mixer RMSNorm weight (`1 + w`).
    pub post: V,
    /// `(q_norm, k_norm)` of an attention layer.
    pub qk: Option<(V, V)>,
}

/// Precomputed `1 + w` RMSNorm weights for every layer and the final norm.
#[derive(Clone, Debug)]
pub struct Qwen35Norms<V> {
    /// Per-layer precomputed norm weights.
    pub layers: Vec<Qwen35LayerNorms<V>>,
    /// Final model RMSNorm weight (`1 + w`).
    pub final_norm: V,
}

/// Form every RMSNorm weight once on `g`: `1 + w` when
/// `zero_centered_rmsnorm` is `true` (Qwen 3.5), or plain `w` otherwise
/// (Qwen 3 dense).
pub fn precompute_norms_for_spec<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    tables: &Qwen35Tables,
) -> Result<Qwen35Norms<G::V>, OjasError> {
    if !spec.zero_centered_rmsnorm {
        let mut layers = Vec::with_capacity(params.layers.len());
        for l in &params.layers {
            let qk = match &l.mixer {
                MixerParams::Attention(m) => Some((m.q_norm.clone(), m.k_norm.clone())),
                MixerParams::GatedDeltaNet(_) => None,
            };
            layers.push(Qwen35LayerNorms {
                input: l.input_norm.clone(),
                post: l.post_norm.clone(),
                qk,
            });
        }
        return Ok(Qwen35Norms {
            layers,
            final_norm: params.norm.clone(),
        });
    }
    precompute_norms(g, params, tables)
}

/// Form every `1 + w` RMSNorm weight once on `g`.
pub fn precompute_norms<G: Graph>(
    g: &mut G,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    tables: &Qwen35Tables,
) -> Result<Qwen35Norms<G::V>, OjasError> {
    let one_d = g.frozen(&tables.ones_hidden)?;
    let one_h = g.frozen(&tables.ones_head)?;
    let mut layers = Vec::with_capacity(params.layers.len());
    for l in &params.layers {
        let qk = match &l.mixer {
            MixerParams::Attention(m) => {
                Some((g.add(&m.q_norm, &one_h)?, g.add(&m.k_norm, &one_h)?))
            }
            MixerParams::GatedDeltaNet(_) => None,
        };
        layers.push(Qwen35LayerNorms {
            input: g.add(&l.input_norm, &one_d)?,
            post: g.add(&l.post_norm, &one_d)?,
            qk,
        });
    }
    let final_norm = g.add(&params.norm, &one_d)?;
    Ok(Qwen35Norms { layers, final_norm })
}

/// Per-layer device-resident state for incremental Qwen3.5 decoding.
pub enum Qwen35LayerCache {
    /// `[1, max_seq, kv_heads, head_dim]` K and V caches.
    Attention {
        /// Key cache tensor.
        k: Tensor,
        /// Value cache tensor.
        v: Tensor,
    },
    /// Recurrent state `[1, gdn_heads, gdn_key_dim, gdn_value_dim]` and
    /// rolling pre-convolution input history `[1, conv_width - 1, C]` for
    /// `q`, `k`, and `v`.
    GatedDeltaNet {
        /// Recurrent GDN state tensor.
        state: Option<Tensor>,
        /// Rolling pre-convolution history for `q`.
        conv_q: Option<Tensor>,
        /// Rolling pre-convolution history for `k`.
        conv_k: Option<Tensor>,
        /// Rolling pre-convolution history for `v`.
        conv_v: Option<Tensor>,
    },
}

struct GdnLayerUpdate {
    layer: usize,
    state: Tensor,
    conv_q: Option<Tensor>,
    conv_k: Option<Tensor>,
    conv_v: Option<Tensor>,
}

/// Staged GDN state updates from one incremental forward step, committed to
/// [`Qwen35HybridCache`] only after the caller syncs the backend.
pub struct Qwen35CacheStep {
    tokens: usize,
    gdn_updates: Vec<GdnLayerUpdate>,
}

enum Qwen35LayerSnapshot {
    Attention {
        k: Option<Tensor>,
        v: Option<Tensor>,
        kv_heads: usize,
        head_dim: usize,
    },
    GatedDeltaNet {
        state: Option<Tensor>,
        conv_q: Option<Tensor>,
        conv_k: Option<Tensor>,
        conv_v: Option<Tensor>,
    },
}

/// Immutable, device-resident prefix snapshot captured from a
/// [`Qwen35HybridCache`], charged to the backend's [`Budget`].
pub struct Qwen35CacheSnapshot {
    layers: Vec<Qwen35LayerSnapshot>,
    len: usize,
    conv_width: usize,
}

impl Qwen35CacheSnapshot {
    /// Number of prefix token positions captured in this snapshot.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether this snapshot captures zero prefix positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Device-resident hybrid cache for incremental batch-1 Qwen3.5 decoding.
pub struct Qwen35HybridCache {
    layers: Vec<Qwen35LayerCache>,
    conv_zeros_qk: Option<Tensor>,
    conv_zeros_v: Option<Tensor>,
    len: usize,
    max_seq: usize,
    conv_width: usize,
}

impl Qwen35HybridCache {
    /// Allocate per-layer Attention KV caches (`[1, max_seq, kv_heads,
    /// head_dim]`) and empty GatedDeltaNet state slots on `backend`.
    pub fn new<B: Backend + ?Sized>(
        backend: &B,
        spec: &Qwen35Spec,
        max_seq: usize,
    ) -> Result<Self, OjasError> {
        spec.validate()?;
        if max_seq == 0 {
            return Err(shape(
                "Qwen35HybridCache::new",
                "max_seq must be at least 1".into(),
            ));
        }
        let alloc_zeros = |dims: &[usize]| -> Result<Tensor, OjasError> {
            let host = Tensor::zeros(dims, DType::F32, backend.budget())?;
            let resident = backend.upload(&host)?;
            drop(host);
            Ok(resident)
        };
        let mut layers = Vec::with_capacity(spec.layers.len());
        let mut has_gdn = false;
        for mixer in &spec.layers {
            match mixer {
                Qwen35Mixer::Attention => {
                    let kv_shape = [1, max_seq, spec.kv_heads, spec.head_dim];
                    layers.push(Qwen35LayerCache::Attention {
                        k: alloc_zeros(&kv_shape)?,
                        v: alloc_zeros(&kv_shape)?,
                    });
                }
                Qwen35Mixer::GatedDeltaNet => {
                    has_gdn = true;
                    layers.push(Qwen35LayerCache::GatedDeltaNet {
                        state: None,
                        conv_q: None,
                        conv_k: None,
                        conv_v: None,
                    });
                }
            }
        }
        let (conv_zeros_qk, conv_zeros_v) = if has_gdn && spec.conv_width > 1 {
            let hist = spec.conv_width - 1;
            let [c_q, _, c_v] = spec.gdn_qkv_channels();
            (
                Some(alloc_zeros(&[1, hist, c_q])?),
                Some(alloc_zeros(&[1, hist, c_v])?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            layers,
            conv_zeros_qk,
            conv_zeros_v,
            len: 0,
            max_seq,
            conv_width: spec.conv_width,
        })
    }

    /// Number of positions currently filled in the cache.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache has zero filled positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum sequence length supported by this cache.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Number of free positions remaining in the cache.
    pub fn remaining(&self) -> usize {
        self.max_seq - self.len
    }

    /// Clear all cached positions and GDN recurrent/convolution states while
    /// keeping allocated Attention KV buffers resident on the device.
    pub fn reset(&mut self) {
        self.len = 0;
        for layer in &mut self.layers {
            if let Qwen35LayerCache::GatedDeltaNet {
                state,
                conv_q,
                conv_k,
                conv_v,
            } = layer
            {
                *state = None;
                *conv_q = None;
                *conv_k = None;
                *conv_v = None;
            }
        }
    }

    /// Commit staged GDN updates and advance [`Self::len`] after a forward
    /// step has succeeded and synced.
    pub fn commit(&mut self, step: Qwen35CacheStep) {
        for update in step.gdn_updates {
            if let Some(Qwen35LayerCache::GatedDeltaNet {
                state,
                conv_q,
                conv_k,
                conv_v,
            }) = self.layers.get_mut(update.layer)
            {
                *state = Some(update.state);
                *conv_q = update.conv_q;
                *conv_k = update.conv_k;
                *conv_v = update.conv_v;
            }
        }
        self.len += step.tokens;
    }

    /// Capture an immutable device-resident prefix snapshot of this cache's
    /// Attention K/V prefix (`0..len`) and GatedDeltaNet states, charging all
    /// newly allocated snapshot buffers to `backend.budget()`.
    ///
    /// Refuses upfront with [`OjasError::CapacityExceeded`] before allocating
    /// any layer buffer when the snapshot exceeds the backend's budget.
    pub fn snapshot<B: Backend + ?Sized>(
        &self,
        backend: &B,
    ) -> Result<Qwen35CacheSnapshot, OjasError> {
        const OP: &str = "Qwen35HybridCache::snapshot";
        let mut total_bytes = 0u64;
        if self.len > 0 {
            for layer in &self.layers {
                if let Qwen35LayerCache::Attention { k, .. } = layer {
                    let &[1, _, kv_heads, head_dim] = k.shape() else {
                        return Err(shape(
                            OP,
                            format!("unexpected attention cache shape {:?}", k.shape()),
                        ));
                    };
                    let layer_bytes = [self.len, kv_heads, head_dim, 2, DType::F32.size()]
                        .iter()
                        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                        .and_then(|b| u64::try_from(b).ok())
                        .ok_or_else(|| OjasError::OutOfRange {
                            op: OP,
                            detail: "snapshot buffer byte length overflows".into(),
                        })?;
                    total_bytes = total_bytes.checked_add(layer_bytes).ok_or_else(|| {
                        OjasError::OutOfRange {
                            op: OP,
                            detail: "total snapshot byte length overflows".into(),
                        }
                    })?;
                }
            }
            if total_bytes > 0 {
                drop(backend.budget().try_reserve(total_bytes)?);
            }
        }

        let alloc_zeros = |dims: &[usize]| -> Result<Tensor, OjasError> {
            let host = Tensor::zeros(dims, DType::F32, backend.budget())?;
            let resident = backend.upload(&host)?;
            drop(host);
            Ok(resident)
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match layer {
                Qwen35LayerCache::Attention { k, v } => {
                    let &[1, _, kv_heads, head_dim] = k.shape() else {
                        return Err(shape(
                            OP,
                            format!("unexpected attention cache shape {:?}", k.shape()),
                        ));
                    };
                    if self.len == 0 {
                        layers.push(Qwen35LayerSnapshot::Attention {
                            k: None,
                            v: None,
                            kv_heads,
                            head_dim,
                        });
                    } else {
                        let row = kv_heads * head_dim;
                        let prefix_shape = [1, self.len, kv_heads, head_dim];
                        let prefix_strides = [self.len * row, row, head_dim, 1];
                        let k_view = k.narrow(0, &prefix_shape, &prefix_strides)?;
                        let v_view = v.narrow(0, &prefix_shape, &prefix_strides)?;
                        let mut snap_k = alloc_zeros(&prefix_shape)?;
                        let mut snap_v = alloc_zeros(&prefix_shape)?;
                        backend.kv_cache_write(&mut snap_k, &k_view, 0)?;
                        backend.kv_cache_write(&mut snap_v, &v_view, 0)?;
                        layers.push(Qwen35LayerSnapshot::Attention {
                            k: Some(snap_k),
                            v: Some(snap_v),
                            kv_heads,
                            head_dim,
                        });
                    }
                }
                Qwen35LayerCache::GatedDeltaNet {
                    state,
                    conv_q,
                    conv_k,
                    conv_v,
                } => {
                    layers.push(Qwen35LayerSnapshot::GatedDeltaNet {
                        state: state.clone(),
                        conv_q: conv_q.clone(),
                        conv_k: conv_k.clone(),
                        conv_v: conv_v.clone(),
                    });
                }
            }
        }
        Ok(Qwen35CacheSnapshot {
            layers,
            len: self.len,
            conv_width: self.conv_width,
        })
    }

    /// Restore this cache to the exact prefix state captured in `snapshot`
    /// without mutating `snapshot`.
    pub fn restore<B: Backend + ?Sized>(
        &mut self,
        backend: &B,
        snapshot: &Qwen35CacheSnapshot,
    ) -> Result<(), OjasError> {
        const OP: &str = "Qwen35HybridCache::restore";
        if snapshot.layers.len() != self.layers.len() {
            return Err(shape(
                OP,
                format!(
                    "snapshot layer count {} != cache layer count {}",
                    snapshot.layers.len(),
                    self.layers.len()
                ),
            ));
        }
        if snapshot.conv_width != self.conv_width {
            return Err(shape(
                OP,
                format!(
                    "snapshot conv_width {} != cache conv_width {}",
                    snapshot.conv_width, self.conv_width
                ),
            ));
        }
        if snapshot.len > self.max_seq {
            return Err(OjasError::CapacityExceeded {
                requested: snapshot.len as u64,
                cap: self.max_seq as u64,
                live: self.len as u64,
                detail: None,
            });
        }
        // Validate every layer kind and shape before mutating self.
        for (idx, (dst, src)) in self.layers.iter().zip(&snapshot.layers).enumerate() {
            match (dst, src) {
                (
                    Qwen35LayerCache::Attention { k, .. },
                    Qwen35LayerSnapshot::Attention {
                        kv_heads, head_dim, ..
                    },
                ) => {
                    let &[1, _, dkvh, dhd] = k.shape() else {
                        return Err(shape(
                            OP,
                            format!(
                                "layer {idx}: unexpected attention cache shape {:?}",
                                k.shape()
                            ),
                        ));
                    };
                    if (dkvh, dhd) != (*kv_heads, *head_dim) {
                        return Err(shape(
                            OP,
                            format!(
                                "layer {idx}: snapshot attention dims ({kv_heads}, {head_dim}) != cache ({dkvh}, {dhd})"
                            ),
                        ));
                    }
                }
                (
                    Qwen35LayerCache::GatedDeltaNet { .. },
                    Qwen35LayerSnapshot::GatedDeltaNet { .. },
                ) => {}
                _ => {
                    return Err(shape(
                        OP,
                        format!("layer {idx}: mixer kind mismatch between cache and snapshot"),
                    ));
                }
            }
        }

        for (dst, src) in self.layers.iter_mut().zip(&snapshot.layers) {
            match (dst, src) {
                (
                    Qwen35LayerCache::Attention { k, v },
                    Qwen35LayerSnapshot::Attention {
                        k: snap_k,
                        v: snap_v,
                        ..
                    },
                ) => {
                    if let (Some(sk), Some(sv)) = (snap_k, snap_v) {
                        backend.kv_cache_write(k, sk, 0)?;
                        backend.kv_cache_write(v, sv, 0)?;
                    }
                }
                (
                    Qwen35LayerCache::GatedDeltaNet {
                        state,
                        conv_q,
                        conv_k,
                        conv_v,
                    },
                    Qwen35LayerSnapshot::GatedDeltaNet {
                        state: s,
                        conv_q: cq,
                        conv_k: ck,
                        conv_v: cv,
                    },
                ) => {
                    *state = s.clone();
                    *conv_q = cq.clone();
                    *conv_k = ck.clone();
                    *conv_v = cv.clone();
                }
                _ => unreachable!("validated layer kinds above"),
            }
        }
        self.len = snapshot.len;
        Ok(())
    }

    /// Fork an independent [`Qwen35HybridCache`] initialized with a copy of
    /// this cache's current prefix state (`0..len`), charged to
    /// `backend.budget()`.
    pub fn fork<B: Backend + ?Sized>(&self, backend: &B) -> Result<Self, OjasError> {
        const OP: &str = "Qwen35HybridCache::fork";
        let mut total_bytes = 0u64;
        for layer in &self.layers {
            if let Qwen35LayerCache::Attention { k, .. } = layer {
                let &[1, max_seq, kv_heads, head_dim] = k.shape() else {
                    return Err(shape(
                        OP,
                        format!("unexpected attention cache shape {:?}", k.shape()),
                    ));
                };
                let layer_bytes = [max_seq, kv_heads, head_dim, 2, DType::F32.size()]
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .and_then(|b| u64::try_from(b).ok())
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: OP,
                        detail: "fork cache byte length overflows".into(),
                    })?;
                total_bytes =
                    total_bytes
                        .checked_add(layer_bytes)
                        .ok_or_else(|| OjasError::OutOfRange {
                            op: OP,
                            detail: "total fork cache byte length overflows".into(),
                        })?;
            }
        }
        if total_bytes > 0 {
            drop(backend.budget().try_reserve(total_bytes)?);
        }

        let alloc_zeros = |dims: &[usize]| -> Result<Tensor, OjasError> {
            let host = Tensor::zeros(dims, DType::F32, backend.budget())?;
            let resident = backend.upload(&host)?;
            drop(host);
            Ok(resident)
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match layer {
                Qwen35LayerCache::Attention { k, v } => {
                    let &[1, max_seq, kv_heads, head_dim] = k.shape() else {
                        return Err(shape(
                            OP,
                            format!("unexpected attention cache shape {:?}", k.shape()),
                        ));
                    };
                    let kv_shape = [1, max_seq, kv_heads, head_dim];
                    let mut new_k = alloc_zeros(&kv_shape)?;
                    let mut new_v = alloc_zeros(&kv_shape)?;
                    if self.len > 0 {
                        let row = kv_heads * head_dim;
                        let prefix_shape = [1, self.len, kv_heads, head_dim];
                        let prefix_strides = [self.len * row, row, head_dim, 1];
                        let k_view = k.narrow(0, &prefix_shape, &prefix_strides)?;
                        let v_view = v.narrow(0, &prefix_shape, &prefix_strides)?;
                        backend.kv_cache_write(&mut new_k, &k_view, 0)?;
                        backend.kv_cache_write(&mut new_v, &v_view, 0)?;
                    }
                    layers.push(Qwen35LayerCache::Attention { k: new_k, v: new_v });
                }
                Qwen35LayerCache::GatedDeltaNet {
                    state,
                    conv_q,
                    conv_k,
                    conv_v,
                } => {
                    layers.push(Qwen35LayerCache::GatedDeltaNet {
                        state: state.clone(),
                        conv_q: conv_q.clone(),
                        conv_k: conv_k.clone(),
                        conv_v: conv_v.clone(),
                    });
                }
            }
        }
        Ok(Self {
            layers,
            conv_zeros_qk: self.conv_zeros_qk.clone(),
            conv_zeros_v: self.conv_zeros_v.clone(),
            len: self.len,
            max_seq: self.max_seq,
            conv_width: self.conv_width,
        })
    }

    /// Allocate a new [`Qwen35HybridCache`] for `spec` with capacity `max_seq`
    /// and initialize it from `snapshot`, charged to `backend.budget()`.
    pub fn fork_from_snapshot<B: Backend + ?Sized>(
        backend: &B,
        spec: &Qwen35Spec,
        max_seq: usize,
        snapshot: &Qwen35CacheSnapshot,
    ) -> Result<Self, OjasError> {
        let mut cache = Self::new(backend, spec, max_seq)?;
        cache.restore(backend, snapshot)?;
        Ok(cache)
    }
}

/// `params` brought into `g` (on a tape, each is a leaf whose gradient
/// [`ojas_autograd::Tape::grad`] returns), in [`Qwen35Params::try_map`]'s
/// order.
pub fn bind<G: Graph>(
    g: &mut G,
    params: &Qwen35Params<Tensor>,
) -> Result<Qwen35Params<G::V>, OjasError> {
    params.try_map(&mut |t| g.param(t))
}

/// [`bind`] with every parameter frozen ([`Graph::frozen`]): no gradient
/// is kept for it. This is the base model of a LoRA run.
pub fn bind_frozen<G: Graph>(
    g: &mut G,
    params: &Qwen35Params<Tensor>,
) -> Result<Qwen35Params<G::V>, OjasError> {
    params.try_map(&mut |t| g.frozen(t))
}

/// [`bind_frozen`] for a base that may hold its wrapped weights packed
/// ([`FrozenWeight::Quant`]): every dense parameter is frozen on the graph
/// ([`Graph::frozen`]) and every packed weight is carried as it is, after it is checked to be
/// placed on this graph's backend ([`OjasError::Placement`] otherwise, so a weight is uploaded
/// once at load and never per tape). Nothing is dequantised here: a packed weight is dequantised
/// by each linear that reads it ([`Graph::linear_q`]).
pub fn bind_frozen_base<G: Graph>(
    g: &mut G,
    params: &Qwen35Params<Tensor, FrozenWeight<Tensor>>,
) -> Result<Qwen35Params<G::V, FrozenWeight<G::V>>, OjasError> {
    let on = g.backend_id();
    params.try_map_base(&mut |t| g.frozen(t), &mut |q| {
        q.require_on("qwen35::bind_frozen_base", on)?;
        Ok(q.clone())
    })
}

/// What the forward needs to add the LoRA branches: the bound sites, the
/// scaling, the frozen constants that apply it, and the dropout masks.
///
/// Everything here is recorded before any layer runs, because a
/// checkpointed segment refuses a leaf recorded inside it; a replayed layer
/// then reads the same masks the first forward did.
pub struct LoraForward<V> {
    sites: Qwen35Lora<LoraSite<V>>,
    scale: f32,
    /// One `scale` constant per distinct `B` shape.
    consts: Vec<(Vec<usize>, V)>,
    /// One mask per site when dropout is on.
    masks: Option<Qwen35Lora<V>>,
}

impl<V: Clone> LoraForward<V> {
    /// `sites` are the adapters' `A` and `B` as graph values (leaves for a
    /// training tape). With `config.dropout() > 0` a mask `[batch, seq, in]`
    /// is drawn per site from `rng`, in [`Qwen35Lora::sites`] order, so a
    /// fixed seed fixes every step's masks.
    #[allow(clippy::too_many_arguments)]
    pub fn new<G: Graph<V = V>>(
        g: &mut G,
        sites: Qwen35Lora<LoraSite<V>>,
        config: &LoraConfig,
        batch: usize,
        seq: usize,
        rng: &mut impl Entropy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let scale = config.scaling();
        let mut consts: Vec<(Vec<usize>, V)> = Vec::new();
        if scale != 1.0 {
            for site in sites.sites() {
                for b in &site.b {
                    let shape = g.tensor(b)?.shape().to_vec();
                    if !consts.iter().any(|(s, _)| *s == shape) {
                        let c = scale_constant(g, &shape, scale, budget)?;
                        consts.push((shape, c));
                    }
                }
            }
        }
        let masks = if config.dropout() > 0.0 {
            let mut one = |site: &LoraSite<V>| -> Result<V, OjasError> {
                let inn = g.tensor(&site.a)?.shape()[1];
                let m = dropout_mask(config.dropout(), &[batch, seq, inn], rng, budget)?;
                g.frozen(&m)
            };
            Some(sites.try_map(&mut one)?)
        } else {
            None
        };
        Ok(Self {
            sites,
            scale,
            consts,
            masks,
        })
    }

    /// The bound sites, e.g. to read each leaf's gradient.
    pub fn sites(&self) -> &Qwen35Lora<LoraSite<V>> {
        &self.sites
    }
}

/// One layer's view of a [`LoraForward`].
struct LayerLoraCtx<'a, V> {
    scale: f32,
    consts: &'a [(Vec<usize>, V)],
    sites: &'a LayerLora<LoraSite<V>>,
    masks: Option<&'a LayerLora<V>>,
}

/// A site's `x A^T`, once, for every part that shares it.
fn site_down<G: Graph>(
    g: &mut G,
    site: Option<&LoraSite<G::V>>,
    mask: Option<&G::V>,
    x: &G::V,
) -> Result<Option<G::V>, OjasError> {
    site.map(|s| lora_down(g, x, &s.a, mask)).transpose()
}

/// `base + (x A^T) B_part_eff^T`, or `base` where there is no adapter.
fn add_lora<G: Graph>(
    g: &mut G,
    ctx: Option<&LayerLoraCtx<'_, G::V>>,
    site: Option<&LoraSite<G::V>>,
    down: Option<&G::V>,
    part: usize,
    base: G::V,
) -> Result<G::V, OjasError> {
    let (Some(ctx), Some(site), Some(down)) = (ctx, site, down) else {
        return Ok(base);
    };
    let b = site
        .b
        .get(part)
        .ok_or_else(|| shape("qwen35::lora", format!("a site has no B part {part}")))?;
    let like = if ctx.scale == 1.0 {
        None
    } else {
        let want = g.tensor(b)?.shape().to_vec();
        ctx.consts.iter().find(|(s, _)| *s == want).map(|(_, c)| c)
    };
    let b_eff = scaled_b(g, b, ctx.scale, like)?;
    lora_up(g, base, down, &b_eff)
}

/// `x @ w^T` for a frozen base weight: [`Graph::linear`] over a dense one, [`Graph::linear_q`]
/// over a packed one. The one place the tower reads a wrapped weight, so no linear can skip the
/// packed branch.
fn base_linear<G: Graph>(g: &mut G, x: &G::V, w: &FrozenWeight<G::V>) -> Result<G::V, OjasError> {
    match w {
        FrozenWeight::Dense(w) => g.linear(x, w),
        FrozenWeight::Quant(q) => g.linear_q(x, q),
    }
}

fn shape(op: &'static str, detail: String) -> OjasError {
    OjasError::Shape { op, detail }
}

/// Mean next-token cross-entropy through the fused tied head: a rank-0 loss.
/// `ids` and `targets` are `U32` `[B, T]` with `T` at most the tables'
/// length; transformers' `labels=ids` is `ids[.., ..T - 1]` against
/// `ids[.., 1..]`. `activations` makes each layer a checkpointed segment
/// ([`ActivationCheckpoint::Blocks`]); it changes memory, not values.
///
/// A target equal to `ignore` (transformers' `ignore_index`, `-100` as a
/// `u32` is `4294967196`) contributes no loss and no gradient and is left out
/// of the mean's divisor, as in the GPT [`crate::forward_loss`]; `None`
/// scores every position. A batch with every target ignored is refused by the
/// fused CE, not scored as zero.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    ids: &Tensor,
    targets: &Tensor,
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_loss_lora(
        g,
        spec,
        params,
        None,
        ids,
        targets,
        tables,
        ignore,
        chunk,
        activations,
    )
}

/// [`forward_loss`] with LoRA branches on the linears `lora` has sites for
/// (`None` is [`forward_loss`] exactly). The base `params` are used as
/// bound: bind them with [`bind_frozen`] to train the adapters alone.
///
/// The tower to the final norm is [`forward_hidden_lora`]; this function
/// adds only the `targets` check and the fused tied-head cross-entropy over
/// every position, so its values and gradients are those of the single
/// function it was split from.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_lora<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    targets: &Tensor,
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_loss_lora_base(
        g,
        spec,
        &params.frozen_view(),
        lora,
        ids,
        targets,
        tables,
        ignore,
        chunk,
        activations,
    )
}

/// [`forward_loss_lora`] over a base that may hold its wrapped weights packed ([`bind_frozen_base`]):
/// the one implementation, which [`forward_loss_lora`] calls over [`Qwen35Params::frozen_view`] of
/// a dense base, so the two give the same bits wherever the dense base is the dequantisation of
/// the packed one. A packed weight is dequantised by every linear that reads it, once in the
/// forward, once in the backward and once more in a checkpointed layer's replay.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_lora_base<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    targets: &Tensor,
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    const OP: &str = "qwen35::forward_loss";
    spec.validate()?;
    let &[batch, seq] = ids.shape() else {
        return Err(shape(
            OP,
            format!("ids {:?} are not [batch, time]", ids.shape()),
        ));
    };
    if targets.shape() != ids.shape() {
        return Err(shape(
            OP,
            format!("targets {:?} for ids {:?}", targets.shape(), ids.shape()),
        ));
    }
    let h = tower(g, OP, spec, params, lora, ids, None, tables, activations)?;
    let rows = batch * seq;
    let h = g.reshape(&h, &[rows, spec.hidden])?;
    let targets = targets.reshape(&[rows])?;
    let head = match (&params.lm_head, spec.tie_word_embeddings) {
        (Some(w), false) => w,
        (None, true) => &params.embed,
        _ => {
            return Err(shape(
                OP,
                "lm_head presence disagrees with spec.tie_word_embeddings".into(),
            ))
        }
    };
    g.lin_ce(&h, head, &targets, ignore, chunk)
}

/// The tower to the final norm: transformers' `Qwen3_5TextModel` output,
/// `last_hidden_state`, `[B, T, hidden]`, before the tied head. `ids` is
/// `U32` `[B, T]` with `T` at most the tables' length. A host-side head
/// (an answer head, a span pointer) reads rows of it with [`gather_rows`]
/// and trains through them on a tape; [`forward_loss`] is this plus the
/// fused tied-head cross-entropy.
///
/// Every layer is causal, so row `b`'s positions `0..n` depend on `ids[b,
/// ..n]` alone: finite tokens after them, such as right padding, change
/// nothing the row reads. That holds for finite padding only: a non-finite
/// value in a padding token's embedding is refused as `NonFinite`, naming
/// the op. The CPU backend refuses it at the op; a GPU backend records the
/// fault and reports it at `ojas_core::BackendCore::sync` or `ojas_core::BackendCore::download`, so read
/// results of a GPU tape through those (raw `Tensor::to_host` is not a fault
/// point on Metal and would hand the caller NaN with no error).
/// [`RightPadded`] is the input form that makes only right padding
/// representable.
pub fn forward_hidden<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    ids: &Tensor,
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_hidden_lora(g, spec, params, None, ids, tables, activations)
}

/// [`forward_hidden`] with LoRA branches (`None` is [`forward_hidden`]
/// exactly), under the same contract as [`forward_loss_lora`].
pub fn forward_hidden_lora<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_hidden_lora_base(
        g,
        spec,
        &params.frozen_view(),
        lora,
        ids,
        tables,
        activations,
    )
}

/// [`forward_hidden_lora`] over a base that may hold its wrapped weights packed, as
/// [`forward_loss_lora_base`] does for the loss.
pub fn forward_hidden_lora_base<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    tower(
        g,
        "qwen35::forward_hidden",
        spec,
        params,
        lora,
        ids,
        None,
        tables,
        activations,
    )
}

/// Validated segment boundaries for a packed `[1, T_total]` sequence batch.
///
/// `cu_seqlens` starts at 0, is strictly increasing, and ends at `T_total`.
/// Every segment receives independent RoPE positions `0..seg_len`, causal
/// attention masked to its own segment, and zero-reset conv1d + GDN state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSegments {
    cu_seqlens: Vec<u32>,
}

impl PackedSegments {
    const OP: &'static str = "qwen35::PackedSegments";

    /// Validate and wrap a cumulative segment-length table `[0, ..., total_len]`.
    pub fn new(cu_seqlens: Vec<u32>) -> Result<Self, OjasError> {
        let Some(&last) = cu_seqlens.last() else {
            return Err(shape(Self::OP, "cu_seqlens cannot be empty".into()));
        };
        validate_cu_seqlens(Self::OP, &cu_seqlens, last as usize)?;
        Ok(Self { cu_seqlens })
    }

    /// Build a validated [`PackedSegments`] from individual positive segment lengths.
    pub fn from_lengths(lengths: &[usize]) -> Result<Self, OjasError> {
        if lengths.is_empty() {
            return Err(shape(
                Self::OP,
                "packed batch requires at least one segment".into(),
            ));
        }
        let mut cu = Vec::with_capacity(lengths.len() + 1);
        cu.push(0u32);
        let mut acc = 0usize;
        for (i, &len) in lengths.iter().enumerate() {
            if len == 0 {
                return Err(shape(Self::OP, format!("segment {i} has length 0")));
            }
            acc = acc
                .checked_add(len)
                .ok_or_else(|| shape(Self::OP, "packed total length overflows".into()))?;
            let end = u32::try_from(acc)
                .map_err(|_| shape(Self::OP, format!("packed offset {acc} overflows u32")))?;
            cu.push(end);
        }
        Self::new(cu)
    }

    /// Cumulative segment boundary offsets (`[0, ..., total_len]`).
    pub fn cu_seqlens(&self) -> &[u32] {
        &self.cu_seqlens
    }

    /// Total number of tokens across all packed segments.
    pub fn total_len(&self) -> usize {
        self.cu_seqlens.last().copied().unwrap_or(0) as usize
    }

    /// Number of packed segments.
    pub fn num_segments(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }

    /// Length of the longest individual segment.
    pub fn max_segment_len(&self) -> usize {
        self.cu_seqlens
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0)
    }
}

/// Packed multi-sequence [`forward_hidden`]: `ids` is `[1, T_total]` with
/// segment boundaries `cu_seqlens`. Each segment resets RoPE positions,
/// attention visibility, causal conv1d state, and GDN state.
#[allow(clippy::too_many_arguments)]
pub fn forward_hidden_packed<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    ids: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_hidden_packed_lora(g, spec, params, None, ids, cu_seqlens, tables, activations)
}

/// [`forward_hidden_packed`] with optional LoRA branches.
#[allow(clippy::too_many_arguments)]
pub fn forward_hidden_packed_lora<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_hidden_packed_lora_base(
        g,
        spec,
        &params.frozen_view(),
        lora,
        ids,
        cu_seqlens,
        tables,
        activations,
    )
}

/// [`forward_hidden_packed_lora`] over a base that may hold packed weights.
#[allow(clippy::too_many_arguments)]
pub fn forward_hidden_packed_lora_base<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    tower(
        g,
        "qwen35::forward_hidden_packed",
        spec,
        params,
        lora,
        ids,
        Some(cu_seqlens),
        tables,
        activations,
    )
}

/// Packed multi-sequence [`forward_loss`]: `ids` and `targets` are `[1, T_total]`
/// with segment boundaries `cu_seqlens`.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_packed<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    ids: &Tensor,
    targets: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_loss_packed_lora(
        g,
        spec,
        params,
        None,
        ids,
        targets,
        cu_seqlens,
        tables,
        ignore,
        chunk,
        activations,
    )
}

/// [`forward_loss_packed`] with optional LoRA branches.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_packed_lora<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    targets: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_loss_packed_lora_base(
        g,
        spec,
        &params.frozen_view(),
        lora,
        ids,
        targets,
        cu_seqlens,
        tables,
        ignore,
        chunk,
        activations,
    )
}

/// [`forward_loss_packed_lora`] over a base that may hold packed weights.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_packed_lora_base<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    targets: &Tensor,
    cu_seqlens: &[u32],
    tables: &Qwen35Tables,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    const OP: &str = "qwen35::forward_loss_packed";
    spec.validate()?;
    let &[batch, seq] = ids.shape() else {
        return Err(shape(
            OP,
            format!("ids {:?} are not [batch, time]", ids.shape()),
        ));
    };
    if targets.shape() != ids.shape() {
        return Err(shape(
            OP,
            format!("targets {:?} for ids {:?}", targets.shape(), ids.shape()),
        ));
    }
    let h = tower(
        g,
        OP,
        spec,
        params,
        lora,
        ids,
        Some(cu_seqlens),
        tables,
        activations,
    )?;
    let rows = batch * seq;
    let h = g.reshape(&h, &[rows, spec.hidden])?;
    let targets = targets.reshape(&[rows])?;
    let head = match (&params.lm_head, spec.tie_word_embeddings) {
        (Some(w), false) => w,
        (None, true) => &params.embed,
        _ => {
            return Err(shape(
                OP,
                "lm_head presence disagrees with spec.tie_word_embeddings".into(),
            ))
        }
    };
    g.lin_ce(&h, head, &targets, ignore, chunk)
}

/// The one implementation behind [`forward_hidden_lora`] and
/// [`forward_loss_lora`] (and their packed counterparts); `op` names the public
/// entry in its errors.
#[allow(clippy::too_many_arguments)]
fn tower<G: Graph>(
    g: &mut G,
    op: &'static str,
    spec: &Qwen35Spec,
    params: &Qwen35Params<G::V, FrozenWeight<G::V>>,
    lora: Option<&LoraForward<G::V>>,
    ids: &Tensor,
    cu_seqlens: Option<&[u32]>,
    tables: &Qwen35Tables,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    spec.validate()?;
    let &[batch, seq] = ids.shape() else {
        return Err(shape(
            op,
            format!("ids {:?} are not [batch, time]", ids.shape()),
        ));
    };
    if seq == 0 {
        return Err(shape(
            op,
            format!("{seq} positions for tables of {}", tables.len()),
        ));
    }
    if params.layers.len() != spec.layers.len() {
        return Err(shape(
            op,
            format!(
                "{} layers for a spec of {}",
                params.layers.len(),
                spec.layers.len()
            ),
        ));
    }
    let r = spec.rotary_dim;
    let (cos, sin) = if let Some(cu) = cu_seqlens {
        if batch != 1 {
            return Err(shape(
                op,
                format!("packed forward requires batch 1, got {batch}"),
            ));
        }
        validate_cu_seqlens(op, cu, seq)?;
        let max_seg = cu
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        if max_seg > tables.len() {
            return Err(shape(
                op,
                format!(
                    "segment of {max_seg} positions for tables of {}",
                    tables.len()
                ),
            ));
        }
        if cu.len() == 2 {
            (
                tables.cos.narrow(0, &[seq, r], &[r, 1])?,
                tables.sin.narrow(0, &[seq, r], &[r, 1])?,
            )
        } else {
            let mut cos_parts = Vec::with_capacity(cu.len() - 1);
            let mut sin_parts = Vec::with_capacity(cu.len() - 1);
            for w in cu.windows(2) {
                let len = (w[1] - w[0]) as usize;
                cos_parts.push(tables.cos.narrow(0, &[len, r], &[r, 1])?);
                sin_parts.push(tables.sin.narrow(0, &[len, r], &[r, 1])?);
            }
            let cos_refs: Vec<&Tensor> = cos_parts.iter().collect();
            let sin_refs: Vec<&Tensor> = sin_parts.iter().collect();
            (
                g.concat_tensors(&cos_refs, 0)?,
                g.concat_tensors(&sin_refs, 0)?,
            )
        }
    } else {
        if seq > tables.len() {
            return Err(shape(
                op,
                format!("{seq} positions for tables of {}", tables.len()),
            ));
        }
        // Rows `0..seq` of the tables: a view, wherever they live.
        tables.slice(0, seq)?
    };
    // Every `1 + w` before any layer: a checkpointed segment refuses a leaf
    // recorded inside it, and the ones are leaves on a tape.
    let norms = precompute_norms_for_spec(g, spec, params, tables)?;

    let mut x = g.embedding(&params.embed, ids)?;
    let dims = Dims {
        batch,
        seq,
        cos: &cos,
        sin: &sin,
        cu_seqlens,
    };
    if let Some(lora) = lora {
        if lora.sites.layers.len() != params.layers.len() {
            return Err(shape(
                op,
                format!(
                    "{} LoRA layers for a spec of {}",
                    lora.sites.layers.len(),
                    params.layers.len()
                ),
            ));
        }
    }
    for (i, (l, n)) in params.layers.iter().zip(&norms.layers).enumerate() {
        let ctx = lora.map(|f| LayerLoraCtx {
            scale: f.scale,
            consts: &f.consts,
            sites: &f.sites.layers[i],
            masks: f.masks.as_ref().map(|m| &m.layers[i]),
        });
        x = match activations {
            ActivationCheckpoint::Off => layer(g, spec, l, n, ctx.as_ref(), &x, &dims)?,
            ActivationCheckpoint::Blocks => {
                let mut outs = g.checkpoint(|g| {
                    layer(g, spec, l, n, ctx.as_ref(), &x, &dims).map(|y| vec![y])
                })?;
                outs.pop()
                    .ok_or_else(|| shape(op, "a checkpointed layer returned no output".into()))?
            }
        };
    }
    g.rms_norm(&x, &norms.final_norm, spec.eps)
}

/// Incremental batch-1 forward through the Qwen3.5 tower using precomputed
/// `1 + w` norms and a device-resident [`Qwen35HybridCache`].
///
/// Advances from `pos = cache.len()` by `tn` tokens (`ids` shape `[1, tn]`).
/// Returns `(hidden, step)` where `hidden` is `[1, tn, hidden]` after the
/// final RMSNorm, and `step` holds the staged GDN updates to pass to
/// [`Qwen35HybridCache::commit`] once the backend has synced.
pub fn forward_hidden_cached<B: Backend>(
    eval: &mut Eval<B>,
    spec: &Qwen35Spec,
    params: &Qwen35Params<Tensor>,
    norms: &Qwen35Norms<Tensor>,
    ids: &Tensor,
    tables: &Qwen35Tables,
    cache: &mut Qwen35HybridCache,
) -> Result<(Tensor, Qwen35CacheStep), OjasError> {
    const OP: &str = "qwen35::forward_hidden_cached";
    spec.validate()?;
    let &[batch, tn] = ids.shape() else {
        return Err(shape(
            OP,
            format!("ids {:?} are not [1, time]", ids.shape()),
        ));
    };
    if batch != 1 || tn == 0 {
        return Err(shape(
            OP,
            format!("ids {:?} must have batch == 1 and time >= 1", ids.shape()),
        ));
    }
    let pos = cache.len;
    if tn > cache.remaining() {
        return Err(OjasError::capacity_exceeded(
            pos.saturating_add(tn) as u64,
            cache.max_seq as u64,
            pos as u64,
        ));
    }
    if params.layers.len() != spec.layers.len()
        || norms.layers.len() != spec.layers.len()
        || cache.layers.len() != spec.layers.len()
    {
        return Err(shape(
            OP,
            format!(
                "layer count mismatch: spec {}, params {}, norms {}, cache {}",
                spec.layers.len(),
                params.layers.len(),
                norms.layers.len(),
                cache.layers.len()
            ),
        ));
    }
    let (cos, sin) = tables.slice(pos, tn)?;
    let dims = Dims {
        batch: 1,
        seq: tn,
        cos: &cos,
        sin: &sin,
        cu_seqlens: None,
    };
    let frozen_params = params.frozen_view();
    let mut x = eval.embedding(&frozen_params.embed, ids)?;
    let conv_width = cache.conv_width;
    let conv_zeros_qk = cache.conv_zeros_qk.as_ref();
    let conv_zeros_v = cache.conv_zeros_v.as_ref();
    let mut gdn_updates = Vec::new();

    for (layer_idx, ((l, n), layer_cache)) in frozen_params
        .layers
        .iter()
        .zip(&norms.layers)
        .zip(&mut cache.layers)
        .enumerate()
    {
        x = layer_with(eval, spec, l, n, None, &x, |g, h| {
            match (&l.mixer, &n.qk, layer_cache) {
                (
                    MixerParams::Attention(m),
                    Some((qn, kn)),
                    Qwen35LayerCache::Attention {
                        k: k_cache,
                        v: v_cache,
                    },
                ) => attention_with(g, spec, m, None, qn, kn, h, &dims, |g, q, k, v| {
                    g.kv_cache_write(k_cache, k, pos)?;
                    g.kv_cache_write(v_cache, v, pos)?;
                    g.cached_attn(q, k_cache, v_cache, pos + tn, None)
                }),
                (
                    MixerParams::GatedDeltaNet(m),
                    None,
                    Qwen35LayerCache::GatedDeltaNet {
                        state,
                        conv_q,
                        conv_k,
                        conv_v,
                    },
                ) => {
                    let prev_convs = [conv_q.as_ref(), conv_k.as_ref(), conv_v.as_ref()];
                    let zeros = [conv_zeros_qk, conv_zeros_qk, conv_zeros_v];
                    let mut next_convs: [Option<Tensor>; 3] = [None, None, None];
                    let mut next_state: Option<Tensor> = None;

                    let out = gated_delta_net_with(
                        g,
                        spec,
                        m,
                        None,
                        h,
                        &dims,
                        |g, part, x_pre, conv_w| {
                            let (y, hist) = cached_conv1d_silu(
                                g,
                                x_pre,
                                conv_w,
                                conv_width,
                                tn,
                                prev_convs[part],
                                zeros[part],
                            )?;
                            next_convs[part] = hist;
                            Ok(y)
                        },
                        |g, q, k, v, decay, beta| {
                            let (o, final_state) =
                                g.gdn_with_state(q, k, v, decay, beta, state.as_ref())?;
                            next_state = Some(final_state);
                            Ok(o)
                        },
                    )?;
                    let [next_q, next_k, next_v] = next_convs;
                    let final_state = next_state.ok_or_else(|| {
                        shape(OP, "gdn layer did not produce a final state".into())
                    })?;
                    gdn_updates.push(GdnLayerUpdate {
                        layer: layer_idx,
                        state: final_state,
                        conv_q: next_q,
                        conv_k: next_k,
                        conv_v: next_v,
                    });
                    Ok(out)
                }
                _ => Err(shape(
                    OP,
                    "a layer's norms or cache do not match its mixer".into(),
                )),
            }
        })?;
    }

    let hidden = eval.rms_norm(&x, &norms.final_norm, spec.eps)?;
    Ok((
        hidden,
        Qwen35CacheStep {
            tokens: tn,
            gdn_updates,
        },
    ))
}

/// Depthwise causal conv1d + SiLU with rolling `[1, conv_width - 1, C]`
/// pre-convolution history, returning `(y_new, next_hist)`.
fn cached_conv1d_silu<B: Backend>(
    eval: &mut Eval<B>,
    x_new: &Tensor,
    conv_w: &Tensor,
    conv_width: usize,
    tn: usize,
    prev_hist: Option<&Tensor>,
    zeros: Option<&Tensor>,
) -> Result<(Tensor, Option<Tensor>), OjasError> {
    if conv_width <= 1 {
        return Ok((eval.conv1d_silu(x_new, conv_w)?, None));
    }
    let hist = conv_width - 1;
    match prev_hist {
        None => {
            let y = eval.conv1d_silu(x_new, conv_w)?;
            let next_hist = if tn >= hist {
                eval.slice(x_new, 1, tn - hist, hist)?
            } else {
                let z = zeros.ok_or_else(|| {
                    shape(
                        "qwen35::cached_conv1d_silu",
                        "missing zero-padding buffer for conv history".into(),
                    )
                })?;
                let pad = eval.slice(z, 1, 0, hist - tn)?;
                eval.concat(&[&pad, x_new], 1)?
            };
            Ok((y, Some(next_hist)))
        }
        Some(prev) => {
            let x_cat = eval.concat(&[prev, x_new], 1)?;
            let y_cat = eval.conv1d_silu(&x_cat, conv_w)?;
            let y_new = eval.slice(&y_cat, 1, hist, tn)?;
            let next_hist = eval.slice(&x_cat, 1, tn, hist)?;
            Ok((y_new, Some(next_hist)))
        }
    }
}

/// The most rows a flat `[B * T]` index can address: `embedding` takes `u32`
/// ids, and a flat index is `b * T + position`.
const MAX_FLAT_ROWS: u64 = u32::MAX as u64;

/// How long each row of a right-padded batch really is, out of `seq`
/// columns. Only right padding is representable: row `b` holds its
/// `lengths[b] >= 1` tokens in columns `0..lengths[b]` and padding after them, which the
/// causal tower cannot carry into the row's own positions as long as the
/// padding is finite ([`forward_hidden`] says what non-finite padding does). Left padding shifts a row's tokens to other
/// positions, and a hole or a packed row lets one segment read another, so
/// [`RightPadded::from_attention_mask`] refuses both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RightPadded {
    lengths: Vec<usize>,
    seq: usize,
}

impl RightPadded {
    const OP: &'static str = "qwen35::RightPadded";

    /// A batch of `lengths.len()` rows of `seq` columns. Every length is in
    /// `1..=seq`, the batch is not empty, and `B * T` fits the `u32` flat row
    /// index [`gather_rows`] uses; that is checked before anything is
    /// allocated for it.
    pub fn new(lengths: Vec<usize>, seq: usize) -> Result<Self, OjasError> {
        Self::check_extent(lengths.len(), seq)?;
        if let Some((b, &n)) = lengths.iter().enumerate().find(|(_, &n)| n == 0 || n > seq) {
            return Err(shape(
                Self::OP,
                format!("row {b} has length {n}, not in 1..={seq}"),
            ));
        }
        Ok(Self { lengths, seq })
    }

    /// `batch` rows with no padding. The extent is checked before the
    /// lengths are allocated.
    pub fn full(batch: usize, seq: usize) -> Result<Self, OjasError> {
        Self::check_extent(batch, seq)?;
        Self::new(vec![seq; batch], seq)
    }

    /// `batch` and `seq` are both positive and `batch * seq` fits the `u32`
    /// flat row index [`gather_rows`] uses. Every constructor calls this
    /// before it allocates anything sized by `batch`.
    fn check_extent(batch: usize, seq: usize) -> Result<(), OjasError> {
        if batch == 0 || seq == 0 {
            return Err(shape(Self::OP, format!("{batch} rows of {seq} columns")));
        }
        if (batch as u64)
            .checked_mul(seq as u64)
            .is_none_or(|n| n > MAX_FLAT_ROWS)
        {
            return Err(shape(
                Self::OP,
                format!(
                    "{batch} rows of {seq} columns exceed the {MAX_FLAT_ROWS} rows a u32 index addresses"
                ),
            ));
        }
        Ok(())
    }

    /// The lengths of Hugging Face's `attention_mask`, `[batch, seq]` row
    /// major, `1` for a token and `0` for padding. Refused: a value other
    /// than 0 or 1; a row whose first entry is 0 and that has a 1 later (left
    /// padding); a 0 followed by a 1 after the row's first tokens (a hole, or
    /// packed rows); a row of all zeros.
    pub fn from_attention_mask(mask: &[i64], batch: usize, seq: usize) -> Result<Self, OjasError> {
        if batch.checked_mul(seq) != Some(mask.len()) {
            return Err(shape(
                Self::OP,
                format!("{} mask values for {batch} rows of {seq}", mask.len()),
            ));
        }
        Self::check_extent(batch, seq)?;
        if let Some(v) = mask.iter().find(|&&v| v != 0 && v != 1) {
            return Err(shape(
                Self::OP,
                format!("attention_mask holds {v}, not 0 or 1"),
            ));
        }
        let mut lengths = Vec::with_capacity(batch);
        for (b, row) in mask.chunks_exact(seq.max(1)).enumerate() {
            let n = row.iter().take_while(|&&v| v == 1).count();
            let rest_has_token = row[n..].contains(&1);
            if n == 0 && !rest_has_token {
                return Err(shape(Self::OP, format!("row {b} is all padding")));
            }
            if n == 0 {
                return Err(shape(
                    Self::OP,
                    format!("row {b} is left padded: only right padding is supported"),
                ));
            }
            if rest_has_token {
                return Err(shape(
                    Self::OP,
                    format!("row {b} has a token after padding (a hole or a packed row)"),
                ));
            }
            lengths.push(n);
        }
        Self::new(lengths, seq)
    }

    /// Executes or returns batch.
    pub fn batch(&self) -> usize {
        self.lengths.len()
    }

    /// Executes or returns seq.
    pub fn seq(&self) -> usize {
        self.seq
    }

    /// Executes or returns lengths.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// The flat index `b * seq + positions[b]` into `[B * T]` rows, one per
    /// example. Refused: not exactly one position per row, and a position at
    /// or beyond its row's length, which would read padding.
    pub fn flat_ids(&self, positions: &[usize]) -> Result<Vec<u32>, OjasError> {
        if positions.len() != self.lengths.len() {
            return Err(shape(
                "qwen35::gather_rows",
                format!(
                    "{} positions for {} rows",
                    positions.len(),
                    self.lengths.len()
                ),
            ));
        }
        positions
            .iter()
            .zip(&self.lengths)
            .enumerate()
            .map(|(b, (&p, &n))| {
                if p >= n {
                    return Err(shape(
                        "qwen35::gather_rows",
                        format!("row {b}: position {p} is not inside its {n} tokens"),
                    ));
                }
                u32::try_from(b * self.seq + p).map_err(|_| {
                    shape(
                        "qwen35::gather_rows",
                        format!("row {b}: flat index overflows u32"),
                    )
                })
            })
            .collect()
    }
}

/// Row `positions[b]` of example `b` of `h`, `[B, T, D]` to `[B, D]`: how a
/// host-side head reads the hidden state ([`forward_hidden`]) at an answer
/// position per example, with a gradient. The rows are gathered with
/// [`Graph::embedding`] over `h` reshaped to `[B * T, D]` as a computed
/// table: the backward is its scatter-add, so the gradient lands on the
/// gathered rows of `h` and is exactly zero everywhere else. `rows` fixes `B`
/// and `T` (they must match `h`) and bounds every position by its row's true
/// length.
pub fn gather_rows<G: Graph>(
    g: &mut G,
    h: &G::V,
    rows: &RightPadded,
    positions: &[usize],
    budget: &Budget,
) -> Result<G::V, OjasError> {
    const OP: &str = "qwen35::gather_rows";
    let want = [rows.batch(), rows.seq()];
    let hidden = match g.tensor(h)?.shape() {
        &[b, t, d] if [b, t] == want => d,
        other => {
            return Err(shape(
                OP,
                format!("h {other:?} is not [{}, {}, hidden]", want[0], want[1]),
            ))
        }
    };
    let flat = rows.flat_ids(positions)?;
    let ids = Tensor::from_u32(&flat, &[flat.len()], budget)?;
    let table = g.reshape(h, &[want[0] * want[1], hidden])?;
    g.embedding(&table, &ids)
}

struct Dims<'a> {
    batch: usize,
    seq: usize,
    cos: &'a Tensor,
    sin: &'a Tensor,
    cu_seqlens: Option<&'a [u32]>,
}

fn layer<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    l: &LayerParams<G::V, FrozenWeight<G::V>>,
    n: &Qwen35LayerNorms<G::V>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    x: &G::V,
    d: &Dims<'_>,
) -> Result<G::V, OjasError> {
    layer_with(g, spec, l, n, lc, x, |g, h| match (&l.mixer, &n.qk) {
        (MixerParams::GatedDeltaNet(m), None) => gated_delta_net(g, spec, m, lc, h, d),
        (MixerParams::Attention(m), Some((qn, kn))) => attention(g, spec, m, lc, qn, kn, h, d),
        _ => Err(shape(
            "qwen35::layer",
            "a layer's norms do not match its mixer".into(),
        )),
    })
}

fn layer_with<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    l: &LayerParams<G::V, FrozenWeight<G::V>>,
    n: &Qwen35LayerNorms<G::V>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    x: &G::V,
    mixer: impl FnOnce(&mut G, &G::V) -> Result<G::V, OjasError>,
) -> Result<G::V, OjasError> {
    let h = g.rms_norm(x, &n.input, spec.eps)?;
    let mixed = mixer(g, &h)?;
    let x = g.add(x, &mixed)?;
    let h = g.rms_norm(&x, &n.post, spec.eps)?;
    let mlp = |g: &mut G,
               input: &G::V,
               w: &FrozenWeight<G::V>,
               site: &Option<LoraSite<G::V>>,
               mask: Option<&G::V>|
     -> Result<G::V, OjasError> {
        let base = base_linear(g, input, w)?;
        let down = site_down(g, site.as_ref(), mask, input)?;
        add_lora(g, lc, site.as_ref(), down.as_ref(), 0, base)
    };
    let masks = lc.and_then(|c| c.masks);
    let gate = mlp(
        g,
        &h,
        &l.gate,
        lc.map_or(&None, |c| &c.sites.gate),
        masks.and_then(|m| m.gate.as_ref()),
    )?;
    let gate = g.silu(&gate)?;
    let up = mlp(
        g,
        &h,
        &l.up,
        lc.map_or(&None, |c| &c.sites.up),
        masks.and_then(|m| m.up.as_ref()),
    )?;
    let act = g.mul(&gate, &up)?;
    let down = mlp(
        g,
        &act,
        &l.down,
        lc.map_or(&None, |c| &c.sites.down),
        masks.and_then(|m| m.down.as_ref()),
    )?;
    g.add(&x, &down)
}

fn gated_delta_net<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    m: &GdnParams<G::V, FrozenWeight<G::V>>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    h: &G::V,
    d: &Dims<'_>,
) -> Result<G::V, OjasError> {
    gated_delta_net_with(
        g,
        spec,
        m,
        lc,
        h,
        d,
        |g, _part, y, conv| match d.cu_seqlens {
            Some(cu) => g.conv1d_silu_packed(y, conv, cu),
            None => g.conv1d_silu(y, conv),
        },
        |g, q, k, v, decay, beta| match d.cu_seqlens {
            Some(cu) => g.gdn_packed(q, k, v, decay, beta, cu),
            None => g.gdn(q, k, v, decay, beta),
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_net_with<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    m: &GdnParams<G::V, FrozenWeight<G::V>>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    h: &G::V,
    d: &Dims<'_>,
    mut conv_step: impl FnMut(&mut G, usize, &G::V, &G::V) -> Result<G::V, OjasError>,
    gdn_step: impl FnOnce(&mut G, &G::V, &G::V, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<G::V, OjasError> {
    let (b, t, heads) = (d.batch, d.seq, spec.gdn_heads);
    let (dk, dv) = (spec.gdn_key_dim, spec.gdn_value_dim);
    let (qkv, z_site, out_site) = match lc.map(|c| (&c.sites.mixer, c.masks.map(|m| &m.mixer))) {
        Some((MixerLora::GatedDeltaNet { qkv, z, out }, _)) => {
            (qkv.as_ref(), z.as_ref(), out.as_ref())
        }
        _ => (None, None, None),
    };
    let (qkv_mask, z_mask, out_mask) = match lc.and_then(|c| c.masks.map(|m| &m.mixer)) {
        Some(MixerLora::GatedDeltaNet { qkv, z, out }) => (qkv.as_ref(), z.as_ref(), out.as_ref()),
        _ => (None, None, None),
    };
    // One `x A^T` for the three parts of `in_proj_qkv`.
    let qkv_down = site_down(g, qkv, qkv_mask, h)?;
    let mut branch =
        |w: &FrozenWeight<G::V>, part: usize, conv: &G::V, dim: usize| -> Result<G::V, OjasError> {
            let y = base_linear(g, h, w)?;
            let y = add_lora(g, lc, qkv, qkv_down.as_ref(), part, y)?;
            let y = conv_step(g, part, &y, conv)?;
            g.reshape(&y, &[b, t, heads, dim])
        };
    let q = branch(&m.wq, 0, &m.conv_q, dk)?;
    let k = branch(&m.wk, 1, &m.conv_k, dk)?;
    let v = branch(&m.wv, 2, &m.conv_v, dv)?;
    let z = base_linear(g, h, &m.wz)?;
    let z_down = site_down(g, z_site, z_mask, h)?;
    let z = add_lora(g, lc, z_site, z_down.as_ref(), 0, z)?;
    let z = g.reshape(&z, &[b, t, heads, dv])?;
    let beta = g.linear(h, &m.wb)?;
    let beta = g.sigmoid(&beta)?;
    let a = g.linear(h, &m.wa)?;
    let decay = g.gdn_log_decay(&a, &m.a_log, &m.dt_bias)?;
    let o = gdn_step(g, &q, &k, &v, &decay, &beta)?;
    let o = g.gated_rms_norm(&o, &z, &m.norm, spec.eps)?;
    let o = g.reshape(&o, &[b, t, heads * dv])?;
    let y = base_linear(g, &o, &m.out)?;
    let out_down = site_down(g, out_site, out_mask, &o)?;
    add_lora(g, lc, out_site, out_down.as_ref(), 0, y)
}

#[allow(clippy::too_many_arguments)]
fn attention<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    m: &AttnParams<G::V, FrozenWeight<G::V>>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    q_norm: &G::V,
    k_norm: &G::V,
    h: &G::V,
    d: &Dims<'_>,
) -> Result<G::V, OjasError> {
    attention_with(g, spec, m, lc, q_norm, k_norm, h, d, |g, q, k, v| {
        let q = g.permute(q, &SWAP_TIME_HEADS)?;
        let k = g.permute(k, &SWAP_TIME_HEADS)?;
        let v = g.permute(v, &SWAP_TIME_HEADS)?;
        let a = match d.cu_seqlens {
            Some(cu) => g.attention_packed(&q, &k, &v, true, None, None, cu)?,
            None => g.sdpa(&q, &k, &v, None)?,
        };
        g.permute(&a, &SWAP_TIME_HEADS)
    })
}

#[allow(clippy::too_many_arguments)]
fn attention_with<G: Graph>(
    g: &mut G,
    spec: &Qwen35Spec,
    m: &AttnParams<G::V, FrozenWeight<G::V>>,
    lc: Option<&LayerLoraCtx<'_, G::V>>,
    q_norm: &G::V,
    k_norm: &G::V,
    h: &G::V,
    d: &Dims<'_>,
    attend: impl FnOnce(&mut G, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<G::V, OjasError> {
    let (b, t, hd) = (d.batch, d.seq, spec.head_dim);
    let (qs, ks, vs, os) = match lc.map(|c| &c.sites.mixer) {
        Some(MixerLora::Attention { q, k, v, o }) => {
            (q.as_ref(), k.as_ref(), v.as_ref(), o.as_ref())
        }
        _ => (None, None, None, None),
    };
    let (qm, km, vm, om) = match lc.and_then(|c| c.masks.map(|m| &m.mixer)) {
        Some(MixerLora::Attention { q, k, v, o }) => {
            (q.as_ref(), k.as_ref(), v.as_ref(), o.as_ref())
        }
        _ => (None, None, None, None),
    };
    // `q_proj` is one fused weight: its adapter's `A` is shared by the
    // query rows (part 0) and the output gate rows (part 1).
    let q_down = site_down(g, qs, qm, h)?;
    let k_down = site_down(g, ks, km, h)?;
    let v_down = site_down(g, vs, vm, h)?;
    let mut head = |w: &FrozenWeight<G::V>,
                    site: Option<&LoraSite<G::V>>,
                    down: Option<&G::V>,
                    part: usize,
                    heads: usize,
                    norm: Option<&G::V>|
     -> Result<G::V, OjasError> {
        let y = base_linear(g, h, w)?;
        let y = add_lora(g, lc, site, down, part, y)?;
        let mut y = g.reshape(&y, &[b, t, heads, hd])?;
        if let Some(norm) = norm {
            y = g.rms_norm(&y, norm, spec.eps)?;
            y = g.rope_partial(&y, d.cos, d.sin)?;
        }
        Ok(y)
    };
    let q = head(&m.wq, qs, q_down.as_ref(), 0, spec.q_heads, Some(q_norm))?;
    let k = head(&m.wk, ks, k_down.as_ref(), 0, spec.kv_heads, Some(k_norm))?;
    let v = head(&m.wv, vs, v_down.as_ref(), 0, spec.kv_heads, None)?;
    let a = attend(g, &q, &k, &v)?;
    let a = g.reshape(&a, &[b, t, spec.q_heads * hd])?;
    let a = match (&m.wgate, spec.attn_output_gate) {
        (Some(wgate), true) => {
            let gate = base_linear(g, h, wgate)?;
            let gate = add_lora(g, lc, qs, q_down.as_ref(), 1, gate)?;
            let gate = g.sigmoid(&gate)?;
            g.mul(&a, &gate)?
        }
        (None, false) => a,
        _ => {
            return Err(shape(
                "qwen35::attention",
                "attention wgate presence disagrees with spec.attn_output_gate".into(),
            ))
        }
    };
    let y = base_linear(g, &a, &m.wo)?;
    let o_down = site_down(g, os, om, &a)?;
    add_lora(g, lc, os, o_down.as_ref(), 0, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_cpu::CpuBackend;

    #[test]
    fn qwen35_tables_new_on_matches_new_bit_for_bit() {
        let spec = Qwen35Spec {
            vocab: 32,
            hidden: 16,
            intermediate: 32,
            layers: vec![crate::qwen35::spec::Qwen35Mixer::Attention],
            q_heads: 2,
            kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            rope_theta: 10_000.0,
            gdn_heads: 2,
            gdn_key_dim: 4,
            gdn_value_dim: 4,
            conv_width: 4,
            eps: 1e-6,
            max_positions: Some(64),
            reserved_token_ids: Vec::new(),
            attn_output_gate: true,
            tie_word_embeddings: true,
            zero_centered_rmsnorm: true,
        };
        let backend = CpuBackend::new(Budget::new(1 << 24));
        let host = Qwen35Tables::new(&spec, 13, backend.budget()).unwrap();
        let direct = Qwen35Tables::new_on(&spec, 13, &backend).unwrap();
        for (a, b) in [
            (&direct.cos, &host.cos),
            (&direct.sin, &host.sin),
            (&direct.ones_hidden, &host.ones_hidden),
            (&direct.ones_head, &host.ones_head),
        ] {
            assert_eq!(
                a.f32_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                b.f32_slice()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Independent f64 reference implementation of `Qwen3ForCausalLM` math:
    /// plain `w` RMSNorm (NOT `1 + w`), QK-norm, full RoPE, GQA without output
    /// gate, SwiGLU MLP, and untied `lm_head` projection + mean cross-entropy.
    #[allow(clippy::too_many_arguments)]
    fn ref_qwen3_dense_loss(
        spec: &Qwen35Spec,
        embed: &[f64],
        lm_head: &[f64],
        norm_w: &[f64],
        layer_in_norm: &[f64],
        layer_post_norm: &[f64],
        wq: &[f64],
        wk: &[f64],
        wv: &[f64],
        wo: &[f64],
        q_norm: &[f64],
        k_norm: &[f64],
        w_gate: &[f64],
        w_up: &[f64],
        w_down: &[f64],
        ids: &[u32],
        targets: &[u32],
    ) -> (Vec<f64>, f64) {
        let t = ids.len();
        let d = spec.hidden;
        let inter = spec.intermediate;
        let qh = spec.q_heads;
        let kvh = spec.kv_heads;
        let hd = spec.head_dim;
        let eps = f64::from(spec.eps);

        let rmsnorm = |x: &[f64], w: &[f64], dim: usize| -> Vec<f64> {
            let rows = x.len() / dim;
            let mut out = vec![0.0; x.len()];
            for r in 0..rows {
                let row = &x[r * dim..(r + 1) * dim];
                let mean_sq = row.iter().map(|v| v * v).sum::<f64>() / dim as f64;
                let inv = 1.0 / (mean_sq + eps).sqrt();
                for c in 0..dim {
                    out[r * dim + c] = row[c] * inv * w[c];
                }
            }
            out
        };
        let matmul_nt = |x: &[f64], w: &[f64], m: usize, n: usize, k: usize| -> Vec<f64> {
            let mut out = vec![0.0; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0;
                    for p in 0..k {
                        acc += x[i * k + p] * w[j * k + p];
                    }
                    out[i * n + j] = acc;
                }
            }
            out
        };

        // 1. Token embedding
        let mut h = vec![0.0; t * d];
        for (pos, &tok) in ids.iter().enumerate() {
            let src = tok as usize * d;
            h[pos * d..(pos + 1) * d].copy_from_slice(&embed[src..src + d]);
        }

        // 2. Single dense attention + SwiGLU layer
        let xn = rmsnorm(&h, layer_in_norm, d);
        let q_flat = matmul_nt(&xn, wq, t, qh * hd, d);
        let k_flat = matmul_nt(&xn, wk, t, kvh * hd, d);
        let v_flat = matmul_nt(&xn, wv, t, kvh * hd, d);

        let mut q = rmsnorm(&q_flat, q_norm, hd);
        let mut k = rmsnorm(&k_flat, k_norm, hd);

        // Full RoPE (half-rotated pairs)
        let half = hd / 2;
        for pos in 0..t {
            for head in 0..qh {
                let base = (pos * qh + head) * hd;
                for i in 0..half {
                    let freq = spec.rope_theta.powf(-(2.0 * i as f64) / hd as f64);
                    let ang = pos as f64 * freq;
                    let (s, c) = ang.sin_cos();
                    let x0 = q[base + i];
                    let x1 = q[base + half + i];
                    q[base + i] = x0 * c - x1 * s;
                    q[base + half + i] = x1 * c + x0 * s;
                }
            }
            for head in 0..kvh {
                let base = (pos * kvh + head) * hd;
                for i in 0..half {
                    let freq = spec.rope_theta.powf(-(2.0 * i as f64) / hd as f64);
                    let ang = pos as f64 * freq;
                    let (s, c) = ang.sin_cos();
                    let x0 = k[base + i];
                    let x1 = k[base + half + i];
                    k[base + i] = x0 * c - x1 * s;
                    k[base + half + i] = x1 * c + x0 * s;
                }
            }
        }

        // Causal GQA attention (NO output gate)
        let group = qh / kvh;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut attn_out = vec![0.0; t * qh * hd];
        for head in 0..qh {
            let kv_head = head / group;
            for i in 0..t {
                let mut scores = vec![0.0; i + 1];
                let mut max_s = f64::NEG_INFINITY;
                for j in 0..=i {
                    let mut dot = 0.0;
                    for p in 0..hd {
                        dot += q[(i * qh + head) * hd + p] * k[(j * kvh + kv_head) * hd + p];
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for j in 0..=i {
                    let prob = scores[j] / denom;
                    for p in 0..hd {
                        attn_out[(i * qh + head) * hd + p] +=
                            prob * v_flat[(j * kvh + kv_head) * hd + p];
                    }
                }
            }
        }

        let proj = matmul_nt(&attn_out, wo, t, d, qh * hd);
        for i in 0..t * d {
            h[i] += proj[i];
        }

        // SwiGLU MLP
        let pn = rmsnorm(&h, layer_post_norm, d);
        let g = matmul_nt(&pn, w_gate, t, inter, d);
        let u = matmul_nt(&pn, w_up, t, inter, d);
        let mut act = vec![0.0; t * inter];
        for i in 0..t * inter {
            let sig = 1.0 / (1.0 + (-g[i]).exp());
            act[i] = g[i] * sig * u[i];
        }
        let down = matmul_nt(&act, w_down, t, d, inter);
        for i in 0..t * d {
            h[i] += down[i];
        }

        // 3. Final RMSNorm (plain w) + untied lm_head logits + mean CE
        let hf = rmsnorm(&h, norm_w, d);
        let logits = matmul_nt(&hf, lm_head, t, spec.vocab, d);
        let mut loss = 0.0;
        for pos in 0..t {
            let row = &logits[pos * spec.vocab..(pos + 1) * spec.vocab];
            let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
            loss += lse - row[targets[pos] as usize];
        }
        (logits, loss / t as f64)
    }

    #[test]
    fn qwen3_dense_forward_and_backward_match_independent_f64_reference() {
        use crate::qwen35::params::{AttnParams, LayerParams, MixerParams, Qwen35Params};
        use ojas_autograd::Tape;
        use ojas_core::Numerics;

        let spec = Qwen35Spec {
            vocab: 11,
            hidden: 8,
            intermediate: 12,
            layers: vec![crate::qwen35::spec::Qwen35Mixer::Attention],
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            rotary_dim: 4,
            rope_theta: 1_000_000.0,
            gdn_heads: 0,
            gdn_key_dim: 0,
            gdn_value_dim: 0,
            conv_width: 0,
            eps: 1e-6,
            max_positions: Some(32),
            reserved_token_ids: Vec::new(),
            attn_output_gate: false,
            tie_word_embeddings: false,
            zero_centered_rmsnorm: false,
        };
        assert!(spec.is_pure_dense());
        spec.validate().unwrap();

        let budget = Budget::new(1 << 24);
        let mut seed = 0x517cc1b727220a95u64;
        let mut mk = |shape: &[usize], scale: f32, bias: f32| -> (Tensor, Vec<f64>) {
            let n: usize = shape.iter().product();
            let mut f32s = Vec::with_capacity(n);
            let mut f64s = Vec::with_capacity(n);
            for _ in 0..n {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 33) as f64) / ((1u64 << 31) as f64) * 2.0 - 1.0;
                let v = (u as f32) * scale + bias;
                f32s.push(v);
                f64s.push(f64::from(v));
            }
            (Tensor::from_f32(&f32s, shape, &budget).unwrap(), f64s)
        };

        let (embed_t, embed_f) = mk(&[spec.vocab, spec.hidden], 0.2, 0.0);
        let (lm_head_t, lm_head_f) = mk(&[spec.vocab, spec.hidden], 0.2, 0.0);
        let (norm_t, norm_f) = mk(&[spec.hidden], 0.15, 0.9);
        let (in_norm_t, in_norm_f) = mk(&[spec.hidden], 0.15, 0.95);
        let (post_norm_t, post_norm_f) = mk(&[spec.hidden], 0.15, 1.05);
        let (wq_t, wq_f) = mk(&[spec.q_heads * spec.head_dim, spec.hidden], 0.2, 0.0);
        let (wk_t, wk_f) = mk(&[spec.kv_heads * spec.head_dim, spec.hidden], 0.2, 0.0);
        let (wv_t, wv_f) = mk(&[spec.kv_heads * spec.head_dim, spec.hidden], 0.2, 0.0);
        let (wo_t, wo_f) = mk(&[spec.hidden, spec.q_heads * spec.head_dim], 0.2, 0.0);
        let (q_norm_t, q_norm_f) = mk(&[spec.head_dim], 0.15, 0.85);
        let (k_norm_t, k_norm_f) = mk(&[spec.head_dim], 0.15, 1.1);
        let (gate_t, gate_f) = mk(&[spec.intermediate, spec.hidden], 0.2, 0.0);
        let (up_t, up_f) = mk(&[spec.intermediate, spec.hidden], 0.2, 0.0);
        let (down_t, down_f) = mk(&[spec.hidden, spec.intermediate], 0.2, 0.0);

        let params = Qwen35Params {
            embed: embed_t,
            lm_head: Some(lm_head_t),
            layers: vec![LayerParams {
                input_norm: in_norm_t,
                mixer: MixerParams::Attention(AttnParams {
                    wq: wq_t,
                    wgate: None,
                    wk: wk_t,
                    wv: wv_t,
                    q_norm: q_norm_t,
                    k_norm: k_norm_t,
                    wo: wo_t,
                }),
                post_norm: post_norm_t,
                gate: gate_t,
                up: up_t,
                down: down_t,
            }],
            norm: norm_t,
        };

        let ids_vec = [2u32, 7, 1, 9];
        let tgt_vec = [5u32, 3, 8, 4];
        let (ref_logits, ref_loss) = ref_qwen3_dense_loss(
            &spec,
            &embed_f,
            &lm_head_f,
            &norm_f,
            &in_norm_f,
            &post_norm_f,
            &wq_f,
            &wk_f,
            &wv_f,
            &wo_f,
            &q_norm_f,
            &k_norm_f,
            &gate_f,
            &up_f,
            &down_f,
            &ids_vec,
            &tgt_vec,
        );

        let cpu = CpuBackend::new(Budget::new(1 << 25)).with_numerics(Numerics::Exact);
        let tables = Qwen35Tables::new(&spec, ids_vec.len(), &budget).unwrap();
        let ids = Tensor::from_u32(&ids_vec, &[1, ids_vec.len()], &budget).unwrap();
        let targets = Tensor::from_u32(&tgt_vec, &[1, tgt_vec.len()], &budget).unwrap();

        // 1. Forward hidden + untied lm_head logits via Eval
        let mut eval = Eval::new(cpu.clone());
        let h = forward_hidden(
            &mut eval,
            &spec,
            &params,
            &ids,
            &tables,
            ActivationCheckpoint::Off,
        )
        .unwrap();
        let head = params.lm_head.as_ref().unwrap();
        let logits_t = eval.linear(&h, head).unwrap();
        let got_logits = logits_t.f32_slice().unwrap();
        let max_logit_err = got_logits
            .iter()
            .zip(&ref_logits)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_logit_err < 1e-5,
            "Qwen3 dense logit mismatch vs independent f64 reference: {max_logit_err}"
        );

        // 2. Tape forward_loss + backward vs central-difference gradients
        let mut tape = Tape::new(&cpu);
        let bound = params.try_map(&mut |t| tape.leaf(t.clone())).unwrap();
        let loss_var = forward_loss(
            &mut tape,
            &spec,
            &bound,
            &ids,
            &targets,
            &tables,
            None,
            CeChunk { rows: 64, cols: 64 },
            ActivationCheckpoint::Off,
        )
        .unwrap();
        let got_loss = f64::from(tape.value(loss_var).unwrap().f32_slice().unwrap()[0]);
        assert!(
            (got_loss - ref_loss).abs() < 1e-5,
            "Qwen3 dense loss mismatch: got {got_loss}, ref {ref_loss}"
        );
        tape.backward(loss_var).unwrap();

        let dense_grad = |v| match tape.grad(v).unwrap() {
            ojas_autograd::Grad::Present(t) => t.f32_slice().unwrap().to_vec(),
            _ => panic!("expected present gradient"),
        };
        let grad_lm_head = dense_grad(bound.lm_head.unwrap());
        let grad_norm = dense_grad(bound.norm);
        let grad_q_norm = match &bound.layers[0].mixer {
            MixerParams::Attention(a) => dense_grad(a.q_norm),
            _ => unreachable!(),
        };

        let h_eps = 1e-5;
        // Check untied lm_head gradient entries against central difference in f64
        for idx in [0usize, 13, 47, lm_head_f.len() - 1] {
            let mut plus = lm_head_f.clone();
            let mut minus = lm_head_f.clone();
            plus[idx] += h_eps;
            minus[idx] -= h_eps;
            let (_, lp) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &plus,
                &norm_f,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &q_norm_f,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let (_, lm) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &minus,
                &norm_f,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &q_norm_f,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let num_g = (lp - lm) / (2.0 * h_eps);
            let err = (f64::from(grad_lm_head[idx]) - num_g).abs();
            assert!(
                err < 1e-4,
                "lm_head grad[{idx}] err={err} got={} ref={num_g}",
                grad_lm_head[idx]
            );
        }

        // Check plain-w final RMSNorm gradient entries
        for idx in 0..spec.hidden {
            let mut plus = norm_f.clone();
            let mut minus = norm_f.clone();
            plus[idx] += h_eps;
            minus[idx] -= h_eps;
            let (_, lp) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &lm_head_f,
                &plus,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &q_norm_f,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let (_, lm) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &lm_head_f,
                &minus,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &q_norm_f,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let num_g = (lp - lm) / (2.0 * h_eps);
            let err = (f64::from(grad_norm[idx]) - num_g).abs();
            assert!(
                err < 1e-4,
                "norm grad[{idx}] err={err} got={} ref={num_g}",
                grad_norm[idx]
            );
        }

        // Check plain-w QK-norm gradient entries
        for idx in 0..spec.head_dim {
            let mut plus = q_norm_f.clone();
            let mut minus = q_norm_f.clone();
            plus[idx] += h_eps;
            minus[idx] -= h_eps;
            let (_, lp) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &lm_head_f,
                &norm_f,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &plus,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let (_, lm) = ref_qwen3_dense_loss(
                &spec,
                &embed_f,
                &lm_head_f,
                &norm_f,
                &in_norm_f,
                &post_norm_f,
                &wq_f,
                &wk_f,
                &wv_f,
                &wo_f,
                &minus,
                &k_norm_f,
                &gate_f,
                &up_f,
                &down_f,
                &ids_vec,
                &tgt_vec,
            );
            let num_g = (lp - lm) / (2.0 * h_eps);
            let err = (f64::from(grad_q_norm[idx]) - num_g).abs();
            assert!(
                err < 1e-4,
                "q_norm grad[{idx}] err={err} got={} ref={num_g}",
                grad_q_norm[idx]
            );
        }
    }
}
