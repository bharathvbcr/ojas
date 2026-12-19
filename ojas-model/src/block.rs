//! The nanolab block, written once over [`Graph`], and the forward to the
//! fused head loss.
//!
//! [`block`] follows nanolab `Attention.forward` (`mixers.py:280-345`) and
//! `Block.forward` (`model.py:189-193`), the same order as `CpuGpt` in
//! `ojas-infer`:
//! 1. `h = norm1(x)`, then the q, k and v projections, viewed `[B, T, H, D]`.
//! 2. Per-head QK RMSNorm, then half-split RoPE, both in `[B, T, H, D]`.
//! 3. Value residual in `[B, T, H, D]`: every layer after the first blends
//!    its `v` with layer 0's raw `v` (`v0`, not detached).
//! 4. Attention, time-major `[B, T, H, D]` in and out: [`block_with`] takes
//!    it from the caller; [`block`] passes [`causal_attention`] (permute to
//!    `[B, H, T, D]`, causal SDPA, permute back). Grouped-query is that
//!    same SDPA with fewer KV heads, on a tape and on eval.
//! 5. Per-head gate (it reads `h`, not `x`), `o_proj`, residual.
//! 6. `norm2`, SwiGLU `down(silu(gate(h2)) * up(h2))`, residual.

use ojas_core::{pow_f64, sin_cos_f64, Backend, Budget, CeChunk, DType, OjasError, Tensor};

use crate::graph::Graph;
use crate::lora::{lora_down, lora_up, scaled_b, BlockLora, LoraPair, ModelLora};
use crate::names::{BlockParams, ModelParams};
use crate::spec::ModelSpec;

/// `[B, T, H, D]` to `[B, H, T, D]`; it is its own inverse.
const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// RoPE `cos` or `sin` table written straight into a backend's storage via
/// [`ojas_core::upload_from`], bit-identical to [`Rope::rows`].
struct RopeSource {
    start: usize,
    len: usize,
    dim: usize,
    rope_base: f64,
    is_sin: bool,
}

impl ojas_core::HostSource for RopeSource {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "Rope::rows_on",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        let half = self.dim / 2;
        for row in 0..self.len {
            let pos = (self.start + row) as f64;
            for _ in 0..2 {
                s.extend((0..half).map(|i| {
                    let inv = self.rope_base.powf(-((2 * i) as f64) / self.dim as f64);
                    let (sv, cv) = (pos * inv).sin_cos();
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

/// RoPE `cos` and `sin` rows, each `[len, head_dim]`, for absolute positions
/// `start..start + len`.
#[derive(Clone, Debug)]
pub struct Rope {
    /// Cos (`cos`).
    pub cos: Tensor,
    /// Sin (`sin`).
    pub sin: Tensor,
    start: usize,
    len: usize,
}

impl Rope {
    /// Positions `0..seq_len`.
    pub fn new(spec: &ModelSpec, seq_len: usize, budget: &Budget) -> Result<Self, OjasError> {
        Self::rows(spec, 0, seq_len, budget)
    }

    /// Build a [`Rope`] from pre-gathered `[len, head_dim]` `cos` and `sin`
    /// tables (e.g. arbitrary per-token positions for ragged continuous batches).
    pub fn from_tables(cos: Tensor, sin: Tensor) -> Result<Self, OjasError> {
        if cos.shape().len() != 2 || cos.shape() != sin.shape() || cos.shape()[0] == 0 {
            return Err(OjasError::Shape {
                op: "Rope::from_tables",
                detail: format!(
                    "expected matching non-empty 2D [len, dim] tables, got {:?} and {:?}",
                    cos.shape(),
                    sin.shape()
                ),
            });
        }
        let len = cos.shape()[0];
        Ok(Self {
            cos,
            sin,
            start: 0,
            len,
        })
    }

    /// Positions `start..start + len`: `inv_i = base^(-2i / head_dim)`,
    /// angle `pos * inv_i`, then `cat(freqs, freqs)` as nanolab's
    /// `build_rope_cache`. Angles are formed in f64 and rounded once, with
    /// the same expression `ojas-infer`'s `CpuGpt` uses, so the two tables
    /// are equal bit for bit. nanolab builds its table in f32, so its values
    /// differ in the last bits and the gap grows with the position.
    pub fn rows(
        spec: &ModelSpec,
        start: usize,
        len: usize,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        spec.validate()?;
        let dim = spec.head_dim;
        let half = dim / 2;
        let n = len.checked_mul(dim).ok_or_else(|| OjasError::OutOfRange {
            op: "Rope::rows",
            detail: "table size overflows".to_string(),
        })?;
        start
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Rope::rows",
                detail: "last position overflows".to_string(),
            })?;
        // Both tables are charged before they are allocated and filled in
        // place: no uncharged staging copy.
        let mut cos_t = Tensor::zeros(&[len, dim], DType::F32, budget)?;
        let mut sin_t = Tensor::zeros(&[len, dim], DType::F32, budget)?;
        {
            let cos = cos_t.f32_slice_mut()?;
            let sin = sin_t.f32_slice_mut()?;
            debug_assert_eq!(cos.len(), n);
            for row in 0..len {
                let pos = (start + row) as f64;
                for i in 0..half {
                    let inv = pow_f64(spec.rope_base, -((2 * i) as f64) / dim as f64);
                    let (s, c) = sin_cos_f64(pos * inv);
                    let at = row * dim;
                    cos[at + i] = c as f32;
                    cos[at + half + i] = c as f32;
                    sin[at + i] = s as f32;
                    sin[at + half + i] = s as f32;
                }
            }
        }
        Ok(Self {
            cos: cos_t,
            sin: sin_t,
            start,
            len,
        })
    }

    /// Positions `0..seq_len`, written straight into `backend`'s storage via
    /// [`ojas_core::upload_from`] with no host staging tensors.
    pub fn new_on<B: Backend + ?Sized>(
        spec: &ModelSpec,
        seq_len: usize,
        backend: &B,
    ) -> Result<Self, OjasError> {
        Self::rows_on(spec, 0, seq_len, backend)
    }

    /// Positions `start..start + len`, written straight into `backend`'s
    /// storage via [`ojas_core::upload_from`], bit-identical to [`Self::rows`].
    pub fn rows_on<B: Backend + ?Sized>(
        spec: &ModelSpec,
        start: usize,
        len: usize,
        backend: &B,
    ) -> Result<Self, OjasError> {
        spec.validate()?;
        let dim = spec.head_dim;
        len.checked_mul(dim).ok_or_else(|| OjasError::OutOfRange {
            op: "Rope::rows_on",
            detail: "table size overflows".to_string(),
        })?;
        start
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Rope::rows_on",
                detail: "last position overflows".to_string(),
            })?;
        let (cos, _) = ojas_core::upload_from(
            backend,
            &[len, dim],
            DType::F32,
            RopeSource {
                start,
                len,
                dim,
                rope_base: spec.rope_base,
                is_sin: false,
            },
        )?;
        let (sin, _) = ojas_core::upload_from(
            backend,
            &[len, dim],
            DType::F32,
            RopeSource {
                start,
                len,
                dim,
                rope_base: spec.rope_base,
                is_sin: true,
            },
        )?;
        Ok(Self {
            cos,
            sin,
            start,
            len,
        })
    }

    /// The same table resident on `backend`, uploaded once so every later
    /// op shares it.
    pub fn upload<B: Backend + ?Sized>(&self, backend: &B) -> Result<Self, OjasError> {
        Ok(Self {
            cos: crate::upload_host_tensor(backend, &self.cos)?,
            sin: crate::upload_host_tensor(backend, &self.sin)?,
            start: self.start,
            len: self.len,
        })
    }

    /// Rows for positions `start..start + len`, a view of this table: no
    /// copy, wherever the table lives. The positions must lie inside
    /// `self.start()..self.start() + self.len()`; `len` 0 is refused.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self, OjasError> {
        let end = start.checked_add(len);
        let inside = start >= self.start && end.is_some_and(|e| e <= self.start + self.len);
        if len == 0 || !inside {
            return Err(OjasError::OutOfRange {
                op: "Rope::slice",
                detail: format!(
                    "positions {start}..{start}+{len} are not inside the table's {}..{}",
                    self.start,
                    self.start + self.len
                ),
            });
        }
        let dim = self.cos.shape()[1];
        let offset = (start - self.start)
            .checked_mul(dim)
            .and_then(|e| e.checked_mul(DType::F32.size()))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Rope::slice",
                detail: "row offset overflows".to_string(),
            })?;
        let view = |t: &Tensor| t.narrow(offset, &[len, dim], &[dim, 1]);
        Ok(Self {
            cos: view(&self.cos)?,
            sin: view(&self.sin)?,
            start,
            len,
        })
    }

    /// Executes or returns start.
    pub fn start(&self) -> usize {
        self.start
    }

    /// Executes or returns len.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A block's output: the new residual stream and this layer's raw `v`
/// (before any blend), which layer 0 publishes as `v0`.
pub struct BlockOut<V> {
    /// X (`x`).
    pub x: V,
    /// Raw v (`raw_v`).
    pub raw_v: V,
}

/// One nanolab block over `x` `[batch, rope.len(), n_embd]` with causal
/// attention: [`block_with`] and [`causal_attention`]. `v0` is layer 0's raw
/// `v`; pass `None` for layer 0, which then does not blend and does not read
/// its `vr_lambda`.
pub fn block<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    p: &BlockParams<G::V>,
    x: &G::V,
    v0: Option<&G::V>,
    rope: &Rope,
    batch: usize,
) -> Result<BlockOut<G::V>, OjasError> {
    let window = spec.attention_window();
    block_with(g, spec, p, x, v0, rope, batch, |g, q, k, v| {
        causal_attention(g, q, k, v, window)
    })
}

/// Causal attention of a whole sequence, the attention step of [`block`].
/// `q` is `[B, T, H, D]`, `k` and `v` `[B, T, Hkv, D]`; returns
/// `[B, T, H, D]`.
///
/// Permute to `[B, H, T, D]`, [`Graph::sdpa`] under `window`
/// ([`ModelSpec::attention_window`]), permute back. Query head `h`
/// reads KV head `h / (H / Hkv)`. The tape differentiates that op. Decode
/// with a cache still goes through [`block_with`] and [`Graph::cached_attn`].
pub fn causal_attention<G: Graph>(
    g: &mut G,
    q: &G::V,
    k: &G::V,
    v: &G::V,
    window: Option<usize>,
) -> Result<G::V, OjasError> {
    let qh = g.permute(q, &SWAP_TIME_HEADS)?;
    let kh = g.permute(k, &SWAP_TIME_HEADS)?;
    let vh = g.permute(v, &SWAP_TIME_HEADS)?;
    let y = g.sdpa(&qh, &kh, &vh, window)?;
    g.permute(&y, &SWAP_TIME_HEADS)
}

/// [`block`] with its attention step supplied by the caller, so one
/// function owns the block for every executor (the training and eval
/// forward through [`causal_attention`], a KV-cache decoder through
/// `kv_cache_write` and [`Graph::cached_attn`]).
///
/// `attn(g, q, k, v)` receives, in time-major `[B, T, heads, D]` layout:
/// - `q` `[B, T, n_head, head_dim]` after optional QK-norm and RoPE;
/// - `k` `[B, T, n_kv_head, head_dim]` after optional QK-norm and RoPE, the
///   layout `ojas_core::BackendModule::kv_cache_write` takes;
/// - `v` `[B, T, n_kv_head, head_dim]` after the optional value residual (the
///   blended `v`, which is what a KV cache holds; the raw `v` is in [`BlockOut`]).
///
/// It returns the attention output `[B, T, n_head, head_dim]`, the layout
/// `Graph::cached_attn` produces. Everything before and after it is the
/// same `Graph` calls in the same order for every caller.
#[allow(clippy::too_many_arguments)]
pub fn block_with<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    p: &BlockParams<G::V>,
    x: &G::V,
    v0: Option<&G::V>,
    rope: &Rope,
    batch: usize,
    attn: impl FnOnce(&mut G, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<BlockOut<G::V>, OjasError> {
    block_with_lora(g, spec, p, None, 1.0, x, v0, rope, batch, attn)
}

fn linear_opt<G: Graph>(
    g: &mut G,
    x: &G::V,
    w: &G::V,
    bias: Option<&G::V>,
    lora: Option<&LoraPair<G::V>>,
    lora_scale: f32,
) -> Result<G::V, OjasError> {
    let base = match bias {
        Some(b) => g.linear_bias(x, w, b)?,
        None => g.linear(x, w)?,
    };
    match lora {
        Some(pair) => {
            let h = lora_down(g, x, &pair.a, None)?;
            let b_eff = scaled_b(g, &pair.b, lora_scale, pair.scale.as_ref())?;
            lora_up(g, base, &h, &b_eff)
        }
        None => Ok(base),
    }
}

fn require_param<'a, V>(opt: &'a Option<V>, name: &str) -> Result<&'a V, OjasError> {
    opt.as_ref().ok_or_else(|| OjasError::Shape {
        op: "block_with",
        detail: format!("spec enables {name}, but BlockParams::{name} is None"),
    })
}

/// [`block_with`] with optional per-projection LoRA adapters.
///
/// When `spec.qk_norm`, `spec.value_residual`, `spec.gated_attention`, or
/// `spec.qkv_bias` is `false`, the corresponding op is skipped and its
/// `Option<V>` parameter in `BlockParams` is not read. When `lora` is `None`,
/// no adapter ops are emitted.
#[allow(clippy::too_many_arguments)]
pub fn block_with_lora<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    p: &BlockParams<G::V>,
    lora: Option<&BlockLora<G::V>>,
    lora_scale: f32,
    x: &G::V,
    v0: Option<&G::V>,
    rope: &Rope,
    batch: usize,
    attn: impl FnOnce(&mut G, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<BlockOut<G::V>, OjasError> {
    let (t, dh) = (rope.len(), spec.head_dim);
    let (nh, nkv) = (spec.n_head, spec.n_kv_head);
    // 1. norm1, projections (with optional QKV bias and optional LoRA).
    let h = g.rms_norm(x, &p.norm1, spec.eps())?;
    let (qb, kb, vb) = if spec.qkv_bias {
        (
            Some(require_param(&p.q_bias, "q_bias")?),
            Some(require_param(&p.k_bias, "k_bias")?),
            Some(require_param(&p.v_bias, "v_bias")?),
        )
    } else {
        (None, None, None)
    };
    let q = linear_opt(
        g,
        &h,
        &p.q_proj,
        qb,
        lora.and_then(|l| l.q_proj.as_ref()),
        lora_scale,
    )?;
    let q = g.reshape(&q, &[batch, t, nh, dh])?;
    let k = linear_opt(
        g,
        &h,
        &p.k_proj,
        kb,
        lora.and_then(|l| l.k_proj.as_ref()),
        lora_scale,
    )?;
    let k = g.reshape(&k, &[batch, t, nkv, dh])?;
    let v = linear_opt(
        g,
        &h,
        &p.v_proj,
        vb,
        lora.and_then(|l| l.v_proj.as_ref()),
        lora_scale,
    )?;
    let raw_v = g.reshape(&v, &[batch, t, nkv, dh])?;
    // 2. Optional QK-norm, then RoPE.
    let (q, k) = if spec.qk_norm {
        let qn = require_param(&p.q_norm, "q_norm")?;
        let kn = require_param(&p.k_norm, "k_norm")?;
        (
            g.rms_norm(&q, qn, spec.eps())?,
            g.rms_norm(&k, kn, spec.eps())?,
        )
    } else {
        (q, k)
    };
    let q = g.rope(&q, &rope.cos, &rope.sin)?;
    let k = g.rope(&k, &rope.cos, &rope.sin)?;
    // 3. Optional value residual.
    let v = if spec.value_residual {
        match v0 {
            Some(v0) => {
                let vr = require_param(&p.vr_lambda, "vr_lambda")?;
                g.vres(&raw_v, v0, vr)?
            }
            None => raw_v.clone(),
        }
    } else {
        raw_v.clone()
    };
    // 4. Attention, time-major in and out.
    let y = attn(g, &q, &k, &v)?;
    // 5. Optional per-head gate on h, o_proj, residual.
    let y = if spec.gated_attention {
        let gw = require_param(&p.gate_w, "gate_w")?;
        let gb = require_param(&p.gate_b, "gate_b")?;
        g.gate(&h, gw, gb, &y)?
    } else {
        y
    };
    let y = g.reshape(&y, &[batch, t, spec.q_width()])?;
    let o = linear_opt(
        g,
        &y,
        &p.o_proj,
        None,
        lora.and_then(|l| l.o_proj.as_ref()),
        lora_scale,
    )?;
    let x = g.add(x, &o)?;
    // 6. norm2, SwiGLU, residual.
    let h2 = g.rms_norm(&x, &p.norm2, spec.eps())?;
    let a = linear_opt(
        g,
        &h2,
        &p.ffn_gate,
        None,
        lora.and_then(|l| l.ffn_gate.as_ref()),
        lora_scale,
    )?;
    let a = g.silu(&a)?;
    let u = linear_opt(
        g,
        &h2,
        &p.ffn_up,
        None,
        lora.and_then(|l| l.ffn_up.as_ref()),
        lora_scale,
    )?;
    let m = g.mul(&a, &u)?;
    let down = linear_opt(
        g,
        &m,
        &p.ffn_down,
        None,
        lora.and_then(|l| l.ffn_down.as_ref()),
        lora_scale,
    )?;
    let x = g.add(&x, &down)?;
    Ok(BlockOut { x, raw_v })
}

/// Bring every parameter (in [`crate::param_table`] order) into `g` as a trainable leaf.
pub fn bind<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &[Tensor],
) -> Result<ModelParams<G::V>, OjasError> {
    let flat = params
        .iter()
        .map(|t| g.param(t))
        .collect::<Result<Vec<_>, _>>()?;
    ModelParams::from_flat(spec, flat)
}

/// Bring every parameter (in [`crate::param_table`] order) into `g` as a frozen
/// leaf ([`Graph::frozen`]), for LoRA fine-tuning where base weights receive no gradients.
pub fn bind_frozen<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &[Tensor],
) -> Result<ModelParams<G::V>, OjasError> {
    let flat = params
        .iter()
        .map(|t| g.frozen(t))
        .collect::<Result<Vec<_>, _>>()?;
    ModelParams::from_flat(spec, flat)
}

/// `(batch, seq)` of `ids`, checked: `U32` `[B, T]` with `T == rope.len()`,
/// on a spec `g` can run ([`Graph::check_spec`]).
fn batch_dims<G: Graph>(
    g: &G,
    spec: &ModelSpec,
    ids: &Tensor,
    rope: &Rope,
) -> Result<(usize, usize), OjasError> {
    g.check_spec(spec)?;
    let &[batch, seq] = ids.shape() else {
        return Err(OjasError::Shape {
            op: "forward",
            detail: format!("token ids {:?} are not [B, T]", ids.shape()),
        });
    };
    if seq > spec.max_seq {
        return Err(OjasError::Shape {
            op: "forward",
            detail: format!("sequence length {seq} exceeds max_seq {}", spec.max_seq),
        });
    }
    if seq != rope.len() || batch == 0 || seq == 0 {
        return Err(OjasError::Shape {
            op: "forward",
            detail: format!(
                "token ids [{batch}, {seq}] against a RoPE table of {} positions",
                rope.len()
            ),
        });
    }
    if rope.start() != 0 {
        return Err(OjasError::Shape {
            op: "forward",
            detail: format!(
                "a full-sequence forward starts at position 0, the table starts at {}",
                rope.start()
            ),
        });
    }
    Ok((batch, seq))
}

/// Whether a training forward keeps every block's activations for the
/// backward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActivationCheckpoint {
    /// Every value inside every block stays on the tape until the backward.
    #[default]
    Off,
    /// Each block is one [`Graph::checkpoint`] segment: the tape keeps the
    /// block's output (and layer 0's raw `v`, which every later block
    /// reads) and recomputes the rest of the block when the backward reaches
    /// it. Activation memory goes from every block's intermediates to the
    /// residual stream per block plus one block's intermediates, for a
    /// second forward of every block. Gradients are the same bits as `Off`
    /// wherever the backend gives the same bits for the same inputs.
    Blocks,
}

/// Embedding, every block, then `norm_f`: `[B, T, n_embd]`.
pub fn forward_hidden<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    ids: &Tensor,
    rope: &Rope,
) -> Result<G::V, OjasError> {
    hidden(g, spec, params, None, ids, rope, ActivationCheckpoint::Off)
}

/// [`forward_hidden`] with optional per-projection LoRA adapters.
///
/// When `lora` is `None` or `lora.enabled` is `false`, no LoRA ops are emitted
/// and the output is bit-identical to [`forward_hidden`].
pub fn forward_hidden_with_lora<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    lora: Option<&ModelLora<G::V>>,
    ids: &Tensor,
    rope: &Rope,
) -> Result<G::V, OjasError> {
    hidden(g, spec, params, lora, ids, rope, ActivationCheckpoint::Off)
}

/// [`forward_hidden`], each block a checkpointed segment under
/// [`ActivationCheckpoint::Blocks`].
pub(crate) fn hidden<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    lora: Option<&ModelLora<G::V>>,
    ids: &Tensor,
    rope: &Rope,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    let (batch, _) = batch_dims(g, spec, ids, rope)?;
    if params.blocks.len() != spec.n_layer {
        return Err(OjasError::Shape {
            op: "forward",
            detail: format!(
                "{} blocks for n_layer {}",
                params.blocks.len(),
                spec.n_layer
            ),
        });
    }
    let active_lora = lora.filter(|l| l.enabled);
    if let Some(l) = active_lora {
        if l.blocks.len() != spec.n_layer {
            return Err(OjasError::Shape {
                op: "forward",
                detail: format!(
                    "{} LoRA blocks for n_layer {}",
                    l.blocks.len(),
                    spec.n_layer
                ),
            });
        }
    }
    let lora_scale = active_lora.map_or(1.0, |l| l.config.scaling());
    let window = spec.attention_window();
    let mut x = g.embedding(&params.tok_emb, ids)?;
    let mut v0: Option<G::V> = None;
    for (idx, p) in params.blocks.iter().enumerate() {
        let block_lora = active_lora.map(|l| &l.blocks[idx]);
        let (next, raw_v) = match activations {
            ActivationCheckpoint::Off => {
                let out = block_with_lora(
                    g,
                    spec,
                    p,
                    block_lora,
                    lora_scale,
                    &x,
                    v0.as_ref(),
                    rope,
                    batch,
                    |g, q, k, v| causal_attention(g, q, k, v, window),
                )?;
                (out.x, Some(out.raw_v))
            }
            ActivationCheckpoint::Blocks => {
                // Only layer 0's raw `v` is read later (and only when
                // value_residual is enabled), so only its segment keeps a
                // second output.
                let first = spec.value_residual && v0.is_none();
                let mut outs = g.checkpoint(|g| {
                    let out = block_with_lora(
                        g,
                        spec,
                        p,
                        block_lora,
                        lora_scale,
                        &x,
                        v0.as_ref(),
                        rope,
                        batch,
                        |g, q, k, v| causal_attention(g, q, k, v, window),
                    )?;
                    Ok(if first {
                        vec![out.x, out.raw_v]
                    } else {
                        vec![out.x]
                    })
                })?;
                let raw_v = if first { outs.pop() } else { None };
                let next = outs.pop().ok_or_else(|| OjasError::Shape {
                    op: "forward",
                    detail: "a checkpointed block returned no output".to_string(),
                })?;
                (next, raw_v)
            }
        };
        if spec.value_residual && v0.is_none() {
            v0 = raw_v;
        }
        x = next;
    }
    g.rms_norm(&x, &params.norm_f, spec.eps())
}

/// Logits `[B, T, vocab]` through the output head (tied `tok_emb` or untied `lm_head`).
pub fn forward_logits<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    ids: &Tensor,
    rope: &Rope,
) -> Result<G::V, OjasError> {
    forward_logits_with_lora(g, spec, params, None, ids, rope)
}

/// [`forward_logits`] with optional per-projection LoRA adapters.
///
/// When `lora` is `None` or `lora.enabled` is `false`, reproduces base model
/// logits bit-for-bit.
pub fn forward_logits_with_lora<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    lora: Option<&ModelLora<G::V>>,
    ids: &Tensor,
    rope: &Rope,
) -> Result<G::V, OjasError> {
    let h = forward_hidden_with_lora(g, spec, params, lora, ids, rope)?;
    g.linear(&h, params.head())
}

/// Mean cross-entropy of the next-token `targets` through the fused output
/// head (§5): a rank-0 loss. `targets` is `U32` `[B, T]` or `[B * T]`.
/// `activations` chooses whether each block is a checkpointed segment
/// ([`ActivationCheckpoint`]); it changes memory, not values.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    ids: &Tensor,
    targets: &Tensor,
    rope: &Rope,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    forward_loss_with_lora(
        g,
        spec,
        params,
        None,
        ids,
        targets,
        rope,
        ignore,
        chunk,
        activations,
    )
}

/// [`forward_loss`] with optional per-projection LoRA adapters.
#[allow(clippy::too_many_arguments)]
pub fn forward_loss_with_lora<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    params: &ModelParams<G::V>,
    lora: Option<&ModelLora<G::V>>,
    ids: &Tensor,
    targets: &Tensor,
    rope: &Rope,
    ignore: Option<u32>,
    chunk: CeChunk,
    activations: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    let (batch, seq) = batch_dims(g, spec, ids, rope)?;
    let rows = batch * seq;
    let flat_ok = targets.shape() == [rows] || targets.shape() == [batch, seq];
    if !flat_ok {
        return Err(OjasError::Shape {
            op: "forward_loss",
            detail: format!("targets {:?} for ids [{batch}, {seq}]", targets.shape()),
        });
    }
    let targets = targets.reshape(&[rows])?;
    let h = hidden(g, spec, params, lora, ids, rope, activations)?;
    let h = g.reshape(&h, &[rows, spec.n_embd])?;
    g.lin_ce(&h, params.head(), &targets, ignore, chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_cpu::CpuBackend;

    #[test]
    fn rope_new_on_matches_rope_new_bit_for_bit() {
        let spec = ModelSpec::tiny();
        let backend = CpuBackend::new(Budget::new(1 << 24));
        let host = Rope::rows(&spec, 3, 17, backend.budget()).unwrap();
        let direct = Rope::rows_on(&spec, 3, 17, &backend).unwrap();
        assert_eq!(
            direct
                .cos
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            host.cos
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            direct
                .sin
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            host.sin
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}
