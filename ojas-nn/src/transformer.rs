//! Composable dense Transformer modules executing over [`Executor`].
//!
//! All modules implement [`Module`] (or provide token-id entry points) once so
//! training ([`ojas_autograd::Tape`]) and inference ([`crate::Eval`]) share one
//! code path and produce bit-identical outputs under `Numerics::Exact` CPU.
//! Every parameter and RoPE cache tensor is charged to an explicit [`Budget`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ojas_core::step::AdapterMode;
use ojas_core::{rope_tables_1d, BackendCore, Budget, DType, OjasError, RopeScaling, Tensor};

use crate::exec::Executor;
use crate::layers::{BoundLinear, Embedding, Linear, RmsNorm};
use crate::module::Module;
use crate::param::{ParamStore, Parameter};

const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// Activation checkpointing policy for [`DenseCausalLm::forward_hidden_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActivationCheckpoint {
    /// Retain every intermediate activation during forward (no recomputation).
    #[default]
    Off,
    /// Wrap each [`TransformerBlock`] in [`Executor::checkpoint`], dropping
    /// block-internal activations during forward and recomputing them during backward.
    Blocks,
}

/// Rotary positional embedding (`RoPE`) table and applicator.
///
/// Precomputes deterministic `f64`-evaluated `cos` and `sin` tables of shape
/// `[max_seq_len, head_dim]` (`DType::F32`) charged to [`Budget`], using the
/// half-split layout (`cat(freqs, freqs)`) expected by [`Executor::rope`] and
/// Hugging Face Llama / Qwen2 / Mistral models.
///
/// Cloning `RotaryEmbedding` clones only the underlying [`Tensor`] handles
/// (`Arc` refcount bump), so all layers in a Transformer share one table with
/// zero duplicated memory.
#[derive(Clone, Debug)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    head_dim: usize,
    max_seq_len: usize,
    rope_theta: f64,
    rope_scaling: RopeScaling,
}

impl RotaryEmbedding {
    /// Build deterministic `cos` and `sin` tables for positions `0..max_seq_len`.
    ///
    /// Angles are computed in `f64` as `pos * rope_theta^(-2i / head_dim)` and
    /// rounded once to `f32`, then duplicated across both halves of `head_dim`.
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        rope_theta: f64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::new_with_scaling(
            head_dim,
            max_seq_len,
            rope_theta,
            RopeScaling::Default,
            budget,
        )
    }

    /// Build deterministic `cos` and `sin` tables for positions `0..max_seq_len`
    /// under the specified [`RopeScaling`] mode.
    pub fn new_with_scaling(
        head_dim: usize,
        max_seq_len: usize,
        rope_theta: f64,
        rope_scaling: RopeScaling,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "RotaryEmbedding::new";
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("head_dim ({head_dim}) must be > 0 and even"),
            });
        }
        if max_seq_len == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "max_seq_len must be > 0".to_string(),
            });
        }
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rope_theta ({rope_theta}) must be finite and > 0"),
            });
        }
        rope_scaling.validate(OP)?;
        let n = max_seq_len
            .checked_mul(head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!("RoPE table size {max_seq_len} * {head_dim} overflows usize"),
            })?;

        if rope_scaling != RopeScaling::Default {
            let max_u32 = u32::try_from(max_seq_len).map_err(|_| OjasError::OutOfRange {
                op: OP,
                detail: format!("max_seq_len ({max_seq_len}) exceeds u32::MAX"),
            })?;
            let positions: Vec<u32> = (0..max_u32).collect();
            let (cos_t, sin_t) =
                rope_tables_1d(&positions, head_dim, rope_theta, rope_scaling, budget)?;
            return Ok(Self {
                cos: cos_t,
                sin: sin_t,
                head_dim,
                max_seq_len,
                rope_theta,
                rope_scaling,
            });
        }

        let mut cos_t = Tensor::zeros(&[max_seq_len, head_dim], DType::F32, budget)?;
        let mut sin_t = Tensor::zeros(&[max_seq_len, head_dim], DType::F32, budget)?;
        let half = head_dim / 2;
        {
            let cos = cos_t.f32_slice_mut()?;
            let sin = sin_t.f32_slice_mut()?;
            debug_assert_eq!(cos.len(), n);
            for row in 0..max_seq_len {
                let pos = row as f64;
                let base = row * head_dim;
                for i in 0..half {
                    let inv = rope_theta.powf(-((2 * i) as f64) / head_dim as f64);
                    let (s, c) = (pos * inv).sin_cos();
                    let cf = c as f32;
                    let sf = s as f32;
                    cos[base + i] = cf;
                    cos[base + half + i] = cf;
                    sin[base + i] = sf;
                    sin[base + half + i] = sf;
                }
            }
        }
        Ok(Self {
            cos: cos_t,
            sin: sin_t,
            head_dim,
            max_seq_len,
            rope_theta,
            rope_scaling,
        })
    }

    /// RoPE scaling configuration used to build this table.
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    /// Head dimension (`D`) of this rotary table.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Maximum cached sequence length.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Base frequency (`rope_theta`) used to build this table.
    pub fn rope_theta(&self) -> f64 {
        self.rope_theta
    }

    /// Full cached `cos` table of shape `[max_seq_len, head_dim]`.
    pub fn cos(&self) -> &Tensor {
        &self.cos
    }

    /// Full cached `sin` table of shape `[max_seq_len, head_dim]`.
    pub fn sin(&self) -> &Tensor {
        &self.sin
    }

    /// Return `(cos, sin)` tables of shape `[seq_len, head_dim]` for positions
    /// `offset..offset + seq_len`.
    ///
    /// When `offset == 0 && seq_len == self.max_seq_len`, returns zero-copy
    /// clones of the cached tables. Otherwise allocates sliced tables charged
    /// to `budget`.
    pub fn cos_sin_slice(
        &self,
        offset: usize,
        seq_len: usize,
        budget: &Budget,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "RotaryEmbedding::cos_sin_slice";
        if seq_len == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "seq_len must be > 0".to_string(),
            });
        }
        let end_pos = offset
            .checked_add(seq_len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!("position range {offset} + {seq_len} overflows usize"),
            })?;
        if end_pos > self.max_seq_len {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "position range {offset}..{end_pos} exceeds max_seq_len {}",
                    self.max_seq_len
                ),
            });
        }
        if offset == 0 && seq_len == self.max_seq_len {
            return Ok((self.cos.clone(), self.sin.clone()));
        }
        let start = offset
            .checked_mul(self.head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "slice start offset overflows usize".to_string(),
            })?;
        let end = end_pos
            .checked_mul(self.head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "slice end offset overflows usize".to_string(),
            })?;
        let cos = Tensor::from_f32(
            &self.cos.f32_slice()?[start..end],
            &[seq_len, self.head_dim],
            budget,
        )?;
        let sin = Tensor::from_f32(
            &self.sin.f32_slice()?[start..end],
            &[seq_len, self.head_dim],
            budget,
        )?;
        Ok((cos, sin))
    }

    /// Return `(cos, sin)` tables of shape `[T_total, head_dim]` for a packed
    /// multi-sequence batch whose segment boundaries are `cu_seqlens`
    /// (`[0, s1, s2, ..., T_total]`).
    ///
    /// Each segment `cu_seqlens[i]..cu_seqlens[i + 1]` receives independent
    /// RoPE positions `0..(cu_seqlens[i + 1] - cu_seqlens[i])`, guaranteeing
    /// strict positional isolation across packed boundaries.
    pub fn cos_sin_packed(
        &self,
        cu_seqlens: &[u32],
        budget: &Budget,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "RotaryEmbedding::cos_sin_packed";
        validate_cu_seqlens(OP, cu_seqlens, None)?;
        let total_len = *cu_seqlens.last().unwrap() as usize;
        let max_seg = cu_seqlens
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        if max_seg > self.max_seq_len {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "packed segment length ({max_seg}) exceeds max_seq_len ({})",
                    self.max_seq_len
                ),
            });
        }
        if cu_seqlens.len() == 2 {
            return self.cos_sin_slice(0, total_len, budget);
        }
        let n = total_len
            .checked_mul(self.head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "packed RoPE size {total_len} * {} overflows usize",
                    self.head_dim
                ),
            })?;
        let src_cos = self.cos.f32_slice()?;
        let src_sin = self.sin.f32_slice()?;
        let mut cos_vals = Vec::with_capacity(n);
        let mut sin_vals = Vec::with_capacity(n);
        for w in cu_seqlens.windows(2) {
            let seg_len = (w[1] - w[0]) as usize;
            let end = seg_len * self.head_dim;
            cos_vals.extend_from_slice(&src_cos[..end]);
            sin_vals.extend_from_slice(&src_sin[..end]);
        }
        let cos = Tensor::from_f32(&cos_vals, &[total_len, self.head_dim], budget)?;
        let sin = Tensor::from_f32(&sin_vals, &[total_len, self.head_dim], budget)?;
        Ok((cos, sin))
    }

    /// Apply RoPE to `x` of shape `[B, T, H, D]` starting at position `offset`.
    pub fn apply<E: Executor>(
        &self,
        exec: &mut E,
        x: &E::Value,
        offset: usize,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "RotaryEmbedding::apply";
        let shape = exec.shape_of(x)?;
        let &[_, seq_len, _, dim] = shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-4 [B, T, H, D] input, got {shape:?}"),
            });
        };
        if dim != self.head_dim {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "input head_dim ({dim}) does not match RotaryEmbedding head_dim ({})",
                    self.head_dim
                ),
            });
        }
        let (cos, sin) = self.cos_sin_slice(offset, seq_len, exec.backend().budget())?;
        exec.rope(x, &cos, &sin)
    }

    /// Apply RoPE to query `q` (`[B, T, H, D]`) and key `k` (`[B, T, Hkv, D]`)
    /// sharing one sliced `(cos, sin)` pair for positions `offset..offset + T`.
    pub fn apply_qk<E: Executor>(
        &self,
        exec: &mut E,
        q: &E::Value,
        k: &E::Value,
        offset: usize,
    ) -> Result<(E::Value, E::Value), OjasError> {
        const OP: &str = "RotaryEmbedding::apply_qk";
        let q_shape = exec.shape_of(q)?;
        let k_shape = exec.shape_of(k)?;
        let &[qb, qt, _, qd] = q_shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-4 [B, T, H, D] query, got {q_shape:?}"),
            });
        };
        let &[kb, kt, _, kd] = k_shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-4 [B, T, Hkv, D] key, got {k_shape:?}"),
            });
        };
        if qb != kb || qt != kt || qd != self.head_dim || kd != self.head_dim {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "query {q_shape:?} and key {k_shape:?} incompatible with head_dim {}",
                    self.head_dim
                ),
            });
        }
        let (cos, sin) = self.cos_sin_slice(offset, qt, exec.backend().budget())?;
        let q_rot = exec.rope(q, &cos, &sin)?;
        let k_rot = exec.rope(k, &cos, &sin)?;
        Ok((q_rot, k_rot))
    }
}

impl Module for RotaryEmbedding {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        self.apply(exec, &input, 0)
    }
}

/// Grouped-query causal self-attention (`GQA` / `MHA` / `MQA`) with optional
/// per-head QK-Norm, RoPE, and optional sliding-window attention.
///
/// Registers parameters under Hugging Face naming:
/// - `{prefix}.q_proj.weight` (and `.bias` when `qkv_bias` is `true`)
/// - `{prefix}.k_proj.weight` (and `.bias` when `qkv_bias` is `true`)
/// - `{prefix}.v_proj.weight` (and `.bias` when `qkv_bias` is `true`)
/// - `{prefix}.o_proj.weight` (and `.bias` when `o_bias` is `true`)
/// - `{prefix}.q_norm.weight` and `{prefix}.k_norm.weight` (when QK-Norm is enabled)
#[derive(Clone, Debug)]
pub struct GroupedQueryAttention {
    /// Query projection (`hidden_size -> num_heads * head_dim`).
    pub q_proj: Linear,
    /// Key projection (`hidden_size -> num_kv_heads * head_dim`).
    pub k_proj: Linear,
    /// Value projection (`hidden_size -> num_kv_heads * head_dim`).
    pub v_proj: Linear,
    /// Output projection (`num_heads * head_dim -> hidden_size`).
    pub o_proj: Linear,
    /// Optional per-head RMS normalization applied to Q before RoPE (`Qwen3`).
    pub q_norm: Option<RmsNorm>,
    /// Optional per-head RMS normalization applied to K before RoPE (`Qwen3`).
    pub k_norm: Option<RmsNorm>,
    /// Rotary positional embedding applied to Q and K.
    pub rope: RotaryEmbedding,
    /// Optional causal sliding window size (must be `>= 1` when `Some`).
    pub window: Option<usize>,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl GroupedQueryAttention {
    /// Construct a `GroupedQueryAttention` module registered in `store` under
    /// `prefix`, charging all parameter allocations to `budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prefix: &str,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        qkv_bias: bool,
        o_bias: bool,
        window: Option<usize>,
        rope: RotaryEmbedding,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_qk_norm(
            prefix,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            qkv_bias,
            o_bias,
            None,
            window,
            rope,
            seed,
            budget,
            store,
        )
    }

    /// Construct a `GroupedQueryAttention` module with optional per-head
    /// QK-Norm (`qk_norm_eps: Some(eps)` registers `{prefix}.q_norm.weight` and
    /// `{prefix}.k_norm.weight` of shape `[head_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_qk_norm(
        prefix: &str,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        qkv_bias: bool,
        o_bias: bool,
        qk_norm_eps: Option<f32>,
        window: Option<usize>,
        rope: RotaryEmbedding,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        const OP: &str = "GroupedQueryAttention::new";
        if hidden_size == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "hidden_size ({hidden_size}), num_heads ({num_heads}), num_kv_heads ({num_kv_heads}), and head_dim ({head_dim}) must be > 0"
                ),
            });
        }
        if !head_dim.is_multiple_of(2) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("head_dim ({head_dim}) must be even for RoPE"),
            });
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
                ),
            });
        }
        if window == Some(0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: "sliding window must be >= 1 when specified".to_string(),
            });
        }
        if rope.head_dim() != head_dim {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "rope.head_dim() ({}) does not match head_dim ({head_dim})",
                    rope.head_dim()
                ),
            });
        }
        let q_dim = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!("num_heads * head_dim ({num_heads} * {head_dim}) overflows usize"),
            })?;
        let kv_dim = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "num_kv_heads * head_dim ({num_kv_heads} * {head_dim}) overflows usize"
                ),
            })?;

        let q_proj = Linear::new(
            &format!("{prefix}.q_proj"),
            hidden_size,
            q_dim,
            qkv_bias,
            seed,
            budget,
            store,
        )?;
        let k_proj = Linear::new(
            &format!("{prefix}.k_proj"),
            hidden_size,
            kv_dim,
            qkv_bias,
            seed,
            budget,
            store,
        )?;
        let v_proj = Linear::new(
            &format!("{prefix}.v_proj"),
            hidden_size,
            kv_dim,
            qkv_bias,
            seed,
            budget,
            store,
        )?;
        let o_proj = Linear::new(
            &format!("{prefix}.o_proj"),
            q_dim,
            hidden_size,
            o_bias,
            seed,
            budget,
            store,
        )?;

        let (q_norm, k_norm) = match qk_norm_eps {
            Some(eps) => {
                if !(eps.is_finite() && eps > 0.0) {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("qk_norm_eps ({eps}) must be finite and > 0"),
                    });
                }
                (
                    Some(RmsNorm::new(
                        &format!("{prefix}.q_norm"),
                        head_dim,
                        eps,
                        budget,
                        store,
                    )?),
                    Some(RmsNorm::new(
                        &format!("{prefix}.k_norm"),
                        head_dim,
                        eps,
                        budget,
                        store,
                    )?),
                )
            }
            None => (None, None),
        };

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            rope,
            window,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Model hidden width (`hidden_size`).
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Number of query attention heads (`num_heads`).
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Number of key/value attention heads (`num_kv_heads`).
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Per-head dimension (`head_dim`).
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Construct a `GroupedQueryAttention` directly from pre-built sublayers
    /// (used by checkpoint loaders to avoid allocating throwaway weights).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        rope: RotaryEmbedding,
        window: Option<usize>,
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            rope,
            window,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
        }
    }

    /// Bind all attention parameters onto `exec` before entering a checkpointed segment.
    pub(crate) fn bind<E: Executor>(
        &self,
        exec: &mut E,
    ) -> Result<BoundGroupedQueryAttention<E::Value>, OjasError> {
        Ok(BoundGroupedQueryAttention {
            q_proj: self.q_proj.bind(exec)?,
            k_proj: self.k_proj.bind(exec)?,
            v_proj: self.v_proj.bind(exec)?,
            o_proj: self.o_proj.bind(exec)?,
            q_norm: self.q_norm.as_ref().map(|n| n.bind(exec)).transpose()?,
            k_norm: self.k_norm.as_ref().map(|n| n.bind(exec)).transpose()?,
        })
    }

    /// Execute grouped-query causal self-attention using pre-bound parameters,
    /// pre-sliced `(cos, sin)` RoPE tables, and optional packed `cu_seqlens`.
    pub(crate) fn forward_bound<E: Executor>(
        &self,
        exec: &mut E,
        bound: &BoundGroupedQueryAttention<E::Value>,
        input: E::Value,
        cos: &Tensor,
        sin: &Tensor,
        cu_seqlens: Option<&[u32]>,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "GroupedQueryAttention::forward";
        let shape = exec.shape_of(&input)?;
        let &[batch, seq_len, hidden] = shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-3 [B, T, hidden_size] input, got {shape:?}"),
            });
        };
        if hidden != self.hidden_size {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "input last dim ({hidden}) does not match hidden_size ({})",
                    self.hidden_size
                ),
            });
        }

        let q = Linear::forward_bound(exec, &bound.q_proj, input.clone())?;
        let k = Linear::forward_bound(exec, &bound.k_proj, input.clone())?;
        let v = Linear::forward_bound(exec, &bound.v_proj, input)?;

        let q = exec.reshape(&q, &[batch, seq_len, self.num_heads, self.head_dim])?;
        let k = exec.reshape(&k, &[batch, seq_len, self.num_kv_heads, self.head_dim])?;
        let v = exec.reshape(&v, &[batch, seq_len, self.num_kv_heads, self.head_dim])?;

        let q = match (&self.q_norm, &bound.q_norm) {
            (Some(norm), Some(w)) => norm.forward_bound(exec, w, q)?,
            _ => q,
        };
        let k = match (&self.k_norm, &bound.k_norm) {
            (Some(norm), Some(w)) => norm.forward_bound(exec, w, k)?,
            _ => k,
        };

        let q = exec.rope(&q, cos, sin)?;
        let k = exec.rope(&k, cos, sin)?;

        let q = exec.permute(&q, &SWAP_TIME_HEADS)?;
        let k = exec.permute(&k, &SWAP_TIME_HEADS)?;
        let v = exec.permute(&v, &SWAP_TIME_HEADS)?;

        let attn = match cu_seqlens {
            Some(cu) => exec.attention_packed(&q, &k, &v, true, self.window, None, cu.to_vec())?,
            None => exec.causal_sdpa(&q, &k, &v, self.window)?,
        };
        let attn = exec.permute(&attn, &SWAP_TIME_HEADS)?;
        let attn = exec.reshape(&attn, &[batch, seq_len, self.num_heads * self.head_dim])?;
        Linear::forward_bound(exec, &bound.o_proj, attn)
    }

    /// Execute grouped-query causal self-attention with an explicit RoPE
    /// position `offset` on rank-3 `[B, T, hidden_size]` input.
    pub fn forward_with_offset<E: Executor>(
        &self,
        exec: &mut E,
        input: E::Value,
        offset: usize,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "GroupedQueryAttention::forward";
        let shape = exec.shape_of(&input)?;
        let &[_, seq_len, _] = shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-3 [B, T, hidden_size] input, got {shape:?}"),
            });
        };
        let (cos, sin) = self
            .rope
            .cos_sin_slice(offset, seq_len, exec.backend().budget())?;
        let bound = self.bind(exec)?;
        self.forward_bound(exec, &bound, input, &cos, &sin, None)
    }
}

pub(crate) struct BoundGroupedQueryAttention<V> {
    q_proj: BoundLinear<V>,
    k_proj: BoundLinear<V>,
    v_proj: BoundLinear<V>,
    o_proj: BoundLinear<V>,
    q_norm: Option<V>,
    k_norm: Option<V>,
}

impl Module for GroupedQueryAttention {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        self.forward_with_offset(exec, input, 0)
    }
}

/// SwiGLU feed-forward network: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
///
/// Registers parameters under Hugging Face naming:
/// - `{prefix}.gate_proj.weight` (and `.bias` if `use_bias`)
/// - `{prefix}.up_proj.weight` (and `.bias` if `use_bias`)
/// - `{prefix}.down_proj.weight` (and `.bias` if `use_bias`)
#[derive(Clone, Debug)]
pub struct SwiGluMlp {
    /// Gate projection (`hidden_size -> intermediate_size`).
    pub gate_proj: Linear,
    /// Up projection (`hidden_size -> intermediate_size`).
    pub up_proj: Linear,
    /// Down projection (`intermediate_size -> hidden_size`).
    pub down_proj: Linear,
}

impl SwiGluMlp {
    /// Construct a `SwiGluMlp` registered in `store` under `prefix`, charging
    /// all parameter allocations to `budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prefix: &str,
        hidden_size: usize,
        intermediate_size: usize,
        use_bias: bool,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        const OP: &str = "SwiGluMlp::new";
        if hidden_size == 0 || intermediate_size == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "hidden_size ({hidden_size}) and intermediate_size ({intermediate_size}) must be > 0"
                ),
            });
        }
        let gate_proj = Linear::new(
            &format!("{prefix}.gate_proj"),
            hidden_size,
            intermediate_size,
            use_bias,
            seed,
            budget,
            store,
        )?;
        let up_proj = Linear::new(
            &format!("{prefix}.up_proj"),
            hidden_size,
            intermediate_size,
            use_bias,
            seed,
            budget,
            store,
        )?;
        let down_proj = Linear::new(
            &format!("{prefix}.down_proj"),
            intermediate_size,
            hidden_size,
            use_bias,
            seed,
            budget,
            store,
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

pub(crate) struct BoundSwiGluMlp<V> {
    gate_proj: BoundLinear<V>,
    up_proj: BoundLinear<V>,
    down_proj: BoundLinear<V>,
}

impl SwiGluMlp {
    pub(crate) fn bind<E: Executor>(
        &self,
        exec: &mut E,
    ) -> Result<BoundSwiGluMlp<E::Value>, OjasError> {
        Ok(BoundSwiGluMlp {
            gate_proj: self.gate_proj.bind(exec)?,
            up_proj: self.up_proj.bind(exec)?,
            down_proj: self.down_proj.bind(exec)?,
        })
    }

    pub(crate) fn forward_bound<E: Executor>(
        exec: &mut E,
        bound: &BoundSwiGluMlp<E::Value>,
        input: E::Value,
    ) -> Result<E::Value, OjasError> {
        let gate = Linear::forward_bound(exec, &bound.gate_proj, input.clone())?;
        let up = Linear::forward_bound(exec, &bound.up_proj, input)?;
        let hidden = exec.swiglu(&gate, &up)?;
        Linear::forward_bound(exec, &bound.down_proj, hidden)
    }
}

impl Module for SwiGluMlp {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let bound = self.bind(exec)?;
        Self::forward_bound(exec, &bound, input)
    }
}

/// Pre-norm dense Transformer decoder block.
///
/// Computes:
/// 1. `h = x + self_attn(input_layernorm(x))`
/// 2. `y = h + mlp(post_attention_layernorm(h))`
///
/// Registers parameters under Hugging Face naming (`{prefix}.input_layernorm`,
/// `{prefix}.self_attn`, `{prefix}.post_attention_layernorm`, `{prefix}.mlp`).
#[derive(Clone, Debug)]
pub struct TransformerBlock {
    /// Pre-attention RMS normalization (`{prefix}.input_layernorm`).
    pub input_layernorm: RmsNorm,
    /// Grouped-query causal self-attention (`{prefix}.self_attn`).
    pub self_attn: GroupedQueryAttention,
    /// Post-attention RMS normalization (`{prefix}.post_attention_layernorm`).
    pub post_attention_layernorm: RmsNorm,
    /// SwiGLU feed-forward network (`{prefix}.mlp`).
    pub mlp: SwiGluMlp,
}

impl TransformerBlock {
    /// Construct a `TransformerBlock` registered in `store` under `prefix`,
    /// charging all parameter allocations to `budget`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prefix: &str,
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        qkv_bias: bool,
        o_bias: bool,
        mlp_bias: bool,
        window: Option<usize>,
        rope: RotaryEmbedding,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_qk_norm(
            prefix,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            qkv_bias,
            o_bias,
            mlp_bias,
            false,
            window,
            rope,
            seed,
            budget,
            store,
        )
    }

    /// Construct a `TransformerBlock` with optional per-head QK-Norm in its
    /// [`GroupedQueryAttention`] sublayer.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_qk_norm(
        prefix: &str,
        hidden_size: usize,
        intermediate_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        qkv_bias: bool,
        o_bias: bool,
        mlp_bias: bool,
        qk_norm: bool,
        window: Option<usize>,
        rope: RotaryEmbedding,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TransformerBlock::new";
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rms_norm_eps ({rms_norm_eps}) must be finite and > 0"),
            });
        }
        let input_layernorm = RmsNorm::new(
            &format!("{prefix}.input_layernorm"),
            hidden_size,
            rms_norm_eps,
            budget,
            store,
        )?;
        let self_attn = GroupedQueryAttention::new_with_qk_norm(
            &format!("{prefix}.self_attn"),
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            qkv_bias,
            o_bias,
            qk_norm.then_some(rms_norm_eps),
            window,
            rope,
            seed,
            budget,
            store,
        )?;
        let post_attention_layernorm = RmsNorm::new(
            &format!("{prefix}.post_attention_layernorm"),
            hidden_size,
            rms_norm_eps,
            budget,
            store,
        )?;
        let mlp = SwiGluMlp::new(
            &format!("{prefix}.mlp"),
            hidden_size,
            intermediate_size,
            mlp_bias,
            seed,
            budget,
            store,
        )?;
        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    /// Bind all parameters of this Transformer block onto `exec` before entering
    /// an [`Executor::checkpoint`] closure.
    pub(crate) fn bind<E: Executor>(
        &self,
        exec: &mut E,
    ) -> Result<BoundTransformerBlock<E::Value>, OjasError> {
        Ok(BoundTransformerBlock {
            input_layernorm: self.input_layernorm.bind(exec)?,
            self_attn: self.self_attn.bind(exec)?,
            post_attention_layernorm: self.post_attention_layernorm.bind(exec)?,
            mlp: self.mlp.bind(exec)?,
        })
    }

    /// Run this Transformer block using pre-bound parameters, pre-sliced RoPE
    /// `(cos, sin)` tables, and optional packed `cu_seqlens`.
    pub(crate) fn forward_bound<E: Executor>(
        &self,
        exec: &mut E,
        bound: &BoundTransformerBlock<E::Value>,
        input: E::Value,
        cos: &Tensor,
        sin: &Tensor,
        cu_seqlens: Option<&[u32]>,
    ) -> Result<E::Value, OjasError> {
        let normed =
            self.input_layernorm
                .forward_bound(exec, &bound.input_layernorm, input.clone())?;
        let attn =
            self.self_attn
                .forward_bound(exec, &bound.self_attn, normed, cos, sin, cu_seqlens)?;
        let h = exec.add(&input, &attn)?;
        let normed2 = self.post_attention_layernorm.forward_bound(
            exec,
            &bound.post_attention_layernorm,
            h.clone(),
        )?;
        let mlp_out = SwiGluMlp::forward_bound(exec, &bound.mlp, normed2)?;
        exec.add(&h, &mlp_out)
    }

    /// Run this Transformer block with an explicit RoPE position `offset`.
    pub fn forward_with_offset<E: Executor>(
        &self,
        exec: &mut E,
        input: E::Value,
        offset: usize,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "TransformerBlock::forward_with_offset";
        let shape = exec.shape_of(&input)?;
        let &[_, seq_len, _] = shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected rank-3 [B, T, hidden_size] input, got {shape:?}"),
            });
        };
        let (cos, sin) =
            self.self_attn
                .rope
                .cos_sin_slice(offset, seq_len, exec.backend().budget())?;
        let bound = self.bind(exec)?;
        self.forward_bound(exec, &bound, input, &cos, &sin, None)
    }
}

pub(crate) struct BoundTransformerBlock<V> {
    input_layernorm: V,
    self_attn: BoundGroupedQueryAttention<V>,
    post_attention_layernorm: V,
    mlp: BoundSwiGluMlp<V>,
}

impl Module for TransformerBlock {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        self.forward_with_offset(exec, input, 0)
    }
}

/// Supported standard dense causal language model topologies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenseArchitecture {
    /// Meta Llama (`model_type = "llama"`).
    Llama,
    /// Alibaba Qwen2 (`model_type = "qwen2"`).
    Qwen2,
    /// Alibaba Qwen3 dense (`model_type = "qwen3"`).
    Qwen3,
    /// Mistral AI (`model_type = "mistral"`).
    Mistral,
}

impl DenseArchitecture {
    /// Canonical Hugging Face `model_type` string for this architecture.
    pub fn model_type(self) -> &'static str {
        match self {
            DenseArchitecture::Llama => "llama",
            DenseArchitecture::Qwen2 => "qwen2",
            DenseArchitecture::Qwen3 => "qwen3",
            DenseArchitecture::Mistral => "mistral",
        }
    }
}

/// Configuration for [`DenseCausalLm`] supporting Llama, Qwen2, Qwen3, and Mistral.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseCausalLmConfig {
    /// Model family (`llama`, `qwen2`, `qwen3`, or `mistral`).
    pub architecture: DenseArchitecture,
    /// Vocabulary size (`vocab_size`).
    pub vocab_size: usize,
    /// Residual stream width (`hidden_size`).
    pub hidden_size: usize,
    /// SwiGLU intermediate width (`intermediate_size`).
    pub intermediate_size: usize,
    /// Number of stacked [`TransformerBlock`] layers (`num_hidden_layers`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`num_attention_heads`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`num_key_value_heads`).
    pub num_key_value_heads: usize,
    /// Per-head attention width (`head_dim`).
    pub head_dim: usize,
    /// Maximum sequence length cached in [`RotaryEmbedding`] (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (`rms_norm_eps`).
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// RoPE frequency/position scaling configuration (`rope_scaling`).
    pub rope_scaling: RopeScaling,
    /// Optional causal sliding window (`sliding_window`).
    pub sliding_window: Option<usize>,
    /// Whether Q, K, and V linear projections include additive bias terms.
    pub attention_bias: bool,
    /// Whether the attention output projection (`o_proj`) includes an additive bias term.
    pub attention_output_bias: bool,
    /// Whether SwiGLU MLP projections include additive bias terms.
    pub mlp_bias: bool,
    /// Whether `lm_head` shares `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Whether per-head QK-Norm (`q_norm` and `k_norm`) is applied before RoPE (`Qwen3`).
    pub qk_norm: bool,
}

impl DenseCausalLmConfig {
    /// Construct a standard Llama configuration (`attention_bias = false`,
    /// `sliding_window = None`, `rms_norm_eps = 1e-6`, `rope_theta = 10_000.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn llama(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        max_position_embeddings: usize,
        tie_word_embeddings: bool,
    ) -> Result<Self, OjasError> {
        let head_dim = checked_default_head_dim(
            "DenseCausalLmConfig::llama",
            hidden_size,
            num_attention_heads,
        )?;
        let cfg = Self {
            architecture: DenseArchitecture::Llama,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::Default,
            sliding_window: None,
            attention_bias: false,
            attention_output_bias: false,
            mlp_bias: false,
            tie_word_embeddings,
            qk_norm: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a standard Qwen2 configuration (`attention_bias = true` on
    /// QKV, `attention_output_bias = false`, `rms_norm_eps = 1e-6`,
    /// `rope_theta = 1_000_000.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen2(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        max_position_embeddings: usize,
        tie_word_embeddings: bool,
    ) -> Result<Self, OjasError> {
        let head_dim = checked_default_head_dim(
            "DenseCausalLmConfig::qwen2",
            hidden_size,
            num_attention_heads,
        )?;
        let cfg = Self {
            architecture: DenseArchitecture::Qwen2,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::Default,
            sliding_window: None,
            attention_bias: true,
            attention_output_bias: false,
            mlp_bias: false,
            tie_word_embeddings,
            qk_norm: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a standard Qwen3 dense configuration (`attention_bias = false`,
    /// `attention_output_bias = false`, `qk_norm = true`, `rms_norm_eps = 1e-6`,
    /// `rope_theta = 1_000_000.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen3(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        max_position_embeddings: usize,
        tie_word_embeddings: bool,
    ) -> Result<Self, OjasError> {
        let cfg = Self {
            architecture: DenseArchitecture::Qwen3,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::Default,
            sliding_window: None,
            attention_bias: false,
            attention_output_bias: false,
            mlp_bias: false,
            tie_word_embeddings,
            qk_norm: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a standard Mistral configuration (`attention_bias = false`,
    /// optional `sliding_window`, `rms_norm_eps = 1e-5`, `rope_theta = 10_000.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn mistral(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        max_position_embeddings: usize,
        sliding_window: Option<usize>,
        tie_word_embeddings: bool,
    ) -> Result<Self, OjasError> {
        let head_dim = checked_default_head_dim(
            "DenseCausalLmConfig::mistral",
            hidden_size,
            num_attention_heads,
        )?;
        let cfg = Self {
            architecture: DenseArchitecture::Mistral,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::Default,
            sliding_window,
            attention_bias: false,
            attention_output_bias: false,
            mlp_bias: false,
            tie_word_embeddings,
            qk_norm: false,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all dimensions, head groupings, RoPE settings, and norms.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "DenseCausalLmConfig::validate";
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.max_position_embeddings == 0
        {
            return Err(OjasError::Shape {
                op: OP,
                detail: "all model dimensions, layer/head counts, and max_position_embeddings must be > 0"
                    .to_string(),
            });
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("head_dim ({}) must be even for RoPE", self.head_dim),
            });
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .is_none()
            || self
                .num_key_value_heads
                .checked_mul(self.head_dim)
                .is_none()
            || self
                .max_position_embeddings
                .checked_mul(self.head_dim)
                .is_none()
        {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "attention or RoPE dimensions overflow usize".to_string(),
            });
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "rms_norm_eps ({}) must be finite and > 0",
                    self.rms_norm_eps
                ),
            });
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("rope_theta ({}) must be finite and > 0", self.rope_theta),
            });
        }
        self.rope_scaling.validate(OP)?;
        if self.sliding_window == Some(0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: "sliding_window must be >= 1 when specified".to_string(),
            });
        }
        Ok(())
    }
}

fn checked_default_head_dim(
    op: &'static str,
    hidden_size: usize,
    num_attention_heads: usize,
) -> Result<usize, OjasError> {
    if hidden_size == 0
        || num_attention_heads == 0
        || !hidden_size.is_multiple_of(num_attention_heads)
    {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "hidden_size ({hidden_size}) must be a positive multiple of num_attention_heads ({num_attention_heads})"
            ),
        });
    }
    Ok(hidden_size / num_attention_heads)
}

/// Which linear projections in each [`TransformerBlock`] receive LoRA adapters
/// when [`DenseCausalLm::attach_lora`] is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseLoraTargets {
    /// Query projection (`self_attn.q_proj`).
    pub q_proj: bool,
    /// Key projection (`self_attn.k_proj`).
    pub k_proj: bool,
    /// Value projection (`self_attn.v_proj`).
    pub v_proj: bool,
    /// Output projection (`self_attn.o_proj`).
    pub o_proj: bool,
    /// SwiGLU gate projection (`mlp.gate_proj`).
    pub gate_proj: bool,
    /// SwiGLU up projection (`mlp.up_proj`).
    pub up_proj: bool,
    /// SwiGLU down projection (`mlp.down_proj`).
    pub down_proj: bool,
}

impl DenseLoraTargets {
    /// Target all seven attention and MLP projections in every layer.
    pub const fn all() -> Self {
        Self {
            q_proj: true,
            k_proj: true,
            v_proj: true,
            o_proj: true,
            gate_proj: true,
            up_proj: true,
            down_proj: true,
        }
    }

    /// Target only the four attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
    pub const fn attention_only() -> Self {
        Self {
            q_proj: true,
            k_proj: true,
            v_proj: true,
            o_proj: true,
            gate_proj: false,
            up_proj: false,
            down_proj: false,
        }
    }

    /// Returns `true` if at least one projection is selected.
    pub const fn any_enabled(self) -> bool {
        self.q_proj
            || self.k_proj
            || self.v_proj
            || self.o_proj
            || self.gate_proj
            || self.up_proj
            || self.down_proj
    }
}

impl Default for DenseLoraTargets {
    fn default() -> Self {
        Self::all()
    }
}

/// Configuration for attaching LoRA adapters to a [`DenseCausalLm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseLoraConfig {
    /// Adapter rank (`>= 1`).
    pub rank: usize,
    /// Adapter scaling numerator (`alpha > 0`, effective scale `alpha / rank`).
    pub alpha: f32,
    /// Which linear projections receive adapters.
    pub targets: DenseLoraTargets,
    /// Deterministic seed for LoRA `A` weight initialization.
    pub seed: u64,
}

impl DenseLoraConfig {
    /// Create a LoRA configuration targeting all seven attention and MLP projections.
    pub const fn new(rank: usize, alpha: f32, seed: u64) -> Self {
        Self {
            rank,
            alpha,
            targets: DenseLoraTargets::all(),
            seed,
        }
    }

    /// Validate rank, alpha, and target selection.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "DenseLoraConfig::validate";
        if self.rank == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "LoRA rank must be > 0".to_string(),
            });
        }
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("LoRA alpha ({}) must be finite and > 0", self.alpha),
            });
        }
        if !self.targets.any_enabled() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "at least one LoRA target projection must be enabled".to_string(),
            });
        }
        Ok(())
    }
}

/// Standard dense causal Transformer language model (Llama, Qwen2, Mistral).
///
/// Registers parameters in [`ParamStore`] using canonical Hugging Face names:
/// - `model.embed_tokens.weight`
/// - `model.layers.{i}.input_layernorm.weight`
/// - `model.layers.{i}.self_attn.{q,k,v,o}_proj.{weight,bias}`
/// - `model.layers.{i}.post_attention_layernorm.weight`
/// - `model.layers.{i}.mlp.{gate,up,down}_proj.{weight,bias}`
/// - `model.norm.weight`
/// - `lm_head.weight` (only when `config.tie_word_embeddings` is `false`)
///
/// Call [`Self::forward_hidden`] to extract final normed hidden states for
/// custom classification or scoring heads, [`Self::forward_logits`] for
/// vocabulary logits, or [`Self::forward_loss`] for mean cross-entropy loss.
#[derive(Clone, Debug)]
pub struct DenseCausalLm {
    config: DenseCausalLmConfig,
    /// Token embedding table (`model.embed_tokens`).
    pub embed_tokens: Embedding,
    /// Decoder Transformer blocks (`model.layers.{i}`).
    pub layers: Vec<TransformerBlock>,
    /// Final RMS normalization (`model.norm`).
    pub norm: RmsNorm,
    /// Untied LM head projection (`lm_head`), or `None` when tied to `embed_tokens`.
    pub lm_head: Option<Linear>,
    adapter_enabled: Arc<AtomicBool>,
    has_lora: bool,
}

impl DenseCausalLm {
    /// Build a [`DenseCausalLm`] from `config`, deterministically initializing
    /// and registering all parameters in `store` and charging all buffers to
    /// `budget`.
    pub fn new(
        config: DenseCausalLmConfig,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        config.validate()?;
        let rope = RotaryEmbedding::new_with_scaling(
            config.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
            config.rope_scaling,
            budget,
        )?;
        let embed_tokens = Embedding::new(
            "model.embed_tokens",
            config.vocab_size,
            config.hidden_size,
            seed,
            budget,
            store,
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(TransformerBlock::new_with_qk_norm(
                &format!("model.layers.{i}"),
                config.hidden_size,
                config.intermediate_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.rms_norm_eps,
                config.attention_bias,
                config.attention_output_bias,
                config.mlp_bias,
                config.qk_norm,
                config.sliding_window,
                rope.clone(),
                seed,
                budget,
                store,
            )?);
        }
        let norm = RmsNorm::new(
            "model.norm",
            config.hidden_size,
            config.rms_norm_eps,
            budget,
            store,
        )?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(Linear::new(
                "lm_head",
                config.hidden_size,
                config.vocab_size,
                false,
                seed,
                budget,
                store,
            )?)
        };
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            adapter_enabled: Arc::new(AtomicBool::new(true)),
            has_lora: false,
        })
    }

    /// Model configuration.
    pub fn config(&self) -> &DenseCausalLmConfig {
        &self.config
    }

    /// Returns `true` if LoRA adapters have been attached via [`Self::attach_lora`].
    pub fn has_lora(&self) -> bool {
        self.has_lora
    }

    /// Current [`AdapterMode`] controlling whether attached LoRA branches run.
    pub fn adapter_mode(&self) -> AdapterMode {
        if self.adapter_enabled.load(Ordering::Relaxed) {
            AdapterMode::Enabled
        } else {
            AdapterMode::Disabled
        }
    }

    /// Toggle all attached LoRA adapters between [`AdapterMode::Enabled`] and
    /// [`AdapterMode::Disabled`] without cloning frozen base weights.
    pub fn set_adapter_mode(&self, mode: AdapterMode) {
        self.adapter_enabled
            .store(matches!(mode, AdapterMode::Enabled), Ordering::Relaxed);
    }

    /// Attach LoRA adapters to the selected linear projections in every
    /// [`TransformerBlock`], freezing all existing base parameters in `store`
    /// without cloning any base weight buffers.
    pub fn attach_lora(
        &mut self,
        cfg: &DenseLoraConfig,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<(), OjasError> {
        const OP: &str = "DenseCausalLm::attach_lora";
        cfg.validate()?;
        if self.has_lora {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "LoRA adapters are already attached to this DenseCausalLm".to_string(),
            });
        }
        // Freeze every existing base parameter in place (zero base-weight cloning).
        for param in store.all() {
            param.set_requires_grad(false);
        }
        let targets = cfg.targets;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let attn_prefix = format!("model.layers.{i}.self_attn");
            if targets.q_proj {
                layer.self_attn.q_proj.attach_lora(
                    &format!("{attn_prefix}.q_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            if targets.k_proj {
                layer.self_attn.k_proj.attach_lora(
                    &format!("{attn_prefix}.k_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            if targets.v_proj {
                layer.self_attn.v_proj.attach_lora(
                    &format!("{attn_prefix}.v_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            if targets.o_proj {
                layer.self_attn.o_proj.attach_lora(
                    &format!("{attn_prefix}.o_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            let mlp_prefix = format!("model.layers.{i}.mlp");
            if targets.gate_proj {
                layer.mlp.gate_proj.attach_lora(
                    &format!("{mlp_prefix}.gate_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            if targets.up_proj {
                layer.mlp.up_proj.attach_lora(
                    &format!("{mlp_prefix}.up_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
            if targets.down_proj {
                layer.mlp.down_proj.attach_lora(
                    &format!("{mlp_prefix}.down_proj"),
                    cfg.rank,
                    cfg.alpha,
                    cfg.seed,
                    self.adapter_enabled.clone(),
                    budget,
                    store,
                )?;
            }
        }
        self.has_lora = true;
        self.set_adapter_mode(AdapterMode::Enabled);
        Ok(())
    }

    /// Construct a `DenseCausalLm` directly from pre-built components
    /// (used by checkpoint loaders to avoid allocating throwaway weights).
    pub(crate) fn from_parts(
        config: DenseCausalLmConfig,
        embed_tokens: Embedding,
        layers: Vec<TransformerBlock>,
        norm: RmsNorm,
        lm_head: Option<Linear>,
    ) -> Self {
        Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
            adapter_enabled: Arc::new(AtomicBool::new(true)),
            has_lora: false,
        }
    }

    /// Run token embedding, all [`TransformerBlock`] layers, and final
    /// [`RmsNorm`], returning `[B, T, hidden_size]` hidden states.
    pub fn forward_hidden<E: Executor>(
        &self,
        exec: &mut E,
        input_ids: &Tensor,
    ) -> Result<E::Value, OjasError> {
        self.forward_hidden_with_options(exec, input_ids, None, ActivationCheckpoint::Off)
    }

    /// Run token embedding, all [`TransformerBlock`] layers, and final
    /// [`RmsNorm`] with optional packed `cu_seqlens` segment isolation and
    /// per-block [`ActivationCheckpoint`].
    ///
    /// When `activations == ActivationCheckpoint::Blocks`, each block's
    /// parameters are bound onto `exec` *before* entering [`Executor::checkpoint`]
    /// so no tape leaves are recorded inside a checkpointed segment.
    ///
    /// When `cu_seqlens` is `Some(cu)`, `input_ids` must have shape `[1, T_total]`
    /// with `cu` starting at `0`, strictly increasing, and ending at `T_total`;
    /// each segment receives independent RoPE positions `0..seg_len` and
    /// causal attention strictly isolated to its own segment.
    pub fn forward_hidden_with_options<E: Executor>(
        &self,
        exec: &mut E,
        input_ids: &Tensor,
        cu_seqlens: Option<&[u32]>,
        activations: ActivationCheckpoint,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "DenseCausalLm::forward_hidden";
        let &[batch, seq_len] = input_ids.shape() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected rank-2 [B, T] U32 input_ids, got {:?}",
                    input_ids.shape()
                ),
            });
        };
        if seq_len == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "input_ids sequence length must be > 0".to_string(),
            });
        }
        let rope = &self.layers[0].self_attn.rope;
        let (cos, sin) = match cu_seqlens {
            Some(cu) => {
                if batch != 1 {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!("packed forward requires batch 1, got {batch}"),
                    });
                }
                validate_cu_seqlens(OP, cu, Some(seq_len))?;
                rope.cos_sin_packed(cu, exec.backend().budget())?
            }
            None => {
                if seq_len > self.config.max_position_embeddings {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "sequence length ({seq_len}) exceeds max_position_embeddings ({})",
                            self.config.max_position_embeddings
                        ),
                    });
                }
                rope.cos_sin_slice(0, seq_len, exec.backend().budget())?
            }
        };

        let mut h = self.embed_tokens.forward_ids(exec, input_ids)?;
        for layer in &self.layers {
            let bound = layer.bind(exec)?;
            h = match activations {
                ActivationCheckpoint::Off => {
                    layer.forward_bound(exec, &bound, h, &cos, &sin, cu_seqlens)?
                }
                ActivationCheckpoint::Blocks => {
                    let mut outs = exec.checkpoint(|exec| {
                        layer
                            .forward_bound(exec, &bound, h, &cos, &sin, cu_seqlens)
                            .map(|y| vec![y])
                    })?;
                    outs.pop().ok_or_else(|| OjasError::Shape {
                        op: OP,
                        detail: "checkpointed TransformerBlock returned no output".to_string(),
                    })?
                }
            };
        }
        self.norm.forward(exec, h)
    }

    /// Return the `[vocab_size, hidden_size]` weight parameter usable directly
    /// with fused chunked [`ojas_autograd::Tape::linear_cross_entropy`], or
    /// `None` if `lm_head` carries a bias or an active LoRA adapter.
    pub fn chunked_lm_head_weight(&self) -> Option<&Parameter> {
        match &self.lm_head {
            Some(head) => {
                if head.bias.is_none() && head.lora().is_none() {
                    Some(&head.weight)
                } else {
                    None
                }
            }
            None => Some(&self.embed_tokens.weight),
        }
    }

    /// Project final normed hidden states `h` (`[..., hidden_size]`) through the
    /// LM head (or tied `embed_tokens.weight`) to `[..., vocab_size]` logits.
    pub fn forward_logits_from_hidden<E: Executor>(
        &self,
        exec: &mut E,
        h: E::Value,
    ) -> Result<E::Value, OjasError> {
        if let Some(ref head) = self.lm_head {
            head.forward(exec, h)
        } else {
            let emb_w = exec.param(&self.embed_tokens.weight)?;
            exec.linear(&h, &emb_w)
        }
    }

    /// Run the full causal language model forward pass, returning `[B, T, vocab_size]` logits.
    pub fn forward_logits<E: Executor>(
        &self,
        exec: &mut E,
        input_ids: &Tensor,
    ) -> Result<E::Value, OjasError> {
        let h = self.forward_hidden(exec, input_ids)?;
        self.forward_logits_from_hidden(exec, h)
    }

    /// Run [`Self::forward_logits`] and compute mean cross-entropy loss against
    /// `U32` `targets` of shape `[B, T]` (or flattened `[B * T]`).
    pub fn forward_loss<E: Executor>(
        &self,
        exec: &mut E,
        input_ids: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<E::Value, OjasError> {
        const OP: &str = "DenseCausalLm::forward_loss";
        let &[batch, seq_len] = input_ids.shape() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected rank-2 [B, T] U32 input_ids, got {:?}",
                    input_ids.shape()
                ),
            });
        };
        let rows = batch
            .checked_mul(seq_len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!("batch * seq_len ({batch} * {seq_len}) overflows usize"),
            })?;
        let targets_1d = match targets.shape() {
            &[tb, tt] if tb == batch && tt == seq_len => targets.reshape(&[rows])?,
            &[tr] if tr == rows => targets.clone(),
            other => {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "expected targets shape [{batch}, {seq_len}] or [{rows}], got {other:?}"
                    ),
                });
            }
        };
        let logits = self.forward_logits(exec, input_ids)?;
        let logits_2d = exec.reshape(&logits, &[rows, self.config.vocab_size])?;
        exec.cross_entropy(&logits_2d, &targets_1d, ignore_index)
    }
}

fn validate_cu_seqlens(
    op: &'static str,
    cu_seqlens: &[u32],
    expected_total: Option<usize>,
) -> Result<(), OjasError> {
    if cu_seqlens.len() < 2 {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "cu_seqlens must have at least 2 entries, got {}",
                cu_seqlens.len()
            ),
        });
    }
    if cu_seqlens[0] != 0 {
        return Err(OjasError::Shape {
            op,
            detail: format!("cu_seqlens must start at 0, got {}", cu_seqlens[0]),
        });
    }
    for w in cu_seqlens.windows(2) {
        if w[1] <= w[0] {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "cu_seqlens must be strictly increasing, found {} then {}",
                    w[0], w[1]
                ),
            });
        }
    }
    if let Some(total) = expected_total {
        let last = *cu_seqlens.last().unwrap() as usize;
        if last != total {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "cu_seqlens ends at {last}, which does not match sequence length {total}"
                ),
            });
        }
    }
    Ok(())
}
