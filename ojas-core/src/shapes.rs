//! Shape and dtype contract of the [`crate::Backend`] training ops.
//!
//! Each `*_dims` function is pure: it reads tensor metadata (dtype and
//! shape), never element values, placement, strides or a [`crate::Budget`],
//! and allocates at most a small output-shape `Vec`. A backend calls it
//! before it reserves budget or dispatches, so a malformed call is refused
//! with the same variant, op name and detail on every backend whatever the
//! budget holds.
//!
//! Every validator checks in this order, and stops at the first refusal:
//!
//! 1. Each operand in argument order: the dtype ([`OjasError::Dtype`]),
//!    then no zero extent (`"empty tensor"`), then that its element and
//!    byte counts fit `usize`.
//! 2. Scalar arguments that the backends check inside their layout code
//!    (`eps` for RMSNorm, [`OjasError::NonFinite`]).
//! 3. Ranks and cross-operand equalities, in the order the op documents.
//! 4. Derived sizes (an output's elements and bytes) fit `usize`.
//!
//! Every refusal of a shape is [`OjasError::Shape`]. An element or byte count
//! that overflows `usize` is [`OjasError::OutOfRange`], the variant every
//! backend and [`crate::shape_product`] already use. The `op` is the name the CPU backend
//! already reports; the composite `rms_qk_norm_*` ops report the
//! `rms_norm_*` name they are built from.
//!
//! Not checked here, and still each backend's: placement, contiguity
//! (non-contiguous metadata is legal; see [`Tensor`]), NaN and infinity,
//! token-id and target ranges, optimizer and clip scalars
//! ([`crate::backend_contract::check_adamw`], [`crate::backend_contract::clip_scale`]), and device limits such as
//! [`crate::backend_contract::METAL_MAX_HEAD_DIM`], 32-bit index caps and workgroup limits.

use crate::autocast::round_f32_to_bf16;
use crate::backend::GDN_CHECKPOINT_TOKENS;
use crate::{AttentionOpts, CeChunk, DType, GdnInputs, OjasError, Tensor};

pub use crate::batch_norm::{batch_norm_backward_dims, batch_norm_forward_dims, BatchNormDims};
pub use crate::source::source_dims;

const EMBEDDING_FORWARD: &str = "embedding_forward";
const EMBEDDING_BACKWARD: &str = "embedding_backward";
const LINEAR_FORWARD: &str = "linear_forward";
const LINEAR_ACCUMULATE: &str = "linear_accumulate";
const LINEAR_BACKWARD: &str = "linear_backward";
const RMS_NORM_FORWARD: &str = "rms_norm_forward";
const RMS_NORM_BACKWARD: &str = "rms_norm_backward";
const ROPE_FORWARD: &str = "rope_half_split_forward";
const ROPE_BACKWARD: &str = "rope_half_split_backward";
const SDPA_FORWARD: &str = "causal_sdpa_forward";
const SDPA_BACKWARD: &str = "causal_sdpa_backward";
const GATE_FORWARD: &str = "per_head_sigmoid_gate_forward";
const GATE_BACKWARD: &str = "per_head_sigmoid_gate_backward";
const VALUE_RESIDUAL_FORWARD: &str = "value_residual_blend_forward";
const VALUE_RESIDUAL_BACKWARD: &str = "value_residual_blend_backward";
const GDN_FORWARD: &str = "chunked_gdn_forward";
const GDN_BACKWARD: &str = "chunked_gdn_backward";
const CONV1D_FORWARD: &str = "causal_conv1d_silu_forward";
const CONV1D_BACKWARD: &str = "causal_conv1d_silu_backward";
const CONV1D_PACKED_FORWARD: &str = "causal_conv1d_silu_packed_forward";
const CONV1D_PACKED_BACKWARD: &str = "causal_conv1d_silu_packed_backward";
const GATED_RMS_FORWARD: &str = "gated_rms_norm_forward";
const GATED_RMS_BACKWARD: &str = "gated_rms_norm_backward";
const ROPE_PARTIAL_FORWARD: &str = "rope_partial_forward";
const ROPE_PARTIAL_BACKWARD: &str = "rope_partial_backward";
const SILU_FORWARD: &str = "silu_forward";
const SILU_BACKWARD: &str = "silu_backward";
const SWIGLU_FORWARD: &str = "swiglu_forward";
const SWIGLU_BACKWARD: &str = "swiglu_backward";
const SIGMOID_FORWARD: &str = "sigmoid_forward";
const SIGMOID_BACKWARD: &str = "sigmoid_backward";
const GDN_DECAY_FORWARD: &str = "gdn_log_decay_forward";
const GDN_DECAY_BACKWARD: &str = "gdn_log_decay_backward";
const MUL_FORWARD: &str = "mul_forward";
const MUL_BACKWARD: &str = "mul_backward";
const ADD_FORWARD: &str = "residual_add_forward";
const ADD_BACKWARD: &str = "residual_add_backward";
const SUB_FORWARD: &str = "sub_forward";
const SUB_BACKWARD: &str = "sub_backward";
const DIV_FORWARD: &str = "div_forward";
const DIV_BACKWARD: &str = "div_backward";
const POW_FORWARD: &str = "pow_forward";
const POW_BACKWARD: &str = "pow_backward";
const SQRT_FORWARD: &str = "sqrt_forward";
const SQRT_BACKWARD: &str = "sqrt_backward";
const EXP_FORWARD: &str = "exp_forward";
const EXP_BACKWARD: &str = "exp_backward";
const LOG_FORWARD: &str = "log_forward";
const LOG_BACKWARD: &str = "log_backward";
const DROPOUT_FORWARD: &str = "dropout_forward";
const DROPOUT_BACKWARD: &str = "dropout_backward";
const MSE_LOSS_FORWARD: &str = "mse_loss_forward";
const MSE_LOSS_BACKWARD: &str = "mse_loss_backward";
const L1_LOSS_FORWARD: &str = "l1_loss_forward";
const L1_LOSS_BACKWARD: &str = "l1_loss_backward";
const HUBER_LOSS_FORWARD: &str = "huber_loss_forward";
const HUBER_LOSS_BACKWARD: &str = "huber_loss_backward";
const SGD: &str = "sgd_step";
const ADAM: &str = "adam_step";
const RMSPROP: &str = "rmsprop_step";
const BROADCAST_SUB_FORWARD: &str = "broadcast_sub_forward";
const BROADCAST_SUB_BACKWARD: &str = "broadcast_sub_backward";
const BROADCAST_DIV_FORWARD: &str = "broadcast_div_forward";
const BROADCAST_DIV_BACKWARD: &str = "broadcast_div_backward";
const ABS_FORWARD: &str = "abs_forward";
const ABS_BACKWARD: &str = "abs_backward";
const NEG_FORWARD: &str = "neg_forward";
const NEG_BACKWARD: &str = "neg_backward";
const CLAMP_FORWARD: &str = "clamp_forward";
const CLAMP_BACKWARD: &str = "clamp_backward";
const REDUCE_MAX: &str = "reduce_max";
const REDUCE_MAX_BACKWARD: &str = "reduce_max_backward";
const REDUCE_MIN: &str = "reduce_min";
const REDUCE_MIN_BACKWARD: &str = "reduce_min_backward";
const LOG_SOFTMAX_FORWARD: &str = "log_softmax_forward";
const LOG_SOFTMAX_BACKWARD: &str = "log_softmax_backward";
const SOFTPLUS_FORWARD: &str = "softplus_forward";
const SOFTPLUS_BACKWARD: &str = "softplus_backward";
const SEQUENCE_LOG_PROBS_FORWARD: &str = "sequence_log_probs_forward";
const SEQUENCE_LOG_PROBS_BACKWARD: &str = "sequence_log_probs_backward";
const MATMUL_FORWARD: &str = "matmul_forward";
const MATMUL_BACKWARD: &str = "matmul_backward";
const BCE_LOSS_FORWARD: &str = "bce_loss_forward";
const BCE_LOSS_BACKWARD: &str = "bce_loss_backward";
const BCE_LOSS_WITH_OPTS_FORWARD: &str = "bce_loss_with_opts_forward";
const BCE_LOSS_WITH_OPTS_BACKWARD: &str = "bce_loss_with_opts_backward";
const BCE_WITH_LOGITS_FORWARD: &str = "bce_with_logits_forward";
const BCE_WITH_LOGITS_BACKWARD: &str = "bce_with_logits_backward";
const BCE_WITH_LOGITS_WITH_OPTS_FORWARD: &str = "bce_with_logits_with_opts_forward";
const BCE_WITH_LOGITS_WITH_OPTS_BACKWARD: &str = "bce_with_logits_with_opts_backward";
const LOG_SIGMOID_FORWARD: &str = "log_sigmoid_forward";
const LOG_SIGMOID_BACKWARD: &str = "log_sigmoid_backward";
const KL_DIV_FORWARD: &str = "kl_div_forward";
const KL_DIV_BACKWARD: &str = "kl_div_backward";
const NLL_LOSS_FORWARD: &str = "nll_loss_forward";
const NLL_LOSS_BACKWARD: &str = "nll_loss_backward";
const ACCUMULATE_GRAD: &str = "accumulate_grad";
const SCALE_GRAD: &str = "scale_grad";
const PERMUTE: &str = "permute";
const LAYER_NORM_FORWARD: &str = "layer_norm_forward";
const LAYER_NORM_BACKWARD: &str = "layer_norm_backward";
const CHANNEL_LAYER_NORM_FORWARD: &str = "channel_layer_norm_forward";
const CHANNEL_LAYER_NORM_BACKWARD: &str = "channel_layer_norm_backward";
const GROUP_NORM_FORWARD: &str = "group_norm_forward";
const GROUP_NORM_BACKWARD: &str = "group_norm_backward";
const GELU_ERF_FORWARD: &str = "gelu_erf_forward";
const GELU_ERF_BACKWARD: &str = "gelu_erf_backward";
const GELU_TANH_FORWARD: &str = "gelu_tanh_forward";
const GELU_TANH_BACKWARD: &str = "gelu_tanh_backward";
const SEQ_MEAN_FORWARD: &str = "seq_mean_forward";
const SEQ_MEAN_BACKWARD: &str = "seq_mean_backward";
const L2_NORMALIZE_FORWARD: &str = "l2_normalize_forward";
const L2_NORMALIZE_BACKWARD: &str = "l2_normalize_backward";
const RELU_FORWARD: &str = "relu_forward";
const RELU_BACKWARD: &str = "relu_backward";
const TANH_FORWARD: &str = "tanh_forward";
const TANH_BACKWARD: &str = "tanh_backward";
const REDUCE_SUM: &str = "reduce_sum";
const REDUCE_SUM_BACKWARD: &str = "reduce_sum_backward";
const REDUCE_MEAN: &str = "reduce_mean";
const REDUCE_MEAN_BACKWARD: &str = "reduce_mean_backward";
const LINEAR_BACKWARD_WEIGHT: &str = "linear_backward_weight";
const CONCAT: &str = "concat";
const SLICE: &str = "slice";
const SLICE_BACKWARD: &str = "slice_backward";
const FILL: &str = "fill";
const LINEAR_BIAS_FORWARD: &str = "linear_bias_forward";
const LINEAR_BIAS_BACKWARD: &str = "linear_bias_backward";
const BROADCAST_ADD_FORWARD: &str = "broadcast_add_forward";
const BROADCAST_ADD_BACKWARD: &str = "broadcast_add_backward";
const BROADCAST_MUL_FORWARD: &str = "broadcast_mul_forward";
const BROADCAST_MUL_BACKWARD: &str = "broadcast_mul_backward";
const SCALE_FORWARD: &str = "scale_forward";
const SOFTMAX_FORWARD: &str = "softmax_forward";
const SOFTMAX_BACKWARD: &str = "softmax_backward";
const CE_FORWARD: &str = "cross_entropy_mean_forward";
const CE_BACKWARD: &str = "cross_entropy_mean_backward";
const CLIP: &str = "clip_grad_norm";
const ADAMW: &str = "adamw_step";
const ADAMW_BATCH: &str = "adamw_step_batch";
const CHECK_GRADS_FINITE: &str = "check_grads_finite";
const MUON: &str = "muon_ns5_step";

/// Dimensions of an embedding lookup or its gradient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingDims {
    /// Vocab (`vocab`).
    pub vocab: usize,
    /// Dim (`dim`).
    pub dim: usize,
    /// Number of token ids (the product of the id tensor's shape).
    pub tokens: usize,
    /// Shape of the result: `ids.shape ++ [dim]` for the forward, the table's
    /// `[vocab, dim]` for the backward.
    pub out_shape: Vec<usize>,
}

/// Dimensions of `y = x @ W^T` with `x` `[..., in]` and `W` `[out, in]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearDims {
    /// Product of `x`'s leading axes.
    pub rows: usize,
    /// In features (`in_features`).
    pub in_features: usize,
    /// Out features (`out_features`).
    pub out_features: usize,
    /// Forward output shape `x.shape[..-1] ++ [out]`. In the backward it is
    /// the shape `grad_output` was checked against; the gradients are shaped
    /// like `input` and `weight`.
    pub out_shape: Vec<usize>,
}

/// Dimensions of general and batched matrix multiplication `a @ b`, where
/// `a` is `[...batch_a, m, k]` and `b` is `[...batch_b, k, n]` (both rank >= 2)
/// and the leading batch axes broadcast via numpy rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatmulDims {
    /// Broadcasted leading batch shape (empty for 2D matmul).
    pub batch_shape: Vec<usize>,
    /// Batch slice strides for `a` (in units of `m * k` matrices; 0 on broadcast axes).
    pub a_batch_strides: Vec<usize>,
    /// Batch slice strides for `b` (in units of `k * n` matrices; 0 on broadcast axes).
    pub b_batch_strides: Vec<usize>,
    /// Product of `batch_shape` (>= 1).
    pub batch: usize,
    /// Number of matrix slices in `a` (`product(batch_a)`).
    pub a_batches: usize,
    /// Number of matrix slices in `b` (`product(batch_b)`).
    pub b_batches: usize,
    /// Rows of each `a` matrix slice (`m`).
    pub m: usize,
    /// Shared inner contraction dimension (`k`).
    pub k: usize,
    /// Columns of each `b` matrix slice (`n`).
    pub n: usize,
    /// Forward output shape `[...batch_shape, m, n]`.
    pub out_shape: Vec<usize>,
}

/// Dimensions of an RMSNorm over the last axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsDims {
    /// Product of the leading axes.
    pub rows: usize,
    /// Dim (`dim`).
    pub dim: usize,
}

/// Dimensions of a channel-wise LayerNorm over `[batch, channels, *spatial]`:
/// each of the `batch * spatial` positions is normalized across its
/// `channels` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelNormDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Channels (`channels`).
    pub channels: usize,
    /// Product of the axes after the channel axis; 1 when there are none.
    pub spatial: usize,
}

/// Dimensions of a GroupNorm over `[batch, channels, height * width]`: each
/// of the `batch * groups` rows is `channels / groups` consecutive channels
/// and every position, contiguous in memory, and is normalized as one set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupNormDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Channels (`channels`).
    pub channels: usize,
    /// Groups (`groups`).
    pub groups: usize,
    /// `height * width`.
    pub spatial: usize,
}

/// Dimensions of a concatenation along one axis: input `i` is
/// `[outer, axis_lens[i], inner]` and the output `[outer, sum(axis_lens),
/// inner]`, `outer` and `inner` being the products of the axes before and
/// after `axis`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConcatDims {
    /// Outer (`outer`).
    pub outer: usize,
    /// Inner (`inner`).
    pub inner: usize,
    /// Extent of each input along the concatenated axis.
    pub axis_lens: Vec<usize>,
    /// Out shape (`out_shape`).
    pub out_shape: Vec<usize>,
}

/// Dimensions of a slice along one axis: the input is `[outer, axis_len,
/// inner]` and the output `[outer, len, inner]`, the rows `start..start +
/// len` of the axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceDims {
    /// Outer (`outer`).
    pub outer: usize,
    /// Inner (`inner`).
    pub inner: usize,
    /// Axis len (`axis_len`).
    pub axis_len: usize,
    /// Start (`start`).
    pub start: usize,
    /// Len (`len`).
    pub len: usize,
    /// Out shape (`out_shape`).
    pub out_shape: Vec<usize>,
}

/// A numpy-style broadcast of two shapes: the output shape, and each
/// operand's element stride along every output axis (0 where the operand has
/// extent 1 or no such axis), for contiguous row-major operands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BroadcastDims {
    /// Out shape (`out_shape`).
    pub out_shape: Vec<usize>,
    /// A strides (`a_strides`).
    pub a_strides: Vec<usize>,
    /// B strides (`b_strides`).
    pub b_strides: Vec<usize>,
}

/// A strided numpy-style broadcast of two tensors: the output shape, each
/// operand's actual element stride along every output axis (0 where broadcast),
/// and each operand's starting element offset into its backing storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedBroadcastDims {
    /// Broadcasted output shape.
    pub out_shape: Vec<usize>,
    /// Element strides of operand `a` along each output axis (`0` where broadcast).
    pub a_strides: Vec<usize>,
    /// Element strides of operand `b` along each output axis (`0` where broadcast).
    pub b_strides: Vec<usize>,
    /// Starting element offset of operand `a` into its backing storage.
    pub a_offset: usize,
    /// Starting element offset of operand `b` into its backing storage.
    pub b_offset: usize,
    /// Total number of output elements.
    pub out_elems: usize,
}

impl StridedBroadcastDims {
    /// True when both operands are contiguous and have the exact same shape as
    /// `out_shape`, allowing a flat linear pass over contiguous slices.
    pub fn is_contiguous_same_shape(&self, a: &Tensor, b: &Tensor) -> Result<bool, OjasError> {
        Ok(a.shape() == self.out_shape.as_slice()
            && b.shape() == self.out_shape.as_slice()
            && a.is_contiguous()?
            && b.is_contiguous()?)
    }
}

/// Validated layout of a possibly non-contiguous unary elementwise operand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StridedUnaryDims {
    /// Tensor shape.
    pub shape: Vec<usize>,
    /// Element strides along each axis.
    pub strides: Vec<usize>,
    /// Starting element offset into backing storage.
    pub offset: usize,
    /// Total number of elements.
    pub elems: usize,
}

/// How the RoPE tables map onto the rotated tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeLayout {
    /// `cos` and `sin` have the rotated tensor's shape.
    Same,
    /// The rotated tensor is `[B, T, H, D]` and the tables are `[T, D]`.
    TimeDim {
        /// Time (`time`).
        time: usize,
        /// Heads (`heads`).
        heads: usize,
    },
    /// The rotated tensor is `[B, T, H, D]` and the tables are `[B, T, D]`.
    BatchTimeDim {
        /// Batch (`batch`).
        batch: usize,
        /// Time (`time`).
        time: usize,
        /// Heads (`heads`).
        heads: usize,
    },
}

/// Dimensions of a half-split RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeDims {
    /// Product of the rotated tensor's leading axes.
    pub rows: usize,
    /// Last axis, even.
    pub dim: usize,
    /// Layout (`layout`).
    pub layout: RopeLayout,
}

/// Dimensions of causal attention. Query is `[B, H, T, D]`; K and V are
/// `[B, Hkv, T, D]`. `H` is a positive multiple of `Hkv` (multi-head when
/// `Hkv == H`, including both zero). The product of each tensor, in `f32`
/// bytes, fits `usize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdpaDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads. Query head `h` reads KV head `h / (heads / kv_heads)`.
    pub kv_heads: usize,
    /// Seq (`seq`).
    pub seq: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
}

/// The bias of [`crate::AttentionOpts`]: each field is `1` (the bias
/// broadcasts along that axis) or the full extent of the axis it matches
/// (`B`, `H`, `Tq`). Its last axis is always `Tk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionBias {
    /// Batch (`batch`).
    pub batch: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Queries (`queries`).
    pub queries: usize,
}

/// The 4D boolean mask of [`crate::AttentionOpts`] and
/// [`crate::BackendModule::cached_attention_masked_forward`]: each field is `1`
/// (the mask broadcasts along that axis) or the full extent of the axis it
/// matches (`B`, `H`, `Tq`). Its last axis is always `Tk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionMask {
    /// Batch (`batch`).
    pub batch: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Queries (`queries`).
    pub queries: usize,
}

/// Dimensions of [`crate::BackendModule::attention_forward`]. Query is `[B, H,
/// Tq, D]`; K and V are `[B, Hkv, Tk, D]`, `H` a positive multiple of `Hkv`.
/// Every extent is non-zero and the product of each tensor, in `f32` bytes,
/// fits `usize`: [`attention_forward_dims`], [`attention_forward_saving_dims`]
/// and [`attention_backward_dims`] refuse a zero extent in any operand
/// (`q`, `k`, `v`, the bias, `key_lens`, and the backward's output, gradient
/// and `lse`) before the layout is read. The layout check itself refuses zero
/// head counts. A backend kernel handed an empty tensor directly is outside
/// these validators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads. Query head `h` reads KV head `h / (heads / kv_heads)`.
    pub kv_heads: usize,
    /// Queries per head, `Tq`.
    pub q_len: usize,
    /// Keys per head, `Tk`.
    pub kv_len: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
    /// Causal (`causal`).
    pub causal: bool,
    /// Always `None` without `causal`, and for a window of at least `Tk`.
    pub window: Option<usize>,
    /// The symmetric band of [`AttentionOpts::radius`]: key `j` is visible
    /// to query `i` when `|i - j| <= radius`. At least 1; always `None` with
    /// `causal` or a `window`, when `Tq != Tk`, and for a radius of at least
    /// `Tk - 1`. The `f32` score scale is not here (this type is `Eq`):
    /// backends read it with [`crate::backend_contract::attention_scale`].
    pub radius: Option<usize>,
    /// Bias (`bias`).
    pub bias: Option<AttentionBias>,
    /// Explicit 4D boolean mask (`mask`).
    pub mask: Option<AttentionMask>,
    /// A `key_lens` tensor `[B]` was given.
    pub key_lens: bool,
    /// Cumulative segment offsets `cu_seqlens` were given for packed causal attention.
    pub cu_seqlens: bool,
    /// Permit `-inf` entries in `bias` to mask keys (`AttentionOpts::allow_neg_inf_bias`).
    pub allow_neg_inf_bias: bool,
}

/// Dimensions of the gated delta rule ([`crate::GdnInputs`]): `q`, `k`
/// `[B, T, H, Dk]`, `v` `[B, T, H, Dv]`, `g`, `beta` `[B, T, H]`, states
/// `[segments, H, Dk, Dv]`, checkpoints `[B, H, checkpoints, Dk, Dv]`. Every one of
/// those tensors' `f32` byte counts fits `usize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Seq (`seq`).
    pub seq: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Key dim (`key_dim`).
    pub key_dim: usize,
    /// Value dim (`value_dim`).
    pub value_dim: usize,
    /// `ceil(seq / GDN_CHECKPOINT_TOKENS)` when unpacked, or
    /// `sum_s ceil(T_s / GDN_CHECKPOINT_TOKENS)` when `cu_seqlens` is given.
    pub checkpoints: usize,
    /// Number of independent sequences: `batch` when unpacked, or
    /// `cu_seqlens.len() - 1` when packed (`batch == 1`).
    pub segments: usize,
}

impl GdnDims {
    /// `B * T * H`: the `(b, t, h)` rows of every per-token operand.
    pub fn rows(&self) -> usize {
        self.batch * self.seq * self.heads
    }

    /// `[segments, H, Dk, Dv]` (`[B, H, Dk, Dv]` when unpacked).
    pub fn state_shape(&self) -> [usize; 4] {
        [self.segments, self.heads, self.key_dim, self.value_dim]
    }

    /// `[B, H, checkpoints, Dk, Dv]`.
    pub fn checkpoint_shape(&self) -> [usize; 5] {
        [
            self.batch,
            self.heads,
            self.checkpoints,
            self.key_dim,
            self.value_dim,
        ]
    }
}

/// Dimensions of the per-head sigmoid gate: `input` `[..., d_model]`,
/// `weight` `[heads, d_model]`, `bias` `[heads]`, `attn_out`
/// `[..., heads, head_dim]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateDims {
    /// Product of `input`'s leading axes.
    pub rows: usize,
    /// D model (`d_model`).
    pub d_model: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
}

/// Dimensions of a depthwise causal conv: input `[batch, time, channels]`,
/// weight `[channels, width]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv1dDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Time (`time`).
    pub time: usize,
    /// Channels (`channels`).
    pub channels: usize,
    /// Width (`width`).
    pub width: usize,
}

/// Dimensions of a partial RoPE over `[batch, time, heads, dim]` with
/// `[time, rotary]` tables: the leading `rotary` of each head's `dim` values
/// rotate, the rest pass through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartialRopeDims {
    /// `batch * time * heads`.
    pub rows: usize,
    /// Time (`time`).
    pub time: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Dim (`dim`).
    pub dim: usize,
    /// Rotary (`rotary`).
    pub rotary: usize,
}

/// Dimensions of the gated delta rule's log decay: `a` `[..., heads]`, and
/// `a_log`, `dt_bias` `[heads]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnDecayDims {
    /// Product of `a`'s leading axes.
    pub rows: usize,
    /// Heads (`heads`).
    pub heads: usize,
}

/// Dimensions of mean cross-entropy over `logits` `[..., vocab]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeDims {
    /// Product of the logits' leading axes; also the number of targets.
    pub rows: usize,
    /// Vocab (`vocab`).
    pub vocab: usize,
}

/// Dimensions of a Muon matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuonDims {
    /// Rows (`rows`).
    pub rows: usize,
    /// Cols (`cols`).
    pub cols: usize,
}

pub(crate) fn refuse(op: &'static str, detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op,
        detail: detail.into(),
    }
}

/// A count that does not fit `usize`. This is [`OjasError::OutOfRange`], as
/// every backend and [`crate::shape_product`] already report it, so adopting
/// these validators does not change that variant.
pub(crate) fn too_large(op: &'static str, detail: impl Into<String>) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: detail.into(),
    }
}

/// Elements of `dims` whose `elem_size`-byte values also fit in `usize`
/// bytes. Overflow of either is [`OjasError::OutOfRange`], never a wrapped count.
fn sized_product(op: &'static str, dims: &[usize], elem_size: usize) -> Result<usize, OjasError> {
    let mut n = 1usize;
    for &d in dims {
        n = n
            .checked_mul(d)
            .ok_or_else(|| too_large(op, format!("shape product of {dims:?} overflows")))?;
    }
    n.checked_mul(elem_size)
        .ok_or_else(|| too_large(op, format!("byte length of {dims:?} overflows")))?;
    Ok(n)
}

/// Product of `dims` as a count of `f32` values.
pub(crate) fn f32_product(op: &'static str, dims: &[usize]) -> Result<usize, OjasError> {
    sized_product(op, dims, DType::F32.size())
}

/// Per-operand rule: the dtype, then no zero extent, then an element and
/// byte count that fit. Returns the element count.
fn operand(op: &'static str, tensor: &Tensor, dtype: DType) -> Result<usize, OjasError> {
    if tensor.dtype() != dtype {
        return Err(OjasError::Dtype {
            op,
            expected: dtype,
            got: tensor.dtype(),
        });
    }
    if tensor.shape().contains(&0) {
        return Err(refuse(
            op,
            format!("empty tensor with shape {:?}", tensor.shape()),
        ));
    }
    sized_product(op, tensor.shape(), dtype.size())
}

pub(crate) fn f32_operand(op: &'static str, tensor: &Tensor) -> Result<usize, OjasError> {
    operand(op, tensor, DType::F32)
}

/// A matmul-class operand or tied table slot: `F32`, `Bf16`, or `F16` storage
/// that the kernel widens into `f32` accumulation where native half lanes are
/// absent. Any other dtype is refused naming `F32`, the default.
fn matmul_operand(op: &'static str, tensor: &Tensor) -> Result<usize, OjasError> {
    let dtype = match tensor.dtype() {
        DType::Bf16 => DType::Bf16,
        DType::F16 => DType::F16,
        DType::Fp8E4M3 => DType::Fp8E4M3,
        _ => DType::F32,
    };
    operand(op, tensor, dtype)
}

/// An elementwise compute operand: `F32` or `F16`. Any other dtype is refused
/// naming `F32`.
fn elementwise_operand(op: &'static str, tensor: &Tensor) -> Result<usize, OjasError> {
    let dtype = match tensor.dtype() {
        DType::F16 => DType::F16,
        _ => DType::F32,
    };
    operand(op, tensor, dtype)
}

/// Shared validator for a unary elementwise op accepting `F32` or `F16` and
/// non-contiguous strided views.
pub fn strided_unary_dims(op: &'static str, input: &Tensor) -> Result<StridedUnaryDims, OjasError> {
    let elems = elementwise_operand(op, input)?;
    let rank = input.shape().len();
    if rank > MAX_BROADCAST_RANK {
        return Err(refuse(
            op,
            format!("rank {rank} exceeds {MAX_BROADCAST_RANK}"),
        ));
    }
    Ok(StridedUnaryDims {
        shape: input.shape().to_vec(),
        strides: input.strides().to_vec(),
        offset: input.byte_offset() / input.dtype().size(),
        elems,
    })
}

/// Shared validator for a binary elementwise op accepting `F32` or `F16`,
/// general NumPy-style broadcastable shapes, and non-contiguous strided views.
pub fn strided_broadcast_dims(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    elementwise_operand(op, a)?;
    elementwise_operand(op, b)?;
    let a_shape = a.shape();
    let b_shape = b.shape();
    let rank = a_shape.len().max(b_shape.len());
    if rank > MAX_BROADCAST_RANK {
        return Err(refuse(
            op,
            format!("rank {rank} exceeds {MAX_BROADCAST_RANK}"),
        ));
    }
    let a_raw_strides = a.strides();
    let b_raw_strides = b.strides();
    let mut out_shape = vec![0usize; rank];
    let mut a_strides = vec![0usize; rank];
    let mut b_strides = vec![0usize; rank];
    for axis in (0..rank).rev() {
        let back = rank - axis;
        let (ad, astr) = if back <= a_shape.len() {
            let idx = a_shape.len() - back;
            (a_shape[idx], a_raw_strides[idx])
        } else {
            (1, 0)
        };
        let (bd, bstr) = if back <= b_shape.len() {
            let idx = b_shape.len() - back;
            (b_shape[idx], b_raw_strides[idx])
        } else {
            (1, 0)
        };
        out_shape[axis] = match (ad, bd) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => {
                return Err(refuse(
                    op,
                    format!("shape {a_shape:?} cannot broadcast with {b_shape:?}"),
                ));
            }
        };
        a_strides[axis] = if ad == 1 { 0 } else { astr };
        b_strides[axis] = if bd == 1 { 0 } else { bstr };
    }
    let out_elems = f32_product(op, &out_shape)?;
    Ok(StridedBroadcastDims {
        out_shape,
        a_strides,
        b_strides,
        a_offset: a.byte_offset() / a.dtype().size(),
        b_offset: b.byte_offset() / b.dtype().size(),
        out_elems,
    })
}

fn strided_broadcast_backward_dims(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    let dims = strided_broadcast_dims(op, a, b)?;
    f32_operand(op, grad_output)?;
    same(op, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// Shared validator for a unary pointwise op accepting `F32`, `Bf16`, or `F16`
/// and non-contiguous strided views.
fn strided_pointwise_unary_dims(
    op: &'static str,
    input: &Tensor,
) -> Result<StridedUnaryDims, OjasError> {
    let dtype = match input.dtype() {
        DType::Bf16 => DType::Bf16,
        DType::F16 => DType::F16,
        _ => DType::F32,
    };
    let elems = operand(op, input, dtype)?;
    let rank = input.shape().len();
    if rank > MAX_BROADCAST_RANK {
        return Err(refuse(
            op,
            format!("rank {rank} exceeds {MAX_BROADCAST_RANK}"),
        ));
    }
    Ok(StridedUnaryDims {
        shape: input.shape().to_vec(),
        strides: input.strides().to_vec(),
        offset: input.byte_offset() / input.dtype().size(),
        elems,
    })
}

/// Shared validator for a binary pointwise op (`mul`, `residual_add`) accepting
/// matching `Bf16`, or `F32`/`F16`, with general NumPy-style broadcasting and
/// non-contiguous strided views.
fn strided_pointwise_broadcast_dims(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    if a.dtype() == DType::Bf16 || b.dtype() == DType::Bf16 {
        let first_dtype = match a.dtype() {
            DType::Bf16 => DType::Bf16,
            DType::F16 => DType::F16,
            _ => DType::F32,
        };
        operand(op, a, first_dtype)?;
        operand(op, b, a.dtype())?;
    } else {
        elementwise_operand(op, a)?;
        elementwise_operand(op, b)?;
    }
    let a_shape = a.shape();
    let b_shape = b.shape();
    let rank = a_shape.len().max(b_shape.len());
    if rank > MAX_BROADCAST_RANK {
        return Err(refuse(
            op,
            format!("rank {rank} exceeds {MAX_BROADCAST_RANK}"),
        ));
    }
    let a_raw_strides = a.strides();
    let b_raw_strides = b.strides();
    let mut out_shape = vec![0usize; rank];
    let mut a_strides = vec![0usize; rank];
    let mut b_strides = vec![0usize; rank];
    for axis in (0..rank).rev() {
        let back = rank - axis;
        let (ad, astr) = if back <= a_shape.len() {
            let idx = a_shape.len() - back;
            (a_shape[idx], a_raw_strides[idx])
        } else {
            (1, 0)
        };
        let (bd, bstr) = if back <= b_shape.len() {
            let idx = b_shape.len() - back;
            (b_shape[idx], b_raw_strides[idx])
        } else {
            (1, 0)
        };
        out_shape[axis] = match (ad, bd) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => {
                return Err(refuse(
                    op,
                    format!("shape {a_shape:?} cannot broadcast with {b_shape:?}"),
                ));
            }
        };
        a_strides[axis] = if ad == 1 { 0 } else { astr };
        b_strides[axis] = if bd == 1 { 0 } else { bstr };
    }
    let out_elems = sized_product(op, &out_shape, a.dtype().size().max(4))?;
    Ok(StridedBroadcastDims {
        out_shape,
        a_strides,
        b_strides,
        a_offset: a.byte_offset() / a.dtype().size(),
        b_offset: b.byte_offset() / b.dtype().size(),
        out_elems,
    })
}

fn strided_pointwise_broadcast_backward_dims(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    let dims = strided_pointwise_broadcast_dims(op, a, b)?;
    if a.dtype() == DType::Bf16 {
        operand(op, grad_output, DType::Bf16)?;
    } else {
        f32_operand(op, grad_output)?;
    }
    same(op, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// [`matmul_operand`] over every tensor, in order.
fn matmul_operands(op: &'static str, tensors: &[&Tensor]) -> Result<(), OjasError> {
    for t in tensors {
        matmul_operand(op, t)?;
    }
    Ok(())
}

/// A pointwise, residual, or data-movement operand: `F32`, `Bf16`, or `F16`.
/// Any other dtype is refused naming `F32`, the default.
pub(crate) fn pointwise_operand(op: &'static str, tensor: &Tensor) -> Result<usize, OjasError> {
    let dtype = match tensor.dtype() {
        DType::Bf16 => DType::Bf16,
        DType::F16 => DType::F16,
        _ => DType::F32,
    };
    operand(op, tensor, dtype)
}

/// All `F32`, all `Bf16`, or all `F16` (matching the first operand's dtype),
/// every later tensor shaped like the first, in order. Returns the element count.
fn same_shape_pointwise(op: &'static str, tensors: &[&Tensor]) -> Result<usize, OjasError> {
    let Some((first, rest)) = tensors.split_first() else {
        return Err(refuse(op, "no operands"));
    };
    let n = pointwise_operand(op, first)?;
    let dtype = first.dtype();
    for t in rest {
        operand(op, t, dtype)?;
    }
    for t in rest {
        same(op, first.shape(), t.shape())?;
    }
    Ok(n)
}

/// A normalization operand: `F32` or `Bf16` (no `F16` lane: the norms widen
/// `Bf16` through the `F32` reference and round once). Any other dtype is
/// refused naming `F32`, the default.
pub(crate) fn norm_operand(op: &'static str, tensor: &Tensor) -> Result<usize, OjasError> {
    let dtype = match tensor.dtype() {
        DType::Bf16 => DType::Bf16,
        _ => DType::F32,
    };
    operand(op, tensor, dtype)
}

/// All `F32` or all `Bf16` (matching the first operand's dtype), in order.
pub(crate) fn norm_operands(op: &'static str, tensors: &[&Tensor]) -> Result<DType, OjasError> {
    let Some((first, rest)) = tensors.split_first() else {
        return Err(refuse(op, "no operands"));
    };
    norm_operand(op, first)?;
    let dtype = first.dtype();
    for t in rest {
        operand(op, t, dtype)?;
    }
    Ok(dtype)
}

/// [`f32_operand`] over every tensor, in order.
pub(crate) fn f32_operands(op: &'static str, tensors: &[&Tensor]) -> Result<(), OjasError> {
    for t in tensors {
        f32_operand(op, t)?;
    }
    Ok(())
}

pub(crate) fn same(op: &'static str, a: &[usize], b: &[usize]) -> Result<(), OjasError> {
    if a == b {
        Ok(())
    } else {
        Err(refuse(op, format!("shape {a:?} does not match {b:?}")))
    }
}

/// All `f32`, every later tensor shaped like the first, in order. Returns
/// the element count.
fn same_shape(op: &'static str, tensors: &[&Tensor]) -> Result<usize, OjasError> {
    f32_operands(op, tensors)?;
    let Some((first, rest)) = tensors.split_first() else {
        return Err(refuse(op, "no operands"));
    };
    for t in rest {
        same(op, first.shape(), t.shape())?;
    }
    f32_product(op, first.shape())
}

/// `(leading axes, last axis)` of a rank-1-or-more shape, with `rank0` as
/// the refusal for rank 0.
fn split_last<'s>(
    op: &'static str,
    shape: &'s [usize],
    rank0: &str,
) -> Result<(&'s [usize], usize), OjasError> {
    match shape.split_last() {
        Some((&last, lead)) => Ok((lead, last)),
        None => Err(refuse(op, rank0)),
    }
}

fn table_dims(op: &'static str, table: &Tensor) -> Result<(usize, usize), OjasError> {
    match table.shape() {
        &[vocab, dim] => Ok((vocab, dim)),
        other => Err(refuse(
            op,
            format!("embedding table rank {} != 2 [vocab, dim]", other.len()),
        )),
    }
}

/// [`crate::BackendInt::argmax_rows`]: `x` `F32` `[rows, cols]`. Returns
/// `(rows, cols)`. Both must fit `u32`, so every result id does too.
pub fn argmax_rows_dims(x: &Tensor) -> Result<(usize, usize), OjasError> {
    const OP: &str = "argmax_rows";
    f32_operand(OP, x)?;
    let &[rows, cols] = x.shape() else {
        return Err(refuse(
            OP,
            format!("rank {} != 2 [rows, cols]", x.shape().len()),
        ));
    };
    if u32::try_from(rows).is_err() || u32::try_from(cols).is_err() {
        return Err(too_large(
            OP,
            format!("[{rows}, {cols}] does not fit u32 ids"),
        ));
    }
    Ok((rows, cols))
}

/// [`crate::BackendInt::topk_rows`]: `x` `F32` `[rows, cols]` and
/// `1 <= k <= cols`. Returns `(rows, cols)`. Both must fit `u32` (so `k`
/// and every result id do too); a zero extent is refused as for any operand.
/// `k` out of `1..=cols` is [`OjasError::OutOfRange`].
pub fn topk_rows_dims(x: &Tensor, k: usize) -> Result<(usize, usize), OjasError> {
    const OP: &str = "topk_rows";
    f32_operand(OP, x)?;
    let &[rows, cols] = x.shape() else {
        return Err(refuse(
            OP,
            format!("rank {} != 2 [rows, cols]", x.shape().len()),
        ));
    };
    if u32::try_from(rows).is_err() || u32::try_from(cols).is_err() {
        return Err(too_large(
            OP,
            format!("[{rows}, {cols}] does not fit u32 ids"),
        ));
    }
    if k == 0 || k > cols {
        return Err(too_large(OP, format!("k = {k} is outside 1..={cols}")));
    }
    Ok((rows, cols))
}

/// [`crate::BackendModule::embedding_forward`]: `table` `[vocab, dim]` `F32` or
/// `Bf16`, `token_ids` `U32` of any rank (rank 0 included). The output is
/// `ids.shape ++ [dim]`, `F32`. Id range is the backend's to check.
pub fn embedding_forward_dims(
    table: &Tensor,
    token_ids: &Tensor,
) -> Result<EmbeddingDims, OjasError> {
    const OP: &str = EMBEDDING_FORWARD;
    matmul_operand(OP, table)?;
    let tokens = operand(OP, token_ids, DType::U32)?;
    let (vocab, dim) = table_dims(OP, table)?;
    let mut out_shape = token_ids.shape().to_vec();
    out_shape.push(dim);
    f32_product(OP, &out_shape)?;
    Ok(EmbeddingDims {
        vocab,
        dim,
        tokens,
        out_shape,
    })
}

/// [`crate::BackendModule::embedding_backward`]: as the forward, plus `grad_output`
/// `F32` shaped `ids.shape ++ [dim]`. The result is `F32` shaped like
/// `table`, whichever of `F32` and `Bf16` the table is.
pub fn embedding_backward_dims(
    table: &Tensor,
    token_ids: &Tensor,
    grad_output: &Tensor,
) -> Result<EmbeddingDims, OjasError> {
    const OP: &str = EMBEDDING_BACKWARD;
    matmul_operand(OP, table)?;
    let tokens = operand(OP, token_ids, DType::U32)?;
    f32_operand(OP, grad_output)?;
    let (vocab, dim) = table_dims(OP, table)?;
    let mut expect = token_ids.shape().to_vec();
    expect.push(dim);
    if grad_output.shape() != expect.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "embedding grad shape {:?} != {expect:?}",
                grad_output.shape()
            ),
        ));
    }
    Ok(EmbeddingDims {
        vocab,
        dim,
        tokens,
        out_shape: table.shape().to_vec(),
    })
}

fn linear_dims(op: &'static str, input: &Tensor, weight: &Tensor) -> Result<LinearDims, OjasError> {
    let &[out_features, w_in] = weight.shape() else {
        let other = weight.shape();
        return Err(refuse(
            op,
            format!(
                "weight rank {} != 2 ([out, in]), got weight shape {other:?} (input shape {:?})",
                other.len(),
                input.shape()
            ),
        ));
    };
    linear_dims_with_weight(op, input, out_features, w_in)
}

fn linear_dims_with_weight(
    op: &'static str,
    input: &Tensor,
    out_features: usize,
    w_in: usize,
) -> Result<LinearDims, OjasError> {
    let (lead, in_features) = split_last(op, input.shape(), "input rank 0 has no in-features")?;
    if in_features != w_in {
        return Err(refuse(
            op,
            format!(
                "input in-features {in_features} != weight in-features {w_in} (input {:?}, weight {:?})",
                input.shape(),
                [out_features, w_in]
            ),
        ));
    }
    let rows = f32_product(op, lead)?;
    let mut out_shape = lead.to_vec();
    out_shape.push(out_features);
    f32_product(op, &out_shape)?;
    Ok(LinearDims {
        rows,
        in_features,
        out_features,
        out_shape,
    })
}

/// [`crate::BackendModule::linear_forward`]: `input` `[..., in]` (rank 1 or more)
/// and `weight` `[out, in]`, each `F32` or `Bf16`. The output is `F32`.
pub fn linear_forward_dims(input: &Tensor, weight: &Tensor) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_FORWARD;
    matmul_operands(OP, &[input, weight])?;
    linear_dims(OP, input, weight)
}

/// [`crate::BackendFloat::linear_accumulate`]: `input` and `weight` by the rules of
/// [`linear_forward_dims`], and `acc` an `F32` tensor of the product's shape, all reported as
/// `linear_accumulate`.
pub fn linear_accumulate_dims(
    acc: &Tensor,
    input: &Tensor,
    weight: &Tensor,
) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_ACCUMULATE;
    matmul_operands(OP, &[input, weight])?;
    f32_operands(OP, &[acc])?;
    let dims = linear_dims(OP, input, weight)?;
    if acc.shape() != dims.out_shape.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "accumulator shape {:?} != product shape {:?}",
                acc.shape(),
                dims.out_shape
            ),
        ));
    }
    Ok(dims)
}

/// [`crate::BackendModule::linear_backward`]: as the forward, plus `grad_output`
/// (`F32` or `Bf16`) shaped like the forward output. Both gradients are
/// `F32`.
pub fn linear_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_BACKWARD;
    matmul_operands(OP, &[input, weight, grad_output])?;
    let dims = linear_dims(OP, input, weight)?;
    if grad_output.shape() != dims.out_shape.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "grad shape {:?} != forward shape {:?}",
                grad_output.shape(),
                dims.out_shape
            ),
        ));
    }
    Ok(dims)
}

fn rms_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    let (lead, dim) = split_last(op, input.shape(), "rms_norm input rank 0")?;
    let w = weight.shape();
    if w != [dim] {
        return Err(refuse(op, format!("rms weight {w:?} != last dim {dim}")));
    }
    Ok(RmsDims {
        rows: f32_product(op, lead)?,
        dim,
    })
}

/// [`crate::BackendModule::rms_norm_forward`]: `input` `[..., dim]` (rank 1 or
/// more) and `weight` `[dim]`, both `F32` or both `Bf16`. A non-finite `eps` is
/// [`OjasError::NonFinite`], checked after the operands and before the
/// shapes, where every backend checks it today.
pub fn rms_norm_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = RMS_NORM_FORWARD;
    norm_operands(OP, &[input, weight])?;
    rms_layout(OP, input, weight, eps)
}

/// [`crate::BackendModule::rms_norm_backward`]: `grad_output` shaped like `input`
/// (checked before `eps` and the weight), then as the forward.
pub fn rms_norm_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = RMS_NORM_BACKWARD;
    norm_operands(OP, &[input, weight, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    rms_layout(OP, input, weight, eps)
}

/// [`crate::BackendModule::rms_qk_norm_forward`]: [`rms_norm_forward_dims`] of
/// `(q, q_weight)` and then of `(k, k_weight)`, both before either norm runs.
/// Refusals name `rms_norm_forward`, as every backend's composition does.
pub fn rms_qk_norm_forward_dims(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    eps: f32,
) -> Result<(RmsDims, RmsDims), OjasError> {
    let qd = rms_norm_forward_dims(q, q_weight, eps)?;
    let kd = rms_norm_forward_dims(k, k_weight, eps)?;
    Ok((qd, kd))
}

/// [`crate::BackendModule::rms_qkv_norm_forward`]: validates `q`, `k`, `v` (each `F32` or `Bf16`,
/// matching its own weight when given; rank >= 1),
/// optional `q_weight` (`[dim_q]`), optional `k_weight` (`[dim_k]`), and finite `eps`.
pub fn rms_qkv_norm_forward_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_weight: Option<&Tensor>,
    k_weight: Option<&Tensor>,
    eps: f32,
) -> Result<(RmsDims, RmsDims, RmsDims), OjasError> {
    const OP: &str = "rms_qkv_norm_forward";
    let qd = match q_weight {
        Some(qw) => rms_norm_forward_dims(q, qw, eps)?,
        None => rms_weightless_dims(OP, q, eps)?,
    };
    let kd = match k_weight {
        Some(kw) => rms_norm_forward_dims(k, kw, eps)?,
        None => rms_weightless_dims(OP, k, eps)?,
    };
    let vd = rms_weightless_dims(OP, v, eps)?;
    Ok((qd, kd, vd))
}

fn rms_weightless_dims(op: &'static str, x: &Tensor, eps: f32) -> Result<RmsDims, OjasError> {
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    norm_operand(op, x)?;
    let (lead, dim) = split_last(op, x.shape(), "rms_norm input rank 0")?;
    Ok(RmsDims {
        rows: f32_product(op, lead)?,
        dim,
    })
}

/// [`crate::BackendModule::rms_qk_norm_backward`]: [`rms_norm_backward_dims`] of
/// `(q, q_weight, grad_q)` and then of `(k, k_weight, grad_k)`. Refusals name
/// `rms_norm_backward`.
#[allow(clippy::too_many_arguments)]
pub fn rms_qk_norm_backward_dims(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    grad_q: &Tensor,
    grad_k: &Tensor,
    eps: f32,
) -> Result<(RmsDims, RmsDims), OjasError> {
    let qd = rms_norm_backward_dims(q, q_weight, grad_q, eps)?;
    let kd = rms_norm_backward_dims(k, k_weight, grad_k, eps)?;
    Ok((qd, kd))
}

fn rope_dims(
    op: &'static str,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<RopeDims, OjasError> {
    pointwise_operand(op, x)?;
    f32_operands(op, &[cos, sin])?;
    let (xs, c, s) = (x.shape(), cos.shape(), sin.shape());
    if c != s {
        return Err(refuse(op, format!("cos shape {c:?} != sin shape {s:?}")));
    }
    let (lead, dim) = split_last(op, xs, "rope input rank 0")?;
    if dim % 2 != 0 {
        return Err(refuse(op, format!("rope last dim {dim} is odd")));
    }
    let rows = f32_product(op, lead)?;
    let layout = match (xs, c) {
        _ if c == xs => RopeLayout::Same,
        (&[_, time, heads, _], &[c_time, c_dim]) if c_time == time && c_dim == dim => {
            RopeLayout::TimeDim { time, heads }
        }
        (&[batch, time, heads, _], &[c_batch, c_time, c_dim])
            if c_batch == batch && c_time == time && c_dim == dim =>
        {
            RopeLayout::BatchTimeDim { batch, time, heads }
        }
        _ => {
            return Err(refuse(
                op,
                format!("cos/sin shape {c:?} does not broadcast onto {xs:?}"),
            ))
        }
    };
    Ok(RopeDims { rows, dim, layout })
}

/// [`crate::BackendModule::rope_half_split_forward`]: `F32` `x` `[..., dim]` (rank 1
/// or more, `dim` even), `cos` and `sin` of equal shape, either `x`'s shape
/// or `[T, dim]` against an `x` of `[B, T, H, dim]`.
pub fn rope_half_split_forward_dims(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<RopeDims, OjasError> {
    rope_dims(ROPE_FORWARD, x, cos, sin)
}

/// [`crate::BackendModule::rope_half_split_backward`]: the forward's rules with
/// `grad_output` in place of `x`.
pub fn rope_half_split_backward_dims(
    grad_output: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<RopeDims, OjasError> {
    rope_dims(ROPE_BACKWARD, grad_output, cos, sin)
}

fn sdpa_dims(op: &'static str, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<SdpaDims, OjasError> {
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    let &[batch, heads, seq, head_dim] = qs else {
        return Err(refuse(
            op,
            format!(
                "sdpa query rank {} != 4 [B, H, T, D] (got shape {qs:?})",
                qs.len()
            ),
        ));
    };
    // K and V are one shape. A mismatch is a shape error even when each
    // would be a legal KV layout against Q on its own.
    if ks != vs {
        return Err(refuse(op, format!("sdpa k {ks:?} and v {vs:?} differ")));
    }
    let &[kb, kv_heads, kseq, kd] = ks else {
        return Err(refuse(
            op,
            format!(
                "sdpa shapes q {qs:?} k {ks:?} v {vs:?} differ: k/v rank {} != 4 [B, Hkv, T, D]",
                ks.len()
            ),
        ));
    };
    // Equal shapes, including zero query heads and zero KV heads, stay
    // multi-head. Grouping is checked only when the head counts differ, so
    // `0 % 0` never runs.
    let grouped = kv_heads != heads;
    let bad_group =
        grouped && (kv_heads == 0 || heads == 0 || kv_heads > heads || heads % kv_heads != 0);
    let bad_axes = kb != batch || kseq != seq || kd != head_dim;
    if bad_axes || bad_group {
        let reason = match (bad_axes, bad_group) {
            (true, true) => format!(
                "expected matching [B, _, T, D] = [{batch}, _, {seq}, {head_dim}] and query heads {heads} divisible by kv heads {kv_heads} (GQA requires H % Hkv == 0 and Hkv <= H)"
            ),
            (false, true) => format!(
                "query heads {heads} must be a positive multiple of kv heads {kv_heads} (GQA requires H % Hkv == 0 and Hkv <= H)"
            ),
            (true, false) => {
                format!("expected matching [B, _, T, D] = [{batch}, _, {seq}, {head_dim}]")
            }
            (false, false) => unreachable!(),
        };
        return Err(refuse(
            op,
            format!("sdpa shapes q {qs:?} k {ks:?} v {vs:?} differ: {reason}"),
        ));
    }
    Ok(SdpaDims {
        batch,
        heads,
        kv_heads,
        seq,
        head_dim,
    })
}

/// A sliding window keeps at least the query's own key.
fn sdpa_window(op: &'static str, window: Option<usize>) -> Result<(), OjasError> {
    if window == Some(0) {
        return Err(refuse(op, "sdpa window must be at least 1"));
    }
    Ok(())
}

/// [`crate::BackendModule::causal_sdpa_forward`]: `q`, `k` and `v` each `F32` or
/// `Bf16`; the output and log-sum-exp are `F32`. Query is
/// rank 4 `[B, H, T, D]`; K and V are `[B, Hkv, T, D]` with the same batch,
/// sequence and head dimension, and `H` a positive multiple of `Hkv`. A
/// window, when given, is at least 1. The head-dimension limit of a device
/// is the backend's.
pub fn causal_sdpa_forward_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    window: Option<usize>,
) -> Result<SdpaDims, OjasError> {
    const OP: &str = SDPA_FORWARD;
    matmul_operands(OP, &[q, k, v])?;
    sdpa_window(OP, window)?;
    sdpa_dims(OP, q, k, v)
}

/// `grad_output` is shaped like `q`: the first rule of
/// [`causal_sdpa_backward_dims`], also checked by
/// [`crate::BackendModule::causal_sdpa_backward_recompute`] before its forward.
pub fn causal_sdpa_grad_shape(q: &Tensor, grad_output: &Tensor) -> Result<(), OjasError> {
    if grad_output.shape() != q.shape() {
        return Err(refuse(
            SDPA_BACKWARD,
            format!(
                "sdpa grad shape {:?} != query {:?}",
                grad_output.shape(),
                q.shape()
            ),
        ));
    }
    Ok(())
}

/// [`crate::BackendModule::causal_sdpa_backward`]: `lse` `F32`, every other
/// operand `F32` or `Bf16`, checked in argument order; the gradients are
/// `F32`. `grad_output` shaped like `q` (checked first), then `output` shaped like
/// `q` and `lse` `[B, H, T]` (`q`'s shape without its last axis), then as the
/// forward.
pub fn causal_sdpa_backward_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    output: &Tensor,
    lse: &Tensor,
    grad_output: &Tensor,
    window: Option<usize>,
) -> Result<SdpaDims, OjasError> {
    const OP: &str = SDPA_BACKWARD;
    matmul_operands(OP, &[q, k, v, output])?;
    f32_operand(OP, lse)?;
    matmul_operand(OP, grad_output)?;
    causal_sdpa_grad_shape(q, grad_output)?;
    if output.shape() != q.shape() {
        return Err(refuse(
            OP,
            format!(
                "sdpa output shape {:?} != query {:?}",
                output.shape(),
                q.shape()
            ),
        ));
    }
    let rows = &q.shape()[..q.shape().len().saturating_sub(1)];
    if lse.shape() != rows {
        return Err(refuse(
            OP,
            format!("sdpa lse shape {:?} != {rows:?}", lse.shape()),
        ));
    }
    sdpa_window(OP, window)?;
    sdpa_dims(OP, q, k, v)
}

fn gate_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    attn_out: &Tensor,
) -> Result<GateDims, OjasError> {
    let (x, w, b, a) = (
        input.shape(),
        weight.shape(),
        bias.shape(),
        attn_out.shape(),
    );
    let &[heads, w_in] = w else {
        return Err(refuse(
            op,
            format!("gate weight must be [n_head, d_model], got shape {w:?}"),
        ));
    };
    let (x_lead, d_model) = split_last(op, x, "gate input rank 0")?;
    if w_in != d_model {
        return Err(refuse(
            op,
            format!("gate weight in {w_in} != input dim {d_model} (input {x:?}, weight {w:?})"),
        ));
    }
    if b != [heads] {
        return Err(refuse(op, format!("gate bias {b:?} != [{heads}]")));
    }
    // `x` has rank 1 or more here, so a matching `a` has rank 2 or more.
    if a.len() != x.len() + 1 {
        return Err(refuse(
            op,
            format!("gate attn rank must be input rank + 1 (attn {a:?}, input {x:?})"),
        ));
    }
    let (a_lead, a_tail) = a.split_at(a.len() - 2);
    let &[a_heads, head_dim] = a_tail else {
        return Err(refuse(
            op,
            format!("gate attn rank must be input rank + 1 (attn {a:?}, input {x:?})"),
        ));
    };
    if a_heads != heads {
        return Err(refuse(
            op,
            format!(
                "gate attn head axis {a_heads} != weight rows {heads} (attn {a:?}, weight {w:?})"
            ),
        ));
    }
    if a_lead != x_lead {
        return Err(refuse(
            op,
            format!("gate attn prefix {a_lead:?} does not match input prefix {x_lead:?} (attn {a:?}, input {x:?})"),
        ));
    }
    Ok(GateDims {
        rows: f32_product(op, x_lead)?,
        d_model,
        heads,
        head_dim,
    })
}

/// [`crate::BackendModule::per_head_sigmoid_gate_forward`]: all `F32`; `weight`
/// `[heads, d_model]`, `input` `[..., d_model]` (rank 1 or more), `bias`
/// `[heads]`, `attn_out` `[..., heads, head_dim]` with `input`'s leading
/// axes. The output is shaped like `attn_out`.
pub fn per_head_sigmoid_gate_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    attn_out: &Tensor,
) -> Result<GateDims, OjasError> {
    const OP: &str = GATE_FORWARD;
    f32_operands(OP, &[input, weight, bias, attn_out])?;
    gate_layout(OP, input, weight, bias, attn_out)
}

/// [`crate::BackendModule::per_head_sigmoid_gate_backward`]: `grad_output` shaped
/// like `attn_out` (checked first), then as the forward.
pub fn per_head_sigmoid_gate_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    attn_out: &Tensor,
    grad_output: &Tensor,
) -> Result<GateDims, OjasError> {
    const OP: &str = GATE_BACKWARD;
    f32_operands(OP, &[input, weight, bias, attn_out, grad_output])?;
    same(OP, attn_out.shape(), grad_output.shape())?;
    gate_layout(OP, input, weight, bias, attn_out)
}

/// Validate cumulative segment lengths `cu_seqlens` for a packed `[1, total_seq, ...]`
/// sequence: must have at least 2 entries, start at 0, strictly increase, and end at
/// `total_seq`. Returns the number of segments `S = cu_seqlens.len() - 1`.
pub fn validate_cu_seqlens(
    op: &'static str,
    cu_seqlens: &[u32],
    total_seq: usize,
) -> Result<usize, OjasError> {
    if cu_seqlens.len() < 2 {
        return Err(refuse(op, "cu_seqlens must have at least 2 entries [0, T]"));
    }
    if cu_seqlens[0] != 0 {
        return Err(refuse(
            op,
            format!("cu_seqlens[0] is {}, expected 0", cu_seqlens[0]),
        ));
    }
    for (i, w) in cu_seqlens.windows(2).enumerate() {
        if w[1] <= w[0] {
            return Err(refuse(
                op,
                format!(
                    "cu_seqlens segment {i} is empty or non-increasing ({} -> {})",
                    w[0], w[1]
                ),
            ));
        }
    }
    let last = *cu_seqlens.last().unwrap() as usize;
    if last != total_seq {
        return Err(refuse(
            op,
            format!("cu_seqlens ends at {last}, expected total seq {total_seq}"),
        ));
    }
    Ok(cu_seqlens.len() - 1)
}

fn gdn_layout(op: &'static str, x: &GdnInputs<'_>) -> Result<GdnDims, OjasError> {
    let &[batch, seq, heads, key_dim] = x.q.shape() else {
        return Err(refuse(op, "gdn q must be rank 4 [B, T, H, Dk]"));
    };
    if x.k.shape() != x.q.shape() {
        return Err(refuse(
            op,
            format!("gdn k {:?} != q {:?}", x.k.shape(), x.q.shape()),
        ));
    }
    let &[vb, vt, vh, value_dim] = x.v.shape() else {
        return Err(refuse(op, "gdn v must be rank 4 [B, T, H, Dv]"));
    };
    if [vb, vt, vh] != [batch, seq, heads] {
        return Err(refuse(
            op,
            format!(
                "gdn v {:?} does not share q's [B, T, H] {:?}",
                x.v.shape(),
                [batch, seq, heads]
            ),
        ));
    }
    for (name, t) in [("g", x.g), ("beta", x.beta)] {
        if t.shape() != [batch, seq, heads] {
            return Err(refuse(
                op,
                format!(
                    "gdn {name} {:?} != [B, T, H] {:?}",
                    t.shape(),
                    [batch, seq, heads]
                ),
            ));
        }
    }
    let (segments, checkpoints) = match x.cu_seqlens {
        None => (batch, seq.div_ceil(GDN_CHECKPOINT_TOKENS)),
        Some(cu) => {
            if batch != 1 {
                return Err(refuse(
                    op,
                    format!("gdn cu_seqlens requires batch == 1, got {batch}"),
                ));
            }
            let segs = validate_cu_seqlens(op, cu, seq)?;
            let mut ckpts = 0usize;
            for w in cu.windows(2) {
                let len = (w[1] - w[0]) as usize;
                ckpts = ckpts
                    .checked_add(len.div_ceil(GDN_CHECKPOINT_TOKENS))
                    .ok_or_else(|| refuse(op, "gdn packed checkpoint count overflows"))?;
            }
            (segs, ckpts)
        }
    };
    let dims = GdnDims {
        batch,
        seq,
        heads,
        key_dim,
        value_dim,
        checkpoints,
        segments,
    };
    if let Some(s0) = x.initial_state {
        if s0.shape() != dims.state_shape() {
            return Err(refuse(
                op,
                format!(
                    "gdn initial state {:?} != [B, H, Dk, Dv] {:?}",
                    s0.shape(),
                    dims.state_shape()
                ),
            ));
        }
    }
    f32_product(op, &dims.checkpoint_shape())?;
    Ok(dims)
}

fn gdn_operands<'a>(x: &GdnInputs<'a>) -> Vec<&'a Tensor> {
    let mut ts = vec![x.q, x.k, x.v, x.g, x.beta];
    ts.extend(x.initial_state);
    ts
}

/// [`crate::BackendModule::chunked_gdn_forward`]: every operand `F32`, in the order
/// `q, k, v, g, beta, initial_state`. Then `q` rank 4 `[B, T, H, Dk]`, `k`
/// shaped like `q`, `v` `[B, T, H, Dv]`, `g` and `beta` `[B, T, H]`, and
/// `initial_state` `[B, H, Dk, Dv]`. The checkpoint tensor's size fits.
/// The key and value dims a device's kernels take are the backend's.
pub fn chunked_gdn_forward_dims(inputs: GdnInputs<'_>) -> Result<GdnDims, OjasError> {
    const OP: &str = GDN_FORWARD;
    f32_operands(OP, &gdn_operands(&inputs))?;
    gdn_layout(OP, &inputs)
}

/// [`crate::BackendModule::chunked_gdn_backward`]: the forward's operands, then
/// `checkpoints`, `grad_output` and `grad_final_state`, all `F32`. Then the
/// forward's layout, `checkpoints` `[B, H, ceil(T / 64), Dk, Dv]`,
/// `grad_output` shaped like `v`, and `grad_final_state` `[B, H, Dk, Dv]`.
pub fn chunked_gdn_backward_dims(
    inputs: GdnInputs<'_>,
    checkpoints: &Tensor,
    grad_output: &Tensor,
    grad_final_state: Option<&Tensor>,
) -> Result<GdnDims, OjasError> {
    const OP: &str = GDN_BACKWARD;
    let mut ts = gdn_operands(&inputs);
    ts.push(checkpoints);
    ts.push(grad_output);
    ts.extend(grad_final_state);
    f32_operands(OP, &ts)?;
    let dims = gdn_layout(OP, &inputs)?;
    if checkpoints.shape() != dims.checkpoint_shape() {
        return Err(refuse(
            OP,
            format!(
                "gdn checkpoints {:?} != [B, H, NC, Dk, Dv] {:?}",
                checkpoints.shape(),
                dims.checkpoint_shape()
            ),
        ));
    }
    same(OP, inputs.v.shape(), grad_output.shape())?;
    if let Some(gf) = grad_final_state {
        if gf.shape() != dims.state_shape() {
            return Err(refuse(
                OP,
                format!(
                    "gdn final state grad {:?} != [B, H, Dk, Dv] {:?}",
                    gf.shape(),
                    dims.state_shape()
                ),
            ));
        }
    }
    Ok(dims)
}

/// One element of any rank: every axis is 1 (zero axes were refused).
fn is_scalar(t: &Tensor) -> bool {
    t.shape().iter().all(|&d| d == 1)
}

fn conv1d_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
) -> Result<Conv1dDims, OjasError> {
    let &[batch, time, channels] = input.shape() else {
        return Err(refuse(
            op,
            format!(
                "conv1d input rank {} != 3 [batch, time, channels]",
                input.shape().len()
            ),
        ));
    };
    let &[w_channels, width] = weight.shape() else {
        return Err(refuse(
            op,
            format!(
                "conv1d weight rank {} != 2 [channels, width]",
                weight.shape().len()
            ),
        ));
    };
    if w_channels != channels {
        return Err(refuse(
            op,
            format!("conv1d weight channels {w_channels} != input channels {channels}"),
        ));
    }
    Ok(Conv1dDims {
        batch,
        time,
        channels,
        width,
    })
}

/// [`crate::BackendModule::causal_conv1d_silu_forward`]: `input` `[batch, time,
/// channels]` and `weight` `[channels, width]`, both `F32`. The output is
/// shaped like `input`. Which widths a kernel is compiled for is the
/// device's to check.
pub fn causal_conv1d_silu_forward_dims(
    input: &Tensor,
    weight: &Tensor,
) -> Result<Conv1dDims, OjasError> {
    const OP: &str = CONV1D_FORWARD;
    f32_operands(OP, &[input, weight])?;
    conv1d_layout(OP, input, weight)
}

/// [`crate::BackendModule::causal_conv1d_silu_backward`]: the forward's operands,
/// then `grad_output` shaped like `input`.
pub fn causal_conv1d_silu_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
) -> Result<Conv1dDims, OjasError> {
    const OP: &str = CONV1D_BACKWARD;
    f32_operands(OP, &[input, weight, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    conv1d_layout(OP, input, weight)
}

/// [`crate::BackendModule::causal_conv1d_silu_packed_forward`]: `input` `[1, T, C]`,
/// `weight` `[C, K]`, both `F32`, and `cu_seqlens` `[0, T_0, ..., T]`.
pub fn causal_conv1d_silu_packed_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    cu_seqlens: &[u32],
) -> Result<Conv1dDims, OjasError> {
    const OP: &str = CONV1D_PACKED_FORWARD;
    f32_operands(OP, &[input, weight])?;
    let d = conv1d_layout(OP, input, weight)?;
    if d.batch != 1 {
        return Err(refuse(
            OP,
            format!("packed conv1d requires batch == 1, got {}", d.batch),
        ));
    }
    validate_cu_seqlens(OP, cu_seqlens, d.time)?;
    Ok(d)
}

/// [`crate::BackendModule::causal_conv1d_silu_packed_backward`]: the forward's operands
/// and `grad_output` shaped like `input`.
pub fn causal_conv1d_silu_packed_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    cu_seqlens: &[u32],
    grad_output: &Tensor,
) -> Result<Conv1dDims, OjasError> {
    const OP: &str = CONV1D_PACKED_BACKWARD;
    f32_operands(OP, &[input, weight, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    let d = conv1d_layout(OP, input, weight)?;
    if d.batch != 1 {
        return Err(refuse(
            OP,
            format!("packed conv1d requires batch == 1, got {}", d.batch),
        ));
    }
    validate_cu_seqlens(OP, cu_seqlens, d.time)?;
    Ok(d)
}

/// [`crate::BackendModule::gated_rms_norm_forward`]: `input` and `gate` of one
/// shape, rank 1 or more, `weight` `[dim]` for the last axis `dim`, all
/// matching `F32` or `Bf16`; `eps` finite. Rows are every leading axis (a head is a row).
pub fn gated_rms_norm_forward_dims(
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = GATED_RMS_FORWARD;
    norm_operands(OP, &[input, gate, weight])?;
    same(OP, input.shape(), gate.shape())?;
    rms_layout(OP, input, weight, eps)
}

/// [`crate::BackendModule::gated_rms_norm_backward`]: the forward's operands,
/// then `grad_output` shaped like `input`.
pub fn gated_rms_norm_backward_dims(
    input: &Tensor,
    gate: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = GATED_RMS_BACKWARD;
    norm_operands(OP, &[input, gate, weight, grad_output])?;
    same(OP, input.shape(), gate.shape())?;
    same(OP, input.shape(), grad_output.shape())?;
    rms_layout(OP, input, weight, eps)
}

fn rope_partial_layout(
    op: &'static str,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<PartialRopeDims, OjasError> {
    pointwise_operand(op, x)?;
    f32_operands(op, &[cos, sin])?;
    let (c, s) = (cos.shape(), sin.shape());
    if c != s {
        return Err(refuse(op, format!("cos shape {c:?} != sin shape {s:?}")));
    }
    let &[batch, time, heads, dim] = x.shape() else {
        return Err(refuse(
            op,
            format!(
                "partial rope input rank {} != 4 [batch, time, heads, head_dim]",
                x.shape().len()
            ),
        ));
    };
    let &[c_time, rotary] = c else {
        return Err(refuse(
            op,
            format!("cos/sin {c:?} are not [time, rotary_dim]"),
        ));
    };
    if c_time != time {
        return Err(refuse(
            op,
            format!("cos/sin hold {c_time} positions for {time}"),
        ));
    }
    if !rotary.is_multiple_of(2) || rotary > dim {
        return Err(refuse(
            op,
            format!("rotary_dim {rotary} must be even and at most head_dim {dim}"),
        ));
    }
    Ok(PartialRopeDims {
        rows: f32_product(op, &[batch, time, heads])?,
        time,
        heads,
        dim,
        rotary,
    })
}

/// [`crate::BackendModule::rope_partial_forward`]: `x` `[batch, time, heads,
/// head_dim]`, `cos` and `sin` `[time, rotary_dim]` with `rotary_dim` even
/// and at most `head_dim`, all `F32`.
pub fn rope_partial_forward_dims(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<PartialRopeDims, OjasError> {
    rope_partial_layout(ROPE_PARTIAL_FORWARD, x, cos, sin)
}

/// [`crate::BackendModule::rope_partial_backward`]: `grad_output` in place of `x`.
pub fn rope_partial_backward_dims(
    grad_output: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<PartialRopeDims, OjasError> {
    rope_partial_layout(ROPE_PARTIAL_BACKWARD, grad_output, cos, sin)
}

/// [`crate::BackendModule::value_residual_blend_forward`]: all `F32`, `lambda` one
/// element of any rank, `value0` shaped like `value`. Returns the element
/// count of `value`.
pub fn value_residual_blend_forward_dims(
    value: &Tensor,
    value0: &Tensor,
    lambda: &Tensor,
) -> Result<usize, OjasError> {
    const OP: &str = VALUE_RESIDUAL_FORWARD;
    f32_operands(OP, &[value, value0, lambda])?;
    if !is_scalar(lambda) {
        return Err(refuse(OP, "expected a scalar tensor"));
    }
    same(OP, value.shape(), value0.shape())?;
    f32_product(OP, value.shape())
}

/// [`crate::BackendModule::value_residual_blend_backward`]: as the forward, plus
/// `grad_output` shaped like `value`.
pub fn value_residual_blend_backward_dims(
    value: &Tensor,
    value0: &Tensor,
    lambda: &Tensor,
    grad_output: &Tensor,
) -> Result<usize, OjasError> {
    const OP: &str = VALUE_RESIDUAL_BACKWARD;
    f32_operands(OP, &[value, value0, lambda, grad_output])?;
    if !is_scalar(lambda) {
        return Err(refuse(OP, "value residual lambda must be a scalar"));
    }
    same(OP, value.shape(), value0.shape())?;
    same(OP, value.shape(), grad_output.shape())?;
    f32_product(OP, value.shape())
}

/// [`crate::BackendFloat::silu_forward`]: one `F32`, `Bf16`, or `F16` tensor
/// of any rank (possibly non-contiguous). Returns its element count.
pub fn silu_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_pointwise_unary_dims(SILU_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::silu_backward`]: `grad_output` shaped like `input`, all `F32`, all `Bf16` or all `F16`.
pub fn silu_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape_pointwise(SILU_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendModule::swiglu_forward`]: `gate` and `up` of identical shape, all `F32`, all `Bf16` or all `F16`.
/// Returns the element count.
pub fn swiglu_forward_dims(gate: &Tensor, up: &Tensor) -> Result<usize, OjasError> {
    same_shape_pointwise(SWIGLU_FORWARD, &[gate, up])
}

/// [`crate::BackendModule::swiglu_backward`]: `gate`, `up`, and `grad_output` of identical shape,
/// all `F32`, all `Bf16` or all `F16`. Returns the element count.
pub fn swiglu_backward_dims(
    gate: &Tensor,
    up: &Tensor,
    grad_output: &Tensor,
) -> Result<usize, OjasError> {
    same_shape_pointwise(SWIGLU_BACKWARD, &[gate, up, grad_output])
}

/// [`crate::BackendFloat::sigmoid_forward`]: one `F32` or `F16` tensor of any rank
/// (possibly non-contiguous). Returns its element count.
pub fn sigmoid_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_unary_dims(SIGMOID_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::sigmoid_backward`]: `grad_output` shaped like `input`.
pub fn sigmoid_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(SIGMOID_BACKWARD, &[input, grad_output])
}

fn gdn_decay_layout(
    op: &'static str,
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
) -> Result<GdnDecayDims, OjasError> {
    f32_operands(op, &[a, a_log, dt_bias])?;
    let (lead, heads) = split_last(op, a.shape(), "gdn log decay input must have rank >= 1")?;
    for (name, t) in [("a_log", a_log), ("dt_bias", dt_bias)] {
        if t.shape() != [heads] {
            return Err(refuse(
                op,
                format!("{name} shape {:?} is not [{heads}]", t.shape()),
            ));
        }
    }
    Ok(GdnDecayDims {
        rows: f32_product(op, lead)?,
        heads,
    })
}

/// [`crate::BackendModule::gdn_log_decay_forward`]: `a` `[..., heads]` of rank 1
/// or more, `a_log` and `dt_bias` `[heads]`, all `F32`.
pub fn gdn_log_decay_forward_dims(
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
) -> Result<GdnDecayDims, OjasError> {
    gdn_decay_layout(GDN_DECAY_FORWARD, a, a_log, dt_bias)
}

/// [`crate::BackendModule::gdn_log_decay_backward`]: the forward's operands, then
/// `grad_output` shaped like `a`.
pub fn gdn_log_decay_backward_dims(
    a: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    grad_output: &Tensor,
) -> Result<GdnDecayDims, OjasError> {
    const OP: &str = GDN_DECAY_BACKWARD;
    f32_operand(OP, grad_output)?;
    let dims = gdn_decay_layout(OP, a, a_log, dt_bias)?;
    same(OP, a.shape(), grad_output.shape())?;
    Ok(dims)
}

/// [`crate::BackendFloat::mul_forward`]: `a` and `b` (`F32`, `Bf16`, or `F16`),
/// general NumPy-style broadcastable shapes and strided views.
pub fn mul_forward_dims(a: &Tensor, b: &Tensor) -> Result<StridedBroadcastDims, OjasError> {
    strided_pointwise_broadcast_dims(MUL_FORWARD, a, b)
}

/// [`crate::BackendFloat::mul_backward`]: `a`, `b`, and `grad_output` shaped like their broadcast.
pub fn mul_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    strided_pointwise_broadcast_backward_dims(MUL_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::residual_add_forward`]: `x` and `y` (`F32`, `Bf16`, or `F16`),
/// general NumPy-style broadcastable shapes and strided views.
pub fn residual_add_forward_dims(
    x: &Tensor,
    y: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    strided_pointwise_broadcast_dims(ADD_FORWARD, x, y)
}

/// [`crate::BackendFloat::residual_add_backward`]: `x`, `y`, and `grad_output`
/// shaped like their broadcast.
pub fn residual_add_backward_dims(
    x: &Tensor,
    y: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    strided_pointwise_broadcast_backward_dims(ADD_BACKWARD, x, y, grad_output)
}

/// [`crate::BackendOptim::accumulate_grad`]: `grad` shaped like `acc`, both `F32`
/// (the rules of [`residual_add_forward_dims`], reported as
/// `accumulate_grad`). Returns the element count.
pub fn accumulate_grad_dims(acc: &Tensor, grad: &Tensor) -> Result<usize, OjasError> {
    same_shape(ACCUMULATE_GRAD, &[acc, grad])
}

/// [`crate::BackendOptim::scale_grad`]: an `F32` `grad` of any rank. Returns the
/// element count.
pub fn scale_grad_dims(grad: &Tensor) -> Result<usize, OjasError> {
    f32_operand(SCALE_GRAD, grad)
}

/// [`crate::BackendModule::layer_norm_forward`]: `input` `[..., dim]` of rank 1 or
/// more, `weight` and `bias` `[dim]`, all matching `F32` or `Bf16`. Returns the row count and
/// `dim`; a non-finite `eps` is [`OjasError::NonFinite`], as for RMSNorm.
pub fn layer_norm_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = LAYER_NORM_FORWARD;
    norm_operands(OP, &[input, weight, bias])?;
    layer_norm_layout(OP, input, weight, bias, eps)
}

/// The shapes and `eps` of a LayerNorm over the last axis, after the
/// operands' own rules, for the forward and the backward.
fn layer_norm_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    let (lead, dim) = split_last(op, input.shape(), "layer_norm input rank 0")?;
    for (name, t) in [("weight", weight), ("bias", bias)] {
        if t.shape() != [dim] {
            return Err(refuse(
                op,
                format!("{name} shape {:?} is not [{dim}]", t.shape()),
            ));
        }
    }
    Ok(RmsDims {
        rows: f32_product(op, lead)?,
        dim,
    })
}

/// [`crate::BackendModule::layer_norm_backward`]: `grad_output` shaped like
/// `input` (checked before `eps` and the weight and bias, as
/// [`rms_norm_backward_dims`] does), then as the forward.
pub fn layer_norm_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = LAYER_NORM_BACKWARD;
    norm_operands(OP, &[input, weight, bias, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    layer_norm_layout(OP, input, weight, bias, eps)
}

/// For [`crate::BackendModule::channel_layer_norm_forward`]: `input`
/// `[batch, channels, *spatial]` of rank 2 or more (`[N, C]`, `[N, C, L]`,
/// `[N, C, H, W]`), `weight` and `bias` `[channels]`, all `F32`.
pub fn channel_layer_norm_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<ChannelNormDims, OjasError> {
    const OP: &str = CHANNEL_LAYER_NORM_FORWARD;
    f32_operands(OP, &[input, weight, bias])?;
    channel_norm_layout(OP, input, weight, bias, eps)
}

/// The shapes and `eps` of a LayerNorm across the channel axis, after the
/// operands' own rules, for the forward and the backward.
fn channel_norm_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<ChannelNormDims, OjasError> {
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    let shape = input.shape();
    if shape.len() < 2 {
        return Err(refuse(
            op,
            format!("input rank {} < 2 ([batch, channels, ...])", shape.len()),
        ));
    }
    let channels = shape[1];
    for (name, t) in [("weight", weight), ("bias", bias)] {
        if t.shape() != [channels] {
            return Err(refuse(
                op,
                format!("{name} shape {:?} is not [{channels}]", t.shape()),
            ));
        }
    }
    f32_product(op, shape)?;
    Ok(ChannelNormDims {
        batch: shape[0],
        channels,
        spatial: shape[2..].iter().product(),
    })
}

/// [`crate::BackendModule::channel_layer_norm_backward`]: `grad_output` shaped
/// like `input`, then as the forward.
pub fn channel_layer_norm_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<ChannelNormDims, OjasError> {
    const OP: &str = CHANNEL_LAYER_NORM_BACKWARD;
    f32_operands(OP, &[input, weight, bias, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    channel_norm_layout(OP, input, weight, bias, eps)
}

/// [`crate::BackendModule::group_norm_forward`]: `input` `[N, C, H, W]`, `weight`
/// and `bias` `[C]`, all `F32`. Refused in this order, after the per-operand
/// rules: a rank other than 4, `groups` of 0 ([`OjasError::OutOfRange`]), a
/// `C` that `groups` does not divide, a `weight` or `bias` that is not `[C]`,
/// then `eps`: non-finite is [`OjasError::NonFinite`] and one that is not
/// above 0 is [`OjasError::OutOfRange`] (a constant group has variance 0, so
/// `eps` is what keeps its reciprocal deviation finite).
pub fn group_norm_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    groups: usize,
    eps: f32,
) -> Result<GroupNormDims, OjasError> {
    const OP: &str = GROUP_NORM_FORWARD;
    f32_operands(OP, &[input, weight, bias])?;
    group_norm_layout(OP, input, weight, bias, groups, eps)
}

/// [`crate::BackendModule::group_norm_backward`]: `grad_output` shaped like
/// `input` (checked after the operands' own rules and before the rest, as
/// [`layer_norm_backward_dims`] does), then as the forward.
pub fn group_norm_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
    groups: usize,
    eps: f32,
) -> Result<GroupNormDims, OjasError> {
    const OP: &str = GROUP_NORM_BACKWARD;
    f32_operands(OP, &[input, weight, bias, grad_output])?;
    same(OP, input.shape(), grad_output.shape())?;
    group_norm_layout(OP, input, weight, bias, groups, eps)
}

/// The rules the GroupNorm forward and backward share, after the
/// per-operand dtype checks.
fn group_norm_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    groups: usize,
    eps: f32,
) -> Result<GroupNormDims, OjasError> {
    let shape = input.shape();
    let &[batch, channels, height, width] = shape else {
        return Err(refuse(
            op,
            format!("input rank {} is not 4 ([N, C, H, W])", shape.len()),
        ));
    };
    if groups == 0 {
        return Err(too_large(op, "groups 0 is not in 1..=channels"));
    }
    if !channels.is_multiple_of(groups) {
        return Err(refuse(
            op,
            format!("{channels} channels are not divisible into {groups} groups"),
        ));
    }
    for (name, t) in [("weight", weight), ("bias", bias)] {
        if t.shape() != [channels] {
            return Err(refuse(
                op,
                format!("{name} shape {:?} is not [{channels}]", t.shape()),
            ));
        }
    }
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if eps <= 0.0 {
        return Err(too_large(op, format!("eps {eps} is not above 0")));
    }
    f32_product(op, shape)?;
    Ok(GroupNormDims {
        batch,
        channels,
        groups,
        spatial: height * width,
    })
}

/// [`crate::BackendFloat::gelu_erf_forward`]: one `F32`, `Bf16`, or `F16` tensor
/// of any rank (possibly non-contiguous). Returns its element count.
pub fn gelu_erf_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_pointwise_unary_dims(GELU_ERF_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::gelu_erf_backward`]: `grad_output` shaped like `input`,
/// all `F32`, all `Bf16` or all `F16`. Returns the element count.
pub fn gelu_erf_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape_pointwise(GELU_ERF_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendFloat::gelu_tanh_forward`]: the contract of
/// [`gelu_erf_forward_dims`] under this op's name.
pub fn gelu_tanh_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_pointwise_unary_dims(GELU_TANH_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::gelu_tanh_backward`]: the contract of
/// [`gelu_erf_backward_dims`] under this op's name.
pub fn gelu_tanh_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape_pointwise(GELU_TANH_BACKWARD, &[input, grad_output])
}

/// Dimensions of [`crate::BackendFloat::seq_mean_forward`]: `x` is `[batch, seq,
/// dim]` and the output `[batch, dim]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqMeanDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// Seq (`seq`).
    pub seq: usize,
    /// Dim (`dim`).
    pub dim: usize,
}

/// The operands [`seq_mean_forward_dims`] and [`seq_mean_backward_dims`]
/// share: `x` `[B, T, D]` `F32` and `key_lens` `U32` `[B]`, checked in that
/// order (dtype, then no zero extent, then size) and then the rank of `x`
/// and the shape of `key_lens`. A length above `T` is `T`, so no length is
/// out of range. Refusals name `op`, so each op names itself.
fn seq_mean_dims(
    op: &'static str,
    x: &Tensor,
    key_lens: &Tensor,
) -> Result<SeqMeanDims, OjasError> {
    f32_operand(op, x)?;
    operand(op, key_lens, DType::U32)?;
    let &[batch, seq, dim] = x.shape() else {
        return Err(refuse(
            op,
            format!("seq_mean x rank {} != 3 [B, T, D]", x.shape().len()),
        ));
    };
    if key_lens.shape() != [batch] {
        return Err(refuse(
            op,
            format!("seq_mean key_lens {:?} != [{batch}]", key_lens.shape()),
        ));
    }
    Ok(SeqMeanDims { batch, seq, dim })
}

/// [`crate::BackendFloat::seq_mean_forward`]: `seq_mean_dims` and then the
/// `[B, D]` output's size.
pub fn seq_mean_forward_dims(x: &Tensor, key_lens: &Tensor) -> Result<SeqMeanDims, OjasError> {
    const OP: &str = SEQ_MEAN_FORWARD;
    let dims = seq_mean_dims(OP, x, key_lens)?;
    f32_product(OP, &[dims.batch, dims.dim])?;
    Ok(dims)
}

/// [`crate::BackendFloat::seq_mean_backward`]: `seq_mean_dims` on the forward's
/// `x` and `key_lens`, then `grad_output` `F32` `[B, D]` (the forward's
/// output shape), then the `[B, T, D]` gradient's size. `x` is taken for its
/// shape and its `key_lens` pairing; the backward reads none of its values.
pub fn seq_mean_backward_dims(
    x: &Tensor,
    key_lens: &Tensor,
    grad_output: &Tensor,
) -> Result<SeqMeanDims, OjasError> {
    const OP: &str = SEQ_MEAN_BACKWARD;
    let dims = seq_mean_dims(OP, x, key_lens)?;
    f32_operand(OP, grad_output)?;
    if grad_output.shape() != [dims.batch, dims.dim] {
        return Err(refuse(
            OP,
            format!(
                "seq_mean grad_output {:?} != [{}, {}]",
                grad_output.shape(),
                dims.batch,
                dims.dim
            ),
        ));
    }
    f32_product(OP, &[dims.batch, dims.seq, dims.dim])?;
    Ok(dims)
}

/// The operand and `eps` [`l2_normalize_forward_dims`] and
/// [`l2_normalize_backward_dims`] share: `x` `[rows, dim]` `F32`, then
/// `eps`: non-finite is [`OjasError::NonFinite`] and one that is not above 0
/// is [`OjasError::OutOfRange`] (a zero row's divisor is `eps`, so `eps` is
/// what keeps it finite). Refusals name `op`, so each op names itself.
fn l2_normalize_dims(op: &'static str, x: &Tensor, eps: f32) -> Result<RmsDims, OjasError> {
    f32_operand(op, x)?;
    let &[rows, dim] = x.shape() else {
        return Err(refuse(
            op,
            format!("l2_normalize x rank {} != 2 [rows, dim]", x.shape().len()),
        ));
    };
    if !eps.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if eps <= 0.0 {
        return Err(too_large(op, format!("eps {eps} is not above 0")));
    }
    Ok(RmsDims { rows, dim })
}

/// [`crate::BackendFloat::l2_normalize_forward`]: [`l2_normalize_dims`].
pub fn l2_normalize_forward_dims(x: &Tensor, eps: f32) -> Result<RmsDims, OjasError> {
    l2_normalize_dims(L2_NORMALIZE_FORWARD, x, eps)
}

/// [`crate::BackendFloat::l2_normalize_backward`]: `l2_normalize_dims` on the
/// forward's `x` and `eps`, then `grad_output`, which is `F32` of `x`'s
/// shape. The gradient is formed from `x` (the norm is recomputed), so the
/// forward's output is not an operand.
pub fn l2_normalize_backward_dims(
    x: &Tensor,
    grad_output: &Tensor,
    eps: f32,
) -> Result<RmsDims, OjasError> {
    const OP: &str = L2_NORMALIZE_BACKWARD;
    let dims = l2_normalize_dims(OP, x, eps)?;
    f32_operand(OP, grad_output)?;
    same(OP, x.shape(), grad_output.shape())?;
    Ok(dims)
}

/// [`crate::BackendFloat::relu_forward`]: one `F32`, `Bf16`, or `F16` tensor
/// of any rank (possibly non-contiguous). Returns its element count.
pub fn relu_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_pointwise_unary_dims(RELU_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::relu_backward`]: `grad_output` shaped like `input`, all `F32`, all `Bf16` or all `F16`.
pub fn relu_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape_pointwise(RELU_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendFloat::tanh_forward`]: one `F32` or `F16` tensor of any rank
/// (possibly non-contiguous). Returns its element count.
pub fn tanh_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_unary_dims(TANH_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::tanh_backward`]: `grad_output` shaped like the
/// forward's `output`. Returns the element count.
pub fn tanh_backward_dims(output: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(TANH_BACKWARD, &[output, grad_output])
}

/// [`crate::BackendFloat::sub_forward`]: `a` and `b` (`F32` or `F16`),
/// general NumPy-style broadcastable shapes and strided views.
pub fn sub_forward_dims(a: &Tensor, b: &Tensor) -> Result<StridedBroadcastDims, OjasError> {
    strided_broadcast_dims(SUB_FORWARD, a, b)
}

/// [`crate::BackendFloat::sub_backward`]: `a`, `b`, `grad_output` shaped like their broadcast.
pub fn sub_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    strided_broadcast_backward_dims(SUB_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::div_forward`]: `a` and `b` (`F32` or `F16`),
/// general NumPy-style broadcastable shapes and strided views.
pub fn div_forward_dims(a: &Tensor, b: &Tensor) -> Result<StridedBroadcastDims, OjasError> {
    strided_broadcast_dims(DIV_FORWARD, a, b)
}

/// [`crate::BackendFloat::div_backward`]: `a`, `b`, `grad_output` shaped like their broadcast.
pub fn div_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<StridedBroadcastDims, OjasError> {
    strided_broadcast_backward_dims(DIV_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::pow_forward`]: one `F32` or `F16` tensor (possibly
/// non-contiguous) and a finite `exponent`.
pub fn pow_forward_dims(input: &Tensor, exponent: f32) -> Result<usize, OjasError> {
    let n = strided_unary_dims(POW_FORWARD, input)?.elems;
    if !exponent.is_finite() {
        return Err(OjasError::NonFinite { op: POW_FORWARD });
    }
    Ok(n)
}

/// [`crate::BackendFloat::pow_backward`]: `input`, `grad_output` of one shape, and finite `exponent`.
pub fn pow_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    exponent: f32,
) -> Result<usize, OjasError> {
    let n = same_shape(POW_BACKWARD, &[input, grad_output])?;
    if !exponent.is_finite() {
        return Err(OjasError::NonFinite { op: POW_BACKWARD });
    }
    Ok(n)
}

/// [`crate::BackendFloat::sqrt_forward`]: one `F32` or `F16` tensor (possibly non-contiguous).
pub fn sqrt_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_unary_dims(SQRT_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::sqrt_backward`]: `output` and `grad_output` of one shape, `F32`.
pub fn sqrt_backward_dims(output: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(SQRT_BACKWARD, &[output, grad_output])
}

/// [`crate::BackendFloat::exp_forward`]: one `F32` or `F16` tensor (possibly non-contiguous).
pub fn exp_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_unary_dims(EXP_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::exp_backward`]: `output` and `grad_output` of one shape, `F32`.
pub fn exp_backward_dims(output: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(EXP_BACKWARD, &[output, grad_output])
}

/// [`crate::BackendFloat::log_forward`]: one `F32` or `F16` tensor (possibly non-contiguous).
pub fn log_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    strided_unary_dims(LOG_FORWARD, input).map(|d| d.elems)
}

/// [`crate::BackendFloat::log_backward`]: `input` and `grad_output` of one shape, `F32`.
pub fn log_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(LOG_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendFloat::dropout_forward`]: one `F32` tensor and drop probability `p` in `[0, 1)`.
pub fn dropout_forward_dims(input: &Tensor, p: f32) -> Result<usize, OjasError> {
    let n = same_shape(DROPOUT_FORWARD, &[input])?;
    if !p.is_finite() {
        return Err(OjasError::NonFinite {
            op: DROPOUT_FORWARD,
        });
    }
    if !(0.0..1.0).contains(&p) {
        return Err(OjasError::OutOfRange {
            op: DROPOUT_FORWARD,
            detail: format!("dropout probability {p} must be in [0, 1)"),
        });
    }
    Ok(n)
}

/// [`crate::BackendFloat::dropout_backward`]: `mask` and `grad_output` of one shape, `F32`.
pub fn dropout_backward_dims(mask: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(DROPOUT_BACKWARD, &[mask, grad_output])
}

/// [`crate::BackendModule::mse_loss_forward`]: `pred` and `target` of one shape, `F32`.
pub fn mse_loss_forward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(MSE_LOSS_FORWARD, &[pred, target])
}

/// [`crate::BackendModule::mse_loss_backward`]: `pred` and `target` of one shape, `F32`.
pub fn mse_loss_backward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(MSE_LOSS_BACKWARD, &[pred, target])
}

/// [`crate::BackendModule::l1_loss_forward`]: `pred` and `target` of one shape, `F32`.
pub fn l1_loss_forward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(L1_LOSS_FORWARD, &[pred, target])
}

/// [`crate::BackendModule::l1_loss_backward`]: `pred` and `target` of one shape, `F32`.
pub fn l1_loss_backward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(L1_LOSS_BACKWARD, &[pred, target])
}

/// [`crate::BackendModule::huber_loss_forward`]: `pred` and `target` of one shape, `F32`, and `delta > 0`.
pub fn huber_loss_forward_dims(
    pred: &Tensor,
    target: &Tensor,
    delta: f32,
) -> Result<usize, OjasError> {
    let n = same_shape(HUBER_LOSS_FORWARD, &[pred, target])?;
    if !delta.is_finite() {
        return Err(OjasError::NonFinite {
            op: HUBER_LOSS_FORWARD,
        });
    }
    if delta <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: HUBER_LOSS_FORWARD,
            detail: format!("huber delta {delta} must be positive"),
        });
    }
    Ok(n)
}

/// [`crate::BackendModule::huber_loss_backward`]: `pred` and `target` of one shape, `F32`, and `delta > 0`.
pub fn huber_loss_backward_dims(
    pred: &Tensor,
    target: &Tensor,
    delta: f32,
) -> Result<usize, OjasError> {
    let n = same_shape(HUBER_LOSS_BACKWARD, &[pred, target])?;
    if !delta.is_finite() {
        return Err(OjasError::NonFinite {
            op: HUBER_LOSS_BACKWARD,
        });
    }
    if delta <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: HUBER_LOSS_BACKWARD,
            detail: format!("huber delta {delta} must be positive"),
        });
    }
    Ok(n)
}

/// [`crate::BackendFloat::abs_forward`]: one `F32` tensor.
pub fn abs_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    same_shape(ABS_FORWARD, &[input])
}

/// [`crate::BackendFloat::abs_backward`]: `input` and `grad_output` of one shape, `F32`.
pub fn abs_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(ABS_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendFloat::neg_forward`]: one `F32` tensor.
pub fn neg_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    same_shape(NEG_FORWARD, &[input])
}

/// [`crate::BackendFloat::neg_backward`]: one `F32` `grad_output` tensor.
pub fn neg_backward_dims(grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(NEG_BACKWARD, &[grad_output])
}

fn validate_clamp_bounds(op: &'static str, min: f32, max: f32) -> Result<(), OjasError> {
    if !min.is_finite() || !max.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if min > max {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("clamp min {min} > max {max}"),
        });
    }
    Ok(())
}

/// [`crate::BackendFloat::clamp_forward`]: one `F32` tensor and finite `min <= max`.
pub fn clamp_forward_dims(input: &Tensor, min: f32, max: f32) -> Result<usize, OjasError> {
    let n = same_shape(CLAMP_FORWARD, &[input])?;
    validate_clamp_bounds(CLAMP_FORWARD, min, max)?;
    Ok(n)
}

/// [`crate::BackendFloat::clamp_backward`]: `input` and `grad_output` of one shape, `F32`, and finite `min <= max`.
pub fn clamp_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    min: f32,
    max: f32,
) -> Result<usize, OjasError> {
    let n = same_shape(CLAMP_BACKWARD, &[input, grad_output])?;
    validate_clamp_bounds(CLAMP_BACKWARD, min, max)?;
    Ok(n)
}

/// [`crate::BackendModule::bce_loss_forward`]: `pred` and `target` of one shape, `F32`.
pub fn bce_loss_forward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(BCE_LOSS_FORWARD, &[pred, target])
}

/// [`crate::BackendModule::bce_loss_backward`]: `pred` and `target` of one shape, `F32`.
pub fn bce_loss_backward_dims(pred: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(BCE_LOSS_BACKWARD, &[pred, target])
}

fn validate_bce_opts(
    op: &'static str,
    input: &Tensor,
    target: &Tensor,
    grad_output: Option<&Tensor>,
    opts: crate::BceOpts<'_>,
) -> Result<usize, OjasError> {
    let n = same_shape(op, &[input, target])?;
    let shape = target.shape();
    if let Some(pw) = opts.pos_weight {
        f32_operands(op, &[pw])?;
        let pw_shape = pw.shape();
        let last_dim = shape.last().copied().unwrap_or(1);
        let valid_shape = pw_shape == shape || pw_shape == [1] || pw_shape == [last_dim];
        if !valid_shape {
            return Err(refuse(
                op,
                format!(
                    "pos_weight shape {pw_shape:?} must match target {shape:?}, [1], or [{last_dim}]"
                ),
            ));
        }
    }
    if let Some(w) = opts.weight {
        same_shape(op, &[target, w])?;
    }
    if let Some(m) = opts.mask {
        same_shape(op, &[target, m])?;
    }
    if let Some(g) = grad_output {
        f32_operands(op, &[g])?;
        match opts.reduction {
            crate::LossReduction::Mean | crate::LossReduction::Sum => {
                if g.shape() != [1] {
                    return Err(refuse(
                        op,
                        format!(
                            "grad_output shape {:?} must be [1] for reduced BCE",
                            g.shape()
                        ),
                    ));
                }
            }
            crate::LossReduction::None => {
                same_shape(op, &[target, g])?;
            }
        }
    }
    Ok(n)
}

/// [`crate::BackendModule::bce_loss_with_opts_forward`]: validates `pred`, `target`, and [`crate::BceOpts`].
pub fn bce_loss_with_opts_forward_dims(
    pred: &Tensor,
    target: &Tensor,
    opts: crate::BceOpts<'_>,
) -> Result<usize, OjasError> {
    validate_bce_opts(BCE_LOSS_WITH_OPTS_FORWARD, pred, target, None, opts)
}

/// [`crate::BackendModule::bce_loss_with_opts_backward`]: validates `pred`, `target`, optional `grad_output`, and [`crate::BceOpts`].
pub fn bce_loss_with_opts_backward_dims(
    pred: &Tensor,
    target: &Tensor,
    grad_output: Option<&Tensor>,
    opts: crate::BceOpts<'_>,
) -> Result<usize, OjasError> {
    validate_bce_opts(BCE_LOSS_WITH_OPTS_BACKWARD, pred, target, grad_output, opts)
}

/// [`crate::BackendModule::bce_with_logits_forward`]: `logits` and `target` of one shape, `F32`.
pub fn bce_with_logits_forward_dims(logits: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(BCE_WITH_LOGITS_FORWARD, &[logits, target])
}

/// [`crate::BackendModule::bce_with_logits_backward`]: `logits` and `target` of one shape, `F32`.
pub fn bce_with_logits_backward_dims(logits: &Tensor, target: &Tensor) -> Result<usize, OjasError> {
    same_shape(BCE_WITH_LOGITS_BACKWARD, &[logits, target])
}

/// [`crate::BackendModule::bce_with_logits_with_opts_forward`]: validates `logits`, `target`, and [`crate::BceOpts`].
pub fn bce_with_logits_with_opts_forward_dims(
    logits: &Tensor,
    target: &Tensor,
    opts: crate::BceOpts<'_>,
) -> Result<usize, OjasError> {
    validate_bce_opts(
        BCE_WITH_LOGITS_WITH_OPTS_FORWARD,
        logits,
        target,
        None,
        opts,
    )
}

/// [`crate::BackendModule::bce_with_logits_with_opts_backward`]: validates `logits`, `target`, optional `grad_output`, and [`crate::BceOpts`].
pub fn bce_with_logits_with_opts_backward_dims(
    logits: &Tensor,
    target: &Tensor,
    grad_output: Option<&Tensor>,
    opts: crate::BceOpts<'_>,
) -> Result<usize, OjasError> {
    validate_bce_opts(
        BCE_WITH_LOGITS_WITH_OPTS_BACKWARD,
        logits,
        target,
        grad_output,
        opts,
    )
}

/// [`crate::BackendModule::log_sigmoid_forward`]: `input` is `F32`, non-empty.
pub fn log_sigmoid_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    same_shape(LOG_SIGMOID_FORWARD, &[input])
}

/// [`crate::BackendModule::log_sigmoid_backward`]: `input` and `grad_output` of one shape, `F32`.
pub fn log_sigmoid_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(LOG_SIGMOID_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendModule::kl_div_forward`]: `log_probs` and `targets` of one shape, `F32`.
pub fn kl_div_forward_dims(log_probs: &Tensor, targets: &Tensor) -> Result<usize, OjasError> {
    same_shape(KL_DIV_FORWARD, &[log_probs, targets])
}

/// [`crate::BackendModule::kl_div_backward`]: `log_probs` and `targets` of one shape, `F32`.
pub fn kl_div_backward_dims(log_probs: &Tensor, targets: &Tensor) -> Result<usize, OjasError> {
    same_shape(KL_DIV_BACKWARD, &[log_probs, targets])
}

fn matmul_dims(op: &'static str, a: &Tensor, b: &Tensor) -> Result<MatmulDims, OjasError> {
    f32_operands(op, &[a, b])?;
    let a_shape = a.shape();
    let b_shape = b.shape();
    if a_shape.len() < 2 {
        return Err(refuse(
            op,
            format!("lhs rank {} < 2 (shape {a_shape:?})", a_shape.len()),
        ));
    }
    if b_shape.len() < 2 {
        return Err(refuse(
            op,
            format!("rhs rank {} < 2 (shape {b_shape:?})", b_shape.len()),
        ));
    }
    let m = a_shape[a_shape.len() - 2];
    let k_a = a_shape[a_shape.len() - 1];
    let k_b = b_shape[b_shape.len() - 2];
    let n = b_shape[b_shape.len() - 1];
    if k_a != k_b {
        return Err(refuse(
            op,
            format!("inner dimensions {k_a} != {k_b} (lhs {a_shape:?}, rhs {b_shape:?})"),
        ));
    }
    let a_batch = &a_shape[..a_shape.len() - 2];
    let b_batch = &b_shape[..b_shape.len() - 2];
    let bcast = broadcast_shapes(op, a_batch, b_batch)?;
    let batch = f32_product(op, &bcast.out_shape)?;
    let a_batches = f32_product(op, a_batch)?;
    let b_batches = f32_product(op, b_batch)?;
    let mut out_shape = bcast.out_shape.clone();
    out_shape.push(m);
    out_shape.push(n);
    f32_product(op, &out_shape)?;
    Ok(MatmulDims {
        batch_shape: bcast.out_shape,
        a_batch_strides: bcast.a_strides,
        b_batch_strides: bcast.b_strides,
        batch,
        a_batches,
        b_batches,
        m,
        k: k_a,
        n,
        out_shape,
    })
}

/// [`crate::BackendModule::matmul_forward`]: `a` `[..., m, k]` and `b` `[..., k, n]`,
/// both `F32` of rank >= 2, with numpy-broadcasted leading batch dims.
pub fn matmul_forward_dims(a: &Tensor, b: &Tensor) -> Result<MatmulDims, OjasError> {
    matmul_dims(MATMUL_FORWARD, a, b)
}

/// [`crate::BackendModule::matmul_backward`]: `a`, `b`, and `grad_output` shaped like `a @ b`.
pub fn matmul_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<MatmulDims, OjasError> {
    let dims = matmul_dims(MATMUL_BACKWARD, a, b)?;
    f32_operand(MATMUL_BACKWARD, grad_output)?;
    same(MATMUL_BACKWARD, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// Geometry of a reduction over one axis: the input is viewed as
/// `[outer, axis_len, inner]` (`outer` the product of the axes before
/// `axis`, `inner` of those after) and the output as `[outer, inner]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReduceDims {
    /// Outer (`outer`).
    pub outer: usize,
    /// Axis len (`axis_len`).
    pub axis_len: usize,
    /// Inner (`inner`).
    pub inner: usize,
    /// The input's shape with `axis` removed (empty for a rank-1 input).
    pub out_shape: Vec<usize>,
}

/// The geometry of reducing `shape` over `axis`. `shape` has no zero extent
/// (the caller's operand check), so `axis_len` is at least 1 and a reduction
/// never divides by zero.
fn reduce_geometry(
    op: &'static str,
    shape: &[usize],
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    if axis >= shape.len() {
        return Err(refuse(
            op,
            format!("axis {axis} is not below the rank {}", shape.len()),
        ));
    }
    if shape.contains(&0) {
        return Err(refuse(op, "empty tensor"));
    }
    let mut out_shape = shape.to_vec();
    let axis_len = out_shape.remove(axis);
    Ok(ReduceDims {
        outer: f32_product(op, &shape[..axis])?,
        axis_len,
        inner: f32_product(op, &shape[axis + 1..])?,
        out_shape,
    })
}

/// [`crate::BackendFloat::reduce_sum`]: an `F32` `input` of rank 1 or more
/// with no empty extent and `axis` below its rank. Refused in that order:
/// dtype, an empty extent, the axis ([`OjasError::Shape`] for each).
pub fn reduce_sum_dims(input: &Tensor, axis: usize) -> Result<ReduceDims, OjasError> {
    f32_operand(REDUCE_SUM, input)?;
    reduce_geometry(REDUCE_SUM, input.shape(), axis)
}

/// [`crate::BackendFloat::reduce_mean`]: as [`reduce_sum_dims`].
pub fn reduce_mean_dims(input: &Tensor, axis: usize) -> Result<ReduceDims, OjasError> {
    f32_operand(REDUCE_MEAN, input)?;
    reduce_geometry(REDUCE_MEAN, input.shape(), axis)
}

fn reduce_backward_geometry(
    op: &'static str,
    grad_output: &Tensor,
    in_shape: &[usize],
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    f32_operand(op, grad_output)?;
    let dims = reduce_geometry(op, in_shape, axis)?;
    same(op, grad_output.shape(), &dims.out_shape)?;
    f32_product(op, in_shape)?;
    Ok(dims)
}

/// [`crate::BackendFloat::reduce_sum_backward`]: an `F32` `grad_output`
/// shaped `in_shape` without `axis`, for an `in_shape` of rank 1 or more
/// with no empty extent. The result is shaped `in_shape`.
pub fn reduce_sum_backward_dims(
    grad_output: &Tensor,
    in_shape: &[usize],
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    reduce_backward_geometry(REDUCE_SUM_BACKWARD, grad_output, in_shape, axis)
}

/// Geometry for [`crate::BackendFloat::reduce_mean_backward`], the same as
/// [`reduce_sum_backward_dims`].
pub fn reduce_mean_backward_dims(
    grad_output: &Tensor,
    in_shape: &[usize],
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    reduce_backward_geometry(REDUCE_MEAN_BACKWARD, grad_output, in_shape, axis)
}

/// [`crate::BackendFloat::reduce_max`]: as [`reduce_sum_dims`].
pub fn reduce_max_dims(input: &Tensor, axis: usize) -> Result<ReduceDims, OjasError> {
    f32_operand(REDUCE_MAX, input)?;
    reduce_geometry(REDUCE_MAX, input.shape(), axis)
}

/// [`crate::BackendFloat::reduce_max_backward`]: `input` and `grad_output` (shaped
/// like `input` without `axis`), both `F32`.
pub fn reduce_max_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    f32_operands(REDUCE_MAX_BACKWARD, &[input, grad_output])?;
    let dims = reduce_geometry(REDUCE_MAX_BACKWARD, input.shape(), axis)?;
    same(REDUCE_MAX_BACKWARD, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// [`crate::BackendFloat::reduce_min`]: as [`reduce_sum_dims`].
pub fn reduce_min_dims(input: &Tensor, axis: usize) -> Result<ReduceDims, OjasError> {
    f32_operand(REDUCE_MIN, input)?;
    reduce_geometry(REDUCE_MIN, input.shape(), axis)
}

/// [`crate::BackendFloat::reduce_min_backward`]: `input` and `grad_output` (shaped
/// like `input` without `axis`), both `F32`.
pub fn reduce_min_backward_dims(
    input: &Tensor,
    grad_output: &Tensor,
    axis: usize,
) -> Result<ReduceDims, OjasError> {
    f32_operands(REDUCE_MIN_BACKWARD, &[input, grad_output])?;
    let dims = reduce_geometry(REDUCE_MIN_BACKWARD, input.shape(), axis)?;
    same(REDUCE_MIN_BACKWARD, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// [`crate::BackendModule::linear_backward_weight`]: the operands of
/// [`linear_backward_dims`], `input` `[..., in]`, `weight` `[out, in]` and
/// `grad_output` shaped like the forward output, each `F32` or `Bf16`. The
/// weight is checked and not read, as `input` is by `linear_backward_input`.
/// The refusals are the same ones under this op's own name; the weight
/// gradient is shaped like `weight`.
pub fn linear_backward_weight_dims(
    input: &Tensor,
    weight: &Tensor,
    grad_output: &Tensor,
) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_BACKWARD_WEIGHT;
    matmul_operands(OP, &[input, weight, grad_output])?;
    let dims = linear_dims(OP, input, weight)?;
    if grad_output.shape() != dims.out_shape.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "grad shape {:?} != forward shape {:?}",
                grad_output.shape(),
                dims.out_shape
            ),
        ));
    }
    Ok(dims)
}

/// [`crate::BackendFloat::concat`]: at least one `F32` tensor, all of one rank
/// and all equal on every axis but `axis`, which must be below that rank.
/// Refused in this order: no inputs, each operand's own rules in turn (dtype,
/// an empty extent, an element or byte count that overflows), the axis, a
/// rank that differs from the first input's, an extent off `axis` that
/// differs, then a summed axis or an output whose element or byte count
/// overflows ([`OjasError::OutOfRange`]). No input is empty, so the output
/// never is.
pub fn concat_dims(inputs: &[&Tensor], axis: usize) -> Result<ConcatDims, OjasError> {
    const OP: &str = CONCAT;
    let Some((first, rest)) = inputs.split_first() else {
        return Err(refuse(OP, "no inputs"));
    };
    pointwise_operand(OP, first)?;
    let dtype = first.dtype();
    for t in rest {
        operand(OP, t, dtype)?;
    }
    let shape = first.shape();
    if axis >= shape.len() {
        return Err(refuse(
            OP,
            format!("axis {axis} is not below the rank {}", shape.len()),
        ));
    }
    for (i, t) in rest.iter().enumerate() {
        let other = t.shape();
        if other.len() != shape.len() {
            return Err(refuse(
                OP,
                format!(
                    "input {} has rank {}, input 0 has {}",
                    i + 1,
                    other.len(),
                    shape.len()
                ),
            ));
        }
        if let Some(a) = (0..shape.len()).find(|&a| a != axis && other[a] != shape[a]) {
            return Err(refuse(
                OP,
                format!(
                    "input {} shape {other:?} differs from input 0 {shape:?} off axis {axis}, at axis {a}",
                    i + 1
                ),
            ));
        }
    }
    let mut total = 0usize;
    let mut axis_lens = Vec::with_capacity(inputs.len());
    for t in inputs {
        let n = t.shape()[axis];
        total = total
            .checked_add(n)
            .ok_or_else(|| too_large(OP, format!("summed extent of axis {axis} overflows")))?;
        axis_lens.push(n);
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = total;
    sized_product(OP, &out_shape, dtype.size())?;
    Ok(ConcatDims {
        outer: shape[..axis].iter().product(),
        inner: shape[axis + 1..].iter().product(),
        axis_lens,
        out_shape,
    })
}

/// [`crate::BackendFloat::fill`]: refused in this order. A `shape` with a zero
/// extent is [`OjasError::Shape`] (rank 0 is one element); then element and
/// byte counts that overflow `usize` are [`OjasError::OutOfRange`]; and then
/// the value, which must be finite ([`OjasError::NonFinite`], as no op takes
/// or stores a NaN or an infinity) and exactly representable in `dtype`: any
/// finite `f32` for `F32`/`F64`; one a bf16 holds bit for bit for `Bf16`; one
/// an IEEE-754 binary16 holds bit for bit for `F16`; one an FP8 format holds
/// bit for bit for `Fp8E4M3`/`Fp8E5M2`; an integer in range for signed and
/// unsigned integer dtypes (`-0.0` is 0); or `0.0`/`1.0` for `Bool`. Anything
/// else is [`OjasError::OutOfRange`], never rounded or truncated. Returns the
/// element count.
pub fn fill_dims(shape: &[usize], dtype: DType, value: f32) -> Result<usize, OjasError> {
    const OP: &str = FILL;
    if shape.contains(&0) {
        return Err(refuse(OP, "empty tensor"));
    }
    let n = sized_product(OP, shape, dtype.size())?;
    if !value.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    match dtype {
        DType::F32 | DType::F64 => {}
        DType::Bf16 if round_f32_to_bf16(value).to_bits() != value.to_bits() => {
            return Err(too_large(
                OP,
                format!("{value:e} is not exactly representable in bf16"),
            ));
        }
        DType::F16 if crate::dtype::round_f32_to_f16(value).to_bits() != value.to_bits() => {
            return Err(too_large(
                OP,
                format!("{value:e} is not exactly representable in f16"),
            ));
        }
        DType::Fp8E4M3
            if crate::dtype::fp8_e4m3_to_f32(crate::dtype::f32_to_fp8_e4m3(value)).to_bits()
                != value.to_bits() =>
        {
            return Err(too_large(
                OP,
                format!("{value:e} is not exactly representable in fp8_e4m3"),
            ));
        }
        DType::Fp8E5M2
            if crate::dtype::fp8_e5m2_to_f32(crate::dtype::f32_to_fp8_e5m2(value)).to_bits()
                != value.to_bits() =>
        {
            return Err(too_large(
                OP,
                format!("{value:e} is not exactly representable in fp8_e5m2"),
            ));
        }
        DType::U32 if value.fract() != 0.0 || value < 0.0 || value >= 4_294_967_296.0 => {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in 0..2^32"),
            ));
        }
        DType::I8 if value.fract() != 0.0 || !(-128.0..=127.0).contains(&value) => {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in -128..=127"),
            ));
        }
        DType::I16 if value.fract() != 0.0 || !(-32768.0..=32767.0).contains(&value) => {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in -32768..=32767"),
            ));
        }
        DType::I32
            if value.fract() != 0.0 || !(-2_147_483_648.0..2_147_483_648.0).contains(&value) =>
        {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in -2^31..2^31"),
            ));
        }
        DType::I64
            if value.fract() != 0.0
                || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                    .contains(&value) =>
        {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in -2^63..2^63"),
            ));
        }
        DType::U8 if value.fract() != 0.0 || !(0.0..=255.0).contains(&value) => {
            return Err(too_large(
                OP,
                format!("{value:e} is not an integer in 0..=255"),
            ));
        }
        DType::Bool if value != 0.0 && value != 1.0 => {
            return Err(too_large(
                OP,
                format!("{value:e} is not a boolean (0 or 1)"),
            ));
        }
        _ => {}
    }
    Ok(n)
}

/// [`crate::BackendFloat::slice`]: an `F32` `input` and `axis` below its rank;
/// the rows `start..start + len` of that axis, `len` at least 1. Refused in
/// this order: the operand's rules, the axis ([`OjasError::Shape`]), `len`
/// of 0 (an empty output, [`OjasError::Shape`]), a `start + len` that
/// overflows or passes the axis extent ([`OjasError::OutOfRange`]).
pub fn slice_dims(
    input: &Tensor,
    axis: usize,
    start: usize,
    len: usize,
) -> Result<SliceDims, OjasError> {
    const OP: &str = SLICE;
    pointwise_operand(OP, input)?;
    let shape = input.shape();
    if axis >= shape.len() {
        return Err(refuse(
            OP,
            format!("axis {axis} is not below the rank {}", shape.len()),
        ));
    }
    if len == 0 {
        return Err(refuse(OP, "empty slice: len 0"));
    }
    let axis_len = shape[axis];
    let end = start
        .checked_add(len)
        .ok_or_else(|| too_large(OP, format!("start {start} + len {len} overflows")))?;
    if end > axis_len {
        return Err(too_large(
            OP,
            format!("rows {start}..{end} pass the extent {axis_len} of axis {axis}"),
        ));
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok(SliceDims {
        outer: shape[..axis].iter().product(),
        inner: shape[axis + 1..].iter().product(),
        axis_len,
        start,
        len,
        out_shape,
    })
}

/// [`crate::BackendFloat::slice_backward`]: places `grad_output` at rows `start..start + len` of `axis`
/// within a zeroed tensor of shape `in_shape`.
pub fn slice_backward_dims(
    grad_output: &Tensor,
    in_shape: &[usize],
    axis: usize,
    start: usize,
) -> Result<SliceDims, OjasError> {
    const OP: &str = SLICE_BACKWARD;
    pointwise_operand(OP, grad_output)?;
    let g_shape = grad_output.shape();
    if in_shape.is_empty() || axis >= in_shape.len() {
        return Err(refuse(
            OP,
            format!("axis {axis} is not below the rank {}", in_shape.len()),
        ));
    }
    if g_shape.len() != in_shape.len() {
        return Err(refuse(
            OP,
            format!(
                "grad_output rank {} does not match in_shape rank {}",
                g_shape.len(),
                in_shape.len()
            ),
        ));
    }
    for (i, (&g_dim, &in_dim)) in g_shape.iter().zip(in_shape).enumerate() {
        if in_dim == 0 {
            return Err(refuse(OP, "empty tensor: axis extent 0"));
        }
        if i != axis && g_dim != in_dim {
            return Err(refuse(
                OP,
                format!("axis {i} extent {g_dim} does not match input {in_dim}"),
            ));
        }
    }
    let len = g_shape[axis];
    if len == 0 {
        return Err(refuse(OP, "empty slice: len 0"));
    }
    let axis_len = in_shape[axis];
    let end = start
        .checked_add(len)
        .ok_or_else(|| too_large(OP, format!("start {start} + len {len} overflows")))?;
    if end > axis_len {
        return Err(too_large(
            OP,
            format!("rows {start}..{end} pass the extent {axis_len} of axis {axis}"),
        ));
    }
    let _ = sized_product(OP, in_shape, grad_output.dtype().size())?;
    Ok(SliceDims {
        outer: in_shape[..axis].iter().product(),
        inner: in_shape[axis + 1..].iter().product(),
        axis_len,
        start,
        len,
        out_shape: in_shape.to_vec(),
    })
}

/// [`crate::BackendModule::linear_bias_forward`]: the rules of
/// [`linear_forward_dims`] (`input` `[..., in]` and `weight` `[out, in]`,
/// each `F32` or `Bf16`) and an `F32` `bias` `[out]`.
pub fn linear_bias_forward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_BIAS_FORWARD;
    matmul_operands(OP, &[input, weight])?;
    f32_operand(OP, bias)?;
    linear_bias_layout(OP, input, weight, bias)
}

/// The shapes of `x @ W^T + b`, after the operands' own rules, for the
/// forward and the backward.
fn linear_bias_layout(
    op: &'static str,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
) -> Result<LinearDims, OjasError> {
    let dims = linear_dims(op, input, weight)?;
    if bias.shape() != [dims.out_features] {
        return Err(refuse(
            op,
            format!(
                "bias shape {:?} is not [{}]",
                bias.shape(),
                dims.out_features
            ),
        ));
    }
    Ok(dims)
}

/// [`crate::BackendModule::linear_bias_backward`]: the forward's operands plus
/// `grad_output` (`F32` or `Bf16`) shaped like the forward output. The
/// gradients are `F32`.
pub fn linear_bias_backward_dims(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    grad_output: &Tensor,
) -> Result<LinearDims, OjasError> {
    const OP: &str = LINEAR_BIAS_BACKWARD;
    matmul_operands(OP, &[input, weight])?;
    f32_operand(OP, bias)?;
    matmul_operand(OP, grad_output)?;
    let dims = linear_bias_layout(OP, input, weight, bias)?;
    if grad_output.shape() != dims.out_shape.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "grad shape {:?} != forward shape {:?}",
                grad_output.shape(),
                dims.out_shape
            ),
        ));
    }
    Ok(dims)
}

/// Largest rank of either operand of a broadcast op.
pub const MAX_BROADCAST_RANK: usize = 8;

/// The broadcast of `a` and `b` as numpy does it: shapes aligned at the
/// last axis, each pair of extents equal or one of them 1. Reads shapes
/// only. A rank above [`MAX_BROADCAST_RANK`] or extents that differ with
/// neither 1 is [`OjasError::Shape`].
pub fn broadcast_shapes(
    op: &'static str,
    a: &[usize],
    b: &[usize],
) -> Result<BroadcastDims, OjasError> {
    let rank = a.len().max(b.len());
    if rank > MAX_BROADCAST_RANK {
        return Err(refuse(
            op,
            format!("rank {rank} exceeds {MAX_BROADCAST_RANK}"),
        ));
    }
    let mut out_shape = vec![0usize; rank];
    let mut a_strides = vec![0usize; rank];
    let mut b_strides = vec![0usize; rank];
    let (mut a_run, mut b_run) = (1usize, 1usize);
    for axis in (0..rank).rev() {
        let back = rank - axis;
        let ad = if back <= a.len() {
            a[a.len() - back]
        } else {
            1
        };
        let bd = if back <= b.len() {
            b[b.len() - back]
        } else {
            1
        };
        out_shape[axis] = match (ad, bd) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => {
                return Err(refuse(
                    op,
                    format!("shape {a:?} cannot broadcast with {b:?}"),
                ))
            }
        };
        a_strides[axis] = if ad == 1 { 0 } else { a_run };
        b_strides[axis] = if bd == 1 { 0 } else { b_run };
        // A running product of extents that already fit a tensor.
        a_run = a_run.saturating_mul(ad);
        b_run = b_run.saturating_mul(bd);
    }
    Ok(BroadcastDims {
        out_shape,
        a_strides,
        b_strides,
    })
}

fn broadcast_dims(op: &'static str, a: &Tensor, b: &Tensor) -> Result<BroadcastDims, OjasError> {
    f32_operands(op, &[a, b])?;
    let dims = broadcast_shapes(op, a.shape(), b.shape())?;
    f32_product(op, &dims.out_shape)?;
    Ok(dims)
}

/// [`crate::BackendFloat::broadcast_add_forward`]: `a` and `b` `F32`, shapes
/// broadcastable ([`broadcast_shapes`]).
pub fn broadcast_add_forward_dims(a: &Tensor, b: &Tensor) -> Result<BroadcastDims, OjasError> {
    broadcast_dims(BROADCAST_ADD_FORWARD, a, b)
}

/// [`crate::BackendFloat::broadcast_mul_forward`]: as [`broadcast_add_forward_dims`].
pub fn broadcast_mul_forward_dims(a: &Tensor, b: &Tensor) -> Result<BroadcastDims, OjasError> {
    broadcast_dims(BROADCAST_MUL_FORWARD, a, b)
}

/// The forward's broadcast, then `grad_output` `F32` shaped like its
/// output.
fn broadcast_backward_dims(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<BroadcastDims, OjasError> {
    let dims = broadcast_dims(op, a, b)?;
    f32_operand(op, grad_output)?;
    same(op, grad_output.shape(), &dims.out_shape)?;
    Ok(dims)
}

/// [`crate::BackendFloat::broadcast_add_backward`]: the rules of
/// [`broadcast_add_forward_dims`], plus `grad_output` shaped like the sum.
pub fn broadcast_add_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<BroadcastDims, OjasError> {
    broadcast_backward_dims(BROADCAST_ADD_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::broadcast_mul_backward`]: the rules of
/// [`broadcast_mul_forward_dims`], plus `grad_output` shaped like the
/// product.
pub fn broadcast_mul_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<BroadcastDims, OjasError> {
    broadcast_backward_dims(BROADCAST_MUL_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::broadcast_sub_forward`]: as [`broadcast_add_forward_dims`].
pub fn broadcast_sub_forward_dims(a: &Tensor, b: &Tensor) -> Result<BroadcastDims, OjasError> {
    broadcast_dims(BROADCAST_SUB_FORWARD, a, b)
}

/// [`crate::BackendFloat::broadcast_sub_backward`]: as [`broadcast_add_backward_dims`].
pub fn broadcast_sub_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<BroadcastDims, OjasError> {
    broadcast_backward_dims(BROADCAST_SUB_BACKWARD, a, b, grad_output)
}

/// [`crate::BackendFloat::broadcast_div_forward`]: as [`broadcast_add_forward_dims`].
pub fn broadcast_div_forward_dims(a: &Tensor, b: &Tensor) -> Result<BroadcastDims, OjasError> {
    broadcast_dims(BROADCAST_DIV_FORWARD, a, b)
}

/// [`crate::BackendFloat::broadcast_div_backward`]: as [`broadcast_add_backward_dims`].
pub fn broadcast_div_backward_dims(
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<BroadcastDims, OjasError> {
    broadcast_backward_dims(BROADCAST_DIV_BACKWARD, a, b, grad_output)
}

/// Strided broadcast metadata for binary operator dispatch (supporting
/// arbitrary matching dtypes, non-contiguous strided views, and NumPy-style
/// broadcasting).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BroadcastMetadata {
    /// Broadcasted output shape.
    pub out_shape: Vec<usize>,
    /// Strided layout descriptor for the left-hand operand.
    pub lhs: crate::StridedDescriptor,
    /// Strided layout descriptor for the right-hand operand.
    pub rhs: crate::StridedDescriptor,
    /// Element strides of `lhs` aligned to `out_shape` (`0` on broadcast axes).
    pub lhs_broadcast_strides: Vec<usize>,
    /// Element strides of `rhs` aligned to `out_shape` (`0` on broadcast axes).
    pub rhs_broadcast_strides: Vec<usize>,
    /// Common element dtype of both operands and the output.
    pub dtype: DType,
}

/// Compute [`BroadcastMetadata`] for two tensors of matching dtype (accepting
/// non-contiguous strided views and broadcastable shapes).
pub fn broadcast_binary_metadata(
    op: &'static str,
    a: &Tensor,
    b: &Tensor,
) -> Result<BroadcastMetadata, OjasError> {
    if a.dtype() != b.dtype() {
        return Err(OjasError::Dtype {
            op,
            expected: a.dtype(),
            got: b.dtype(),
        });
    }
    let lhs = a.strided_descriptor()?;
    let rhs = b.strided_descriptor()?;
    let bdims = broadcast_shapes(op, &lhs.shape, &rhs.shape)?;
    let _ = sized_product(op, &bdims.out_shape, lhs.dtype.size())?;
    let rank = bdims.out_shape.len();
    let mut lhs_broadcast_strides = vec![0usize; rank];
    let mut rhs_broadcast_strides = vec![0usize; rank];
    let a_pad = rank - lhs.shape.len();
    let b_pad = rank - rhs.shape.len();
    for i in 0..rank {
        if i >= a_pad {
            let ai = i - a_pad;
            lhs_broadcast_strides[i] = if lhs.shape[ai] == 1 {
                0
            } else {
                lhs.strides[ai]
            };
        }
        if i >= b_pad {
            let bi = i - b_pad;
            rhs_broadcast_strides[i] = if rhs.shape[bi] == 1 {
                0
            } else {
                rhs.strides[bi]
            };
        }
    }
    Ok(BroadcastMetadata {
        out_shape: bdims.out_shape,
        dtype: lhs.dtype,
        lhs,
        rhs,
        lhs_broadcast_strides,
        rhs_broadcast_strides,
    })
}

/// Broadcast metadata for strided/broadcastable elementwise multiplication.
pub fn mul_broadcast_metadata(a: &Tensor, b: &Tensor) -> Result<BroadcastMetadata, OjasError> {
    broadcast_binary_metadata(MUL_FORWARD, a, b)
}

/// Broadcast metadata for strided/broadcastable elementwise addition.
pub fn add_broadcast_metadata(x: &Tensor, y: &Tensor) -> Result<BroadcastMetadata, OjasError> {
    broadcast_binary_metadata(ADD_FORWARD, x, y)
}

/// [`crate::BackendFloat::scale_forward`]: an `F32` or `F16` `input` of any rank
/// (possibly non-contiguous) and a finite `scale` ([`OjasError::NonFinite`] otherwise).
/// Returns the element count.
pub fn scale_forward_dims(input: &Tensor, scale: f32) -> Result<usize, OjasError> {
    let n = strided_unary_dims(SCALE_FORWARD, input)?.elems;
    if !scale.is_finite() {
        return Err(OjasError::NonFinite { op: SCALE_FORWARD });
    }
    Ok(n)
}

/// [`crate::BackendFloat::softmax_forward`]: an `F32` `input` `[..., dim]` of
/// rank 1 or more. Returns the row count and `dim`.
pub fn softmax_forward_dims(input: &Tensor) -> Result<RmsDims, OjasError> {
    const OP: &str = SOFTMAX_FORWARD;
    f32_operand(OP, input)?;
    let (lead, dim) = split_last(OP, input.shape(), "softmax input rank 0")?;
    Ok(RmsDims {
        rows: f32_product(OP, lead)?,
        dim,
    })
}

/// [`crate::BackendFloat::softmax_backward`]: the forward's `output` `[..., dim]`
/// of rank 1 or more and `grad_output` shaped like it, both `F32`. Returns
/// the row count and `dim`.
pub fn softmax_backward_dims(output: &Tensor, grad_output: &Tensor) -> Result<RmsDims, OjasError> {
    const OP: &str = SOFTMAX_BACKWARD;
    f32_operands(OP, &[output, grad_output])?;
    same(OP, output.shape(), grad_output.shape())?;
    let (lead, dim) = split_last(OP, output.shape(), "softmax output rank 0")?;
    Ok(RmsDims {
        rows: f32_product(OP, lead)?,
        dim,
    })
}

/// [`crate::BackendFloat::log_softmax_forward`]: an `F32` `input` `[..., dim]` of
/// rank 1 or more. Returns the row count and `dim`.
pub fn log_softmax_forward_dims(input: &Tensor) -> Result<RmsDims, OjasError> {
    const OP: &str = LOG_SOFTMAX_FORWARD;
    f32_operand(OP, input)?;
    let (lead, dim) = split_last(OP, input.shape(), "log_softmax input rank 0")?;
    Ok(RmsDims {
        rows: f32_product(OP, lead)?,
        dim,
    })
}

/// [`crate::BackendFloat::log_softmax_backward`]: the forward's `output` `[..., dim]`
/// of rank 1 or more and `grad_output` shaped like it, both `F32`.
pub fn log_softmax_backward_dims(
    output: &Tensor,
    grad_output: &Tensor,
) -> Result<RmsDims, OjasError> {
    const OP: &str = LOG_SOFTMAX_BACKWARD;
    f32_operands(OP, &[output, grad_output])?;
    same(OP, output.shape(), grad_output.shape())?;
    let (lead, dim) = split_last(OP, output.shape(), "log_softmax output rank 0")?;
    Ok(RmsDims {
        rows: f32_product(OP, lead)?,
        dim,
    })
}

/// [`crate::BackendFloat::softplus_forward`]: one `F32` tensor of any rank.
/// Returns its element count.
pub fn softplus_forward_dims(input: &Tensor) -> Result<usize, OjasError> {
    same_shape(SOFTPLUS_FORWARD, &[input])
}

/// [`crate::BackendFloat::softplus_backward`]: `grad_output` shaped like `input`, both `F32`.
pub fn softplus_backward_dims(input: &Tensor, grad_output: &Tensor) -> Result<usize, OjasError> {
    same_shape(SOFTPLUS_BACKWARD, &[input, grad_output])
}

/// [`crate::BackendFloat::sequence_log_probs_forward`]: `logits` `F32` `[..., vocab]`
/// (rank 1 or more) and `targets` `U32` shaped like the logits' leading axes.
pub fn sequence_log_probs_forward_dims(
    logits: &Tensor,
    targets: &Tensor,
) -> Result<CeDims, OjasError> {
    ce_dims(SEQUENCE_LOG_PROBS_FORWARD, logits, targets)
}

/// [`crate::BackendFloat::sequence_log_probs_backward`]: `logits` `F32` `[..., vocab]`,
/// `targets` `U32` shaped like the leading axes, and `grad_output` `F32` shaped like `targets`.
pub fn sequence_log_probs_backward_dims(
    logits: &Tensor,
    targets: &Tensor,
    grad_output: &Tensor,
) -> Result<CeDims, OjasError> {
    const OP: &str = SEQUENCE_LOG_PROBS_BACKWARD;
    let dims = ce_dims(OP, logits, targets)?;
    f32_operand(OP, grad_output)?;
    same(OP, targets.shape(), grad_output.shape())?;
    Ok(dims)
}

/// Largest rank [`crate::BackendFloat::permute`] accepts.
pub const MAX_PERMUTE_RANK: usize = 8;

/// [`crate::BackendFloat::permute`]: an `F32` `input` with no zero axis, and
/// `dims` naming each of its axes exactly once ([`permute_output_shape`]).
/// Returns the output shape. Rank 0 with `dims` `[]` is accepted: it is one
/// element. A zero axis is `"empty tensor"`, as for every other op (D17 in
/// `docs/shape-contract.md`).
pub fn permute_dims(input: &Tensor, dims: &[usize]) -> Result<Vec<usize>, OjasError> {
    pointwise_operand(PERMUTE, input)?;
    permute_output_shape(PERMUTE, input.shape(), dims)
}

/// Output shape of permuting `shape` by `dims`, after checking that `dims`
/// names every axis of `shape` exactly once. Reads shapes only, so a caller
/// that holds no tensor (the tape, before it records) can check axes with
/// it; a backend validates with [`permute_dims`].
///
/// Output axis `i` is input axis `dims[i]`, as in `torch.permute`. A rank
/// above [`MAX_PERMUTE_RANK`], a length mismatch, an axis out of range, or a
/// repeated axis is [`OjasError::Shape`]; nothing is clamped or reordered.
pub fn permute_output_shape(
    op: &'static str,
    shape: &[usize],
    dims: &[usize],
) -> Result<Vec<usize>, OjasError> {
    if shape.len() > MAX_PERMUTE_RANK {
        return Err(refuse(
            op,
            format!("rank {} exceeds {MAX_PERMUTE_RANK}", shape.len()),
        ));
    }
    if dims.len() != shape.len() {
        return Err(refuse(
            op,
            format!(
                "{} permutation axes for a rank-{} tensor",
                dims.len(),
                shape.len()
            ),
        ));
    }
    let mut seen = [false; MAX_PERMUTE_RANK];
    for &axis in dims {
        if axis >= shape.len() {
            return Err(refuse(
                op,
                format!("axis {axis} out of range for rank {}", shape.len()),
            ));
        }
        if seen[axis] {
            return Err(refuse(op, format!("axis {axis} repeated in {dims:?}")));
        }
        seen[axis] = true;
    }
    Ok(dims.iter().map(|&axis| shape[axis]).collect())
}

/// The permutation that undoes `dims`: permuting by `dims` and then by the
/// result is the identity. The gradient of a permute is the upstream gradient
/// permuted by this. `dims` must already have passed [`permute_output_shape`].
pub fn inverse_permutation(dims: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; dims.len()];
    for (out_axis, &in_axis) in dims.iter().enumerate() {
        inverse[in_axis] = out_axis;
    }
    inverse
}

fn ce_dims(op: &'static str, logits: &Tensor, targets: &Tensor) -> Result<CeDims, OjasError> {
    f32_operand(op, logits)?;
    operand(op, targets, DType::U32)?;
    let (prefix, vocab) = split_last(op, logits.shape(), "cross-entropy logits rank 0")?;
    let t = targets.shape();
    if t != prefix {
        return Err(refuse(
            op,
            format!("targets {t:?} != logits prefix {prefix:?}"),
        ));
    }
    Ok(CeDims {
        rows: f32_product(op, prefix)?,
        vocab,
    })
}

/// [`crate::BackendModule::cross_entropy_mean_forward`]: `logits` `F32` `[..., vocab]`
/// (rank 1 or more) and `targets` `U32` shaped like the logits' leading
/// axes (rank 0 for rank-1 logits). Target range and the all-ignored case
/// are the backend's.
pub fn cross_entropy_mean_forward_dims(
    logits: &Tensor,
    targets: &Tensor,
) -> Result<CeDims, OjasError> {
    ce_dims(CE_FORWARD, logits, targets)
}

/// [`crate::BackendModule::cross_entropy_mean_backward`]: the forward's rules. The
/// gradient is shaped like `logits`.
pub fn cross_entropy_mean_backward_dims(
    logits: &Tensor,
    targets: &Tensor,
) -> Result<CeDims, OjasError> {
    ce_dims(CE_BACKWARD, logits, targets)
}

/// [`crate::BackendModule::nll_loss_forward`]: `log_probs` `F32` `[..., classes]`
/// (rank 1 or more) and `targets` `U32` shaped like the leading axes.
pub fn nll_loss_forward_dims(log_probs: &Tensor, targets: &Tensor) -> Result<CeDims, OjasError> {
    ce_dims(NLL_LOSS_FORWARD, log_probs, targets)
}

/// [`crate::BackendModule::nll_loss_backward`]: the forward's rules. The gradient
/// is shaped like `log_probs`.
pub fn nll_loss_backward_dims(log_probs: &Tensor, targets: &Tensor) -> Result<CeDims, OjasError> {
    ce_dims(NLL_LOSS_BACKWARD, log_probs, targets)
}

/// [`crate::BackendOptim::clip_grad_norm`]: at least one gradient, each `F32` of
/// any rank and any shape. Returns the total element count, whose `f32`
/// bytes fit `usize`. `max_norm` is checked by [`crate::backend_contract::clip_scale`].
pub fn clip_grad_norm_dims(grads: &[Tensor]) -> Result<usize, OjasError> {
    const OP: &str = CLIP;
    if grads.is_empty() {
        return Err(refuse(OP, "empty tensor"));
    }
    let mut total = 0usize;
    for g in grads {
        let n = f32_operand(OP, g)?;
        total = total
            .checked_add(n)
            .ok_or_else(|| too_large(OP, "total gradient length overflows"))?;
    }
    total
        .checked_mul(DType::F32.size())
        .ok_or_else(|| too_large(OP, "total gradient byte length overflows"))?;
    Ok(total)
}

/// [`crate::BackendOptim::adamw_step`]: `param`, `grad`, `moment1` and `moment2`
/// `F32`, each later one shaped like `param`. Returns the element count.
/// The config and step are checked by [`crate::backend_contract::check_adamw`].
pub fn adamw_step_dims(
    param: &Tensor,
    grad: &Tensor,
    moment1: &Tensor,
    moment2: &Tensor,
) -> Result<usize, OjasError> {
    same_shape(ADAMW, &[param, grad, moment1, moment2])
}

/// [`crate::BackendOptim::sgd_step`]: `param`, `grad`, and optional
/// `momentum_buf` `F32`, each shaped like `param`. Returns the element count.
pub fn sgd_step_dims(
    param: &Tensor,
    grad: &Tensor,
    momentum_buf: Option<&Tensor>,
) -> Result<usize, OjasError> {
    match momentum_buf {
        Some(buf) => same_shape(SGD, &[param, grad, buf]),
        None => same_shape(SGD, &[param, grad]),
    }
}

/// [`crate::BackendOptim::adam_step`]: `param`, `grad`, `moment1` and `moment2`
/// `F32`, each later one shaped like `param`. Returns the element count.
/// The config and step are checked by [`crate::backend_contract::check_adam`].
pub fn adam_step_dims(
    param: &Tensor,
    grad: &Tensor,
    moment1: &Tensor,
    moment2: &Tensor,
) -> Result<usize, OjasError> {
    same_shape(ADAM, &[param, grad, moment1, moment2])
}

/// [`crate::BackendOptim::rmsprop_step`]: `param`, `grad`, `square_avg`, and
/// optional `momentum_buf` / `grad_avg` `F32`, each shaped like `param`.
/// Returns the element count.
pub fn rmsprop_step_dims(
    param: &Tensor,
    grad: &Tensor,
    square_avg: &Tensor,
    momentum_buf: Option<&Tensor>,
    grad_avg: Option<&Tensor>,
) -> Result<usize, OjasError> {
    match (momentum_buf, grad_avg) {
        (Some(m), Some(g)) => same_shape(RMSPROP, &[param, grad, square_avg, m, g]),
        (Some(m), None) => same_shape(RMSPROP, &[param, grad, square_avg, m]),
        (None, Some(g)) => same_shape(RMSPROP, &[param, grad, square_avg, g]),
        (None, None) => same_shape(RMSPROP, &[param, grad, square_avg]),
    }
}

/// [`crate::BackendOptim::adamw_step_batch`]: `grad_scale` finite and `>= 0`,
/// and for every entry `param`, `grad`, `moment1` and `moment2` `F32` with
/// identical non-empty shape. Returns each entry's element count in order.
/// Each entry's config and step are checked by [`crate::backend_contract::check_adamw`].
pub fn adamw_step_batch_dims(
    entries: &[crate::AdamWBatchEntry<'_>],
    grad_scale: f32,
) -> Result<Vec<usize>, OjasError> {
    if !grad_scale.is_finite() {
        return Err(OjasError::NonFinite { op: ADAMW_BATCH });
    }
    if grad_scale < 0.0 {
        return Err(OjasError::OutOfRange {
            op: ADAMW_BATCH,
            detail: format!("grad_scale {grad_scale} is negative"),
        });
    }
    let mut lens = Vec::with_capacity(entries.len());
    for e in entries {
        lens.push(same_shape(
            ADAMW_BATCH,
            &[e.param, e.grad, e.moment1, e.moment2],
        )?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::adam_step_batch`]: `grad_scale` finite and `>= 0`,
/// and every entry's tensors `F32` with identical non-empty shape.
pub fn adam_step_batch_dims(
    entries: &[crate::AdamBatchEntry<'_>],
    grad_scale: f32,
) -> Result<Vec<usize>, OjasError> {
    const OP: &str = "adam_step_batch";
    if !grad_scale.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if grad_scale < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("grad_scale {grad_scale} is negative"),
        });
    }
    let mut lens = Vec::with_capacity(entries.len());
    for e in entries {
        lens.push(same_shape(OP, &[e.param, e.grad, e.moment1, e.moment2])?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::rmsprop_step_batch`]: `grad_scale` finite and `>= 0`,
/// and every entry's tensors `F32` with identical non-empty shape.
pub fn rmsprop_step_batch_dims(
    entries: &[crate::RMSpropBatchEntry<'_>],
    grad_scale: f32,
) -> Result<Vec<usize>, OjasError> {
    const OP: &str = "rmsprop_step_batch";
    if !grad_scale.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if grad_scale < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("grad_scale {grad_scale} is negative"),
        });
    }
    let mut lens = Vec::with_capacity(entries.len());
    for e in entries {
        let mut all = Vec::with_capacity(5);
        all.push(&*e.param);
        all.push(e.grad);
        all.push(&*e.square_avg);
        if let Some(m) = e.momentum_buf.as_deref() {
            all.push(m);
        }
        if let Some(g) = e.grad_avg.as_deref() {
            all.push(g);
        }
        lens.push(same_shape(OP, &all)?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::adagrad_step`]: `param`, `grad`, and `state_sum`
/// `F32` with identical non-empty shape.
pub fn adagrad_step_dims(
    param: &Tensor,
    grad: &Tensor,
    state_sum: &Tensor,
) -> Result<usize, OjasError> {
    same_shape("adagrad_step", &[param, grad, state_sum])
}

/// [`crate::BackendOptim::adagrad_step_batch`]: `grad_scale` finite and `>= 0`,
/// and every entry's tensors `F32` with identical non-empty shape.
pub fn adagrad_step_batch_dims(
    entries: &[crate::AdagradBatchEntry<'_>],
    grad_scale: f32,
) -> Result<Vec<usize>, OjasError> {
    const OP: &str = "adagrad_step_batch";
    if !grad_scale.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if grad_scale < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("grad_scale {grad_scale} is negative"),
        });
    }
    let mut lens = Vec::with_capacity(entries.len());
    for e in entries {
        lens.push(same_shape(OP, &[e.param, e.grad, e.state_sum])?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::grad_scaler_unscale_check`]: `inv_scale` finite and
/// strictly positive, and every gradient tensor `F32` with non-empty shape.
pub fn grad_scaler_unscale_check_dims(
    grads: &[Tensor],
    inv_scale: f32,
) -> Result<Vec<usize>, OjasError> {
    const OP: &str = "grad_scaler_unscale_check";
    if !inv_scale.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if inv_scale <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("inv_scale {inv_scale} must be > 0"),
        });
    }
    let mut lens = Vec::with_capacity(grads.len());
    for g in grads {
        f32_operands(OP, &[g])?;
        lens.push(g.num_elements()?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::check_grads_finite`]: `max_abs` (when `Some`) finite
/// and `>= 0`, and every gradient tensor `F32` with non-empty shape. Returns
/// each gradient's element count in order.
pub fn check_grads_finite_dims(
    grads: &[&Tensor],
    max_abs: Option<f32>,
) -> Result<Vec<usize>, OjasError> {
    if let Some(limit) = max_abs {
        if !limit.is_finite() {
            return Err(OjasError::NonFinite {
                op: CHECK_GRADS_FINITE,
            });
        }
        if limit < 0.0 {
            return Err(OjasError::OutOfRange {
                op: CHECK_GRADS_FINITE,
                detail: format!("max_abs {limit} is negative"),
            });
        }
    }
    let mut lens = Vec::with_capacity(grads.len());
    for g in grads {
        lens.push(f32_operand(CHECK_GRADS_FINITE, g)?);
    }
    Ok(lens)
}

/// [`crate::BackendOptim::muon_ns5_step`]: `param` a rank-2 `F32` matrix, `grad`
/// and then `momentum` shaped like it. The config is the backend's.
pub fn muon_ns5_step_dims(
    param: &Tensor,
    grad: &Tensor,
    momentum: &Tensor,
) -> Result<MuonDims, OjasError> {
    const OP: &str = MUON;
    f32_operands(OP, &[param, grad, momentum])?;
    let &[rows, cols] = param.shape() else {
        return Err(refuse(
            OP,
            format!(
                "muon parameter must be a matrix [rows, cols], got shape {:?}",
                param.shape()
            ),
        ));
    };
    same(OP, param.shape(), grad.shape())?;
    same(OP, param.shape(), momentum.shape())?;
    Ok(MuonDims { rows, cols })
}

/// Validated dimensions of a [`crate::BackendModule::linear_cross_entropy_mean`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearCeDims {
    /// Rows (`rows`).
    pub rows: usize,
    /// Model dim (`model_dim`).
    pub model_dim: usize,
    /// Vocab (`vocab`).
    pub vocab: usize,
}

/// Check the operands of [`crate::BackendModule::linear_cross_entropy_mean`]: `input`
/// `[N, d]` in `F32`, `weight` `[V, d]` in `F32` or `Bf16`, `targets` `[N]` in
/// `U32`, `N`,
/// `d` and `V` non-zero, and both chunk dimensions non-zero. Target values
/// are the backend's to check, as in the unfused path.
pub fn linear_ce_dims(
    input: &Tensor,
    weight: &Tensor,
    targets: &Tensor,
    chunk: CeChunk,
) -> Result<LinearCeDims, OjasError> {
    const OP: &str = "linear_cross_entropy_mean";
    operand(OP, input, DType::F32)?;
    matmul_operand(OP, weight)?;
    operand(OP, targets, DType::U32)?;
    let (x, w, t) = (input.shape(), weight.shape(), targets.shape());
    let ([rows, model_dim], [vocab, w_dim], [t_rows]) = (x, w, t) else {
        return Err(refuse(
            OP,
            format!("expected input [N, d], weight [V, d], targets [N]; got {x:?}, {w:?}, {t:?}"),
        ));
    };
    if model_dim != w_dim || rows != t_rows {
        return Err(refuse(
            OP,
            format!("input {x:?}, weight {w:?} and targets {t:?} disagree"),
        ));
    }
    if *rows == 0 || *model_dim == 0 || *vocab == 0 {
        return Err(refuse(
            OP,
            format!("empty operand: input {x:?}, weight {w:?}"),
        ));
    }
    if chunk.rows == 0 || chunk.cols == 0 {
        return Err(refuse(OP, format!("chunk {chunk:?} has a zero dimension")));
    }
    Ok(LinearCeDims {
        rows: *rows,
        model_dim: *model_dim,
        vocab: *vocab,
    })
}

/// Validated dimensions of a KV-cache attention or write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvDims {
    /// Batch (`batch`).
    pub batch: usize,
    /// New positions: `Tq` for attention, `Tn` for a write.
    pub new: usize,
    /// Capacity (`capacity`).
    pub capacity: usize,
    /// Heads (`heads`).
    pub heads: usize,
    /// Kv heads (`kv_heads`).
    pub kv_heads: usize,
    /// Head dim (`head_dim`).
    pub head_dim: usize,
    /// Keys an attention query sees, counting its own; `None` is every
    /// earlier key, and so is a window that covers all `kv_len` positions
    /// (it is stored as `None`). Always `None` for a write.
    pub window: Option<usize>,
}

impl KvDims {
    /// The absolute positions attention query `i` (of `new`) reads when
    /// `kv_len` positions exist: it sits at `p = kv_len - new + i` and sees
    /// `max(0, p + 1 - window)..=p`. Position `j` lives in cache slot
    /// `j % capacity`.
    pub fn visible(&self, kv_len: usize, i: usize) -> std::ops::Range<usize> {
        let p = kv_len - self.new + i;
        window_start(p, self.window)..p + 1
    }
}

/// The oldest position a query at absolute position `p` reads: `0` without
/// a window, `max(0, p + 1 - window)` with one. [`KvDims::visible`] and the
/// Metal device (which holds only raw counts, no [`KvDims`]) both start
/// their key walks here, so the windowed-attention rule has one owner.
pub fn window_start(p: usize, window: Option<usize>) -> usize {
    match window {
        Some(w) => p.saturating_add(1).saturating_sub(w),
        None => 0,
    }
}

/// f32 values of the partials a split cached attention writes for its
/// merge: max, sum and a `head_dim` output per row and split. `rows` is
/// `batch * new * heads`. `None` on overflow. Backends charge this as
/// scratch; whether a single split writes any is theirs to say.
pub fn cached_attention_partial_elems(
    rows: usize,
    splits: usize,
    head_dim: usize,
) -> Option<usize> {
    let width = head_dim.checked_add(2)?;
    rows.checked_mul(splits)?.checked_mul(width)
}

const ATTENTION_FORWARD: &str = "attention_forward";
const ATTENTION_SAVING: &str = "attention_forward_saving";
const ATTENTION_BACKWARD: &str = "attention_backward";

/// The rules both attention validators share, after the per-operand dtype
/// checks: ranks, the batch and head-dimension agreement of `q`, `k` and
/// `v`, head grouping, then the masks and the bias.
fn attention_layout(
    op: &'static str,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    opts: &AttentionOpts<'_>,
) -> Result<AttentionDims, OjasError> {
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    let &[batch, heads, q_len, head_dim] = qs else {
        return Err(refuse(
            op,
            format!("attention query rank {} != 4 [B, H, Tq, D]", qs.len()),
        ));
    };
    if ks != vs {
        return Err(refuse(
            op,
            format!("attention k {ks:?} and v {vs:?} differ"),
        ));
    }
    let &[kb, kv_heads, kv_len, kd] = ks else {
        return Err(refuse(
            op,
            format!("attention k {ks:?} must be rank 4 [B, Hkv, Tk, D]"),
        ));
    };
    if kb != batch || kd != head_dim {
        return Err(refuse(
            op,
            format!("attention shapes q {qs:?} k {ks:?} v {vs:?} differ"),
        ));
    }
    // The operands' own rule already refused a zero extent; the head counts
    // are checked again here so the remainder never depends on that order.
    if heads == 0 || kv_heads == 0 || kv_heads > heads || heads % kv_heads != 0 {
        return Err(refuse(
            op,
            format!("attention has {heads} query heads over {kv_heads} kv heads"),
        ));
    }
    if opts.window == Some(0) {
        return Err(refuse(op, "attention window must be at least 1"));
    }
    if opts.window.is_some() && !opts.causal {
        return Err(refuse(op, "attention window needs causal"));
    }
    if opts.radius == Some(0) {
        return Err(refuse(op, "attention radius must be at least 1"));
    }
    if opts.radius.is_some() {
        if opts.causal {
            return Err(refuse(op, "attention radius is not causal"));
        }
        if q_len != kv_len {
            return Err(refuse(
                op,
                format!("attention radius needs Tq == Tk, got Tq {q_len} and Tk {kv_len}"),
            ));
        }
    }
    if opts.scale.is_some_and(|s| !s.is_finite()) {
        return Err(OjasError::NonFinite { op });
    }
    let bias = match opts.bias {
        None => None,
        Some(bias) => {
            let &[bb, bh, bq, bk] = bias.shape() else {
                return Err(refuse(
                    op,
                    format!(
                        "attention bias {:?} must be rank 4 [Bb, Hb, Tqb, Tk]",
                        bias.shape()
                    ),
                ));
            };
            let fits = |extent: usize, full: usize| extent == 1 || extent == full;
            if !(fits(bb, batch) && fits(bh, heads) && fits(bq, q_len) && bk == kv_len) {
                return Err(refuse(
                    op,
                    format!(
                        "attention bias {:?} does not broadcast to [{batch}, {heads}, {q_len}, {kv_len}]",
                        bias.shape()
                    ),
                ));
            }
            Some(AttentionBias {
                batch: bb,
                heads: bh,
                queries: bq,
            })
        }
    };
    let mask = match opts.mask {
        None => None,
        Some(mask) => {
            let &[mb, mh, mq, mk] = mask.shape() else {
                return Err(refuse(
                    op,
                    format!(
                        "attention mask {:?} must be rank 4 [Bm, Hm, Tqm, Tk]",
                        mask.shape()
                    ),
                ));
            };
            let fits = |extent: usize, full: usize| extent == 1 || extent == full;
            if !(fits(mb, batch) && fits(mh, heads) && fits(mq, q_len) && mk == kv_len) {
                return Err(refuse(
                    op,
                    format!(
                        "attention mask {:?} does not broadcast to [{batch}, {heads}, {q_len}, {kv_len}]",
                        mask.shape()
                    ),
                ));
            }
            Some(AttentionMask {
                batch: mb,
                heads: mh,
                queries: mq,
            })
        }
    };
    if let Some(lens) = opts.key_lens {
        if lens.shape() != [batch] {
            return Err(refuse(
                op,
                format!("attention key_lens {:?} != [{batch}]", lens.shape()),
            ));
        }
    }
    if let Some(cu) = opts.cu_seqlens {
        if !opts.causal {
            return Err(refuse(op, "attention cu_seqlens requires causal = true"));
        }
        if batch != 1 {
            return Err(refuse(
                op,
                format!("attention cu_seqlens requires batch == 1, got {batch}"),
            ));
        }
        if q_len != kv_len {
            return Err(refuse(
                op,
                format!("attention cu_seqlens requires q_len ({q_len}) == kv_len ({kv_len})"),
            ));
        }
        if opts.key_lens.is_some()
            || opts.radius.is_some()
            || opts.bias.is_some()
            || opts.mask.is_some()
        {
            return Err(refuse(
                op,
                "attention cu_seqlens cannot be combined with key_lens, radius, bias, or mask",
            ));
        }
        validate_cu_seqlens(op, cu, q_len)?;
    }
    Ok(AttentionDims {
        batch,
        heads,
        kv_heads,
        q_len,
        kv_len,
        head_dim,
        causal: opts.causal,
        window: opts.window.filter(|&w| w < kv_len),
        radius: opts.radius.filter(|&r| r < kv_len.saturating_sub(1)),
        bias,
        mask,
        key_lens: opts.key_lens.is_some(),
        cu_seqlens: opts.cu_seqlens.is_some(),
        allow_neg_inf_bias: opts.allow_neg_inf_bias,
    })
}

/// The dtype of each operand that `opts` carries: the bias a bf16-operand
/// slot, the mask `Bool`, the key lengths `U32`.
fn attention_opts_operands(op: &'static str, opts: &AttentionOpts<'_>) -> Result<(), OjasError> {
    if let Some(bias) = opts.bias {
        matmul_operand(op, bias)?;
    }
    if let Some(mask) = opts.mask {
        operand(op, mask, DType::Bool)?;
    }
    if let Some(lens) = opts.key_lens {
        operand(op, lens, DType::U32)?;
    }
    Ok(())
}

/// [`crate::BackendModule::attention_forward`]: `q`, `k`, `v` and the bias each
/// `F32` or `Bf16`, `key_lens` `U32`, checked in that order; the output is
/// `F32` shaped like `q`, and the log-sum-exp of the saving form `[B, H,
/// Tq]`. Query is rank 4 `[B, H, Tq, D]`; K and V are `[B, Hkv, Tk, D]`
/// with `H` a positive multiple of `Hkv`; the other rules are
/// [`crate::AttentionOpts`]'s. The head-dimension limit of a device is the
/// backend's.
pub fn attention_forward_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    opts: &AttentionOpts<'_>,
) -> Result<AttentionDims, OjasError> {
    attention_dims(ATTENTION_FORWARD, q, k, v, opts)
}

/// [`attention_forward_dims`] under the name of the saving form.
pub fn attention_forward_saving_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    opts: &AttentionOpts<'_>,
) -> Result<AttentionDims, OjasError> {
    attention_dims(ATTENTION_SAVING, q, k, v, opts)
}

fn attention_dims(
    op: &'static str,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    opts: &AttentionOpts<'_>,
) -> Result<AttentionDims, OjasError> {
    matmul_operands(op, &[q, k, v])?;
    attention_opts_operands(op, opts)?;
    attention_layout(op, q, k, v, opts)
}

/// [`crate::BackendModule::attention_backward`]: `lse` `F32`, every other
/// operand as the forward's, checked in argument order; the gradients are
/// `F32`. `grad_output` and `output` are shaped like `q` and `lse` is `[B,
/// H, Tq]`; then the forward's rules. `bias_grad` needs a bias.
#[allow(clippy::too_many_arguments)]
pub fn attention_backward_dims(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    output: &Tensor,
    lse: &Tensor,
    grad_output: &Tensor,
    opts: &AttentionOpts<'_>,
    bias_grad: bool,
) -> Result<AttentionDims, OjasError> {
    const OP: &str = ATTENTION_BACKWARD;
    matmul_operands(OP, &[q, k, v, output])?;
    f32_operand(OP, lse)?;
    matmul_operand(OP, grad_output)?;
    attention_opts_operands(OP, opts)?;
    causal_sdpa_grad_shape_for(OP, q, grad_output)?;
    if output.shape() != q.shape() {
        return Err(refuse(
            OP,
            format!(
                "attention output shape {:?} != query {:?}",
                output.shape(),
                q.shape()
            ),
        ));
    }
    let rows = &q.shape()[..q.shape().len().saturating_sub(1)];
    if lse.shape() != rows {
        return Err(refuse(
            OP,
            format!("attention lse shape {:?} != {rows:?}", lse.shape()),
        ));
    }
    if bias_grad && opts.bias.is_none() {
        return Err(refuse(OP, "attention bias gradient asked without a bias"));
    }
    attention_layout(OP, q, k, v, opts)
}

fn causal_sdpa_grad_shape_for(
    op: &'static str,
    q: &Tensor,
    grad_output: &Tensor,
) -> Result<(), OjasError> {
    if grad_output.shape() != q.shape() {
        return Err(refuse(
            op,
            format!(
                "attention grad shape {:?} != query {:?}",
                grad_output.shape(),
                q.shape()
            ),
        ));
    }
    Ok(())
}

/// The four extents of a rank-4 `tensor`, or a shape refusal naming `what`
/// (which may carry its layout, `"input [N, C, H, W]"`). Dtype is not
/// checked: callers run [`f32_operand`] where, and in the order, their
/// contract refuses a dtype before a shape.
pub(crate) fn rank4(
    op: &'static str,
    what: &str,
    tensor: &Tensor,
) -> Result<[usize; 4], OjasError> {
    match *tensor.shape() {
        [a, b, c, d] => Ok([a, b, c, d]),
        ref other => Err(refuse(
            op,
            format!("{what} rank {} != 4, shape {other:?}", other.len()),
        )),
    }
}

/// Check the operands of [`crate::BackendModule::cached_attention_forward`]: `F32`
/// `q [B, Tq, H, D]`, `k_cache` and `v_cache [B, Tcap, Hkv, D]` of equal
/// shape, every dimension non-zero, `H % Hkv == 0`, `kv_len >= Tq`, a
/// `window` of at least 1, and every position some query reads still in
/// the ring: the span from the oldest visible position to `kv_len - 1`,
/// `kv_len` without a window and `min(kv_len, Tq + window - 1)` with one,
/// is at most `Tcap`.
/// Check a KV cache tensor's dtype: `F32`, `Bf16`, or `Fp8E4m3`.
fn kv_cache_operand(op: &'static str, t: &Tensor) -> Result<DType, OjasError> {
    let dt = t.dtype();
    if matches!(dt, DType::F32 | DType::Bf16 | DType::Fp8E4M3) {
        Ok(dt)
    } else {
        Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: dt,
        })
    }
}

/// Check a KV write source tensor's dtype: `F32` or matching `cache_dtype`.
fn kv_src_operand(op: &'static str, src: &Tensor, cache_dtype: DType) -> Result<(), OjasError> {
    let dt = src.dtype();
    if dt == DType::F32 || dt == cache_dtype {
        Ok(())
    } else {
        Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: dt,
        })
    }
}

/// Check the operands of [`crate::BackendModule::cached_attention_forward`].
pub fn cached_attention_dims(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    kv_len: usize,
    window: Option<usize>,
) -> Result<KvDims, OjasError> {
    cached_attention_dims_for(
        "cached_attention_forward",
        q,
        k_cache,
        v_cache,
        kv_len,
        window,
    )
}

/// Check the operands of [`crate::BackendModule::cached_attention_masked_forward`]:
/// [`cached_attention_dims`] rules plus an optional 4D `DType::Bool` `mask` of
/// shape `[Bm, Hm, Tqm, kv_len]` with `Bm in {1, B}`, `Hm in {1, H}`, and
/// `Tqm in {1, Tq}`.
pub fn cached_attention_masked_dims(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    kv_len: usize,
    window: Option<usize>,
    mask: Option<&Tensor>,
) -> Result<(KvDims, Option<AttentionMask>), OjasError> {
    const OP: &str = "cached_attention_masked_forward";
    let dims = cached_attention_dims_for(OP, q, k_cache, v_cache, kv_len, window)?;
    let mask_dims = match mask {
        None => None,
        Some(mask) => {
            operand(OP, mask, DType::Bool)?;
            let &[mb, mh, mq, mk] = mask.shape() else {
                return Err(refuse(
                    OP,
                    format!(
                        "cached attention mask {:?} must be rank 4 [Bm, Hm, Tqm, kv_len]",
                        mask.shape()
                    ),
                ));
            };
            let fits = |extent: usize, full: usize| extent == 1 || extent == full;
            if !(fits(mb, dims.batch) && fits(mh, dims.heads) && fits(mq, dims.new) && mk == kv_len)
            {
                return Err(refuse(
                    OP,
                    format!(
                        "cached attention mask {:?} does not broadcast to [{}, {}, {}, {kv_len}]",
                        mask.shape(),
                        dims.batch,
                        dims.heads,
                        dims.new
                    ),
                ));
            }
            Some(AttentionMask {
                batch: mb,
                heads: mh,
                queries: mq,
            })
        }
    };
    Ok((dims, mask_dims))
}

fn cached_attention_dims_for(
    op: &'static str,
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    kv_len: usize,
    window: Option<usize>,
) -> Result<KvDims, OjasError> {
    f32_operand(op, q)?;
    let [batch, tq, heads, head_dim] = rank4(op, "q", q)?;
    let k_dt = kv_cache_operand(op, k_cache)?;
    let k = rank4(op, "k_cache", k_cache)?;
    let v_dt = kv_cache_operand(op, v_cache)?;
    if v_dt != k_dt {
        return Err(OjasError::Dtype {
            op,
            expected: k_dt,
            got: v_dt,
        });
    }
    let v = rank4(op, "v_cache", v_cache)?;
    if k != v {
        return Err(refuse(op, format!("k_cache {k:?} != v_cache {v:?}")));
    }
    let [kb, capacity, kv_heads, kd] = k;
    if kb != batch || kd != head_dim {
        return Err(refuse(
            op,
            format!("q {:?} and cache {k:?} disagree", q.shape()),
        ));
    }
    if [batch, tq, heads, head_dim, capacity, kv_heads].contains(&0) {
        return Err(refuse(
            op,
            format!("zero dimension in q {:?} or cache {k:?}", q.shape()),
        ));
    }
    if heads % kv_heads != 0 {
        return Err(refuse(
            op,
            format!("{heads} query heads over {kv_heads} kv heads"),
        ));
    }
    if window == Some(0) {
        return Err(refuse(op, "attention window must be at least 1"));
    }
    if kv_len < tq {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("kv_len {kv_len} is below the {tq} new positions"),
        });
    }
    // A window that covers every position is no window.
    let window = window.filter(|&w| w < kv_len);
    let span = match window {
        Some(w) => kv_len.min(tq.saturating_add(w - 1)),
        None => kv_len,
    };
    if span > capacity {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!(
                "the {span} positions read up to kv_len {kv_len} (window {window:?}) exceed \
                 cache capacity {capacity}"
            ),
        });
    }
    Ok(KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim,
        window,
    })
}

/// Check the operands of [`crate::BackendModule::cached_attention_forward_with_bias`]:
/// all [`cached_attention_dims`] checks, plus an optional rank-4 `F32`/`Bf16`
/// bias `[Bb, Hb, Tqb, kv_len]` broadcasting to `[B, H, Tq, kv_len]`.
pub fn cached_attention_with_bias_dims(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    kv_len: usize,
    window: Option<usize>,
    bias: Option<&Tensor>,
) -> Result<(KvDims, Option<AttentionBias>), OjasError> {
    const OP: &str = "cached_attention_forward_with_bias";
    let dims = cached_attention_dims(q, k_cache, v_cache, kv_len, window).map_err(|e| match e {
        OjasError::Shape { detail, .. } => OjasError::Shape { op: OP, detail },
        OjasError::Dtype { expected, got, .. } => OjasError::Dtype {
            op: OP,
            expected,
            got,
        },
        OjasError::OutOfRange { detail, .. } => OjasError::OutOfRange { op: OP, detail },
        other => other,
    })?;
    let bias_dims = match bias {
        None => None,
        Some(bias) => {
            matmul_operand(OP, bias)?;
            let &[bb, bh, bq, bk] = bias.shape() else {
                return Err(refuse(
                    OP,
                    format!(
                        "cached attention bias {:?} must be rank 4 [Bb, Hb, Tqb, kv_len]",
                        bias.shape()
                    ),
                ));
            };
            let fits = |extent: usize, full: usize| extent == 1 || extent == full;
            if !(fits(bb, dims.batch) && fits(bh, dims.heads) && fits(bq, dims.new) && bk == kv_len)
            {
                return Err(refuse(
                    OP,
                    format!(
                        "cached attention bias {:?} does not broadcast to [{}, {}, {}, {kv_len}]",
                        bias.shape(),
                        dims.batch,
                        dims.heads,
                        dims.new
                    ),
                ));
            }
            Some(AttentionBias {
                batch: bb,
                heads: bh,
                queries: bq,
            })
        }
    };
    Ok((dims, bias_dims))
}

/// Check the operands of [`crate::BackendModule::kv_cache_write`]: `F32` `cache
/// [B, Tcap, Hkv, D]` and `src [B, Tn, Hkv, D]`, every dimension non-zero,
/// `Tn <= Tcap`, and `at + Tn` without overflow. Position `at + t` goes to
/// slot `(at + t) % Tcap`: a cache is a ring, and one that is never written
/// past `Tcap` is a plain prefix.
pub fn kv_cache_write_dims(cache: &Tensor, src: &Tensor, at: usize) -> Result<KvDims, OjasError> {
    const OP: &str = "kv_cache_write";
    let cache_dt = kv_cache_operand(OP, cache)?;
    let [batch, capacity, kv_heads, head_dim] = rank4(OP, "cache", cache)?;
    kv_src_operand(OP, src, cache_dt)?;
    let [sb, tn, sh, sd] = rank4(OP, "src", src)?;
    if [sb, sh, sd] != [batch, kv_heads, head_dim] {
        return Err(refuse(
            OP,
            format!(
                "src {:?} does not fit cache {:?}",
                src.shape(),
                cache.shape()
            ),
        ));
    }
    if [batch, capacity, kv_heads, head_dim, tn].contains(&0) {
        return Err(refuse(
            OP,
            format!(
                "zero dimension in cache {:?} or src {:?}",
                cache.shape(),
                src.shape()
            ),
        ));
    }
    at.checked_add(tn).ok_or_else(|| OjasError::OutOfRange {
        op: OP,
        detail: format!("at {at} + {tn} overflows"),
    })?;
    if tn > capacity {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("{tn} positions exceed capacity {capacity}"),
        });
    }
    Ok(KvDims {
        batch,
        new: tn,
        capacity,
        heads: kv_heads,
        kv_heads,
        head_dim,
        window: None,
    })
}

/// Dimensions of a checked [`crate::BackendModule::dequant_affine_bf16`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineDims {
    /// Rows (`rows`).
    pub rows: usize,
    /// Columns of the dequantised weight: `groups * group_size`.
    pub cols: usize,
    /// Groups per row: the width of `scales` and `biases`.
    pub groups: usize,
    /// Packed `u32` words per row: the width of `packed`.
    pub words: usize,
}

/// Check the operands of [`crate::BackendModule::dequant_affine_bf16`]: `packed` is `U32`,
/// `scales` and `biases` are `Bf16`, all three rank 2 with the same non-zero `rows`, `scales` and
/// `biases` the same shape `[rows, groups]`, and `packed` `[rows, groups * words_per_group]` for
/// `spec`. The caller supplies the width and group size, so a q4 triple presented as q8 is refused
/// here and named by the bits its words imply. Order: each operand's dtype and extents in argument
/// order, then ranks, rows, the scales/biases pair, the geometry's size checks
/// ([`crate::AffineSpec::geometry`]: overflow is [`OjasError::OutOfRange`]), then the packed width.
pub fn dequant_affine_bf16_dims(
    packed: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    spec: crate::AffineSpec,
) -> Result<AffineDims, OjasError> {
    dequant_affine_bf16_dims_op("dequant_affine_bf16", packed, scales, biases, spec)
}

fn dequant_affine_bf16_dims_op(
    op: &'static str,
    packed: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    spec: crate::AffineSpec,
) -> Result<AffineDims, OjasError> {
    operand(op, packed, DType::U32)?;
    operand(op, scales, DType::Bf16)?;
    operand(op, biases, DType::Bf16)?;
    let (rows, words) = rank2(op, "packed", packed)?;
    let (srows, groups) = rank2(op, "scales", scales)?;
    let (brows, bgroups) = rank2(op, "biases", biases)?;
    if srows != rows || brows != rows {
        return Err(refuse(
            op,
            format!(
                "rows disagree: packed {:?}, scales {:?}, biases {:?}",
                packed.shape(),
                scales.shape(),
                biases.shape()
            ),
        ));
    }
    if bgroups != groups {
        return Err(refuse(
            op,
            format!(
                "scales {:?} and biases {:?} differ",
                scales.shape(),
                biases.shape()
            ),
        ));
    }
    let cols = groups
        .checked_mul(spec.group_size())
        .ok_or_else(|| too_large(op, format!("{groups} groups * group size overflows")))?;
    let geometry = spec.geometry(op, rows, cols)?;
    if words != geometry.words {
        // Words per group are `bits * group_size / 32`, so the stored words imply
        // `words_per_group * 32 / group_size` bits when that is a whole number.
        let implied_bits = words
            .is_multiple_of(groups)
            .then(|| (words / groups).checked_mul(32))
            .flatten()
            .filter(|stored| stored.is_multiple_of(spec.group_size()))
            .map(|stored| stored / spec.group_size());
        let implied_note = implied_bits.map_or_else(
            || "no supported code width".to_string(),
            |bits| format!("{bits}-bit codes"),
        );
        return Err(refuse(
            op,
            format!(
                "packed has {words} words per row for {groups} groups, which implies {implied_note}; \
                 {}-bit codes at group size {} need {}",
                spec.bits().bits(),
                spec.group_size(),
                geometry.words
            ),
        ));
    }
    Ok(AffineDims {
        rows,
        cols,
        groups,
        words,
    })
}

/// Dimensions of a checked [`crate::BackendModule::dequant_fp8_bf16`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Dims {
    /// Number of rows in the weight matrix.
    pub rows: usize,
    /// Number of columns in the weight matrix.
    pub cols: usize,
    /// Number of quantisation groups per row.
    pub groups: usize,
}

/// Check the operands of [`crate::BackendModule::dequant_fp8_bf16`]: `data` is `Fp8E4m3 [rows, cols]`,
/// `scales` is `Bf16 [rows, groups]`, with `cols == groups * spec.group_size()`.
pub fn dequant_fp8_bf16_dims(
    data: &Tensor,
    scales: &Tensor,
    spec: crate::Fp8Spec,
) -> Result<Fp8Dims, OjasError> {
    const OP: &str = "dequant_fp8_bf16";
    operand(OP, data, DType::Fp8E4M3)?;
    operand(OP, scales, DType::Bf16)?;
    let (rows, cols) = rank2(OP, "data", data)?;
    let (srows, groups) = rank2(OP, "scales", scales)?;
    if srows != rows {
        return Err(refuse(
            OP,
            format!(
                "rows disagree: data {:?}, scales {:?}",
                data.shape(),
                scales.shape()
            ),
        ));
    }
    let geometry = spec.geometry(OP, rows, cols)?;
    if groups != geometry.groups {
        return Err(refuse(
            OP,
            format!(
                "scales has {groups} groups per row for cols {cols}; group size {} needs {}",
                spec.group_size(),
                geometry.groups
            ),
        ));
    }
    Ok(Fp8Dims { rows, cols, groups })
}

/// Validated dimensions of [`crate::BackendModule::paged_kv_cache_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvWriteDims {
    /// Total physical blocks in the KV cache pool.
    pub num_blocks: usize,
    /// Number of token slots per physical block.
    pub block_size: usize,
    /// Number of tokens being written in this call.
    pub num_tokens: usize,
    /// Number of KV heads.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Element dtype stored in the KV cache pool.
    pub cache_dtype: DType,
}

/// Check the operands of [`crate::BackendModule::paged_kv_cache_write`]:
/// `cache_pool` `[num_blocks, block_size, Hkv, D]` (`F32 | Bf16 | Fp8E4m3`),
/// `src` `[N, Hkv, D]` (`F32` or matching `cache_pool.dtype()`),
/// `slot_mapping` `[N]` (`U32`).
pub fn paged_kv_cache_write_dims(
    cache_pool: &Tensor,
    src: &Tensor,
    slot_mapping: &Tensor,
) -> Result<PagedKvWriteDims, OjasError> {
    const OP: &str = "paged_kv_cache_write";
    let cache_dtype = kv_cache_operand(OP, cache_pool)?;
    let [num_blocks, block_size, kv_heads, head_dim] = rank4(OP, "cache_pool", cache_pool)?;
    kv_src_operand(OP, src, cache_dtype)?;
    let [num_tokens, sh, sd] = match src.shape() {
        &[n, h, d] => [n, h, d],
        other => {
            return Err(refuse(
                OP,
                format!("src rank {} != 3 [N, Hkv, D] ({other:?})", other.len()),
            ))
        }
    };
    operand(OP, slot_mapping, DType::U32)?;
    let &[sm_n] = slot_mapping.shape() else {
        return Err(refuse(
            OP,
            format!(
                "slot_mapping rank {} != 1 [N] ({:?})",
                slot_mapping.shape().len(),
                slot_mapping.shape()
            ),
        ));
    };
    if [num_blocks, block_size, kv_heads, head_dim, num_tokens, sm_n].contains(&0) {
        return Err(refuse(
            OP,
            format!(
                "zero dimension in cache_pool {:?}, src {:?}, or slot_mapping {:?}",
                cache_pool.shape(),
                src.shape(),
                slot_mapping.shape()
            ),
        ));
    }
    if [sh, sd] != [kv_heads, head_dim] {
        return Err(refuse(
            OP,
            format!(
                "src {:?} does not match cache_pool {:?}",
                src.shape(),
                cache_pool.shape()
            ),
        ));
    }
    if sm_n != num_tokens {
        return Err(refuse(
            OP,
            format!("slot_mapping length {sm_n} != src token count {num_tokens}"),
        ));
    }
    num_blocks
        .checked_mul(block_size)
        .ok_or_else(|| too_large(OP, "num_blocks * block_size overflows"))?;
    Ok(PagedKvWriteDims {
        num_blocks,
        block_size,
        num_tokens,
        kv_heads,
        head_dim,
        cache_dtype,
    })
}

/// Internal skip sentinel written into a masked paged-KV `slot_mapping` to suppress
/// superseded earlier writes to a duplicated slot.
pub const PAGED_KV_SKIP_SLOT: u32 = u32::MAX;

/// Validate `slot_mapping` indices for [`crate::BackendModule::paged_kv_cache_write`] and
/// resolve duplicate slot indices to deterministic last-writer-wins order.
///
/// Rejects `total_slots > u32::MAX as usize` so [`PAGED_KV_SKIP_SLOT`] (`u32::MAX`) stays
/// reserved as an internal skip sentinel, and rejects any slot `>= total_slots` with
/// [`OjasError::OutOfRange`].
///
/// Returns `Ok(None)` when all slots are unique (allowing GPU backends to reuse the
/// existing device `slot_mapping` buffer without extra allocation), or
/// `Ok(Some(masked_slots))` where every superseded earlier occurrence of a repeated slot
/// is replaced with [`PAGED_KV_SKIP_SLOT`].
pub fn resolve_paged_kv_slots(
    op: &'static str,
    slots: &[u32],
    total_slots: usize,
) -> Result<Option<Vec<u32>>, OjasError> {
    if u32::try_from(total_slots).is_err() {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!(
                "total pool slots {total_slots} exceeds u32::MAX ({}) reserved for skip sentinel",
                PAGED_KV_SKIP_SLOT
            ),
        });
    }
    if slots.len() <= 1 {
        if let Some(&slot) = slots.first() {
            if (slot as usize) >= total_slots {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("slot_mapping[0] = {slot} >= total pool slots {total_slots}"),
                });
            }
        }
        return Ok(None);
    }

    let mut last_seen = std::collections::HashMap::with_capacity(slots.len());
    let mut masked: Option<Vec<u32>> = None;
    for (t, &slot) in slots.iter().enumerate() {
        if (slot as usize) >= total_slots {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("slot_mapping[{t}] = {slot} >= total pool slots {total_slots}"),
            });
        }
        if let Some(prev) = last_seen.insert(slot, t) {
            let buf = masked.get_or_insert_with(|| slots.to_vec());
            buf[prev] = PAGED_KV_SKIP_SLOT;
        }
    }
    Ok(masked)
}

/// Validate `seq_lens` and `block_tables` indices for
/// [`crate::BackendModule::paged_kv_attention_forward`].
///
/// Checks that for every batch item `b in 0..dims.batch`:
/// - `seq_lens[b] >= dims.tq`
/// - `blocks_needed = seq_lens[b].div_ceil(dims.block_size) <= dims.max_blocks_per_seq`
/// - for every logical block `lb in 0..blocks_needed`,
///   `block_tables[b * dims.max_blocks_per_seq + lb] < dims.num_blocks`
///
/// Returns [`OjasError::OutOfRange`] on any invalid index.
pub fn validate_paged_kv_attention_indices(
    op: &'static str,
    dims: &PagedKvAttentionDims,
    block_tables: &[u32],
    seq_lens: &[u32],
) -> Result<(), OjasError> {
    if dims.block_size == 0 {
        return Err(refuse(op, "block_size must be >= 1"));
    }
    if seq_lens.len() != dims.batch {
        return Err(refuse(
            op,
            format!(
                "seq_lens length {} does not match batch {}",
                seq_lens.len(),
                dims.batch
            ),
        ));
    }
    let expected_bt = dims
        .batch
        .checked_mul(dims.max_blocks_per_seq)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "batch * max_blocks_per_seq overflows usize".to_string(),
        })?;
    if block_tables.len() != expected_bt {
        return Err(refuse(
            op,
            format!(
                "block_tables length {} does not match batch * max_blocks_per_seq {expected_bt}",
                block_tables.len()
            ),
        ));
    }
    for (b, &sl_u32) in seq_lens.iter().enumerate() {
        let sl = sl_u32 as usize;
        if sl < dims.tq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("seq_lens[{b}] = {sl} < tq {}", dims.tq),
            });
        }
        let blocks_needed = sl.div_ceil(dims.block_size);
        if blocks_needed > dims.max_blocks_per_seq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "seq_lens[{b}] = {sl} needs {blocks_needed} blocks > max_blocks_per_seq {}",
                    dims.max_blocks_per_seq
                ),
            });
        }
        for lb in 0..blocks_needed {
            let phys = block_tables[b * dims.max_blocks_per_seq + lb] as usize;
            if phys >= dims.num_blocks {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!(
                        "block_tables[{b}, {lb}] = {phys} >= num_blocks {}",
                        dims.num_blocks
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Validated dimensions of [`crate::BackendModule::paged_kv_copy_blocks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvCopyBlocksDims {
    /// Total physical blocks in the KV cache pool.
    pub num_blocks: usize,
    /// Number of token slots per physical block.
    pub block_size: usize,
    /// Number of KV heads.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Number of `(src_block, dst_block)` pairs to copy.
    pub num_pairs: usize,
    /// Element dtype stored in the KV cache pool.
    pub cache_dtype: DType,
}

/// Check the operands of [`crate::BackendModule::paged_kv_copy_blocks`]:
/// `cache_pool` `[num_blocks, block_size, Hkv, D]` (`F32 | Bf16 | Fp8E4m3`),
/// `block_mapping` `[num_pairs, 2]` (`U32`, each row `[src_block, dst_block]`).
pub fn paged_kv_copy_blocks_dims(
    cache_pool: &Tensor,
    block_mapping: &Tensor,
) -> Result<PagedKvCopyBlocksDims, OjasError> {
    const OP: &str = "paged_kv_copy_blocks";
    let cache_dtype = kv_cache_operand(OP, cache_pool)?;
    let [num_blocks, block_size, kv_heads, head_dim] = rank4(OP, "cache_pool", cache_pool)?;
    operand(OP, block_mapping, DType::U32)?;
    let (num_pairs, pair_cols) = rank2(OP, "block_mapping", block_mapping)?;
    if pair_cols != 2 {
        return Err(refuse(
            OP,
            format!(
                "block_mapping shape {:?} must have 2 columns [src_block, dst_block]",
                block_mapping.shape()
            ),
        ));
    }
    if [num_blocks, block_size, kv_heads, head_dim, num_pairs].contains(&0) {
        return Err(refuse(
            OP,
            format!(
                "zero dimension in cache_pool {:?} or block_mapping {:?}",
                cache_pool.shape(),
                block_mapping.shape()
            ),
        ));
    }
    let block_elems = block_size
        .checked_mul(kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| too_large(OP, "block_size * kv_heads * head_dim overflows"))?;
    num_blocks
        .checked_mul(block_elems)
        .ok_or_else(|| too_large(OP, "pool element count overflows"))?;
    num_pairs
        .checked_mul(block_elems)
        .ok_or_else(|| too_large(OP, "num_pairs * block_elems overflows"))?;
    Ok(PagedKvCopyBlocksDims {
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        num_pairs,
        cache_dtype,
    })
}

/// Validated dimensions of [`crate::BackendModule::paged_attention_forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedAttentionDims {
    /// Total packed query tokens across all sequences in the batch.
    pub total_q: usize,
    /// Number of sequences in the batch.
    pub num_seqs: usize,
    /// Width of each sequence's block table row.
    pub max_blocks_per_seq: usize,
    /// Total physical blocks in the KV cache pool.
    pub num_blocks: usize,
    /// Number of token slots per physical block.
    pub block_size: usize,
    /// Number of query heads.
    pub heads: usize,
    /// Number of KV heads.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Element dtype stored in the KV cache pools.
    pub cache_dtype: DType,
    /// Optional sliding attention window length.
    pub window: Option<usize>,
}

/// Check the operands of [`crate::BackendModule::paged_attention_forward`]:
/// `q` `[total_q, H, D]` (`F32`),
/// `k_pool`, `v_pool` `[num_blocks, block_size, Hkv, D]` (same dtype in `F32 | Bf16 | Fp8E4m3`),
/// `block_tables` `[num_seqs, max_blocks_per_seq]` (`U32`),
/// `context_lens` `[num_seqs]` (`U32`),
/// `query_offsets` `[num_seqs + 1]` (`U32`),
/// `window` optional sliding window (`>= 1`).
pub fn paged_attention_dims(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    query_offsets: &Tensor,
    window: Option<usize>,
) -> Result<PagedAttentionDims, OjasError> {
    const OP: &str = "paged_attention_forward";
    f32_operand(OP, q)?;
    let [total_q, heads, head_dim] = match q.shape() {
        &[tq, h, d] => [tq, h, d],
        other => {
            return Err(refuse(
                OP,
                format!("q rank {} != 3 [total_q, H, D] ({other:?})", other.len()),
            ))
        }
    };
    let cache_dtype = kv_cache_operand(OP, k_pool)?;
    let k = rank4(OP, "k_pool", k_pool)?;
    let v_dt = kv_cache_operand(OP, v_pool)?;
    if v_dt != cache_dtype {
        return Err(OjasError::Dtype {
            op: OP,
            expected: cache_dtype,
            got: v_dt,
        });
    }
    let v = rank4(OP, "v_pool", v_pool)?;
    if k != v {
        return Err(refuse(OP, format!("k_pool {k:?} != v_pool {v:?}")));
    }
    let [num_blocks, block_size, kv_heads, kd] = k;
    operand(OP, block_tables, DType::U32)?;
    let (num_seqs, max_blocks_per_seq) = rank2(OP, "block_tables", block_tables)?;
    operand(OP, context_lens, DType::U32)?;
    let &[cl_seqs] = context_lens.shape() else {
        return Err(refuse(
            OP,
            format!(
                "context_lens rank {} != 1 [num_seqs] ({:?})",
                context_lens.shape().len(),
                context_lens.shape()
            ),
        ));
    };
    operand(OP, query_offsets, DType::U32)?;
    let &[qo_len] = query_offsets.shape() else {
        return Err(refuse(
            OP,
            format!(
                "query_offsets rank {} != 1 [num_seqs + 1] ({:?})",
                query_offsets.shape().len(),
                query_offsets.shape()
            ),
        ));
    };
    if [
        total_q,
        heads,
        head_dim,
        num_blocks,
        block_size,
        kv_heads,
        num_seqs,
        max_blocks_per_seq,
    ]
    .contains(&0)
    {
        return Err(refuse(OP, "zero dimension in paged_attention_forward"));
    }
    if kd != head_dim {
        return Err(refuse(
            OP,
            format!("q head_dim {head_dim} != pool head_dim {kd}"),
        ));
    }
    if heads % kv_heads != 0 {
        return Err(refuse(
            OP,
            format!("{heads} query heads over {kv_heads} kv heads"),
        ));
    }
    if cl_seqs != num_seqs {
        return Err(refuse(
            OP,
            format!("context_lens len {cl_seqs} != block_tables num_seqs {num_seqs}"),
        ));
    }
    if qo_len != num_seqs + 1 {
        return Err(refuse(
            OP,
            format!(
                "query_offsets len {qo_len} != num_seqs + 1 ({})",
                num_seqs + 1
            ),
        ));
    }
    if window == Some(0) {
        return Err(refuse(OP, "attention window must be at least 1"));
    }
    Ok(PagedAttentionDims {
        total_q,
        num_seqs,
        max_blocks_per_seq,
        num_blocks,
        block_size,
        heads,
        kv_heads,
        head_dim,
        cache_dtype,
        window,
    })
}

/// Dimensions of a checked [`crate::BackendModule::linear_q_forward`] or
/// [`crate::BackendModule::linear_q_backward_input`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearQDims {
    /// Linear (`linear`).
    pub linear: LinearDims,
    /// Affine (`affine`).
    pub affine: AffineDims,
}

/// [`crate::BackendModule::linear_q_forward`]: composes [`dequant_affine_bf16_dims`]
/// for the quantised `[out, in]` weight and [`linear_forward_dims`] for `input` `[..., in]`
/// (`F32` or `Bf16`). The output is `F32` `[..., out]`.
pub fn linear_q_forward_dims(
    input: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    spec: crate::AffineSpec,
) -> Result<LinearQDims, OjasError> {
    const OP: &str = "linear_q_forward";
    matmul_operand(OP, input)?;
    let affine = dequant_affine_bf16_dims_op(OP, packed, scales, biases, spec)?;
    let linear = linear_dims_with_weight(OP, input, affine.rows, affine.cols)?;
    Ok(LinearQDims { linear, affine })
}

/// [`crate::BackendModule::linear_q_backward_input`]: composes [`dequant_affine_bf16_dims`]
/// for the quantised `[out, in]` weight and [`linear_backward_dims`] for `input` `[..., in]`
/// and `grad_output` `[..., out]` (each `F32` or `Bf16`). The returned gradient is `F32`
/// shaped like `input`.
pub fn linear_q_backward_input_dims(
    input: &Tensor,
    packed: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    spec: crate::AffineSpec,
    grad_output: &Tensor,
) -> Result<LinearQDims, OjasError> {
    const OP: &str = "linear_q_backward_input";
    matmul_operands(OP, &[input, grad_output])?;
    let affine = dequant_affine_bf16_dims_op(OP, packed, scales, biases, spec)?;
    let linear = linear_dims_with_weight(OP, input, affine.rows, affine.cols)?;
    if grad_output.shape() != linear.out_shape.as_slice() {
        return Err(refuse(
            OP,
            format!(
                "grad shape {:?} != forward shape {:?}",
                grad_output.shape(),
                linear.out_shape
            ),
        ));
    }
    Ok(LinearQDims { linear, affine })
}

/// Dimensions of a checked [`crate::BackendModule::paged_kv_write`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvBlockWriteDims {
    /// Number of tokens being scattered into the KV pool.
    pub num_tokens: usize,
    /// Total physical blocks in the cache pool.
    pub num_blocks: usize,
    /// Tokens per physical block.
    pub block_size: usize,
    /// Number of key/value heads.
    pub kv_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Storage dtype of the paged KV pool.
    pub page_dtype: crate::KvPageDType,
}

/// Check the operands of [`crate::BackendModule::paged_kv_write`]:
/// `cache_pool` is `[num_blocks, block_size, Hkv, page_dtype.last_dim(D)]` with dtype
/// `page_dtype.tensor_dtype()`, `src` is `F32 [N, Hkv, D]`, and `slot_mapping` is `U32 [N]`.
pub fn paged_kv_write_dims(
    cache_pool: &Tensor,
    src: &Tensor,
    slot_mapping: &Tensor,
    block_size: usize,
    page_dtype: crate::KvPageDType,
) -> Result<PagedKvBlockWriteDims, OjasError> {
    const OP: &str = "paged_kv_write";
    if block_size == 0 {
        return Err(refuse(OP, "block_size must be >= 1"));
    }
    let expected_dtype = page_dtype.tensor_dtype();
    if cache_pool.dtype() != expected_dtype {
        return Err(OjasError::Dtype {
            op: OP,
            expected: expected_dtype,
            got: cache_pool.dtype(),
        });
    }
    f32_operand(OP, src)?;
    if slot_mapping.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::U32,
            got: slot_mapping.dtype(),
        });
    }
    let [num_blocks, pool_bs, kv_heads, pool_last] = rank4(OP, "cache_pool", cache_pool)?;
    let [num_tokens, src_kv_heads, head_dim] = match *src.shape() {
        [n, h, d] => [n, h, d],
        ref other => {
            return Err(refuse(
                OP,
                format!("src rank {} != 3, shape {other:?}", other.len()),
            ))
        }
    };
    let [map_len] = match *slot_mapping.shape() {
        [n] => [n],
        ref other => {
            return Err(refuse(
                OP,
                format!("slot_mapping rank {} != 1, shape {other:?}", other.len()),
            ))
        }
    };
    if [num_blocks, pool_bs, kv_heads, head_dim, num_tokens].contains(&0) {
        return Err(refuse(OP, "zero dimension in paged_kv_write operands"));
    }
    if pool_bs != block_size {
        return Err(refuse(
            OP,
            format!("cache_pool block_size {pool_bs} != {block_size}"),
        ));
    }
    if src_kv_heads != kv_heads {
        return Err(refuse(
            OP,
            format!("src kv_heads {src_kv_heads} != cache_pool kv_heads {kv_heads}"),
        ));
    }
    let expected_last = page_dtype.last_dim(head_dim);
    if pool_last != expected_last {
        return Err(refuse(
            OP,
            format!(
                "cache_pool last dim {pool_last} != expected {expected_last} for {page_dtype:?} head_dim {head_dim}"
            ),
        ));
    }
    if map_len != num_tokens {
        return Err(refuse(
            OP,
            format!("slot_mapping len {map_len} != src tokens {num_tokens}"),
        ));
    }
    Ok(PagedKvBlockWriteDims {
        num_tokens,
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        page_dtype,
    })
}

/// Dimensions of a checked [`crate::BackendModule::paged_kv_attention_forward`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedKvAttentionDims {
    /// Batch size (number of sequences).
    pub batch: usize,
    /// Query sequence length per batch item.
    pub tq: usize,
    /// Number of query attention heads.
    pub heads: usize,
    /// Number of key/value attention heads.
    pub kv_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Total physical blocks in the cache pool.
    pub num_blocks: usize,
    /// Tokens per physical block.
    pub block_size: usize,
    /// Maximum logical blocks per sequence in `block_tables`.
    pub max_blocks_per_seq: usize,
    /// Storage dtype of the paged KV pool.
    pub page_dtype: crate::KvPageDType,
    /// Optional sliding attention window length.
    pub window: Option<usize>,
}

/// Check the operands of [`crate::BackendModule::paged_kv_attention_forward`]:
/// `q` is `F32 [B, Tq, H, D]`, `k_pool` and `v_pool` are
/// `[num_blocks, block_size, Hkv, page_dtype.last_dim(D)]` with dtype `page_dtype.tensor_dtype()`,
/// `block_tables` is `U32 [B, max_blocks_per_seq]`, and `seq_lens` is `U32 [B]`.
#[allow(clippy::too_many_arguments)]
pub fn paged_kv_attention_dims(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_tables: &Tensor,
    seq_lens: &Tensor,
    block_size: usize,
    page_dtype: crate::KvPageDType,
    window: Option<usize>,
) -> Result<PagedKvAttentionDims, OjasError> {
    const OP: &str = "paged_kv_attention_forward";
    if block_size == 0 {
        return Err(refuse(OP, "block_size must be >= 1"));
    }
    if window == Some(0) {
        return Err(refuse(OP, "attention window must be at least 1"));
    }
    f32_operand(OP, q)?;
    let expected_dtype = page_dtype.tensor_dtype();
    if k_pool.dtype() != expected_dtype {
        return Err(OjasError::Dtype {
            op: OP,
            expected: expected_dtype,
            got: k_pool.dtype(),
        });
    }
    if v_pool.dtype() != expected_dtype {
        return Err(OjasError::Dtype {
            op: OP,
            expected: expected_dtype,
            got: v_pool.dtype(),
        });
    }
    if block_tables.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::U32,
            got: block_tables.dtype(),
        });
    }
    if seq_lens.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::U32,
            got: seq_lens.dtype(),
        });
    }
    let [batch, tq, heads, head_dim] = rank4(OP, "q", q)?;
    let k_shape = rank4(OP, "k_pool", k_pool)?;
    let v_shape = rank4(OP, "v_pool", v_pool)?;
    if k_shape != v_shape {
        return Err(refuse(
            OP,
            format!("k_pool {k_shape:?} != v_pool {v_shape:?}"),
        ));
    }
    let [num_blocks, pool_bs, kv_heads, pool_last] = k_shape;
    let (bt_b, max_blocks_per_seq) = rank2(OP, "block_tables", block_tables)?;
    let [sl_b] = match *seq_lens.shape() {
        [b] => [b],
        ref other => {
            return Err(refuse(
                OP,
                format!("seq_lens rank {} != 1, shape {other:?}", other.len()),
            ))
        }
    };
    if [
        batch,
        tq,
        heads,
        head_dim,
        num_blocks,
        pool_bs,
        kv_heads,
        max_blocks_per_seq,
    ]
    .contains(&0)
    {
        return Err(refuse(OP, "zero dimension in paged_attention_forward"));
    }
    if pool_bs != block_size {
        return Err(refuse(
            OP,
            format!("pool block_size {pool_bs} != {block_size}"),
        ));
    }
    if heads % kv_heads != 0 {
        return Err(refuse(
            OP,
            format!("{heads} query heads over {kv_heads} kv heads"),
        ));
    }
    let expected_last = page_dtype.last_dim(head_dim);
    if pool_last != expected_last {
        return Err(refuse(
            OP,
            format!(
                "pool last dim {pool_last} != expected {expected_last} for {page_dtype:?} head_dim {head_dim}"
            ),
        ));
    }
    if bt_b != batch || sl_b != batch {
        return Err(refuse(
            OP,
            format!("batch mismatch: q={batch}, block_tables={bt_b}, seq_lens={sl_b}"),
        ));
    }
    Ok(PagedKvAttentionDims {
        batch,
        tq,
        heads,
        kv_heads,
        head_dim,
        num_blocks,
        block_size,
        max_blocks_per_seq,
        page_dtype,
        window,
    })
}

/// Dimensions of a checked [`crate::BackendModule::linear_quant_forward`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearQuantDims {
    /// Underlying linear projection dimensions.
    pub linear: LinearDims,
    /// Quantization scheme of the packed weight.
    pub scheme: crate::QuantScheme,
    /// Logical output row count of the weight matrix.
    pub rows: usize,
    /// Logical input column count of the weight matrix.
    pub cols: usize,
    /// Packed `u32` words per weight row.
    pub words_per_row: usize,
}

/// Check the operands of [`crate::BackendModule::linear_quant_forward`].
#[allow(clippy::too_many_arguments)]
pub fn linear_quant_forward_dims(
    input: &Tensor,
    packed: &Tensor,
    scales: Option<&Tensor>,
    biases: Option<&Tensor>,
    scheme: crate::QuantScheme,
    rows: usize,
    cols: usize,
) -> Result<LinearQuantDims, OjasError> {
    const OP: &str = "linear_quant_forward";
    matmul_operand(OP, input)?;
    if rows == 0 || cols == 0 {
        return Err(refuse(OP, format!("empty weight [{rows}, {cols}]")));
    }
    if packed.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::U32,
            got: packed.dtype(),
        });
    }
    let words_per_row = scheme.packed_words_per_row(OP, cols)?;
    let (pr, pw) = rank2(OP, "packed", packed)?;
    if pr != rows || pw != words_per_row {
        return Err(refuse(
            OP,
            format!("packed shape [{pr}, {pw}] != expected [{rows}, {words_per_row}]"),
        ));
    }
    match scheme {
        crate::QuantScheme::Affine(spec) => {
            let s = scales.ok_or_else(|| refuse(OP, "Affine scheme requires scales"))?;
            let b = biases.ok_or_else(|| refuse(OP, "Affine scheme requires biases"))?;
            let affine = dequant_affine_bf16_dims_op(OP, packed, s, b, spec)?;
            if affine.rows != rows || affine.cols != cols {
                return Err(refuse(
                    OP,
                    format!(
                        "affine dims [{}, {}] != [{rows}, {cols}]",
                        affine.rows, affine.cols
                    ),
                ));
            }
        }
        crate::QuantScheme::GgufQ4K | crate::QuantScheme::GgufQ6K => {
            if scales.is_some() || biases.is_some() {
                return Err(refuse(
                    OP,
                    format!("{scheme:?} does not accept external scales or biases"),
                ));
            }
        }
        crate::QuantScheme::Int8PerChannel => {
            let s =
                scales.ok_or_else(|| refuse(OP, "Int8PerChannel requires F32 [rows] scales"))?;
            if biases.is_some() {
                return Err(refuse(OP, "Int8PerChannel does not accept biases"));
            }
            f32_operand(OP, s)?;
            if s.shape() != [rows] {
                return Err(refuse(
                    OP,
                    format!("scales shape {:?} != [{rows}]", s.shape()),
                ));
            }
        }
    }
    let linear = linear_dims_with_weight(OP, input, rows, cols)?;
    Ok(LinearQuantDims {
        linear,
        scheme,
        rows,
        cols,
        words_per_row,
    })
}

fn rank2(op: &'static str, what: &str, tensor: &Tensor) -> Result<(usize, usize), OjasError> {
    match *tensor.shape() {
        [a, b] => Ok((a, b)),
        ref other => Err(refuse(
            op,
            format!("{what} rank {} != 2, shape {other:?}", other.len()),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BackendId, Budget, DeviceBuffer};
    use std::any::Any;
    use std::sync::Arc;

    fn budget() -> Budget {
        Budget::new(1 << 24)
    }

    fn f(shape: &[usize]) -> Tensor {
        Tensor::zeros(shape, DType::F32, &budget()).unwrap()
    }

    fn u(shape: &[usize]) -> Tensor {
        Tensor::zeros(shape, DType::U32, &budget()).unwrap()
    }

    fn of(dtype: DType, shape: &[usize]) -> Tensor {
        Tensor::zeros(shape, dtype, &budget()).unwrap()
    }

    /// A one-element tensor viewed with stride 0 on every axis: legal
    /// metadata of any shape, whatever its product, with no allocation.
    fn broadcast(dtype: DType, shape: &[usize]) -> Tensor {
        of(dtype, &[1])
            .view(shape, &vec![0; shape.len()], 0)
            .unwrap()
    }

    /// Device memory that reports `len` bytes and holds none, so a
    /// contiguous tensor of any size can exist as metadata.
    #[derive(Debug)]
    struct Phantom(usize);

    impl DeviceBuffer for Phantom {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            self.0
        }
        fn read_bytes(&self, _: usize, _: usize) -> Result<Vec<u8>, OjasError> {
            Err(OjasError::Unsupported {
                op: "Phantom::read_bytes",
                detail: "metadata only".to_string(),
            })
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn phantom(dtype: DType, shape: &[usize]) -> Tensor {
        let bytes = shape.iter().product::<usize>() * dtype.size();
        Tensor::from_device(
            Arc::new(Phantom(bytes)),
            shape,
            dtype,
            &Budget::new(u64::MAX),
        )
        .unwrap()
    }

    #[track_caller]
    fn shape_err<T: std::fmt::Debug>(r: Result<T, OjasError>, op: &str, needle: &str) {
        match r {
            Err(OjasError::Shape { op: got, detail }) => {
                assert_eq!(got, op, "{detail}");
                assert!(detail.contains(needle), "{op}: {detail:?} lacks {needle:?}");
            }
            other => panic!("{op}: expected Shape containing {needle:?}, got {other:?}"),
        }
    }

    #[track_caller]
    fn range_err<T: std::fmt::Debug>(r: Result<T, OjasError>, op: &str, needle: &str) {
        match r {
            Err(OjasError::OutOfRange { op: got, detail }) => {
                assert_eq!(got, op, "{detail}");
                assert!(detail.contains(needle), "{op}: {detail:?} lacks {needle:?}");
            }
            other => panic!("{op}: expected OutOfRange containing {needle:?}, got {other:?}"),
        }
    }

    #[track_caller]
    fn dtype_err<T: std::fmt::Debug>(
        r: Result<T, OjasError>,
        op: &str,
        expected: DType,
        got: DType,
    ) {
        match r {
            Err(OjasError::Dtype {
                op: o,
                expected: e,
                got: g,
            }) => assert_eq!((o, e, g), (op, expected, got)),
            other => panic!("{op}: expected Dtype {expected:?}/{got:?}, got {other:?}"),
        }
    }

    // ---- per-operand rules, shared by every validator -------------------

    #[test]
    fn every_operand_refuses_a_zero_extent_and_a_wrong_dtype() {
        let op = "silu_backward";
        let ok = f(&[2, 3]);
        shape_err(silu_backward_dims(&f(&[2, 0]), &ok), op, "empty tensor");
        shape_err(silu_backward_dims(&ok, &f(&[0])), op, "empty tensor");
        dtype_err(
            silu_backward_dims(&u(&[2, 3]), &ok),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            silu_backward_dims(&ok, &of(DType::Bf16, &[2, 3])),
            op,
            DType::F32,
            DType::Bf16,
        );
        // The first operand's refusal wins, and dtype precedes emptiness.
        dtype_err(
            silu_backward_dims(&u(&[0]), &f(&[0])),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(silu_backward_dims(&f(&[0]), &u(&[2])), op, "empty tensor");
    }

    #[test]
    fn an_operand_whose_element_or_byte_count_overflows_is_out_of_range() {
        let big = broadcast(DType::F32, &[1 << 40, 1 << 40]);
        range_err(silu_forward_dims(&big), "silu_forward", "shape product");
        // Elements fit, bytes do not.
        let bytes = broadcast(DType::F32, &[usize::MAX / 2]);
        range_err(silu_forward_dims(&bytes), "silu_forward", "byte length");
        // A zero extent is refused as empty before any product is formed.
        let zero = broadcast(DType::F32, &[0, usize::MAX, usize::MAX]);
        shape_err(silu_forward_dims(&zero), "silu_forward", "empty tensor");
    }

    // ---- embedding ------------------------------------------------------

    #[test]
    fn embedding_forward_rules() {
        let op = "embedding_forward";
        let table = f(&[10, 4]);
        let d = embedding_forward_dims(&table, &u(&[2, 3])).unwrap();
        assert_eq!(
            d,
            EmbeddingDims {
                vocab: 10,
                dim: 4,
                tokens: 6,
                out_shape: vec![2, 3, 4]
            }
        );
        // Rank-0 ids give a [dim] row.
        let d = embedding_forward_dims(&table, &u(&[])).unwrap();
        assert_eq!((d.tokens, d.out_shape), (1, vec![4]));
        // A Bf16 or F16 table is a half-precision operand slot; its dims are the F32 ones.
        let d = embedding_forward_dims(&of(DType::Bf16, &[10, 4]), &u(&[2, 3])).unwrap();
        assert_eq!((d.vocab, d.dim, d.out_shape), (10, 4, vec![2, 3, 4]));
        let d = embedding_forward_dims(&of(DType::F16, &[10, 4]), &u(&[3])).unwrap();
        assert_eq!((d.vocab, d.dim, d.out_shape), (10, 4, vec![3, 4]));
        // The ids are not: Bf16 ids are refused naming U32, and an F64
        // table naming F32.
        dtype_err(
            embedding_forward_dims(&table, &of(DType::Bf16, &[3])),
            op,
            DType::U32,
            DType::Bf16,
        );
        dtype_err(
            embedding_forward_dims(&of(DType::F64, &[10, 4]), &u(&[3])),
            op,
            DType::F32,
            DType::F64,
        );
        let f16_dims = embedding_forward_dims(&of(DType::F16, &[10, 4]), &u(&[3])).unwrap();
        assert_eq!(f16_dims.vocab, 10);
        assert_eq!(f16_dims.dim, 4);
        for bad in [&[10][..], &[], &[2, 5, 4]] {
            shape_err(
                embedding_forward_dims(&f(bad), &u(&[3])),
                op,
                "embedding table rank",
            );
        }
        dtype_err(
            embedding_forward_dims(&u(&[10, 4]), &u(&[3])),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            embedding_forward_dims(&table, &f(&[3])),
            op,
            DType::U32,
            DType::F32,
        );
        // Table before ids: both wrong reports the table.
        dtype_err(
            embedding_forward_dims(&u(&[10, 4]), &f(&[3])),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            embedding_forward_dims(&f(&[10, 0]), &u(&[3])),
            op,
            "empty tensor",
        );
        shape_err(embedding_forward_dims(&table, &u(&[0])), op, "empty tensor");
        // tokens * dim overflows although each operand fits.
        let wide = broadcast(DType::F32, &[2, 1 << 40]);
        let many = broadcast(DType::U32, &[1 << 40]);
        range_err(embedding_forward_dims(&wide, &many), op, "shape product");
    }

    #[test]
    fn embedding_backward_rules() {
        let op = "embedding_backward";
        let table = f(&[10, 4]);
        let ids = u(&[2, 3]);
        let d = embedding_backward_dims(&table, &ids, &f(&[2, 3, 4])).unwrap();
        assert_eq!(
            (d.vocab, d.dim, d.tokens, d.out_shape),
            (10, 4, 6, vec![10, 4])
        );
        // A Bf16 table gives the same dims; the gradient stays F32.
        let half = of(DType::Bf16, &[10, 4]);
        let d = embedding_backward_dims(&half, &ids, &f(&[2, 3, 4])).unwrap();
        assert_eq!((d.vocab, d.dim, d.out_shape), (10, 4, vec![10, 4]));
        dtype_err(
            embedding_backward_dims(&half, &ids, &of(DType::Bf16, &[2, 3, 4])),
            op,
            DType::F32,
            DType::Bf16,
        );
        for bad in [&[2, 3][..], &[2, 3, 5], &[6, 4], &[3, 2, 4], &[1, 2, 3, 4]] {
            shape_err(
                embedding_backward_dims(&table, &ids, &f(bad)),
                op,
                "embedding grad shape",
            );
        }
        // The table's rank is checked before the gradient's shape.
        shape_err(
            embedding_backward_dims(&f(&[40]), &ids, &f(&[9])),
            op,
            "embedding table rank",
        );
        dtype_err(
            embedding_backward_dims(&table, &ids, &u(&[2, 3, 4])),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            embedding_backward_dims(&table, &f(&[2, 3]), &f(&[2, 3, 4])),
            op,
            DType::U32,
            DType::F32,
        );
        dtype_err(
            embedding_backward_dims(&u(&[10, 4]), &ids, &f(&[2, 3, 4])),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            embedding_backward_dims(&table, &ids, &f(&[2, 0, 4])),
            op,
            "empty tensor",
        );
    }

    // ---- linear ---------------------------------------------------------

    #[test]
    fn linear_forward_rules() {
        let op = "linear_forward";
        let w = f(&[5, 4]);
        let d = linear_forward_dims(&f(&[2, 3, 4]), &w).unwrap();
        assert_eq!(
            d,
            LinearDims {
                rows: 6,
                in_features: 4,
                out_features: 5,
                out_shape: vec![2, 3, 5]
            }
        );
        let d = linear_forward_dims(&f(&[4]), &w).unwrap();
        assert_eq!((d.rows, d.out_shape), (1, vec![5]));
        shape_err(
            linear_forward_dims(&f(&[]), &w),
            op,
            "input rank 0 has no in-features",
        );
        for bad in [&[20][..], &[], &[1, 5, 4]] {
            shape_err(linear_forward_dims(&f(&[2, 4]), &f(bad)), op, "weight rank");
        }
        shape_err(
            linear_forward_dims(&f(&[2, 3]), &w),
            op,
            "input in-features 3 != weight in-features 4",
        );
        // The weight rank is checked before the input rank.
        shape_err(linear_forward_dims(&f(&[]), &f(&[4])), op, "weight rank");
        let f16_lin = linear_forward_dims(&f(&[2, 4]), &of(DType::F16, &[5, 4])).unwrap();
        assert_eq!(f16_lin.rows, 2);
        assert_eq!(f16_lin.out_features, 5);
        dtype_err(
            linear_forward_dims(&f(&[2, 4]), &of(DType::F64, &[5, 4])),
            op,
            DType::F32,
            DType::F64,
        );
        shape_err(
            linear_forward_dims(&f(&[2, 4]), &f(&[0, 4])),
            op,
            "empty tensor",
        );
    }

    #[test]
    fn linear_backward_rules() {
        let op = "linear_backward";
        let (x, w) = (f(&[2, 3, 4]), f(&[5, 4]));
        let d = linear_backward_dims(&x, &w, &f(&[2, 3, 5])).unwrap();
        assert_eq!((d.rows, d.out_shape), (6, vec![2, 3, 5]));
        for bad in [&[2, 3, 4][..], &[6, 5], &[2, 3], &[3, 2, 5], &[1, 2, 3, 5]] {
            shape_err(linear_backward_dims(&x, &w, &f(bad)), op, "grad shape");
        }
        // Forward rules come before the gradient check.
        shape_err(
            linear_backward_dims(&f(&[2, 3]), &w, &f(&[9])),
            op,
            "in-features",
        );
        dtype_err(
            linear_backward_dims(&x, &w, &u(&[2, 3, 5])),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn linear_output_overflow_is_out_of_range_for_contiguous_operands() {
        // rows * out = 2^64 elements; each operand is 2^34 bytes.
        let (x, w) = (
            phantom(DType::F32, &[1 << 32, 1]),
            phantom(DType::F32, &[1 << 32, 1]),
        );
        assert!(x.is_contiguous().unwrap());
        range_err(
            linear_forward_dims(&x, &w),
            "linear_forward",
            "shape product",
        );
        // rows * out = 2^62 elements fit, their bytes do not.
        let (x, w) = (
            phantom(DType::F32, &[1 << 31, 1]),
            phantom(DType::F32, &[1 << 31, 1]),
        );
        range_err(linear_forward_dims(&x, &w), "linear_forward", "byte length");
        // The same sizes one power lower pass.
        let (x, w) = (
            phantom(DType::F32, &[1 << 30, 1]),
            phantom(DType::F32, &[1 << 30, 1]),
        );
        assert_eq!(
            linear_forward_dims(&x, &w).unwrap().out_shape,
            vec![1 << 30, 1 << 30]
        );
    }

    // ---- rms_norm and rms_qk_norm ---------------------------------------

    #[test]
    fn rms_norm_forward_rules() {
        let op = "rms_norm_forward";
        let d = rms_norm_forward_dims(&f(&[2, 3, 8]), &f(&[8]), 1e-6).unwrap();
        assert_eq!(d, RmsDims { rows: 6, dim: 8 });
        assert_eq!(
            rms_norm_forward_dims(&f(&[8]), &f(&[8]), 0.0).unwrap(),
            RmsDims { rows: 1, dim: 8 }
        );
        shape_err(
            rms_norm_forward_dims(&f(&[]), &f(&[1]), 1e-6),
            op,
            "rms_norm input rank 0",
        );
        for bad in [&[7][..], &[9], &[1, 8], &[]] {
            shape_err(
                rms_norm_forward_dims(&f(&[2, 8]), &f(bad), 1e-6),
                op,
                "rms weight",
            );
        }
        for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                rms_norm_forward_dims(&f(&[2, 8]), &f(&[8]), eps),
                Err(OjasError::NonFinite {
                    op: "rms_norm_forward"
                })
            ));
            // eps is checked before the shapes, after the operands.
            assert!(matches!(
                rms_norm_forward_dims(&f(&[]), &f(&[3]), eps),
                Err(OjasError::NonFinite { .. })
            ));
            dtype_err(
                rms_norm_forward_dims(&u(&[2, 8]), &f(&[8]), eps),
                op,
                DType::F32,
                DType::U32,
            );
        }
        dtype_err(
            rms_norm_forward_dims(&f(&[2, 8]), &u(&[8]), 1e-6),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn rms_norm_backward_rules() {
        let op = "rms_norm_backward";
        let (x, w) = (f(&[2, 8]), f(&[8]));
        assert_eq!(
            rms_norm_backward_dims(&x, &w, &f(&[2, 8]), 1e-6).unwrap(),
            RmsDims { rows: 2, dim: 8 }
        );
        shape_err(
            rms_norm_backward_dims(&x, &w, &f(&[8, 2]), 1e-6),
            op,
            "does not match",
        );
        // grad_output is checked before eps and before the weight.
        shape_err(
            rms_norm_backward_dims(&x, &f(&[3]), &f(&[16]), f32::NAN),
            op,
            "does not match",
        );
        assert!(matches!(
            rms_norm_backward_dims(&x, &f(&[3]), &f(&[2, 8]), f32::NAN),
            Err(OjasError::NonFinite {
                op: "rms_norm_backward"
            })
        ));
        shape_err(
            rms_norm_backward_dims(&x, &f(&[3]), &f(&[2, 8]), 1e-6),
            op,
            "rms weight",
        );
        dtype_err(
            rms_norm_backward_dims(&x, &w, &u(&[2, 8]), 1e-6),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn rms_qk_norm_checks_both_pairs_under_the_rms_norm_name() {
        let (q, k, w) = (f(&[2, 3, 8]), f(&[2, 1, 8]), f(&[8]));
        let (qd, kd) = rms_qk_norm_forward_dims(&q, &k, &w, &w, 1e-6).unwrap();
        assert_eq!(
            (qd, kd),
            (RmsDims { rows: 6, dim: 8 }, RmsDims { rows: 2, dim: 8 })
        );
        // A malformed k is refused even though q is fine, before either runs.
        shape_err(
            rms_qk_norm_forward_dims(&q, &k, &w, &f(&[4]), 1e-6),
            "rms_norm_forward",
            "rms weight",
        );
        // q's pair is checked first.
        dtype_err(
            rms_qk_norm_forward_dims(&u(&[2]), &f(&[0]), &w, &w, 1e-6),
            "rms_norm_forward",
            DType::F32,
            DType::U32,
        );
        let (gq, gk) = (f(&[2, 3, 8]), f(&[2, 1, 8]));
        assert!(rms_qk_norm_backward_dims(&q, &k, &w, &w, &gq, &gk, 1e-6).is_ok());
        shape_err(
            rms_qk_norm_backward_dims(&q, &k, &w, &w, &gq, &gq, 1e-6),
            "rms_norm_backward",
            "does not match",
        );
    }

    // ---- rope -----------------------------------------------------------

    #[test]
    fn rope_rules() {
        type Rope = fn(&Tensor, &Tensor, &Tensor) -> Result<RopeDims, OjasError>;
        let checks: [(&str, Rope); 2] = [
            ("rope_half_split_forward", rope_half_split_forward_dims),
            ("rope_half_split_backward", rope_half_split_backward_dims),
        ];
        for (op, check) in checks {
            let x = f(&[2, 5, 3, 8]);
            let same_tables = f(&[2, 5, 3, 8]);
            let d = check(&x, &same_tables, &same_tables).unwrap();
            assert_eq!(
                d,
                RopeDims {
                    rows: 30,
                    dim: 8,
                    layout: RopeLayout::Same
                }
            );
            let td = f(&[5, 8]);
            let d = check(&x, &td, &td).unwrap();
            assert_eq!(d.layout, RopeLayout::TimeDim { time: 5, heads: 3 });
            // A rank-2 x with [T, D] tables is the Same layout.
            assert_eq!(check(&td, &td, &td).unwrap().layout, RopeLayout::Same);
            shape_err(check(&x, &td, &f(&[5, 6])), op, "cos shape");
            shape_err(check(&f(&[]), &f(&[]), &f(&[])), op, "rope input rank 0");
            let odd = f(&[3, 5]);
            shape_err(check(&odd, &odd, &odd), op, "rope last dim 5 is odd");
            for bad in [&[4, 8][..], &[5, 6], &[1, 5, 8], &[8], &[2, 5, 3, 6]] {
                let t = f(bad);
                shape_err(check(&x, &t, &t), op, "does not broadcast");
            }
            // [T, D] tables need a rank-4 x.
            let x3 = f(&[5, 3, 8]);
            shape_err(check(&x3, &td, &td), op, "does not broadcast");
            dtype_err(check(&x, &td, &u(&[5, 8])), op, DType::F32, DType::U32);
            shape_err(check(&x, &f(&[0, 8]), &td), op, "empty tensor");
        }
    }

    // ---- causal sdpa ----------------------------------------------------

    #[test]
    fn causal_sdpa_forward_rules() {
        let op = "causal_sdpa_forward";
        let q = f(&[2, 3, 5, 4]);
        let d = causal_sdpa_forward_dims(&q, &q, &q, None).unwrap();
        assert_eq!(
            d,
            SdpaDims {
                batch: 2,
                heads: 3,
                kv_heads: 3,
                seq: 5,
                head_dim: 4
            }
        );
        for rank in [&[][..], &[4], &[5, 4], &[3, 5, 4], &[1, 2, 3, 5, 4]] {
            let t = f(rank);
            shape_err(
                causal_sdpa_forward_dims(&t, &t, &t, None),
                op,
                "sdpa query rank",
            );
        }
        // A mismatch on each axis, in k and in v.
        for bad in [[1, 3, 5, 4], [2, 1, 5, 4], [2, 3, 6, 4], [2, 3, 5, 2]] {
            let t = f(&bad);
            shape_err(causal_sdpa_forward_dims(&q, &t, &q, None), op, "differ");
            shape_err(causal_sdpa_forward_dims(&q, &q, &t, None), op, "differ");
        }
        // Legal grouped-query: both K and V carry the smaller head count.
        let kv = f(&[2, 1, 5, 4]);
        let gqa = causal_sdpa_forward_dims(&q, &kv, &kv, None).unwrap();
        assert_eq!(gqa.heads, 3);
        assert_eq!(gqa.kv_heads, 1);
        // Not a divisor, and more KV heads than query heads. A zero KV-head
        // count is an empty tensor, refused before the grouping check.
        for bad in [[2, 2, 5, 4], [2, 6, 5, 4]] {
            let t = f(&bad);
            shape_err(causal_sdpa_forward_dims(&q, &t, &t, None), op, "differ");
        }
        dtype_err(
            causal_sdpa_forward_dims(&q, &q, &u(&[2, 3, 5, 4]), None),
            op,
            DType::F32,
            DType::U32,
        );
        // A wide head dimension is not a shape error; device limits are the backend's.
        let wide = f(&[1, 1, 1, 4096]);
        assert!(causal_sdpa_forward_dims(&wide, &wide, &wide, None).is_ok());
    }

    #[test]
    fn causal_sdpa_window_rules() {
        let q = f(&[2, 3, 5, 4]);
        for w in [Some(1), Some(4), Some(5), Some(usize::MAX), None] {
            assert!(causal_sdpa_forward_dims(&q, &q, &q, w).is_ok(), "{w:?}");
        }
        shape_err(
            causal_sdpa_forward_dims(&q, &q, &q, Some(0)),
            "causal_sdpa_forward",
            "sdpa window must be at least 1",
        );
        let lse = f(&[2, 3, 5]);
        shape_err(
            causal_sdpa_backward_dims(&q, &q, &q, &q, &lse, &q, Some(0)),
            "causal_sdpa_backward",
            "sdpa window must be at least 1",
        );
    }

    #[test]
    fn causal_sdpa_backward_rules() {
        let op = "causal_sdpa_backward";
        let q = f(&[2, 3, 5, 4]);
        let lse = f(&[2, 3, 5]);
        let call = |q: &Tensor, k: &Tensor, v: &Tensor, o: &Tensor, l: &Tensor, g: &Tensor| {
            causal_sdpa_backward_dims(q, k, v, o, l, g, None)
        };
        assert!(call(&q, &q, &q, &q, &lse, &f(&[2, 3, 5, 4])).is_ok());
        shape_err(
            call(&q, &q, &q, &q, &lse, &f(&[2, 3, 5, 2])),
            op,
            "sdpa grad shape",
        );
        // The gradient is checked before the rank, the output and the lse.
        let r3 = f(&[3, 5, 4]);
        shape_err(
            call(&r3, &r3, &r3, &f(&[1]), &f(&[1]), &f(&[4])),
            op,
            "sdpa grad shape",
        );
        shape_err(
            call(&r3, &r3, &r3, &r3, &f(&[3, 5]), &r3),
            op,
            "sdpa query rank",
        );
        // The output is the query's shape, the lse drops its last axis.
        shape_err(
            call(&q, &q, &q, &f(&[2, 3, 5, 2]), &lse, &q),
            op,
            "sdpa output shape",
        );
        for bad in [&[2, 3, 5, 1][..], &[2, 3, 4], &[2, 3], &[3, 5]] {
            shape_err(call(&q, &q, &q, &q, &f(bad), &q), op, "sdpa lse shape");
        }
        dtype_err(
            call(&q, &q, &q, &q, &u(&[2, 3, 5]), &q),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(call(&q, &f(&[2, 3, 6, 4]), &q, &q, &lse, &q), op, "differ");
        let kv = f(&[2, 1, 5, 4]);
        assert!(call(&q, &kv, &kv, &q, &lse, &q).is_ok());
        shape_err(
            call(&q, &f(&[2, 2, 5, 4]), &f(&[2, 2, 5, 4]), &q, &lse, &q),
            op,
            "differ",
        );
    }

    // ---- per-head gate --------------------------------------------------

    #[test]
    fn gate_forward_rules() {
        let op = "per_head_sigmoid_gate_forward";
        let (x, w, b, a) = (f(&[2, 5, 16]), f(&[4, 16]), f(&[4]), f(&[2, 5, 4, 8]));
        let d = per_head_sigmoid_gate_forward_dims(&x, &w, &b, &a).unwrap();
        assert_eq!(
            d,
            GateDims {
                rows: 10,
                d_model: 16,
                heads: 4,
                head_dim: 8
            }
        );
        let d = per_head_sigmoid_gate_forward_dims(&f(&[16]), &w, &b, &f(&[4, 8])).unwrap();
        assert_eq!(d.rows, 1);
        let call = |x: &Tensor, w: &Tensor, b: &Tensor, a: &Tensor| {
            per_head_sigmoid_gate_forward_dims(x, w, b, a)
        };
        for bad in [&[64][..], &[], &[1, 4, 16]] {
            shape_err(call(&x, &f(bad), &b, &a), op, "gate weight must be");
        }
        shape_err(call(&f(&[]), &w, &b, &f(&[4, 8])), op, "gate input rank 0");
        shape_err(
            call(&f(&[2, 5, 15]), &w, &b, &a),
            op,
            "gate weight in 16 != input dim 15",
        );
        for bad in [&[3][..], &[5], &[1, 4], &[]] {
            shape_err(call(&x, &w, &f(bad), &a), op, "gate bias");
        }
        for bad in [&[2, 5, 4][..], &[2, 5, 4, 8, 1], &[10, 4, 8]] {
            shape_err(call(&x, &w, &b, &f(bad)), op, "gate attn rank");
        }
        shape_err(
            call(&x, &w, &b, &f(&[2, 5, 3, 8])),
            op,
            "gate attn head axis",
        );
        shape_err(call(&x, &w, &b, &f(&[5, 2, 4, 8])), op, "gate attn prefix");
        shape_err(call(&x, &w, &b, &f(&[2, 6, 4, 8])), op, "gate attn prefix");
        dtype_err(call(&x, &w, &u(&[4]), &a), op, DType::F32, DType::U32);
    }

    #[test]
    fn gate_backward_rules() {
        let op = "per_head_sigmoid_gate_backward";
        let (x, w, b, a) = (f(&[2, 5, 16]), f(&[4, 16]), f(&[4]), f(&[2, 5, 4, 8]));
        assert!(per_head_sigmoid_gate_backward_dims(&x, &w, &b, &a, &f(&[2, 5, 4, 8])).is_ok());
        shape_err(
            per_head_sigmoid_gate_backward_dims(&x, &w, &b, &a, &f(&[2, 5, 4, 7])),
            op,
            "does not match",
        );
        // The gradient is checked before the layout.
        shape_err(
            per_head_sigmoid_gate_backward_dims(&x, &f(&[64]), &b, &a, &f(&[1])),
            op,
            "does not match",
        );
        shape_err(
            per_head_sigmoid_gate_backward_dims(&x, &f(&[64]), &b, &a, &a),
            op,
            "gate weight must be",
        );
    }

    // ---- value residual -------------------------------------------------

    #[test]
    fn value_residual_rules() {
        let (v, s) = (f(&[2, 3]), f(&[]));
        assert_eq!(value_residual_blend_forward_dims(&v, &v, &s).unwrap(), 6);
        for lam in [&[1][..], &[1, 1, 1]] {
            assert_eq!(
                value_residual_blend_forward_dims(&v, &v, &f(lam)).unwrap(),
                6
            );
        }
        let op = "value_residual_blend_forward";
        for lam in [&[2][..], &[1, 2], &[3, 1]] {
            shape_err(
                value_residual_blend_forward_dims(&v, &v, &f(lam)),
                op,
                "expected a scalar tensor",
            );
        }
        shape_err(
            value_residual_blend_forward_dims(&v, &f(&[3, 2]), &s),
            op,
            "does not match",
        );
        // lambda is checked before the value shapes.
        shape_err(
            value_residual_blend_forward_dims(&v, &f(&[6]), &f(&[2])),
            op,
            "expected a scalar",
        );
        dtype_err(
            value_residual_blend_forward_dims(&v, &v, &u(&[])),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            value_residual_blend_forward_dims(&v, &v, &f(&[0])),
            op,
            "empty tensor",
        );

        let op = "value_residual_blend_backward";
        assert_eq!(
            value_residual_blend_backward_dims(&v, &v, &s, &v).unwrap(),
            6
        );
        shape_err(
            value_residual_blend_backward_dims(&v, &v, &f(&[2]), &v),
            op,
            "lambda must be a scalar",
        );
        shape_err(
            value_residual_blend_backward_dims(&v, &f(&[6]), &s, &v),
            op,
            "does not match",
        );
        shape_err(
            value_residual_blend_backward_dims(&v, &v, &s, &f(&[2, 4])),
            op,
            "does not match",
        );
    }

    // ---- pointwise ------------------------------------------------------

    #[test]
    fn pointwise_rules() {
        type BroadcastTwo = fn(&Tensor, &Tensor) -> Result<StridedBroadcastDims, OjasError>;
        type BroadcastThree =
            fn(&Tensor, &Tensor, &Tensor) -> Result<StridedBroadcastDims, OjasError>;
        let (a, s) = (f(&[2, 3]), f(&[]));
        assert_eq!(silu_forward_dims(&a).unwrap(), 6);
        assert_eq!(silu_forward_dims(&s).unwrap(), 1);
        assert_eq!(silu_backward_dims(&a, &a).unwrap(), 6);
        assert_eq!(silu_backward_dims(&s, &s).unwrap(), 1);
        for bad in [&[3, 2][..], &[6], &[2, 3, 1], &[]] {
            shape_err(
                silu_backward_dims(&a, &f(bad)),
                "silu_backward",
                "does not match",
            );
        }
        dtype_err(
            silu_backward_dims(&a, &u(&[2, 3])),
            "silu_backward",
            DType::F32,
            DType::U32,
        );

        let twos: [(&str, BroadcastTwo); 2] = [
            ("mul_forward", mul_forward_dims),
            ("residual_add_forward", residual_add_forward_dims),
        ];
        for (op, check) in twos {
            assert_eq!(check(&a, &a).unwrap().out_elems, 6);
            assert_eq!(check(&s, &s).unwrap().out_elems, 1);
            // Broadcastable shapes succeed without copying.
            assert_eq!(check(&a, &s).unwrap().out_shape, vec![2, 3]);
            assert_eq!(check(&a, &f(&[1, 3])).unwrap().out_shape, vec![2, 3]);
            for bad in [&[3, 2][..], &[6]] {
                assert!(
                    matches!(check(&a, &f(bad)), Err(OjasError::Shape { .. })),
                    "{op}"
                );
            }
            dtype_err(check(&a, &u(&[2, 3])), op, DType::F32, DType::U32);
        }
        let threes: [(&str, BroadcastThree); 2] = [
            ("mul_backward", mul_backward_dims),
            ("residual_add_backward", residual_add_backward_dims),
        ];
        for (op, check) in threes {
            assert_eq!(check(&a, &a, &a).unwrap().out_elems, 6);
            assert!(
                matches!(check(&a, &f(&[3, 2]), &a), Err(OjasError::Shape { .. })),
                "{op}"
            );
            shape_err(check(&a, &a, &f(&[6])), op, "does not match");
            dtype_err(check(&a, &a, &u(&[2, 3])), op, DType::F32, DType::U32);
        }
    }

    // ---- cross-entropy --------------------------------------------------

    #[test]
    fn cross_entropy_rules() {
        type Ce = fn(&Tensor, &Tensor) -> Result<CeDims, OjasError>;
        let checks: [(&str, Ce); 2] = [
            (
                "cross_entropy_mean_forward",
                cross_entropy_mean_forward_dims,
            ),
            (
                "cross_entropy_mean_backward",
                cross_entropy_mean_backward_dims,
            ),
        ];
        for (op, check) in checks {
            assert_eq!(
                check(&f(&[2, 3, 7]), &u(&[2, 3])).unwrap(),
                CeDims { rows: 6, vocab: 7 }
            );
            // Rank-1 logits take rank-0 targets.
            assert_eq!(
                check(&f(&[7]), &u(&[])).unwrap(),
                CeDims { rows: 1, vocab: 7 }
            );
            shape_err(check(&f(&[]), &u(&[])), op, "cross-entropy logits rank 0");
            for bad in [&[6][..], &[3, 2], &[2, 3, 7], &[2], &[]] {
                shape_err(check(&f(&[2, 3, 7]), &u(bad)), op, "logits prefix");
            }
            dtype_err(check(&f(&[2, 7]), &f(&[2])), op, DType::U32, DType::F32);
            dtype_err(check(&u(&[2, 7]), &u(&[2])), op, DType::F32, DType::U32);
            // Logits before targets: both wrong reports the logits.
            dtype_err(check(&u(&[2, 7]), &f(&[2])), op, DType::F32, DType::U32);
            shape_err(check(&f(&[2, 7]), &u(&[0])), op, "empty tensor");
        }
    }

    // ---- optimizer and clip ---------------------------------------------

    #[test]
    fn clip_grad_norm_rules() {
        let op = "clip_grad_norm";
        assert_eq!(
            clip_grad_norm_dims(&[f(&[2, 3]), f(&[]), f(&[4])]).unwrap(),
            11
        );
        shape_err(clip_grad_norm_dims(&[]), op, "empty tensor");
        shape_err(clip_grad_norm_dims(&[f(&[2]), f(&[0])]), op, "empty tensor");
        dtype_err(
            clip_grad_norm_dims(&[f(&[2]), u(&[2])]),
            op,
            DType::F32,
            DType::U32,
        );
        // Each fits. Three eighths of usize::MAX elements fit, their bytes
        // do not; five quarters do not fit as elements.
        let eighth = broadcast(DType::F32, &[usize::MAX / 8]);
        let three = [eighth.clone(), eighth.clone(), eighth];
        range_err(
            clip_grad_norm_dims(&three),
            op,
            "total gradient byte length",
        );
        let quarter = broadcast(DType::F32, &[usize::MAX / 4]);
        let five: Vec<Tensor> = (0..5).map(|_| quarter.clone()).collect();
        range_err(clip_grad_norm_dims(&five), op, "total gradient length");
    }

    #[test]
    fn adamw_rules() {
        let op = "adamw_step";
        let p = f(&[3, 4]);
        assert_eq!(adamw_step_dims(&p, &p, &p, &p).unwrap(), 12);
        assert_eq!(
            adamw_step_dims(&f(&[]), &f(&[]), &f(&[]), &f(&[])).unwrap(),
            1
        );
        let bad = f(&[4, 3]);
        shape_err(adamw_step_dims(&p, &bad, &p, &p), op, "does not match");
    }

    #[test]
    fn adamw_batch_rules() {
        let op = "adamw_step_batch";
        assert_eq!(
            adamw_step_batch_dims(&[], 1.0).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            adamw_step_batch_dims(&[], 0.0).unwrap(),
            Vec::<usize>::new()
        );
        assert!(matches!(
            adamw_step_batch_dims(&[], f32::NAN),
            Err(OjasError::NonFinite {
                op: "adamw_step_batch"
            })
        ));
        assert!(matches!(
            adamw_step_batch_dims(&[], f32::INFINITY),
            Err(OjasError::NonFinite {
                op: "adamw_step_batch"
            })
        ));
        range_err(adamw_step_batch_dims(&[], -0.5), op, "negative");

        let cfg = crate::AdamWConfig::nanolab(1e-3, 0.01);
        let (mut p1, g1, mut m1, mut v1) = (f(&[3, 4]), f(&[3, 4]), f(&[3, 4]), f(&[3, 4]));
        let (mut p2, g2, mut m2, mut v2) = (f(&[5]), f(&[5]), f(&[5]), f(&[5]));
        let entries = [
            crate::AdamWBatchEntry {
                param: &mut p1,
                grad: &g1,
                moment1: &mut m1,
                moment2: &mut v1,
                config: cfg,
            },
            crate::AdamWBatchEntry {
                param: &mut p2,
                grad: &g2,
                moment1: &mut m2,
                moment2: &mut v2,
                config: cfg,
            },
        ];
        assert_eq!(adamw_step_batch_dims(&entries, 0.5).unwrap(), vec![12, 5]);

        let bad_shape = f(&[4, 3]);
        let bad_entries = [crate::AdamWBatchEntry {
            param: &mut p1,
            grad: &bad_shape,
            moment1: &mut m1,
            moment2: &mut v1,
            config: cfg,
        }];
        shape_err(
            adamw_step_batch_dims(&bad_entries, 1.0),
            op,
            "does not match",
        );

        let bad_dtype = u(&[3, 4]);
        let bad_dtype_entries = [crate::AdamWBatchEntry {
            param: &mut p1,
            grad: &bad_dtype,
            moment1: &mut m1,
            moment2: &mut v1,
            config: cfg,
        }];
        dtype_err(
            adamw_step_batch_dims(&bad_dtype_entries, 1.0),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn adamw_rules_extra() {
        let op = "adamw_step";
        let p = f(&[3, 4]);
        let bad = f(&[4, 3]);
        shape_err(adamw_step_dims(&p, &bad, &p, &p), op, "does not match");
        shape_err(adamw_step_dims(&p, &p, &bad, &p), op, "does not match");
        shape_err(adamw_step_dims(&p, &p, &p, &bad), op, "does not match");
        // Param before grad.
        dtype_err(
            adamw_step_dims(&u(&[3, 4]), &u(&[3, 4]), &p, &p),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            adamw_step_dims(&p, &p, &p, &u(&[3, 4])),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn muon_rules() {
        let op = "muon_ns5_step";
        let p = f(&[3, 4]);
        assert_eq!(
            muon_ns5_step_dims(&p, &p, &p).unwrap(),
            MuonDims { rows: 3, cols: 4 }
        );
        for rank in [&[][..], &[12], &[1, 3, 4]] {
            let t = f(rank);
            shape_err(
                muon_ns5_step_dims(&t, &t, &t),
                op,
                "muon parameter must be a matrix",
            );
        }
        shape_err(
            muon_ns5_step_dims(&p, &f(&[4, 3]), &p),
            op,
            "does not match",
        );
        shape_err(
            muon_ns5_step_dims(&p, &p, &f(&[3, 5])),
            op,
            "does not match",
        );
        dtype_err(
            muon_ns5_step_dims(&p, &u(&[3, 4]), &p),
            op,
            DType::F32,
            DType::U32,
        );
    }

    // ---- op names -------------------------------------------------------

    /// Every validator names the trait method the CPU backend reports, so a
    /// backend's existing error text does not change when it adopts these.
    #[test]
    fn every_validator_names_its_op() {
        fn unit<T>(r: Result<T, OjasError>) -> Result<(), OjasError> {
            r.map(|_| ())
        }
        // Every op takes F32 in its first position, so a U32 tensor in every
        // position is a Dtype refusal naming the op.
        let x = &u(&[2]);
        let cases = [
            ("embedding_forward", unit(embedding_forward_dims(x, x))),
            ("embedding_backward", unit(embedding_backward_dims(x, x, x))),
            ("linear_forward", unit(linear_forward_dims(x, x))),
            ("linear_backward", unit(linear_backward_dims(x, x, x))),
            ("rms_norm_forward", unit(rms_norm_forward_dims(x, x, 1e-6))),
            (
                "rms_norm_backward",
                unit(rms_norm_backward_dims(x, x, x, 1e-6)),
            ),
            (
                "rms_norm_forward",
                unit(rms_qk_norm_forward_dims(x, x, x, x, 1e-6)),
            ),
            (
                "rms_norm_backward",
                unit(rms_qk_norm_backward_dims(x, x, x, x, x, x, 1e-6)),
            ),
            (
                "rope_half_split_forward",
                unit(rope_half_split_forward_dims(x, x, x)),
            ),
            (
                "rope_half_split_backward",
                unit(rope_half_split_backward_dims(x, x, x)),
            ),
            (
                "causal_sdpa_forward",
                unit(causal_sdpa_forward_dims(x, x, x, None)),
            ),
            (
                "causal_sdpa_backward",
                unit(causal_sdpa_backward_dims(x, x, x, x, x, x, None)),
            ),
            (
                "per_head_sigmoid_gate_forward",
                unit(per_head_sigmoid_gate_forward_dims(x, x, x, x)),
            ),
            (
                "per_head_sigmoid_gate_backward",
                unit(per_head_sigmoid_gate_backward_dims(x, x, x, x, x)),
            ),
            (
                "value_residual_blend_forward",
                unit(value_residual_blend_forward_dims(x, x, x)),
            ),
            (
                "value_residual_blend_backward",
                unit(value_residual_blend_backward_dims(x, x, x, x)),
            ),
            ("silu_forward", unit(silu_forward_dims(x))),
            ("silu_backward", unit(silu_backward_dims(x, x))),
            ("mul_forward", unit(mul_forward_dims(x, x))),
            ("mul_backward", unit(mul_backward_dims(x, x, x))),
            (
                "residual_add_forward",
                unit(residual_add_forward_dims(x, x)),
            ),
            (
                "residual_add_backward",
                unit(residual_add_backward_dims(x, x, x)),
            ),
            (
                "cross_entropy_mean_forward",
                unit(cross_entropy_mean_forward_dims(x, x)),
            ),
            (
                "cross_entropy_mean_backward",
                unit(cross_entropy_mean_backward_dims(x, x)),
            ),
            (
                "clip_grad_norm",
                unit(clip_grad_norm_dims(std::slice::from_ref(x))),
            ),
            ("adamw_step", unit(adamw_step_dims(x, x, x, x))),
            ("muon_ns5_step", unit(muon_ns5_step_dims(x, x, x))),
            (
                "chunked_gdn_forward",
                unit(chunked_gdn_forward_dims(gdn_all(x))),
            ),
            (
                "chunked_gdn_backward",
                unit(chunked_gdn_backward_dims(gdn_all(x), x, x, Some(x))),
            ),
        ];
        for (want, got) in cases {
            dtype_err(got, want, DType::F32, DType::U32);
        }
        // The empty-list refusal of clip carries the name too.
        shape_err(clip_grad_norm_dims(&[]), "clip_grad_norm", "empty tensor");
    }

    /// Every operand position of every validator, with the others valid:
    /// the other dtype is a Dtype refusal naming the op and that slot's
    /// dtype, and a zero extent is an `"empty tensor"` Shape refusal.
    #[test]
    fn every_operand_position_refuses_a_wrong_dtype_and_a_zero_extent() {
        type Call = fn(&[Tensor]) -> Result<(), OjasError>;
        fn unit<T>(r: Result<T, OjasError>) -> Result<(), OjasError> {
            r.map(|_| ())
        }
        let cases: Vec<(&str, Call, Vec<Tensor>)> = vec![
            (
                "embedding_forward",
                |t| unit(embedding_forward_dims(&t[0], &t[1])),
                vec![f(&[10, 4]), u(&[2, 3])],
            ),
            (
                "embedding_backward",
                |t| unit(embedding_backward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[10, 4]), u(&[2, 3]), f(&[2, 3, 4])],
            ),
            (
                "linear_forward",
                |t| unit(linear_forward_dims(&t[0], &t[1])),
                vec![f(&[2, 4]), f(&[5, 4])],
            ),
            (
                "linear_backward",
                |t| unit(linear_backward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 4]), f(&[5, 4]), f(&[2, 5])],
            ),
            (
                "rms_norm_forward",
                |t| unit(rms_norm_forward_dims(&t[0], &t[1], 1e-6)),
                vec![f(&[2, 8]), f(&[8])],
            ),
            (
                "rms_norm_backward",
                |t| unit(rms_norm_backward_dims(&t[0], &t[1], &t[2], 1e-6)),
                vec![f(&[2, 8]), f(&[8]), f(&[2, 8])],
            ),
            (
                "rms_norm_forward",
                |t| unit(rms_qk_norm_forward_dims(&t[0], &t[1], &t[2], &t[3], 1e-6)),
                vec![f(&[2, 8]), f(&[3, 8]), f(&[8]), f(&[8])],
            ),
            (
                "rms_norm_backward",
                |t| {
                    unit(rms_qk_norm_backward_dims(
                        &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], 1e-6,
                    ))
                },
                vec![
                    f(&[2, 8]),
                    f(&[3, 8]),
                    f(&[8]),
                    f(&[8]),
                    f(&[2, 8]),
                    f(&[3, 8]),
                ],
            ),
            (
                "rope_half_split_forward",
                |t| unit(rope_half_split_forward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 8]), f(&[2, 8]), f(&[2, 8])],
            ),
            (
                "rope_half_split_backward",
                |t| unit(rope_half_split_backward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 8]), f(&[2, 8]), f(&[2, 8])],
            ),
            (
                "causal_sdpa_forward",
                |t| unit(causal_sdpa_forward_dims(&t[0], &t[1], &t[2], None)),
                vec![f(&[1, 2, 3, 4]); 3],
            ),
            (
                "causal_sdpa_backward",
                |t| {
                    unit(causal_sdpa_backward_dims(
                        &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], None,
                    ))
                },
                vec![
                    f(&[1, 2, 3, 4]),
                    f(&[1, 2, 3, 4]),
                    f(&[1, 2, 3, 4]),
                    f(&[1, 2, 3, 4]),
                    f(&[1, 2, 3]),
                    f(&[1, 2, 3, 4]),
                ],
            ),
            (
                "per_head_sigmoid_gate_forward",
                |t| {
                    unit(per_head_sigmoid_gate_forward_dims(
                        &t[0], &t[1], &t[2], &t[3],
                    ))
                },
                vec![f(&[2, 16]), f(&[4, 16]), f(&[4]), f(&[2, 4, 8])],
            ),
            (
                "per_head_sigmoid_gate_backward",
                |t| {
                    unit(per_head_sigmoid_gate_backward_dims(
                        &t[0], &t[1], &t[2], &t[3], &t[4],
                    ))
                },
                vec![
                    f(&[2, 16]),
                    f(&[4, 16]),
                    f(&[4]),
                    f(&[2, 4, 8]),
                    f(&[2, 4, 8]),
                ],
            ),
            (
                "value_residual_blend_forward",
                |t| unit(value_residual_blend_forward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 3]), f(&[2, 3]), f(&[])],
            ),
            (
                "value_residual_blend_backward",
                |t| {
                    unit(value_residual_blend_backward_dims(
                        &t[0], &t[1], &t[2], &t[3],
                    ))
                },
                vec![f(&[2, 3]), f(&[2, 3]), f(&[]), f(&[2, 3])],
            ),
            (
                "silu_forward",
                |t| unit(silu_forward_dims(&t[0])),
                vec![f(&[2, 3])],
            ),
            (
                "silu_backward",
                |t| unit(silu_backward_dims(&t[0], &t[1])),
                vec![f(&[2, 3]); 2],
            ),
            (
                "mul_forward",
                |t| unit(mul_forward_dims(&t[0], &t[1])),
                vec![f(&[2, 3]); 2],
            ),
            (
                "mul_backward",
                |t| unit(mul_backward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 3]); 3],
            ),
            (
                "residual_add_forward",
                |t| unit(residual_add_forward_dims(&t[0], &t[1])),
                vec![f(&[2, 3]); 2],
            ),
            (
                "residual_add_backward",
                |t| unit(residual_add_backward_dims(&t[0], &t[1], &t[2])),
                vec![f(&[2, 3]); 3],
            ),
            (
                "cross_entropy_mean_forward",
                |t| unit(cross_entropy_mean_forward_dims(&t[0], &t[1])),
                vec![f(&[2, 7]), u(&[2])],
            ),
            (
                "cross_entropy_mean_backward",
                |t| unit(cross_entropy_mean_backward_dims(&t[0], &t[1])),
                vec![f(&[2, 7]), u(&[2])],
            ),
            (
                "clip_grad_norm",
                |t| unit(clip_grad_norm_dims(t)),
                vec![f(&[2]), f(&[3, 1]), f(&[])],
            ),
            (
                "adamw_step",
                |t| unit(adamw_step_dims(&t[0], &t[1], &t[2], &t[3])),
                vec![f(&[3, 4]); 4],
            ),
            (
                "muon_ns5_step",
                |t| unit(muon_ns5_step_dims(&t[0], &t[1], &t[2])),
                vec![f(&[3, 4]); 3],
            ),
            (
                "chunked_gdn_forward",
                |t| unit(chunked_gdn_forward_dims(gdn_slots(t))),
                gdn_valid(false),
            ),
            (
                "chunked_gdn_backward",
                |t| {
                    unit(chunked_gdn_backward_dims(
                        gdn_slots(t),
                        &t[6],
                        &t[7],
                        Some(&t[8]),
                    ))
                },
                gdn_valid(true),
            ),
        ];
        let mut positions = 0;
        for (op, call, valid) in &cases {
            assert!(call(valid).is_ok(), "{op}: the valid operands are refused");
            for slot in 0..valid.len() {
                let expected = valid[slot].dtype();
                let other = if expected == DType::F32 {
                    DType::U32
                } else {
                    DType::F32
                };
                let mut operands = valid.clone();
                operands[slot] = of(other, valid[slot].shape());
                dtype_err(call(&operands), op, expected, other);
                operands[slot] = of(expected, &[2, 0]);
                shape_err(call(&operands), op, "empty tensor");
                positions += 1;
            }
        }
        assert_eq!(cases.len(), 29);
        assert_eq!(positions, 98);
    }

    /// Every slot of a GDN call is the same tensor.
    fn gdn_all(x: &Tensor) -> GdnInputs<'_> {
        GdnInputs {
            q: x,
            k: x,
            v: x,
            g: x,
            beta: x,
            initial_state: Some(x),
            cu_seqlens: None,
        }
    }

    /// `q, k, v, g, beta, initial_state` from the first six slots.
    fn gdn_slots(t: &[Tensor]) -> GdnInputs<'_> {
        GdnInputs {
            q: &t[0],
            k: &t[1],
            v: &t[2],
            g: &t[3],
            beta: &t[4],
            initial_state: Some(&t[5]),
            cu_seqlens: None,
        }
    }

    /// B 1, T 65 (two checkpoints), H 2, Dk 4, Dv 3, with an initial state;
    /// the backward adds checkpoints, `grad_output` and `grad_final_state`.
    fn gdn_valid(backward: bool) -> Vec<Tensor> {
        let mut ts = vec![
            f(&[1, 65, 2, 4]),
            f(&[1, 65, 2, 4]),
            f(&[1, 65, 2, 3]),
            f(&[1, 65, 2]),
            f(&[1, 65, 2]),
            f(&[1, 2, 4, 3]),
        ];
        if backward {
            ts.extend([f(&[1, 2, 2, 4, 3]), f(&[1, 65, 2, 3]), f(&[1, 2, 4, 3])]);
        }
        ts
    }

    #[test]
    fn gdn_dims_and_checkpoint_count() {
        let t = gdn_valid(true);
        let dims = chunked_gdn_forward_dims(gdn_slots(&t)).unwrap();
        assert_eq!(
            dims,
            GdnDims {
                batch: 1,
                seq: 65,
                heads: 2,
                key_dim: 4,
                value_dim: 3,
                checkpoints: 2,
                segments: 1,
            }
        );
        assert_eq!(dims.rows(), 130);
        assert_eq!(dims.checkpoint_shape(), [1, 2, 2, 4, 3]);
        assert_eq!(
            chunked_gdn_backward_dims(gdn_slots(&t), &t[6], &t[7], Some(&t[8])).unwrap(),
            dims
        );
        // No initial state and no final-state gradient.
        let bare = GdnInputs {
            initial_state: None,
            ..gdn_slots(&t)
        };
        assert_eq!(chunked_gdn_forward_dims(bare).unwrap(), dims);
        assert_eq!(
            chunked_gdn_backward_dims(bare, &t[6], &t[7], None).unwrap(),
            dims
        );
        for (seq, nc) in [(1, 1), (63, 1), (64, 1), (65, 2), (128, 2), (129, 3)] {
            let (q, v, gb) = (f(&[1, seq, 1, 2]), f(&[1, seq, 1, 2]), f(&[1, seq, 1]));
            let x = GdnInputs {
                q: &q,
                k: &q,
                v: &v,
                g: &gb,
                beta: &gb,
                initial_state: None,
                cu_seqlens: None,
            };
            assert_eq!(
                chunked_gdn_forward_dims(x).unwrap().checkpoints,
                nc,
                "T {seq}"
            );
        }
    }

    #[test]
    fn gdn_layout_refusals() {
        let op = "chunked_gdn_forward";
        let t = gdn_valid(false);
        let with = |slot: usize, bad: Tensor| {
            let mut ts = t.clone();
            ts[slot] = bad;
            chunked_gdn_forward_dims(gdn_slots(&ts)).map(|_| ())
        };
        shape_err(with(0, f(&[65, 2, 4])), op, "q must be rank 4");
        shape_err(with(1, f(&[1, 65, 2, 5])), op, "gdn k");
        shape_err(with(2, f(&[65, 2, 3])), op, "v must be rank 4");
        shape_err(with(2, f(&[1, 64, 2, 3])), op, "does not share");
        shape_err(with(3, f(&[1, 65, 1])), op, "gdn g");
        shape_err(with(4, f(&[1, 65, 2, 1])), op, "gdn beta");
        shape_err(with(5, f(&[1, 2, 3, 4])), op, "initial state");

        let op = "chunked_gdn_backward";
        let t = gdn_valid(true);
        let back = |slot: usize, bad: Tensor| {
            let mut ts = t.clone();
            ts[slot] = bad;
            chunked_gdn_backward_dims(gdn_slots(&ts), &ts[6], &ts[7], Some(&ts[8])).map(|_| ())
        };
        shape_err(back(6, f(&[1, 2, 1, 4, 3])), op, "checkpoints");
        shape_err(back(7, f(&[1, 65, 2, 4])), op, "does not match");
        shape_err(back(8, f(&[1, 2, 3, 4])), op, "final state grad");
        // The forward's layout is checked before the backward's own operands.
        shape_err(back(0, f(&[65, 2, 4])), op, "q must be rank 4");
    }

    /// The validators read metadata only: a device tensor (whose bytes are
    /// unreadable here) validates exactly as a host tensor of its shape.
    #[test]
    fn device_tensors_validate_by_metadata_alone() {
        let x = phantom(DType::F32, &[2, 3, 4]);
        let w = phantom(DType::F32, &[5, 4]);
        assert_eq!(
            linear_forward_dims(&x, &w).unwrap(),
            linear_forward_dims(&f(&[2, 3, 4]), &f(&[5, 4])).unwrap()
        );
        assert!(x.to_f32_vec().is_err());
    }

    #[test]
    fn linear_ce_dims_checks_operands_and_both_chunk_dimensions() {
        let budget = Budget::new(1 << 14);
        let f = |shape: &[usize]| {
            let n = shape.iter().product::<usize>();
            Tensor::from_f32(&vec![0.0; n], shape, &budget).unwrap()
        };
        let u = |n: usize| Tensor::from_u32(&vec![0; n], &[n], &budget).unwrap();
        let chunk = CeChunk { rows: 2, cols: 3 };
        assert_eq!(
            linear_ce_dims(&f(&[4, 8]), &f(&[11, 8]), &u(4), chunk).unwrap(),
            LinearCeDims {
                rows: 4,
                model_dim: 8,
                vocab: 11
            }
        );
        // Chunks larger than the problem are fine; the backend clamps.
        let big = CeChunk {
            rows: usize::MAX,
            cols: usize::MAX,
        };
        assert!(linear_ce_dims(&f(&[4, 8]), &f(&[11, 8]), &u(4), big).is_ok());
        for bad in [CeChunk { rows: 0, cols: 3 }, CeChunk { rows: 2, cols: 0 }] {
            assert!(
                matches!(
                    linear_ce_dims(&f(&[4, 8]), &f(&[11, 8]), &u(4), bad),
                    Err(OjasError::Shape { .. })
                ),
                "{bad:?}"
            );
        }
        let shape_refusals = [
            (f(&[4, 8]), f(&[11, 7]), u(4)),    // d mismatch
            (f(&[4, 8]), f(&[11, 8]), u(3)),    // N mismatch
            (f(&[2, 2, 8]), f(&[11, 8]), u(4)), // rank
            (f(&[4]), f(&[11, 8]), u(4)),       // rank
        ];
        for (x, w, t) in &shape_refusals {
            assert!(
                matches!(linear_ce_dims(x, w, t, chunk), Err(OjasError::Shape { .. })),
                "{:?} {:?} {:?}",
                x.shape(),
                w.shape(),
                t.shape()
            );
        }
        assert!(matches!(
            linear_ce_dims(&f(&[4, 8]), &f(&[11, 8]), &f(&[4]), chunk),
            Err(OjasError::Dtype { .. })
        ));
        assert!(matches!(
            linear_ce_dims(&u(4), &f(&[11, 8]), &u(4), chunk),
            Err(OjasError::Dtype { .. })
        ));
        // The weight (the tied table) may be Bf16; the input may not.
        let bf = |shape: &[usize]| Tensor::zeros(shape, DType::Bf16, &budget).unwrap();
        assert_eq!(
            linear_ce_dims(&f(&[4, 8]), &bf(&[11, 8]), &u(4), chunk).unwrap(),
            LinearCeDims {
                rows: 4,
                model_dim: 8,
                vocab: 11
            }
        );
        assert!(matches!(
            linear_ce_dims(&bf(&[4, 8]), &f(&[11, 8]), &u(4), chunk),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::Bf16,
                ..
            })
        ));
        assert!(matches!(
            linear_ce_dims(&f(&[4, 8]), &bf(&[11, 8]), &bf(&[4]), chunk),
            Err(OjasError::Dtype {
                expected: DType::U32,
                got: DType::Bf16,
                ..
            })
        ));
    }

    /// The Metal device walks keys from `window_start(kv_len - tq, window)`
    /// (it holds raw counts, `0` meaning no window) and wgpu from
    /// `KvDims::visible(kv_len, 0).start`; both must be the rule the Metal
    /// backend used to spell itself: `(kv_len - tq + 1).saturating_sub(w)`.
    #[test]
    fn window_start_is_the_one_rule_for_every_backend() {
        assert_eq!(window_start(9, None), 0);
        assert_eq!(window_start(9, Some(4)), 6);
        assert_eq!(window_start(2, Some(4)), 0);
        assert_eq!(window_start(0, Some(1)), 0);
        assert_eq!(window_start(5, Some(1)), 5);
        let budget = Budget::new(1 << 16);
        let f = |shape: &[usize]| {
            let n = shape.iter().product::<usize>();
            Tensor::from_f32(&vec![0.0; n], shape, &budget).unwrap()
        };
        for tq in 1..=6usize {
            let q = f(&[1, tq, 2, 4]);
            let cache = f(&[1, 32, 2, 4]);
            for kv_len in tq..=12 {
                for w in 0..=14usize {
                    let legacy = if w == 0 {
                        0
                    } else {
                        (kv_len.saturating_sub(tq) + 1).saturating_sub(w)
                    };
                    let window = (w != 0).then_some(w);
                    assert_eq!(
                        window_start(kv_len - tq, window),
                        legacy,
                        "tq {tq}, kv_len {kv_len}, window {w}"
                    );
                    let dims = cached_attention_dims(&q, &cache, &cache, kv_len, window).unwrap();
                    assert_eq!(
                        dims.visible(kv_len, 0).start,
                        legacy,
                        "tq {tq}, kv_len {kv_len}, window {w}"
                    );
                }
            }
        }
    }

    /// Split-decode scratch for the shapes the Metal and wgpu callers use
    /// (12 heads over 1024 keys, one decode query): `rows * splits * (d + 2)`.
    #[test]
    fn cached_attention_partial_elems_is_rows_splits_and_d_plus_two() {
        assert_eq!(cached_attention_partial_elems(12, 8, 64), Some(12 * 8 * 66));
        assert_eq!(cached_attention_partial_elems(1, 64, 128), Some(64 * 130));
        assert_eq!(cached_attention_partial_elems(0, 8, 64), Some(0));
        assert_eq!(cached_attention_partial_elems(usize::MAX, 2, 64), None);
        assert_eq!(cached_attention_partial_elems(1, 1, usize::MAX - 1), None);
    }

    #[test]
    fn kv_dims_accept_gqa_and_refuse_every_out_of_range_position() {
        let budget = Budget::new(1 << 16);
        let f = |shape: &[usize]| {
            let n = shape.iter().product::<usize>();
            Tensor::from_f32(&vec![0.0; n], shape, &budget).unwrap()
        };
        // 6 query heads over 2 kv heads, 3 new queries, cache of 8.
        let q = f(&[2, 3, 6, 4]);
        let cache = f(&[2, 8, 2, 4]);
        let dims = cached_attention_dims(&q, &cache, &cache, 5, None).unwrap();
        assert_eq!(
            dims,
            KvDims {
                batch: 2,
                new: 3,
                capacity: 8,
                heads: 6,
                kv_heads: 2,
                head_dim: 4,
                window: None,
            }
        );
        assert!(cached_attention_dims(&q, &cache, &cache, 3, None).is_ok());
        assert!(cached_attention_dims(&q, &cache, &cache, 8, None).is_ok());
        for kv_len in [0, 2, 9, usize::MAX] {
            assert!(
                matches!(
                    cached_attention_dims(&q, &cache, &cache, kv_len, None),
                    Err(OjasError::OutOfRange { .. })
                ),
                "kv_len {kv_len}"
            );
        }
        let shape_refusals = [
            (f(&[2, 3, 5, 4]), f(&[2, 8, 2, 4]), f(&[2, 8, 2, 4])), // 5 % 2
            (f(&[2, 3, 6, 4]), f(&[2, 8, 2, 4]), f(&[2, 8, 3, 4])), // k != v
            (f(&[1, 3, 6, 4]), f(&[2, 8, 2, 4]), f(&[2, 8, 2, 4])), // batch
            (f(&[2, 3, 6, 8]), f(&[2, 8, 2, 4]), f(&[2, 8, 2, 4])), // head dim
            (f(&[2, 3, 6]), f(&[2, 8, 2, 4]), f(&[2, 8, 2, 4])),    // rank
        ];
        for (q, k, v) in &shape_refusals {
            assert!(
                matches!(
                    cached_attention_dims(q, k, v, 3, None),
                    Err(OjasError::Shape { .. })
                ),
                "{:?} {:?} {:?}",
                q.shape(),
                k.shape(),
                v.shape()
            );
        }

        // A window: query i of 3 at p = kv_len - 3 + i reads p - 3..=p, so
        // the read spans min(kv_len, 3 + 4 - 1) = 6 positions, wherever
        // kv_len is; past the 8-slot ring, positions are slots j % 8.
        for kv_len in [3, 5, 9, 100, usize::MAX] {
            let dims = cached_attention_dims(&q, &cache, &cache, kv_len, Some(4)).unwrap();
            assert_eq!(dims.window, (kv_len > 4).then_some(4), "kv_len {kv_len}");
        }
        let dims = cached_attention_dims(&q, &cache, &cache, 9, Some(4)).unwrap();
        assert_eq!(
            (0..3).map(|i| dims.visible(9, i)).collect::<Vec<_>>(),
            [3..7, 4..8, 5..9]
        );
        let full = cached_attention_dims(&q, &cache, &cache, 5, None).unwrap();
        assert_eq!(full.visible(5, 0), 0..3);
        // A window that covers kv_len is none; one whose span outgrows the
        // ring (3 + 7 - 1 = 9 > 8) is refused, as is a window of 0.
        assert_eq!(
            cached_attention_dims(&q, &cache, &cache, 8, Some(8)).unwrap(),
            cached_attention_dims(&q, &cache, &cache, 8, None).unwrap()
        );
        assert!(matches!(
            cached_attention_dims(&q, &cache, &cache, 9, Some(7)),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            cached_attention_dims(&q, &cache, &cache, 5, Some(0)),
            Err(OjasError::Shape { .. })
        ));

        // Writes wrap the ring: any `at` takes Tn <= Tcap positions, until
        // `at + Tn` overflows.
        let src = f(&[2, 3, 2, 4]);
        assert_eq!(kv_cache_write_dims(&cache, &src, 0).unwrap().new, 3);
        assert!(kv_cache_write_dims(&cache, &src, 5).is_ok(), "exact fit");
        for at in [6, 8, 1 << 40] {
            assert!(kv_cache_write_dims(&cache, &src, at).is_ok(), "at {at}");
        }
        assert!(matches!(
            kv_cache_write_dims(&cache, &f(&[2, 9, 2, 4]), 0),
            Err(OjasError::OutOfRange { .. })
        ));
        for at in [usize::MAX - 1, usize::MAX] {
            assert!(
                matches!(
                    kv_cache_write_dims(&cache, &src, at),
                    Err(OjasError::OutOfRange { .. })
                ),
                "at {at}"
            );
        }
        for bad in [
            f(&[2, 3, 1, 4]),
            f(&[1, 3, 2, 4]),
            f(&[2, 3, 2, 5]),
            f(&[2, 3, 2]),
        ] {
            assert!(
                matches!(
                    kv_cache_write_dims(&cache, &bad, 0),
                    Err(OjasError::Shape { .. })
                ),
                "{:?}",
                bad.shape()
            );
        }
        let ids = Tensor::from_u32(&[0; 48], &[2, 3, 2, 4], &budget).unwrap();
        assert!(matches!(
            kv_cache_write_dims(&cache, &ids, 0),
            Err(OjasError::Dtype { .. })
        ));
    }

    #[test]
    fn accumulate_grad_has_residual_add_rules_under_its_own_name() {
        const OP: &str = "accumulate_grad";
        assert_eq!(accumulate_grad_dims(&f(&[3, 5]), &f(&[3, 5])).unwrap(), 15);
        assert_eq!(accumulate_grad_dims(&f(&[]), &f(&[])).unwrap(), 1);
        shape_err(
            accumulate_grad_dims(&f(&[3, 5]), &f(&[5, 3])),
            OP,
            "does not match",
        );
        shape_err(
            accumulate_grad_dims(&f(&[3, 5]), &f(&[15])),
            OP,
            "does not match",
        );
        // Each operand in argument order: acc's dtype outranks grad's.
        dtype_err(
            accumulate_grad_dims(&u(&[3]), &of(DType::Bf16, &[3])),
            OP,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            accumulate_grad_dims(&f(&[3]), &u(&[3])),
            OP,
            DType::F32,
            DType::U32,
        );
        shape_err(
            accumulate_grad_dims(&f(&[0, 3]), &f(&[0, 3])),
            OP,
            "empty tensor",
        );
        shape_err(
            accumulate_grad_dims(&f(&[2, 3]), &f(&[2, 0])),
            OP,
            "empty tensor",
        );
        let huge = broadcast(DType::F32, &[usize::MAX, 2]);
        range_err(accumulate_grad_dims(&huge, &huge), OP, "overflows");
        // accumulate_grad requires exact matching shapes (unlike residual_add_forward,
        // which supports NumPy-style broadcasting).
        shape_err(
            accumulate_grad_dims(&f(&[2, 3]), &f(&[3, 2])),
            OP,
            "does not match",
        );
        dtype_err(
            accumulate_grad_dims(&u(&[2]), &f(&[2])),
            OP,
            DType::F32,
            DType::U32,
        );
        shape_err(accumulate_grad_dims(&f(&[0]), &f(&[0])), OP, "empty tensor");
        assert_eq!(accumulate_grad_dims(&f(&[4]), &f(&[4])).unwrap(), 4);
    }

    #[test]
    fn permute_dims_checks_the_operand_then_the_axes() {
        const OP: &str = "permute";
        assert_eq!(
            permute_dims(&f(&[2, 5, 3, 4]), &[0, 2, 1, 3]).unwrap(),
            vec![2, 3, 5, 4]
        );
        // Rank 0 is one element and permutes by `[]`.
        assert_eq!(permute_dims(&f(&[]), &[]).unwrap(), Vec::<usize>::new());
        // D17: a zero axis is refused as every other op refuses one, before
        // the axes are looked at.
        shape_err(permute_dims(&f(&[2, 0, 3]), &[2, 0, 1]), OP, "empty tensor");
        shape_err(permute_dims(&f(&[0]), &[1]), OP, "empty tensor");
        // The dtype outranks both the zero axis and bad axes.
        dtype_err(
            permute_dims(&u(&[0, 3]), &[0, 0]),
            OP,
            DType::F32,
            DType::U32,
        );
        range_err(
            permute_dims(&broadcast(DType::F32, &[usize::MAX, 2]), &[1, 0]),
            OP,
            "overflows",
        );
        shape_err(permute_dims(&f(&[2, 3]), &[1, 1]), OP, "repeated");
        shape_err(
            permute_dims(&f(&[1; 9]), &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
            OP,
            "exceeds",
        );
        // Metadata only: a strided view is the backend's to refuse.
        let strided = f(&[3, 2]).view(&[2, 3], &[1, 2], 0).unwrap();
        assert_eq!(permute_dims(&strided, &[1, 0]).unwrap(), vec![3, 2]);
    }

    #[test]
    fn permute_shape_accepts_exactly_the_permutations() {
        // [B, T, H, D] -> [B, H, T, D], the RoPE-to-attention move.
        assert_eq!(
            permute_output_shape("t", &[2, 5, 3, 4], &[0, 2, 1, 3]).unwrap(),
            vec![2, 3, 5, 4]
        );
        assert_eq!(
            permute_output_shape("t", &[], &[]).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(permute_output_shape("t", &[7], &[0]).unwrap(), vec![7]);
        let refused: [(&[usize], &[usize]); 5] = [
            (&[2, 3], &[0]),                         // too few axes
            (&[2, 3], &[0, 1, 2]),                   // too many axes
            (&[2, 3], &[0, 2]),                      // axis out of range
            (&[2, 3], &[1, 1]),                      // repeated axis
            (&[1; 9], &[0, 1, 2, 3, 4, 5, 6, 7, 8]), // rank above the cap
        ];
        for (shape, dims) in refused {
            match permute_output_shape("t", shape, dims) {
                Err(OjasError::Shape { op, .. }) => assert_eq!(op, "t"),
                other => panic!("{shape:?} by {dims:?}: expected Shape, got {other:?}"),
            }
        }
    }

    #[test]
    fn inverse_permutation_round_trips_every_rank_four_order() {
        let shape = [2usize, 3, 5, 7];
        let mut count = 0;
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let dims = [a, b, c, d];
                        let Ok(out) = permute_output_shape("t", &shape, &dims) else {
                            continue;
                        };
                        count += 1;
                        let inverse = inverse_permutation(&dims);
                        let back = permute_output_shape("t", &out, &inverse).unwrap();
                        assert_eq!(back, shape, "{dims:?} then {inverse:?}");
                    }
                }
            }
        }
        assert_eq!(count, 24);
    }

    #[test]
    fn gdn_log_decay_takes_per_head_parameters_over_any_leading_axes() {
        let (fw, bw) = ("gdn_log_decay_forward", "gdn_log_decay_backward");
        let a = f(&[2, 5, 3]);
        let h = f(&[3]);
        assert_eq!(
            gdn_log_decay_forward_dims(&a, &h, &h).unwrap(),
            GdnDecayDims { rows: 10, heads: 3 }
        );
        assert_eq!(
            gdn_log_decay_forward_dims(&h, &h, &h).unwrap(),
            GdnDecayDims { rows: 1, heads: 3 }
        );
        assert_eq!(
            gdn_log_decay_backward_dims(&a, &h, &h, &a).unwrap(),
            GdnDecayDims { rows: 10, heads: 3 }
        );
        shape_err(
            gdn_log_decay_forward_dims(&a, &f(&[2]), &h),
            fw,
            "a_log shape [2] is not [3]",
        );
        shape_err(
            gdn_log_decay_forward_dims(&a, &h, &f(&[1, 3])),
            fw,
            "dt_bias shape [1, 3] is not [3]",
        );
        shape_err(
            gdn_log_decay_backward_dims(&a, &h, &h, &f(&[2, 5, 4])),
            bw,
            "does not match",
        );
        shape_err(gdn_log_decay_forward_dims(&f(&[2, 0]), &h, &h), fw, "empty");
        dtype_err(
            gdn_log_decay_backward_dims(&a, &h, &h, &u(&[2, 5, 3])),
            bw,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn sigmoid_takes_one_shape_of_any_rank() {
        assert_eq!(sigmoid_forward_dims(&f(&[2, 3, 4])).unwrap(), 24);
        assert_eq!(sigmoid_backward_dims(&f(&[7]), &f(&[7])).unwrap(), 7);
        shape_err(
            sigmoid_backward_dims(&f(&[2, 3]), &f(&[3, 2])),
            "sigmoid_backward",
            "does not match",
        );
        dtype_err(
            sigmoid_forward_dims(&u(&[2])),
            "sigmoid_forward",
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn topk_rows_takes_a_rank_2_f32_and_k_in_one_to_cols() {
        let op = "topk_rows";
        assert_eq!(topk_rows_dims(&f(&[3, 5]), 1).unwrap(), (3, 5));
        assert_eq!(topk_rows_dims(&f(&[3, 5]), 5).unwrap(), (3, 5));
        range_err(topk_rows_dims(&f(&[3, 5]), 0), op, "k = 0");
        range_err(topk_rows_dims(&f(&[3, 5]), 6), op, "k = 6");
        range_err(topk_rows_dims(&f(&[3, 5]), usize::MAX), op, "1..=5");
        shape_err(topk_rows_dims(&f(&[15]), 1), op, "rank 1");
        shape_err(topk_rows_dims(&f(&[1, 3, 5]), 1), op, "rank 3");
        shape_err(topk_rows_dims(&f(&[0, 5]), 1), op, "empty tensor");
        shape_err(topk_rows_dims(&f(&[3, 0]), 1), op, "empty tensor");
        dtype_err(topk_rows_dims(&u(&[3, 5]), 1), op, DType::F32, DType::U32);
        dtype_err(
            topk_rows_dims(&of(DType::Bf16, &[3, 5]), 1),
            op,
            DType::F32,
            DType::Bf16,
        );
        // Columns or rows past u32 (metadata only: nothing is allocated).
        let wide = phantom(DType::F32, &[1, 1 << 32]);
        range_err(topk_rows_dims(&wide, 1), op, "does not fit u32");
        let tall = broadcast(DType::F32, &[1 << 32, 2]);
        range_err(topk_rows_dims(&tall, 1), op, "does not fit u32");
    }

    #[test]
    fn broadcast_shapes_aligns_at_the_last_axis_and_zeroes_stretched_strides() {
        let d = broadcast_shapes("op", &[2, 3, 4], &[3, 1]).unwrap();
        assert_eq!(d.out_shape, [2, 3, 4]);
        assert_eq!(d.a_strides, [12, 4, 1]);
        assert_eq!(d.b_strides, [0, 1, 0]);
        let d = broadcast_shapes("op", &[], &[5]).unwrap();
        assert_eq!(
            (d.out_shape, d.a_strides, d.b_strides),
            (vec![5], vec![0], vec![1])
        );
        let d = broadcast_shapes("op", &[], &[]).unwrap();
        assert!(d.out_shape.is_empty());
        shape_err(
            broadcast_shapes("op", &[2, 3], &[4]),
            "op",
            "cannot broadcast",
        );
        shape_err(
            broadcast_shapes("op", &[2, 3], &[2]),
            "op",
            "cannot broadcast",
        );
        shape_err(broadcast_shapes("op", &[1; 9], &[1]), "op", "exceeds 8");
    }

    #[test]
    fn layer_norm_and_softmax_dims_split_the_last_axis() {
        let (x, w, b) = (f(&[2, 3, 5]), f(&[5]), f(&[5]));
        let d = layer_norm_forward_dims(&x, &w, &b, 1e-5).unwrap();
        assert_eq!((d.rows, d.dim), (6, 5));
        let op = "layer_norm_forward";
        shape_err(
            layer_norm_forward_dims(&x, &f(&[4]), &b, 1e-5),
            op,
            "weight shape",
        );
        shape_err(
            layer_norm_forward_dims(&x, &w, &f(&[2, 5]), 1e-5),
            op,
            "bias shape",
        );
        shape_err(layer_norm_forward_dims(&f(&[]), &w, &b, 1e-5), op, "rank 0");
        dtype_err(
            layer_norm_forward_dims(&u(&[2, 5]), &w, &b, 1e-5),
            op,
            DType::F32,
            DType::U32,
        );
        assert!(matches!(
            layer_norm_forward_dims(&x, &w, &b, f32::NAN),
            Err(OjasError::NonFinite {
                op: "layer_norm_forward"
            })
        ));
        let s = softmax_forward_dims(&x).unwrap();
        assert_eq!((s.rows, s.dim), (6, 5));
        shape_err(softmax_forward_dims(&f(&[])), "softmax_forward", "rank 0");
    }

    #[test]
    fn relu_dims_take_any_rank_of_f32_and_refuse_the_rest() {
        let op = "relu_forward";
        assert_eq!(relu_forward_dims(&f(&[2, 3, 4])).unwrap(), 24);
        assert_eq!(relu_forward_dims(&f(&[])).unwrap(), 1);
        dtype_err(relu_forward_dims(&u(&[2, 5])), op, DType::F32, DType::U32);
        shape_err(relu_forward_dims(&f(&[0, 3])), op, "empty tensor");
        let big = broadcast(DType::F32, &[1 << 40, 1 << 40]);
        range_err(relu_forward_dims(&big), op, "shape product");
    }

    #[test]
    fn tanh_dims_take_any_rank_of_f32_and_refuse_the_rest() {
        assert_eq!(tanh_forward_dims(&f(&[2, 3, 4])).unwrap(), 24);
        assert_eq!(tanh_forward_dims(&f(&[])).unwrap(), 1);
        dtype_err(
            tanh_forward_dims(&u(&[2, 5])),
            "tanh_forward",
            DType::F32,
            DType::U32,
        );
        shape_err(
            tanh_forward_dims(&f(&[0, 3])),
            "tanh_forward",
            "empty tensor",
        );
        assert_eq!(tanh_backward_dims(&f(&[2, 3]), &f(&[2, 3])).unwrap(), 6);
        shape_err(
            tanh_backward_dims(&f(&[2, 3]), &f(&[3, 2])),
            "tanh_backward",
            "does not match",
        );
    }

    #[test]
    fn reduce_dims_view_the_input_as_outer_axis_inner() {
        let x = f(&[8, 65, 192]);
        for (axis, outer, len, inner, out) in [
            (0, 1, 8, 65 * 192, vec![65, 192]),
            (1, 8, 65, 192, vec![8, 192]),
            (2, 8 * 65, 192, 1, vec![8, 65]),
        ] {
            let sum = reduce_sum_dims(&x, axis).unwrap();
            let mean = reduce_mean_dims(&x, axis).unwrap();
            assert_eq!(sum, mean);
            assert_eq!(
                (sum.outer, sum.axis_len, sum.inner, sum.out_shape.clone()),
                (outer, len, inner, out.clone())
            );
            let g = f(&out);
            assert_eq!(reduce_sum_backward_dims(&g, x.shape(), axis).unwrap(), sum);
            assert_eq!(reduce_mean_backward_dims(&g, x.shape(), axis).unwrap(), sum);
        }
        // A rank-1 input reduces to a rank-0 output.
        let v = reduce_sum_dims(&f(&[5]), 0).unwrap();
        assert_eq!(
            (v.outer, v.axis_len, v.inner, v.out_shape),
            (1, 5, 1, vec![])
        );
        reduce_sum_backward_dims(&f(&[]), &[5], 0).unwrap();
    }

    #[test]
    fn reduce_dims_refuse_a_bad_axis_an_empty_extent_and_a_wrong_gradient() {
        let x = f(&[2, 3]);
        shape_err(
            reduce_sum_dims(&x, 2),
            "reduce_sum",
            "axis 2 is not below the rank 2",
        );
        shape_err(
            reduce_mean_dims(&x, usize::MAX),
            "reduce_mean",
            "is not below the rank",
        );
        shape_err(
            reduce_sum_dims(&f(&[2, 0]), 0),
            "reduce_sum",
            "empty tensor",
        );
        shape_err(
            reduce_mean_dims(&f(&[0, 4]), 1),
            "reduce_mean",
            "empty tensor",
        );
        dtype_err(
            reduce_sum_dims(&u(&[2, 3]), 0),
            "reduce_sum",
            DType::F32,
            DType::U32,
        );
        let big = broadcast(DType::F32, &[1 << 40, 1 << 40]);
        range_err(reduce_sum_dims(&big, 0), "reduce_sum", "shape product");
        shape_err(
            reduce_sum_backward_dims(&f(&[2]), &[2, 3], 2),
            "reduce_sum_backward",
            "is not below the rank",
        );
        shape_err(
            reduce_sum_backward_dims(&f(&[3]), &[2, 3], 1),
            "reduce_sum_backward",
            "does not match",
        );
        shape_err(
            reduce_mean_backward_dims(&f(&[2]), &[2, 0], 1),
            "reduce_mean_backward",
            "empty tensor",
        );
        shape_err(
            reduce_mean_backward_dims(&f(&[1]), &[], 0),
            "reduce_mean_backward",
            "is not below the rank 0",
        );
    }

    #[test]
    fn linear_backward_weight_dims_are_the_full_paths_under_their_own_name() {
        let op = "linear_backward_weight";
        let d = linear_backward_weight_dims(&f(&[4, 5, 6]), &f(&[7, 6]), &f(&[4, 5, 7])).unwrap();
        assert_eq!((d.rows, d.in_features, d.out_features), (20, 6, 7));
        assert_eq!(d.out_shape, vec![4, 5, 7]);
        // A rank-1 input is one row.
        let d = linear_backward_weight_dims(&f(&[6]), &f(&[7, 6]), &f(&[7])).unwrap();
        assert_eq!((d.rows, d.in_features, d.out_features), (1, 6, 7));
        let full = linear_backward_dims(&f(&[3, 6]), &f(&[7, 6]), &f(&[3, 7])).unwrap();
        let only = linear_backward_weight_dims(&f(&[3, 6]), &f(&[7, 6]), &f(&[3, 7])).unwrap();
        assert_eq!(full, only);
        shape_err(
            linear_backward_weight_dims(&f(&[3, 6]), &f(&[7, 6]), &f(&[4, 7])),
            op,
            "grad shape",
        );
        shape_err(
            linear_backward_weight_dims(&f(&[3, 6]), &f(&[7, 5]), &f(&[3, 7])),
            op,
            "in-features",
        );
        shape_err(
            linear_backward_weight_dims(&f(&[]), &f(&[7, 6]), &f(&[7])),
            op,
            "rank 0",
        );
        shape_err(
            linear_backward_weight_dims(&f(&[0, 6]), &f(&[7, 6]), &f(&[0, 7])),
            op,
            "empty tensor",
        );
        dtype_err(
            linear_backward_weight_dims(&u(&[3, 6]), &f(&[7, 6]), &f(&[3, 7])),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn group_norm_dims_split_channels_into_groups() {
        let op = "group_norm_forward";
        let (w, b) = (f(&[6]), f(&[6]));
        let x = f(&[2, 6, 4, 5]);
        let d = group_norm_forward_dims(&x, &w, &b, 3, 1e-5).unwrap();
        assert_eq!(
            d,
            GroupNormDims {
                batch: 2,
                channels: 6,
                groups: 3,
                spatial: 20
            }
        );
        // Both ends of 1..=channels are legal.
        assert_eq!(
            group_norm_forward_dims(&x, &w, &b, 1, 1e-5).unwrap().groups,
            1
        );
        assert_eq!(
            group_norm_forward_dims(&x, &w, &b, 6, 1e-5).unwrap().groups,
            6
        );
        for rank in [&[6][..], &[2, 6], &[2, 6, 4], &[2, 6, 4, 5, 1]] {
            shape_err(
                group_norm_forward_dims(&f(rank), &w, &b, 3, 1e-5),
                op,
                "is not 4",
            );
        }
        range_err(group_norm_forward_dims(&x, &w, &b, 0, 1e-5), op, "groups 0");
        for groups in [4, 5, 7, 12] {
            shape_err(
                group_norm_forward_dims(&x, &w, &b, groups, 1e-5),
                op,
                "divisible",
            );
        }
        shape_err(
            group_norm_forward_dims(&x, &f(&[5]), &b, 3, 1e-5),
            op,
            "weight shape",
        );
        shape_err(
            group_norm_forward_dims(&x, &w, &f(&[6, 1]), 3, 1e-5),
            op,
            "bias shape",
        );
        for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                group_norm_forward_dims(&x, &w, &b, 3, eps),
                Err(OjasError::NonFinite {
                    op: "group_norm_forward"
                })
            ));
        }
        for eps in [0.0, -0.0, -1e-5, f32::MIN] {
            range_err(group_norm_forward_dims(&x, &w, &b, 3, eps), op, "eps");
        }
        // Operand rules come first: dtype, then an empty extent.
        dtype_err(
            group_norm_forward_dims(&u(&[2, 6, 4, 5]), &w, &b, 3, 1e-5),
            op,
            DType::F32,
            DType::U32,
        );
        for dead in [&[0, 6, 4, 5][..], &[2, 6, 0, 5], &[2, 6, 4, 0]] {
            shape_err(
                group_norm_forward_dims(&f(dead), &w, &b, 3, 1e-5),
                op,
                "empty tensor",
            );
        }
        let big = broadcast(DType::F32, &[1 << 20, 6, 1 << 22, 1 << 22]);
        range_err(
            group_norm_forward_dims(&big, &w, &b, 3, 1e-5),
            op,
            "shape product",
        );
    }

    #[test]
    fn attention_layout_refuses_zero_head_counts_without_dividing() {
        // `attention_layout` takes its operands already checked, so a zero
        // extent never reaches it through the public validators. It is called
        // directly here: with zero kv heads it must refuse, not divide by zero.
        let op = "attention_forward";
        let opts = AttentionOpts::default();
        for (q, k) in [
            (&[1, 2, 4, 8][..], &[1, 0, 4, 8][..]),
            (&[1, 0, 4, 8], &[1, 0, 4, 8]),
            (&[1, 0, 4, 8], &[1, 2, 4, 8]),
            (&[1, 3, 4, 8], &[1, 0, 4, 8]),
        ] {
            shape_err(
                attention_layout(op, &f(q), &f(k), &f(k), &opts).map(|_| ()),
                op,
                "query heads",
            );
        }
        // Grouping is unchanged for non-zero heads.
        let d = attention_layout(
            op,
            &f(&[1, 4, 2, 8]),
            &f(&[1, 2, 2, 8]),
            &f(&[1, 2, 2, 8]),
            &opts,
        )
        .unwrap();
        assert_eq!((d.heads, d.kv_heads), (4, 2));
        shape_err(
            attention_layout(
                op,
                &f(&[1, 4, 2, 8]),
                &f(&[1, 3, 2, 8]),
                &f(&[1, 3, 2, 8]),
                &opts,
            )
            .map(|_| ()),
            op,
            "query heads",
        );
    }

    #[test]
    fn attention_radius_rules() {
        let op = "attention_forward";
        let q = f(&[2, 4, 7, 8]);
        let k = f(&[2, 2, 7, 8]);
        let radius = |r: usize| AttentionOpts {
            radius: Some(r),
            ..AttentionOpts::default()
        };
        let dims = |opts: &AttentionOpts<'_>| attention_forward_dims(&q, &k, &k, opts);

        // The band is kept when it hides something: Tk 7, radius 1..=5.
        assert_eq!(dims(&AttentionOpts::default()).unwrap().radius, None);
        for r in 1..=5 {
            let d = dims(&radius(r)).unwrap();
            assert_eq!(
                (d.radius, d.causal, d.window),
                (Some(r), false, None),
                "{r}"
            );
        }
        // A radius of Tk - 1 or more hides nothing: it normalizes to no
        // radius, as a window of at least Tk does.
        for r in [6, 7, 1000, usize::MAX] {
            assert_eq!(dims(&radius(r)).unwrap().radius, None, "{r}");
        }
        shape_err(dims(&radius(0)), op, "radius must be at least 1");
        // Zero is refused before the other radius rules.
        shape_err(
            dims(&AttentionOpts {
                causal: true,
                ..radius(0)
            }),
            op,
            "radius must be at least 1",
        );
        // Causal, windowed (a window needs causal, so that is the refusal),
        // and cross-attention (Tq != Tk) are refused.
        shape_err(
            dims(&AttentionOpts {
                causal: true,
                ..radius(2)
            }),
            op,
            "radius is not causal",
        );
        shape_err(
            dims(&AttentionOpts {
                causal: true,
                window: Some(3),
                ..radius(2)
            }),
            op,
            "radius is not causal",
        );
        shape_err(
            dims(&AttentionOpts {
                window: Some(3),
                ..radius(2)
            }),
            op,
            "window needs causal",
        );
        shape_err(
            attention_forward_dims(&f(&[2, 4, 5, 8]), &k, &k, &radius(2)),
            op,
            "radius needs Tq == Tk",
        );
        // The saving form and the backward say the same under their names.
        shape_err(
            attention_forward_saving_dims(&q, &k, &k, &radius(0)),
            "attention_forward_saving",
            "radius must be at least 1",
        );
        let (o, lse) = (f(&[2, 4, 7, 8]), f(&[2, 4, 7]));
        shape_err(
            attention_backward_dims(&q, &k, &k, &o, &lse, &o, &radius(0), false),
            "attention_backward",
            "radius must be at least 1",
        );
        assert_eq!(
            attention_backward_dims(&q, &k, &k, &o, &lse, &o, &radius(3), false)
                .unwrap()
                .radius,
            Some(3)
        );
        // A radius composes with key_lens and a bias.
        let lens = Tensor::zeros(&[2], DType::U32, &budget()).unwrap();
        let bias = f(&[1, 1, 7, 7]);
        let d = dims(&AttentionOpts {
            key_lens: Some(&lens),
            bias: Some(&bias),
            ..radius(2)
        })
        .unwrap();
        assert_eq!(
            (d.radius, d.key_lens, d.bias.is_some()),
            (Some(2), true, true)
        );
        // A single position has no band to cut.
        let one = f(&[1, 1, 1, 8]);
        assert_eq!(
            attention_forward_dims(&one, &one, &one, &radius(1))
                .unwrap()
                .radius,
            None
        );
    }

    #[test]
    fn attention_scale_must_be_finite_and_leaves_the_dims_alone() {
        let op = "attention_forward";
        let q = f(&[1, 2, 3, 8]);
        let with = |scale: Option<f32>| AttentionOpts {
            scale,
            ..AttentionOpts::default()
        };
        let base = attention_forward_dims(&q, &q, &q, &AttentionOpts::default()).unwrap();
        for s in [1.0f32, 0.0, -2.5, f32::MAX] {
            // The scale is not part of the dims: every other field is as
            // without it.
            assert_eq!(
                attention_forward_dims(&q, &q, &q, &with(Some(s))).unwrap(),
                base,
                "{s}"
            );
        }
        for s in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for got in [
                attention_forward_dims(&q, &q, &q, &with(Some(s))),
                attention_forward_saving_dims(&q, &q, &q, &with(Some(s))),
            ] {
                assert!(
                    matches!(&got, Err(OjasError::NonFinite { op: o }) if o.starts_with(op)),
                    "{s}: {got:?}"
                );
            }
        }
        let (o, lse) = (f(&[1, 2, 3, 8]), f(&[1, 2, 3]));
        assert!(matches!(
            attention_backward_dims(&q, &q, &q, &o, &lse, &o, &with(Some(f32::NAN)), false),
            Err(OjasError::NonFinite {
                op: "attention_backward"
            })
        ));
    }

    #[test]
    fn attention_mask_4d_bool_validation_and_broadcast_extents() {
        let b = budget();
        let q = f(&[2, 4, 3, 8]);
        let k = f(&[2, 2, 5, 8]);
        let v = f(&[2, 2, 5, 8]);
        let o = f(&[2, 4, 3, 8]);
        let lse = f(&[2, 4, 3]);
        let bool_t = |shape: &[usize]| Tensor::zeros(shape, DType::Bool, &b).unwrap();

        // Valid broadcast extents: [1,1,1,Tk], [1,1,Tq,Tk], [B,1,1,Tk], [B,H,Tq,Tk].
        for shape in [
            [1, 1, 1, 5],
            [1, 1, 3, 5],
            [2, 1, 1, 5],
            [2, 4, 3, 5],
            [1, 4, 1, 5],
        ] {
            let m = bool_t(&shape);
            let opts = AttentionOpts {
                mask: Some(&m),
                ..AttentionOpts::default()
            };
            let d = attention_forward_dims(&q, &k, &v, &opts).unwrap();
            assert_eq!(
                d.mask,
                Some(AttentionMask {
                    batch: shape[0],
                    heads: shape[1],
                    queries: shape[2],
                })
            );
            let db = attention_backward_dims(&q, &k, &v, &o, &lse, &o, &opts, false).unwrap();
            assert_eq!(db.mask, d.mask);
        }

        // Non-Bool dtype rejected with Dtype.
        for (bad, got) in [
            (f(&[1, 1, 3, 5]), DType::F32),
            (u(&[1, 1, 3, 5]), DType::U32),
        ] {
            let opts = AttentionOpts {
                mask: Some(&bad),
                ..AttentionOpts::default()
            };
            dtype_err(
                attention_forward_dims(&q, &k, &v, &opts),
                "attention_forward",
                DType::Bool,
                got,
            );
            dtype_err(
                attention_backward_dims(&q, &k, &v, &o, &lse, &o, &opts, false),
                "attention_backward",
                DType::Bool,
                got,
            );
        }

        // Wrong rank rejected with Shape.
        for bad_shape in [&[3, 5][..], &[1, 3, 5][..], &[1, 1, 1, 3, 5][..]] {
            let bad = bool_t(bad_shape);
            let opts = AttentionOpts {
                mask: Some(&bad),
                ..AttentionOpts::default()
            };
            shape_err(
                attention_forward_dims(&q, &k, &v, &opts),
                "attention_forward",
                "rank 4",
            );
        }

        // Invalid broadcast extents rejected with Shape.
        for bad_shape in [
            [3, 1, 1, 5], // Bm not in {1, B=2}
            [1, 2, 1, 5], // Hm not in {1, H=4}
            [1, 1, 2, 5], // Tqm not in {1, Tq=3}
            [1, 1, 3, 4], // Tk != kv_len=5
        ] {
            let bad = bool_t(&bad_shape);
            let opts = AttentionOpts {
                mask: Some(&bad),
                ..AttentionOpts::default()
            };
            assert!(
                matches!(
                    attention_forward_dims(&q, &k, &v, &opts),
                    Err(OjasError::Shape {
                        op: "attention_forward",
                        ..
                    })
                ),
                "expected Shape error for mask {bad_shape:?}"
            );
        }

        // cu_seqlens + mask rejected with Shape.
        let qp = f(&[1, 4, 5, 8]);
        let kp = f(&[1, 2, 5, 8]);
        let mp = bool_t(&[1, 1, 5, 5]);
        let cu = [0u32, 2, 5];
        shape_err(
            attention_forward_dims(
                &qp,
                &kp,
                &kp,
                &AttentionOpts {
                    mask: Some(&mp),
                    cu_seqlens: Some(&cu),
                    ..AttentionOpts::default()
                },
            ),
            "attention_forward",
            "cu_seqlens",
        );

        // cached_attention_masked_dims validation.
        let qc = f(&[2, 3, 4, 8]);
        let kc = f(&[2, 6, 2, 8]);
        let vc = f(&[2, 6, 2, 8]);
        let (kv_d, m_d) =
            cached_attention_masked_dims(&qc, &kc, &vc, 5, None, Some(&bool_t(&[2, 1, 3, 5])))
                .unwrap();
        assert_eq!(kv_d.batch, 2);
        assert_eq!(
            m_d,
            Some(AttentionMask {
                batch: 2,
                heads: 1,
                queries: 3,
            })
        );
        let (_, m_none) = cached_attention_masked_dims(&qc, &kc, &vc, 5, None, None).unwrap();
        assert_eq!(m_none, None);
        dtype_err(
            cached_attention_masked_dims(&qc, &kc, &vc, 5, None, Some(&f(&[1, 1, 3, 5]))),
            "cached_attention_masked_forward",
            DType::Bool,
            DType::F32,
        );
        shape_err(
            cached_attention_masked_dims(&qc, &kc, &vc, 5, None, Some(&bool_t(&[1, 1, 3, 6]))),
            "cached_attention_masked_forward",
            "does not broadcast",
        );
    }

    #[test]
    fn gelu_tanh_dims_are_the_erf_contract_under_their_own_names() {
        let x = f(&[3, 4]);
        assert_eq!(gelu_tanh_forward_dims(&x).unwrap(), 12);
        assert_eq!(gelu_tanh_backward_dims(&x, &x).unwrap(), 12);
        shape_err(
            gelu_tanh_backward_dims(&x, &f(&[4, 3])),
            "gelu_tanh_backward",
            "does not match",
        );
        shape_err(
            gelu_tanh_forward_dims(&f(&[3, 0])),
            "gelu_tanh_forward",
            "empty tensor",
        );
        dtype_err(
            gelu_tanh_forward_dims(&u(&[3])),
            "gelu_tanh_forward",
            DType::F32,
            DType::U32,
        );
        dtype_err(
            gelu_tanh_backward_dims(&x, &u(&[3, 4])),
            "gelu_tanh_backward",
            DType::F32,
            DType::U32,
        );
        // The erf pair still answers to its own names.
        shape_err(
            gelu_erf_backward_dims(&x, &f(&[4, 3])),
            "gelu_erf_backward",
            "does not match",
        );
    }

    #[test]
    fn group_norm_backward_dims_are_the_forwards_under_their_own_name() {
        let op = "group_norm_backward";
        let (x, w, b) = (f(&[2, 6, 4, 5]), f(&[6]), f(&[6]));
        let d = group_norm_backward_dims(&x, &w, &b, &x, 3, 1e-5).unwrap();
        assert_eq!(
            d,
            group_norm_forward_dims(&x, &w, &b, 3, 1e-5).unwrap(),
            "the same dims as the forward"
        );
        assert_eq!((d.batch, d.channels, d.groups, d.spatial), (2, 6, 3, 20));
        // grad_output is checked against the input before the layout.
        shape_err(
            group_norm_backward_dims(&x, &w, &b, &f(&[2, 6, 5, 4]), 3, 1e-5),
            op,
            "does not match",
        );
        shape_err(
            group_norm_backward_dims(&x, &w, &b, &f(&[2, 6, 4, 5]), 4, 1e-5),
            op,
            "not divisible",
        );
        shape_err(
            group_norm_backward_dims(&f(&[6, 4, 5]), &w, &b, &f(&[6, 4, 5]), 3, 1e-5),
            op,
            "rank 3 is not 4",
        );
        range_err(
            group_norm_backward_dims(&x, &w, &b, &x, 0, 1e-5),
            op,
            "groups 0",
        );
        shape_err(
            group_norm_backward_dims(&x, &f(&[5]), &b, &x, 3, 1e-5),
            op,
            "weight shape",
        );
        shape_err(
            group_norm_backward_dims(&x, &w, &f(&[6, 1]), &x, 3, 1e-5),
            op,
            "bias shape",
        );
        for eps in [f32::NAN, f32::INFINITY] {
            assert!(matches!(
                group_norm_backward_dims(&x, &w, &b, &x, 3, eps),
                Err(OjasError::NonFinite {
                    op: "group_norm_backward"
                })
            ));
        }
        for eps in [0.0, -1e-5] {
            range_err(group_norm_backward_dims(&x, &w, &b, &x, 3, eps), op, "eps");
        }
        // Each operand in turn: a wrong dtype names the backward.
        dtype_err(
            group_norm_backward_dims(&x, &w, &b, &u(&[2, 6, 4, 5]), 3, 1e-5),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            group_norm_backward_dims(&x, &w, &b, &f(&[2, 0, 4, 5]), 3, 1e-5),
            op,
            "empty tensor",
        );
        // The forward keeps its own name.
        shape_err(
            group_norm_forward_dims(&x, &w, &b, 4, 1e-5),
            "group_norm_forward",
            "not divisible",
        );
    }

    #[test]
    fn seq_mean_dims_rules() {
        let op = "seq_mean_forward";
        let (x, lens) = (f(&[3, 5, 8]), u(&[3]));
        let d = seq_mean_forward_dims(&x, &lens).unwrap();
        assert_eq!((d.batch, d.seq, d.dim), (3, 5, 8));
        dtype_err(
            seq_mean_forward_dims(&u(&[3, 5, 8]), &lens),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            seq_mean_forward_dims(&x, &f(&[3])),
            op,
            DType::U32,
            DType::F32,
        );
        shape_err(
            seq_mean_forward_dims(&f(&[3, 0, 8]), &lens),
            op,
            "empty tensor",
        );
        shape_err(seq_mean_forward_dims(&x, &u(&[0])), op, "empty tensor");
        for shape in [&[5, 8][..], &[2, 3, 5, 8]] {
            shape_err(seq_mean_forward_dims(&f(shape), &lens), op, "rank");
        }
        shape_err(seq_mean_forward_dims(&x, &u(&[2])), op, "key_lens");
        shape_err(seq_mean_forward_dims(&x, &u(&[3, 1])), op, "key_lens");
        // The dtype of x is checked before that of key_lens.
        dtype_err(
            seq_mean_forward_dims(&u(&[3, 5, 8]), &f(&[3])),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn seq_mean_backward_dims_rules() {
        let op = "seq_mean_backward";
        let (x, lens, g) = (f(&[3, 5, 8]), u(&[3]), f(&[3, 8]));
        let d = seq_mean_backward_dims(&x, &lens, &g).unwrap();
        assert_eq!((d.batch, d.seq, d.dim), (3, 5, 8));
        // The operands `seq_mean_forward_dims` checks, refused under this
        // op's own name.
        dtype_err(
            seq_mean_backward_dims(&u(&[3, 5, 8]), &lens, &g),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            seq_mean_backward_dims(&x, &f(&[3]), &g),
            op,
            DType::U32,
            DType::F32,
        );
        shape_err(seq_mean_backward_dims(&x, &u(&[2]), &g), op, "key_lens");
        for shape in [&[5, 8][..], &[2, 3, 5, 8]] {
            shape_err(seq_mean_backward_dims(&f(shape), &lens, &g), op, "rank");
        }
        // The gradient is the forward's [B, D] output, nothing else.
        dtype_err(
            seq_mean_backward_dims(&x, &lens, &u(&[3, 8])),
            op,
            DType::F32,
            DType::U32,
        );
        for shape in [&[3, 5, 8][..], &[3, 7], &[2, 8], &[8], &[3, 8, 1]] {
            shape_err(
                seq_mean_backward_dims(&x, &lens, &f(shape)),
                op,
                "grad_output",
            );
        }
        shape_err(seq_mean_backward_dims(&x, &lens, &f(&[3, 0])), op, "empty");
    }

    #[test]
    fn l2_normalize_dims_rules() {
        let op = "l2_normalize_forward";
        let d = l2_normalize_forward_dims(&f(&[4, 9]), 1e-12).unwrap();
        assert_eq!((d.rows, d.dim), (4, 9));
        dtype_err(
            l2_normalize_forward_dims(&u(&[4, 9]), 1e-12),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            l2_normalize_forward_dims(&f(&[4, 0]), 1e-12),
            op,
            "empty tensor",
        );
        for shape in [&[9][..], &[2, 4, 9]] {
            shape_err(l2_normalize_forward_dims(&f(shape), 1e-12), op, "rank");
        }
        for eps in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                l2_normalize_forward_dims(&f(&[4, 9]), eps),
                Err(OjasError::NonFinite {
                    op: "l2_normalize_forward"
                })
            ));
        }
        for eps in [0.0, -1e-12] {
            range_err(l2_normalize_forward_dims(&f(&[4, 9]), eps), op, "eps");
        }
        // The smallest positive eps is legal.
        assert!(l2_normalize_forward_dims(&f(&[1, 1]), f32::MIN_POSITIVE).is_ok());
    }

    #[test]
    fn l2_normalize_backward_dims_rules() {
        let op = "l2_normalize_backward";
        let (x, g) = (f(&[4, 9]), f(&[4, 9]));
        let d = l2_normalize_backward_dims(&x, &g, 1e-12).unwrap();
        assert_eq!((d.rows, d.dim), (4, 9));
        // Everything the forward's validator refuses, under this op's name.
        dtype_err(
            l2_normalize_backward_dims(&u(&[4, 9]), &g, 1e-12),
            op,
            DType::F32,
            DType::U32,
        );
        for shape in [&[9][..], &[2, 4, 9]] {
            shape_err(
                l2_normalize_backward_dims(&f(shape), &f(shape), 1e-12),
                op,
                "rank",
            );
        }
        for eps in [f32::NAN, f32::INFINITY] {
            assert!(matches!(
                l2_normalize_backward_dims(&x, &g, eps),
                Err(OjasError::NonFinite {
                    op: "l2_normalize_backward"
                })
            ));
        }
        for eps in [0.0, -1e-12] {
            range_err(l2_normalize_backward_dims(&x, &g, eps), op, "eps");
        }
        // The gradient is the input's shape, and `F32`.
        dtype_err(
            l2_normalize_backward_dims(&x, &u(&[4, 9]), 1e-12),
            op,
            DType::F32,
            DType::U32,
        );
        for shape in [&[4, 8][..], &[3, 9], &[36]] {
            shape_err(
                l2_normalize_backward_dims(&x, &f(shape), 1e-12),
                op,
                "does not match",
            );
        }
    }

    #[test]
    fn concat_dims_view_each_input_as_outer_axis_inner() {
        let op = "concat";
        let (a, b, c) = (f(&[2, 3, 4]), f(&[2, 5, 4]), f(&[2, 1, 4]));
        let d = concat_dims(&[&a, &b, &c], 1).unwrap();
        assert_eq!(
            d,
            ConcatDims {
                outer: 2,
                inner: 4,
                axis_lens: vec![3, 5, 1],
                out_shape: vec![2, 9, 4],
            }
        );
        let d = concat_dims(&[&a], 2).unwrap();
        assert_eq!((d.outer, d.inner, d.out_shape), (6, 1, vec![2, 3, 4]));
        let d = concat_dims(&[&a, &a], 0).unwrap();
        assert_eq!((d.outer, d.inner, d.out_shape), (1, 12, vec![4, 3, 4]));
        // Rank 0 has no axis to join along.
        shape_err(concat_dims(&[&f(&[])], 0), op, "axis 0");
        shape_err(concat_dims(&[], 0), op, "no inputs");
        shape_err(concat_dims(&[&a, &b], 3), op, "axis 3");
        shape_err(concat_dims(&[&a, &b], usize::MAX), op, "axis");
        shape_err(concat_dims(&[&a, &f(&[2, 3])], 1), op, "rank 2");
        shape_err(concat_dims(&[&a, &f(&[2, 3, 4, 1])], 1), op, "rank 4");
        // An extent off the axis that differs, and which one.
        shape_err(concat_dims(&[&a, &f(&[3, 3, 4])], 1), op, "at axis 0");
        shape_err(concat_dims(&[&a, &f(&[2, 3, 5])], 1), op, "at axis 2");
        shape_err(concat_dims(&[&a, &a, &f(&[2, 3, 5])], 1), op, "input 2");
        // Per-operand rules come before the axis and the other shapes.
        shape_err(concat_dims(&[&a, &f(&[2, 0, 4])], 1), op, "empty tensor");
        shape_err(concat_dims(&[&f(&[0, 3])], 9), op, "empty tensor");
        dtype_err(
            concat_dims(&[&a, &u(&[2, 3, 4])], 1),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            concat_dims(&[&u(&[2, 3, 4]), &a], 1),
            op,
            DType::F32,
            DType::U32,
        );
        dtype_err(
            concat_dims(&[&a, &of(DType::Bf16, &[2, 3, 4])], 1),
            op,
            DType::F32,
            DType::Bf16,
        );
        // A summed axis whose output overflows is out of range, not wrapped.
        let big = broadcast(DType::F32, &[1 << 40, 1 << 20]);
        range_err(concat_dims(&[&big, &big, &big, &big], 0), op, "overflows");
        range_err(
            concat_dims(&[&broadcast(DType::F32, &[1 << 40, 1 << 22])], 0),
            op,
            "overflows",
        );
    }

    #[test]
    fn fill_dims_take_exactly_representable_finite_values() {
        let op = "fill";
        assert_eq!(fill_dims(&[2, 3], DType::F32, 1.5).unwrap(), 6);
        assert_eq!(fill_dims(&[], DType::F32, -0.0).unwrap(), 1);
        for value in [f32::MAX, f32::MIN, f32::MIN_POSITIVE, 1e-45, -0.0] {
            assert_eq!(fill_dims(&[4], DType::F32, value).unwrap(), 4);
        }
        // bf16 holds a value with its low 16 bits clear, and no other.
        for value in [1.0, -2.5, 0.15625, -0.0, f32::from_bits(0x7f7f_0000)] {
            assert_eq!(fill_dims(&[2], DType::Bf16, value).unwrap(), 2, "{value}");
        }
        for value in [
            0.1,
            1.0 + f32::EPSILON,
            f32::from_bits(0x3f80_0001),
            f32::MAX,
        ] {
            range_err(fill_dims(&[2], DType::Bf16, value), op, "bf16");
        }
        // U32 takes integers in 0..2^32 only.
        for value in [0.0, -0.0, 1.0, 255.0, 16_777_216.0, 4_294_967_040.0] {
            assert_eq!(fill_dims(&[2], DType::U32, value).unwrap(), 2, "{value}");
        }
        for value in [
            0.5,
            -0.5,
            -1.0,
            1e-45,
            4_294_967_296.0,
            1e30,
            f32::MAX,
            f32::MIN,
        ] {
            range_err(fill_dims(&[2], DType::U32, value), op, "0..2^32");
        }
        for dtype in [DType::F32, DType::Bf16, DType::U32] {
            for value in [
                f32::NAN,
                f32::from_bits(0x7f80_0001),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                assert!(
                    matches!(
                        fill_dims(&[2], dtype, value),
                        Err(OjasError::NonFinite { op: "fill" })
                    ),
                    "{dtype:?} {value}"
                );
            }
        }
        // F16 takes values representable bit-for-bit in IEEE-754 binary16.
        for value in [0.0, -0.0, 1.0, -2.5, 0.5, 65504.0] {
            assert_eq!(fill_dims(&[2], DType::F16, value).unwrap(), 2, "{value}");
        }
        for value in [0.1, 1.0 / 3.0, 1.0 + f32::EPSILON, 65536.0, f32::MAX] {
            range_err(fill_dims(&[2], DType::F16, value), op, "f16");
        }
        // New standard dtypes accept exact values and refuse non-representable ones.
        assert_eq!(fill_dims(&[3], DType::F64, 1.25).unwrap(), 3);
        assert_eq!(fill_dims(&[3], DType::I8, -128.0).unwrap(), 3);
        range_err(fill_dims(&[3], DType::I8, 128.0), op, "-128..=127");
        assert_eq!(fill_dims(&[3], DType::I32, -42.0).unwrap(), 3);
        assert_eq!(fill_dims(&[3], DType::Bool, 1.0).unwrap(), 3);
        assert_eq!(fill_dims(&[2], DType::Fp8E4M3, 1.5).unwrap(), 2);
        assert_eq!(fill_dims(&[2], DType::Fp8E5M2, 1.5).unwrap(), 2);
        range_err(fill_dims(&[3], DType::Bool, 2.0), op, "boolean");
        // A zero extent is a shape error whatever the dtype.
        for dtype in DType::ALL {
            shape_err(fill_dims(&[2, 0], dtype, 1.0), op, "empty tensor");
            shape_err(fill_dims(&[0], dtype, f32::NAN), op, "empty tensor");
        }
        // Shape rules come first: a NaN in an empty fill reports the shape.
        shape_err(fill_dims(&[2, 0], DType::F32, f32::NAN), op, "empty tensor");
        shape_err(fill_dims(&[0], DType::U32, 0.5), op, "empty tensor");
        range_err(
            fill_dims(&[1 << 40, 1 << 40], DType::F32, f32::NAN),
            op,
            "shape product",
        );
        range_err(fill_dims(&[usize::MAX], DType::F32, 0.0), op, "byte length");
        range_err(fill_dims(&[1 << 62], DType::U32, 0.0), op, "byte length");
        // bf16 elements are two bytes, so twice as many fit.
        assert_eq!(fill_dims(&[1 << 62], DType::Bf16, 0.0).unwrap(), 1 << 62);
    }

    #[test]
    fn slice_dims_check_the_axis_then_the_rows() {
        let op = "slice";
        let x = f(&[2, 6, 4]);
        let d = slice_dims(&x, 1, 2, 3).unwrap();
        assert_eq!(
            d,
            SliceDims {
                outer: 2,
                inner: 4,
                axis_len: 6,
                start: 2,
                len: 3,
                out_shape: vec![2, 3, 4],
            }
        );
        // The whole axis, and the last row, are legal.
        assert_eq!(slice_dims(&x, 1, 0, 6).unwrap().out_shape, [2, 6, 4]);
        assert_eq!(slice_dims(&x, 1, 5, 1).unwrap().out_shape, [2, 1, 4]);
        assert_eq!(slice_dims(&x, 0, 1, 1).unwrap().out_shape, [1, 6, 4]);
        assert_eq!(slice_dims(&x, 2, 0, 4).unwrap().inner, 1);
        shape_err(slice_dims(&x, 3, 0, 1), op, "axis 3");
        shape_err(slice_dims(&x, usize::MAX, 0, 1), op, "axis");
        shape_err(slice_dims(&f(&[]), 0, 0, 1), op, "axis 0");
        shape_err(slice_dims(&x, 1, 0, 0), op, "len 0");
        // len 0 is refused even where the start would be out of range.
        shape_err(slice_dims(&x, 1, 99, 0), op, "len 0");
        range_err(slice_dims(&x, 1, 6, 1), op, "6..7");
        range_err(slice_dims(&x, 1, 4, 3), op, "4..7");
        range_err(slice_dims(&x, 1, 0, 7), op, "0..7");
        range_err(slice_dims(&x, 1, usize::MAX, 1), op, "overflows");
        range_err(slice_dims(&x, 1, 1, usize::MAX), op, "overflows");
        shape_err(slice_dims(&f(&[2, 0, 4]), 1, 0, 1), op, "empty tensor");
        dtype_err(
            slice_dims(&u(&[2, 6, 4]), 1, 0, 1),
            op,
            DType::F32,
            DType::U32,
        );
    }

    #[test]
    fn channel_layer_norm_dims_take_channels_from_axis_one() {
        let (w, b) = (f(&[6]), f(&[6]));
        let d = channel_layer_norm_forward_dims(&f(&[2, 6, 4, 5]), &w, &b, 1e-6).unwrap();
        assert_eq!((d.batch, d.channels, d.spatial), (2, 6, 20));
        let d = channel_layer_norm_forward_dims(&f(&[3, 6]), &w, &b, 1e-6).unwrap();
        assert_eq!((d.batch, d.channels, d.spatial), (3, 6, 1));
        let op = "channel_layer_norm_forward";
        shape_err(
            channel_layer_norm_forward_dims(&f(&[6]), &w, &b, 1e-6),
            op,
            "rank 1 < 2",
        );
        shape_err(
            channel_layer_norm_forward_dims(&f(&[2, 5, 4]), &w, &b, 1e-6),
            op,
            "weight shape",
        );
    }

    #[test]
    fn linear_bias_dims_need_a_bias_per_output_feature() {
        let (x, w) = (f(&[4, 7]), f(&[3, 7]));
        let d = linear_bias_forward_dims(&x, &w, &f(&[3])).unwrap();
        assert_eq!((d.rows, d.in_features, d.out_features), (4, 7, 3));
        let op = "linear_bias_forward";
        shape_err(linear_bias_forward_dims(&x, &w, &f(&[4])), op, "bias shape");
        dtype_err(
            linear_bias_forward_dims(&x, &w, &of(DType::Bf16, &[3])),
            op,
            DType::F32,
            DType::Bf16,
        );
        // The matmul operands may be bf16, as for linear_forward.
        linear_bias_forward_dims(&x, &of(DType::Bf16, &[3, 7]), &f(&[3])).unwrap();
    }

    #[test]
    fn scale_dims_refuse_a_non_finite_scale() {
        assert_eq!(scale_forward_dims(&f(&[2, 3]), 0.5).unwrap(), 6);
        for scale in [f32::NAN, f32::INFINITY] {
            assert!(matches!(
                scale_forward_dims(&f(&[2]), scale),
                Err(OjasError::NonFinite {
                    op: "scale_forward"
                })
            ));
        }
    }

    #[test]
    fn norm_backward_dims_check_the_gradient_before_eps_and_the_affine() {
        let (x, w, b) = (f(&[2, 3, 5]), f(&[5]), f(&[5]));
        let g = f(&[2, 3, 5]);
        let d = layer_norm_backward_dims(&x, &w, &b, &g, 1e-5).unwrap();
        assert_eq!((d.rows, d.dim), (6, 5));
        let op = "layer_norm_backward";
        // The gradient's shape outranks a bad eps and a bad weight.
        shape_err(
            layer_norm_backward_dims(&x, &f(&[4]), &b, &f(&[2, 3, 4]), f32::NAN),
            op,
            "does not match",
        );
        assert!(matches!(
            layer_norm_backward_dims(&x, &w, &b, &g, f32::INFINITY),
            Err(OjasError::NonFinite {
                op: "layer_norm_backward"
            })
        ));
        shape_err(
            layer_norm_backward_dims(&x, &f(&[4]), &b, &g, 1e-5),
            op,
            "weight shape",
        );
        shape_err(
            layer_norm_backward_dims(&x, &w, &f(&[2, 5]), &g, 1e-5),
            op,
            "bias shape",
        );
        dtype_err(
            layer_norm_backward_dims(&x, &w, &b, &u(&[2, 3, 5]), 1e-5),
            op,
            DType::F32,
            DType::U32,
        );
        shape_err(
            layer_norm_backward_dims(&f(&[0, 5]), &w, &b, &f(&[0, 5]), 1e-5),
            op,
            "empty tensor",
        );

        let (w, b) = (f(&[6]), f(&[6]));
        let img = f(&[2, 6, 4, 5]);
        let d = channel_layer_norm_backward_dims(&img, &w, &b, &img, 1e-6).unwrap();
        assert_eq!((d.batch, d.channels, d.spatial), (2, 6, 20));
        let op = "channel_layer_norm_backward";
        shape_err(
            channel_layer_norm_backward_dims(&img, &w, &b, &f(&[2, 6, 5, 4]), 1e-6),
            op,
            "does not match",
        );
        shape_err(
            channel_layer_norm_backward_dims(&f(&[2, 5, 4]), &w, &b, &f(&[2, 5, 4]), 1e-6),
            op,
            "weight shape",
        );
    }

    #[test]
    fn gelu_and_softmax_backward_dims_need_a_gradient_of_the_same_shape() {
        let x = f(&[3, 4]);
        assert_eq!(gelu_erf_backward_dims(&x, &x).unwrap(), 12);
        shape_err(
            gelu_erf_backward_dims(&x, &f(&[4, 3])),
            "gelu_erf_backward",
            "does not match",
        );
        let d = softmax_backward_dims(&x, &x).unwrap();
        assert_eq!((d.rows, d.dim), (3, 4));
        shape_err(
            softmax_backward_dims(&x, &f(&[3])),
            "softmax_backward",
            "does not match",
        );
        shape_err(
            softmax_backward_dims(&f(&[]), &f(&[])),
            "softmax_backward",
            "rank 0",
        );
    }

    #[test]
    fn linear_bias_and_broadcast_backward_dims_check_the_forward_shapes() {
        let (x, w, b) = (f(&[4, 7]), f(&[3, 7]), f(&[3]));
        let d = linear_bias_backward_dims(&x, &w, &b, &f(&[4, 3])).unwrap();
        assert_eq!((d.rows, d.in_features, d.out_features), (4, 7, 3));
        let op = "linear_bias_backward";
        shape_err(
            linear_bias_backward_dims(&x, &w, &b, &f(&[3, 4])),
            op,
            "grad shape",
        );
        shape_err(
            linear_bias_backward_dims(&x, &w, &f(&[4]), &f(&[4, 3])),
            op,
            "bias shape",
        );
        dtype_err(
            linear_bias_backward_dims(&x, &w, &of(DType::Bf16, &[3]), &f(&[4, 3])),
            op,
            DType::F32,
            DType::Bf16,
        );
        // The product's operands and the gradient may be bf16, as for
        // linear_backward.
        linear_bias_backward_dims(&x, &of(DType::Bf16, &[3, 7]), &b, &of(DType::Bf16, &[4, 3]))
            .unwrap();

        let (a, c) = (f(&[2, 3, 4]), f(&[3, 1]));
        let d = broadcast_add_backward_dims(&a, &c, &f(&[2, 3, 4])).unwrap();
        assert_eq!(d.out_shape, [2, 3, 4]);
        let d = broadcast_mul_backward_dims(&a, &c, &f(&[2, 3, 4])).unwrap();
        assert_eq!(d.b_strides, [0, 1, 0]);
        shape_err(
            broadcast_add_backward_dims(&a, &c, &f(&[3, 4])),
            "broadcast_add_backward",
            "does not match",
        );
        shape_err(
            broadcast_mul_backward_dims(&a, &f(&[5]), &f(&[2, 3, 4])),
            "broadcast_mul_backward",
            "cannot broadcast",
        );
    }

    #[test]
    fn audited_shape_validators_include_full_shapes_and_gqa_reasons() {
        // 1. operand: empty tensor includes full shape
        shape_err(
            silu_forward_dims(&f(&[2, 0, 3])),
            "silu_forward",
            "empty tensor with shape [2, 0, 3]",
        );

        // 2. linear_dims: weight rank and in-features include full shapes
        let w_bad_rank = f(&[4, 5, 6]);
        let x = f(&[2, 3]);
        shape_err(
            linear_forward_dims(&x, &w_bad_rank),
            "linear_forward",
            "[4, 5, 6]",
        );
        shape_err(
            linear_forward_dims(&x, &w_bad_rank),
            "linear_forward",
            "[2, 3]",
        );
        let w = f(&[5, 4]);
        shape_err(linear_forward_dims(&x, &w), "linear_forward", "[2, 3]");
        shape_err(linear_forward_dims(&x, &w), "linear_forward", "[5, 4]");

        // 3. sdpa_dims: query rank includes shape; GQA divisibility explains rule and shapes
        let q_bad_rank = f(&[2, 5, 4]);
        shape_err(
            causal_sdpa_forward_dims(&q_bad_rank, &q_bad_rank, &q_bad_rank, None),
            "causal_sdpa_forward",
            "[2, 5, 4]",
        );
        let q = f(&[2, 6, 5, 4]);
        let kv_not_div = f(&[2, 4, 5, 4]);
        shape_err(
            causal_sdpa_forward_dims(&q, &kv_not_div, &kv_not_div, None),
            "causal_sdpa_forward",
            "query heads 6 must be a positive multiple of kv heads 4",
        );
        shape_err(
            causal_sdpa_forward_dims(&q, &kv_not_div, &kv_not_div, None),
            "causal_sdpa_forward",
            "[2, 6, 5, 4]",
        );
        shape_err(
            causal_sdpa_forward_dims(&q, &kv_not_div, &kv_not_div, None),
            "causal_sdpa_forward",
            "[2, 4, 5, 4]",
        );

        // 4. gate_layout: weight rank, weight in, attn rank, head axis, and prefix include full shapes
        let (gx, gw, gb, ga) = (f(&[2, 5, 16]), f(&[4, 16]), f(&[4]), f(&[2, 5, 4, 8]));
        shape_err(
            per_head_sigmoid_gate_forward_dims(&gx, &f(&[1, 4, 16]), &gb, &ga),
            "per_head_sigmoid_gate_forward",
            "[1, 4, 16]",
        );
        shape_err(
            per_head_sigmoid_gate_forward_dims(&f(&[2, 5, 15]), &gw, &gb, &ga),
            "per_head_sigmoid_gate_forward",
            "[2, 5, 15]",
        );
        shape_err(
            per_head_sigmoid_gate_forward_dims(&gx, &gw, &gb, &f(&[2, 5, 4])),
            "per_head_sigmoid_gate_forward",
            "[2, 5, 4]",
        );
        shape_err(
            per_head_sigmoid_gate_forward_dims(&gx, &gw, &gb, &f(&[2, 5, 3, 8])),
            "per_head_sigmoid_gate_forward",
            "[2, 5, 3, 8]",
        );
        shape_err(
            per_head_sigmoid_gate_forward_dims(&gx, &gw, &gb, &f(&[2, 6, 4, 8])),
            "per_head_sigmoid_gate_forward",
            "[2, 6, 4, 8]",
        );

        // 5. muon_ns5_step_dims: non-matrix includes full parameter shape
        let bad_p = f(&[2, 3, 4]);
        shape_err(
            muon_ns5_step_dims(&bad_p, &bad_p, &bad_p),
            "muon_ns5_step",
            "[2, 3, 4]",
        );
    }

    #[test]
    fn check_grads_finite_dims_validates_dtype_and_max_abs() {
        let budget = Budget::new(1 << 20);
        let g1 = Tensor::zeros(&[2, 3], DType::F32, &budget).unwrap();
        let g2 = Tensor::zeros(&[5], DType::F32, &budget).unwrap();
        let u = Tensor::zeros(&[4], DType::U32, &budget).unwrap();

        assert_eq!(
            check_grads_finite_dims(&[], None).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            check_grads_finite_dims(&[&g1, &g2], None).unwrap(),
            vec![6, 5]
        );
        assert_eq!(
            check_grads_finite_dims(&[&g1], Some(1e15)).unwrap(),
            vec![6]
        );
        assert_eq!(check_grads_finite_dims(&[&g1], Some(0.0)).unwrap(), vec![6]);

        assert!(matches!(
            check_grads_finite_dims(&[&g1, &u], None),
            Err(OjasError::Dtype {
                op: "check_grads_finite",
                expected: DType::F32,
                got: DType::U32,
            })
        ));
        assert!(matches!(
            check_grads_finite_dims(&[&g1], Some(-1.0)),
            Err(OjasError::OutOfRange {
                op: "check_grads_finite",
                ..
            })
        ));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    check_grads_finite_dims(&[&g1], Some(bad)),
                    Err(OjasError::NonFinite {
                        op: "check_grads_finite"
                    })
                ),
                "expected NonFinite for max_abs={bad}"
            );
        }
    }

    #[test]
    fn bf16_pointwise_residual_rope_and_movement_validators_accept_homogeneous_bf16() {
        let budget = Budget::new(1 << 20);
        let bf = |shape: &[usize]| Tensor::zeros(shape, DType::Bf16, &budget).unwrap();
        let f32t = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &budget).unwrap();

        let a = bf(&[2, 3, 4]);
        let b = bf(&[2, 3, 4]);
        let g = bf(&[2, 3, 4]);
        let af = f32t(&[2, 3, 4]);

        assert!(silu_forward_dims(&a).is_ok());
        assert!(silu_backward_dims(&a, &g).is_ok());
        assert!(gelu_erf_forward_dims(&a).is_ok());
        assert!(gelu_erf_backward_dims(&a, &g).is_ok());
        assert!(gelu_tanh_forward_dims(&a).is_ok());
        assert!(gelu_tanh_backward_dims(&a, &g).is_ok());
        assert!(relu_forward_dims(&a).is_ok());
        assert!(relu_backward_dims(&a, &g).is_ok());
        assert!(mul_forward_dims(&a, &b).is_ok());
        assert!(mul_backward_dims(&a, &b, &g).is_ok());
        assert!(residual_add_forward_dims(&a, &b).is_ok());
        assert!(residual_add_backward_dims(&a, &b, &g).is_ok());
        assert!(permute_dims(&a, &[0, 2, 1]).is_ok());
        assert!(concat_dims(&[&a, &b], 1).is_ok());
        assert!(slice_dims(&a, 1, 0, 2).is_ok());
        assert!(slice_backward_dims(&bf(&[2, 2, 4]), &[2, 3, 4], 1, 0).is_ok());

        // RoPE accepts Bf16 x/grad_output with F32 cos/sin, and refuses Bf16 cos/sin.
        let x4 = bf(&[1, 3, 2, 8]);
        let cos = f32t(&[3, 8]);
        let sin = f32t(&[3, 8]);
        let cos_bf = bf(&[3, 8]);
        assert!(rope_half_split_forward_dims(&x4, &cos, &sin).is_ok());
        assert!(rope_half_split_backward_dims(&x4, &cos, &sin).is_ok());
        assert!(rope_partial_forward_dims(&x4, &f32t(&[3, 4]), &f32t(&[3, 4])).is_ok());
        assert!(rope_partial_backward_dims(&x4, &f32t(&[3, 4]), &f32t(&[3, 4])).is_ok());
        assert!(matches!(
            rope_half_split_forward_dims(&x4, &cos_bf, &sin),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::Bf16,
                ..
            })
        ));

        // Mixed F32/Bf16 is refused cleanly.
        assert!(matches!(
            mul_forward_dims(&a, &af),
            Err(OjasError::Dtype {
                expected: DType::Bf16,
                got: DType::F32,
                ..
            })
        ));
        assert!(matches!(
            residual_add_forward_dims(&af, &b),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::Bf16,
                ..
            })
        ));

        // SwiGLU and 2D half-split RoPE accept Bf16 inputs.
        assert!(swiglu_forward_dims(&a, &b).is_ok());
        assert!(swiglu_backward_dims(&a, &b, &a).is_ok());
        let x4 = bf(&[2, 3, 2, 4]);
        let cos2d = f32t(&[2, 3, 4]);
        let sin2d = f32t(&[2, 3, 4]);
        assert_eq!(
            rope_half_split_forward_dims(&x4, &cos2d, &sin2d)
                .unwrap()
                .layout,
            RopeLayout::BatchTimeDim {
                batch: 2,
                time: 3,
                heads: 2,
            }
        );

        // Norms accept homogeneous Bf16 and refuse mixed F32/Bf16.
        let w = f32t(&[4]);
        let w_bf = bf(&[4]);
        let b_bf = bf(&[4]);
        assert!(rms_norm_forward_dims(&a, &w_bf, 1e-5).is_ok());
        assert!(rms_norm_backward_dims(&a, &w_bf, &g, 1e-5).is_ok());
        assert!(rms_qk_norm_forward_dims(&a, &b, &w_bf, &w_bf, 1e-5).is_ok());
        assert!(rms_qk_norm_backward_dims(&a, &b, &w_bf, &w_bf, &g, &g, 1e-5).is_ok());
        assert!(rms_qkv_norm_forward_dims(&a, &b, &g, None, Some(&w_bf), 1e-5).is_ok());
        assert!(gated_rms_norm_forward_dims(&a, &b, &w_bf, 1e-5).is_ok());
        assert!(gated_rms_norm_backward_dims(&a, &b, &w_bf, &g, 1e-5).is_ok());
        assert!(layer_norm_forward_dims(&a, &w_bf, &b_bf, 1e-5).is_ok());
        assert!(layer_norm_backward_dims(&a, &w_bf, &b_bf, &g, 1e-5).is_ok());

        assert!(matches!(
            rms_norm_forward_dims(&a, &w, 1e-5),
            Err(OjasError::Dtype {
                expected: DType::Bf16,
                got: DType::F32,
                ..
            })
        ));
        assert!(matches!(
            gated_rms_norm_forward_dims(&a, &af, &w_bf, 1e-5),
            Err(OjasError::Dtype {
                expected: DType::Bf16,
                got: DType::F32,
                ..
            })
        ));
        assert!(matches!(
            layer_norm_forward_dims(&a, &w, &w, 1e-5),
            Err(OjasError::Dtype {
                expected: DType::Bf16,
                got: DType::F32,
                ..
            })
        ));
        assert!(matches!(
            layer_norm_backward_dims(&a, &w_bf, &b_bf, &af, 1e-5),
            Err(OjasError::Dtype {
                expected: DType::Bf16,
                got: DType::F32,
                ..
            })
        ));

        // Losses and optimizers stay strictly F32.
        let targets = Tensor::zeros(&[6], DType::U32, &budget).unwrap();
        assert!(matches!(
            cross_entropy_mean_forward_dims(&bf(&[6, 4]), &targets),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::Bf16,
                ..
            })
        ));
    }

    #[test]
    fn resolve_paged_kv_slots_masks_duplicates_and_checks_bounds() {
        const OP: &str = "paged_kv_cache_write";

        // Empty, single, and unique batches return Ok(None) with no masking needed.
        assert_eq!(resolve_paged_kv_slots(OP, &[], 16).unwrap(), None);
        assert_eq!(resolve_paged_kv_slots(OP, &[7], 16).unwrap(), None);
        assert_eq!(
            resolve_paged_kv_slots(OP, &[0, 5, 15, 2], 16).unwrap(),
            None
        );

        // Single duplicate pair: earlier occurrence is masked, later occurrence wins.
        assert_eq!(
            resolve_paged_kv_slots(OP, &[3, 1, 3, 2], 16).unwrap(),
            Some(vec![PAGED_KV_SKIP_SLOT, 1, 3, 2])
        );

        // Repeated 3+ times and all-same batches keep only the final occurrence.
        assert_eq!(
            resolve_paged_kv_slots(OP, &[4, 4, 4, 4], 16).unwrap(),
            Some(vec![
                PAGED_KV_SKIP_SLOT,
                PAGED_KV_SKIP_SLOT,
                PAGED_KV_SKIP_SLOT,
                4,
            ])
        );
        assert_eq!(
            resolve_paged_kv_slots(OP, &[2, 5, 2, 7, 5, 2], 16).unwrap(),
            Some(vec![
                PAGED_KV_SKIP_SLOT,
                PAGED_KV_SKIP_SLOT,
                PAGED_KV_SKIP_SLOT,
                7,
                5,
                2,
            ])
        );

        // Out-of-range slots fail even when preceded by duplicates or on single-element input.
        assert!(matches!(
            resolve_paged_kv_slots(OP, &[16], 16),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
        assert!(matches!(
            resolve_paged_kv_slots(OP, &[1, 1, 16], 16),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));

        // total_slots == u32::MAX allows slots < u32::MAX and rejects u32::MAX itself.
        let max_valid_total = u32::MAX as usize;
        assert_eq!(
            resolve_paged_kv_slots(OP, &[0, u32::MAX - 1], max_valid_total).unwrap(),
            None
        );
        assert_eq!(
            resolve_paged_kv_slots(OP, &[u32::MAX - 1, u32::MAX - 1], max_valid_total).unwrap(),
            Some(vec![PAGED_KV_SKIP_SLOT, u32::MAX - 1])
        );
        assert!(matches!(
            resolve_paged_kv_slots(OP, &[u32::MAX], max_valid_total),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));

        // total_slots == u32::MAX + 1 is rejected on 64-bit targets to keep u32::MAX reserved.
        if let Some(too_many_slots) = max_valid_total.checked_add(1) {
            assert!(matches!(
                resolve_paged_kv_slots(OP, &[0], too_many_slots),
                Err(OjasError::OutOfRange { op: OP, .. })
            ));
        }
    }

    #[test]
    fn validate_paged_kv_attention_indices_checks_seq_lens_and_block_tables() {
        const OP: &str = "paged_kv_attention_forward";
        let dims = PagedKvAttentionDims {
            batch: 2,
            tq: 3,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            num_blocks: 8,
            block_size: 4,
            max_blocks_per_seq: 3,
            page_dtype: crate::KvPageDType::F32,
            window: None,
        };

        // Valid: seq 0 has sl=3 (needs 1 block, tail entries unused/can be out-of-range);
        // seq 1 has sl=12 (needs 3 blocks == max_blocks_per_seq).
        let bt_valid = [5, 99, 99, 0, 7, 2];
        let sl_valid = [3, 12];
        validate_paged_kv_attention_indices(OP, &dims, &bt_valid, &sl_valid).unwrap();

        // sl < tq is rejected with OutOfRange.
        assert!(matches!(
            validate_paged_kv_attention_indices(OP, &dims, &bt_valid, &[2, 12]),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
        assert!(matches!(
            validate_paged_kv_attention_indices(OP, &dims, &bt_valid, &[3, 0]),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));

        // blocks_needed > max_blocks_per_seq is rejected with OutOfRange (13 needs 4 > 3).
        assert!(matches!(
            validate_paged_kv_attention_indices(OP, &dims, &bt_valid, &[3, 13]),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));

        // phys >= num_blocks within blocks_needed is rejected with OutOfRange.
        let bt_bad_phys = [5, 0, 0, 0, 8, 2];
        assert!(matches!(
            validate_paged_kv_attention_indices(OP, &dims, &bt_bad_phys, &[3, 12]),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
        let bt_bad_first = [8, 0, 0, 0, 1, 2];
        assert!(matches!(
            validate_paged_kv_attention_indices(OP, &dims, &bt_bad_first, &[3, 12]),
            Err(OjasError::OutOfRange { op: OP, .. })
        ));
    }

    #[test]
    fn pointwise_operand_validators_accept_matching_f16_and_refuse_mismatched_dtypes() {
        let f16_2d = of(DType::F16, &[2, 4]);
        let f32_2d = f(&[2, 4]);
        let bf16_2d = of(DType::Bf16, &[2, 4]);
        let f16_4d = of(DType::F16, &[1, 3, 2, 8]);
        let cos_full = f(&[3, 8]);
        let sin_full = f(&[3, 8]);
        let cos_half = f(&[3, 4]);
        let sin_half = f(&[3, 4]);
        let cos_f16 = of(DType::F16, &[3, 8]);
        let cos_half_f16 = of(DType::F16, &[3, 4]);

        // All 16 validators accept matching DType::F16.
        assert_eq!(silu_backward_dims(&f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(swiglu_forward_dims(&f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(swiglu_backward_dims(&f16_2d, &f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(gelu_erf_backward_dims(&f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(gelu_tanh_backward_dims(&f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(relu_backward_dims(&f16_2d, &f16_2d).unwrap(), 8);
        assert_eq!(permute_dims(&f16_2d, &[1, 0]).unwrap(), vec![4, 2]);
        assert_eq!(
            concat_dims(&[&f16_2d, &f16_2d], 0).unwrap().out_shape,
            vec![4, 4]
        );
        assert_eq!(slice_dims(&f16_2d, 1, 1, 2).unwrap().out_shape, vec![2, 2]);
        assert_eq!(
            slice_backward_dims(&of(DType::F16, &[2, 2]), &[2, 4], 1, 1)
                .unwrap()
                .out_shape,
            vec![2, 4]
        );
        rope_half_split_forward_dims(&f16_4d, &cos_full, &sin_full).unwrap();
        rope_half_split_backward_dims(&f16_4d, &cos_full, &sin_full).unwrap();
        rope_partial_forward_dims(&f16_4d, &cos_half, &sin_half).unwrap();
        rope_partial_backward_dims(&f16_4d, &cos_half, &sin_half).unwrap();
        crate::spatial::rope_interleaved_forward_dims(&f16_4d, &cos_half, &sin_half).unwrap();
        crate::spatial::rope_interleaved_backward_dims(&f16_4d, &cos_half, &sin_half).unwrap();

        // Mixed dtypes are refused.
        assert!(matches!(
            silu_backward_dims(&f16_2d, &f32_2d),
            Err(OjasError::Dtype {
                expected: DType::F16,
                got: DType::F32,
                ..
            })
        ));
        assert!(matches!(
            swiglu_forward_dims(&f16_2d, &bf16_2d),
            Err(OjasError::Dtype {
                expected: DType::F16,
                got: DType::Bf16,
                ..
            })
        ));
        assert!(matches!(
            concat_dims(&[&f16_2d, &f32_2d], 0),
            Err(OjasError::Dtype {
                expected: DType::F16,
                got: DType::F32,
                ..
            })
        ));
        // RoPE cos/sin tables must stay F32.
        assert!(matches!(
            rope_half_split_forward_dims(&f16_4d, &cos_f16, &sin_full),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::F16,
                ..
            })
        ));
        assert!(matches!(
            crate::spatial::rope_interleaved_forward_dims(&f16_4d, &cos_half_f16, &sin_half),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::F16,
                ..
            })
        ));
    }

    #[test]
    fn norm_validators_refuse_f16_while_pointwise_validators_accept_it() {
        let x = of(DType::F16, &[2, 4]);
        let w = of(DType::F16, &[4]);
        let refused = |r: Result<RmsDims, OjasError>| {
            assert!(
                matches!(
                    r,
                    Err(OjasError::Dtype {
                        expected: DType::F32,
                        got: DType::F16,
                        ..
                    })
                ),
                "{r:?}"
            );
        };
        refused(rms_norm_forward_dims(&x, &w, 1e-5));
        refused(rms_norm_backward_dims(&x, &w, &x, 1e-5));
        refused(gated_rms_norm_forward_dims(&x, &x, &w, 1e-5));
        refused(gated_rms_norm_backward_dims(&x, &x, &w, &x, 1e-5));
        refused(layer_norm_forward_dims(&x, &w, &w, 1e-5));
        refused(layer_norm_backward_dims(&x, &w, &w, &x, 1e-5));
        assert!(silu_backward_dims(&x, &x).is_ok());
        // Any non-float dtype is refused naming F32 as well (from #366).
        let u = of(DType::U32, &[2, 4]);
        assert!(matches!(
            rms_norm_forward_dims(&u, &f(&[4]), 1e-5),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::U32,
                ..
            })
        ));
    }
}
