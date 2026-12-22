//! Device-resident [`Backend`] over wgpu.
//!
//! Shape first (docs/shape-contract.md): every op calls its
//! `ojas_core::shapes` validator before anything else, so a malformed call
//! returns the validator's exact error (dtype, empty axis, rank, shape,
//! count overflow) whatever the placement, values or budget. Placement,
//! contiguity, token-id and target ranges, optimizer scalars and device
//! limits are this backend's and come after it.
//!
//! Upload policy: every op takes tensors that live on this backend's
//! [`WgpuContext`] and returns tensors that stay there. A well-formed host
//! tensor passed to an op is [`OjasError::Placement`] with `found: None`; a
//! tensor of another device or another wgpu context is `Placement` as well.
//! Data moves
//! only through [`ojas_core::BackendCore::upload`] (contiguous, non-empty) and
//! [`ojas_core::BackendCore::download`]. A contiguous view with a non-zero `byte_offset` is
//! bound in place at that offset when the device's storage-offset alignment
//! allows it, and compacted on the device otherwise; a non-contiguous view
//! is [`OjasError::Shape`]. A
//! U32 upload keeps a host copy of its ids so token ids and targets are
//! range-checked, and the cross-entropy valid count formed, with no readback.
//!
//! bf16 operands ([`ojas_core::BackendCore::bf16_operands`]): the matmul-class ops take a
//! `Bf16` operand (two values a word, any element offset) directly into the
//! `GemmBf16` / `AttentionBf16` kernels and unpack it inline (`bits << 16`)
//! during tile loads with no widening dispatch or F32 scratch allocation, so a
//! `Bf16` operand gives the bits its bf16-exact `F32` twin gives. WGSL has no
//! bf16 type, so this is bf16 storage over f32 compute. A bf16 NaN or infinity
//! raises the op's fault bit, reported at the next sync point as below.
//!
//! Ops record into one shared encoder and do not wait. Nothing is read back
//! until `download`, `clip_grad_norm` (the trait returns the norm) or
//! [`WgpuBackend::sync`].
//!
//! # Non-finite values are reported at the next sync point (the contract)
//!
//! This backend's contract differs from the CPU's on purpose: an op whose
//! kernel produces a non-finite value still returns `Ok`. Detecting it
//! synchronously would cost a device round trip per op, which is the cost
//! the shared encoder exists to avoid. Instead:
//!
//! - the kernel raises its op's bit in a device fault word and keeps going;
//! - the next [`WgpuBackend::sync`], [`ojas_core::BackendCore::download`] (of any tensor,
//!   any layout, any context) or [`ojas_core::BackendOptim::clip_grad_norm`] whose own read
//!   observes it returns [`OjasError::NonFinite`] naming the first op, in
//!   recording order, that faulted. The caller that made the read is the one
//!   told, whichever thread raised the fault, so a read through these that
//!   observed a fault is never answered `Ok` because another thread took a
//!   report first;
//! - a read that cannot return a mask (`Tensor::to_host` through
//!   `DeviceBuffer::read_bytes`, the public `WgpuContext::sync`, a read that
//!   failed after it observed) defers the mask to one pair on the context.
//!   The next `sync`, `download`, `clip_grad_norm` or `adamw_step` on any
//!   thread takes it and reports it once. A mask is delivered by exactly
//!   one of the two paths, never both, so a read that was not followed by a
//!   report leaves nothing to be mistaken for a later fault. Two reads that
//!   overlap a held fault before either release lands both observe it and
//!   both report it: every reader that may have copied faulted bytes errs
//!   (fail closed), and a "reported once" guarantee is not given
//!   (ft-84e2b74e);
//! - `clip_grad_norm` reports a pending fault before it scales anything;
//! - `adamw_step` also refuses, before it records anything, while an error
//!   or a deferred fault is already pending (below);
//! - `adamw_step` and `muon_ns5_step` decide on the device: if any value of
//!   *this* call is non-finite they write nothing, so a bad step is never
//!   applied in part, and the fault is reported as above.
//!
//! A caller that must not run past a fault calls `sync` after the steps it
//! cares about. The fault word belongs to the context, not to a caller. What
//! this does not give: once a fault has been reported to one caller, a later
//! read by another thread of data that op produced is answered `Ok`; telling
//! it needs the fault attributed to the buffer, which is not built. Callers
//! that need their faults kept apart open one backend each.
//!
//! Uncaptured wgpu errors (validation, out of memory) belong to the context
//! too, and are sticky: after the first, every later `sync`, `download` and
//! `clip_grad_norm` on every thread and on every backend sharing the context
//! (`rebudget` backends do) returns [`OjasError::Backend`] naming them, until
//! the context is reopened, as for a lost device ([`OjasError::DeviceLost`]).
//! At most 16 messages are kept, each at most 4096 bytes plus a cut marker of
//! under 64; later errors are counted and reported as "and N more uncaptured
//! errors dropped".
//!
//! The optimizers update in place through [`Tensor::device_buffer_mut`], so
//! a parameter shared with another tensor is refused before anything is
//! written.
//!
//! [`Numerics::Fast`]: reductions are tree- and chunk-ordered, GEMM tiles
//! accumulate in registers, Adam runs in f32 (the CPU reference uses f64),
//! and the Metal HAL may contract multiply-adds (AdamW's first moment: every element equals CPU Fast or the contracted form exactly; max gap to CPU Fast 948 ulp, measured once on one adapter (this Mac's), `tests/parity.rs`). Results match the CPU at a
//! tolerance and are bit-identical across runs on one device.

use std::sync::{Arc, Mutex};

use ojas_core::backend_contract::GDN_CHECKPOINT_TOKENS;
use ojas_core::backend_contract::{
    cached_attention_partial_elems, clip_scale, refuse_bf16_pointwise, require_ns5, sdpa_scale,
    MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS,
};
use ojas_core::shapes::{
    accumulate_grad_dims, adamw_step_batch_dims, adamw_step_dims, argmax_rows_dims,
    cached_attention_dims, causal_conv1d_silu_backward_dims, causal_conv1d_silu_forward_dims,
    causal_conv1d_silu_packed_backward_dims, causal_conv1d_silu_packed_forward_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, check_grads_finite_dims,
    clip_grad_norm_dims, cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims,
    dequant_affine_bf16_dims, dequant_fp8_bf16_dims, embedding_backward_dims,
    embedding_forward_dims, gated_rms_norm_backward_dims, gated_rms_norm_forward_dims,
    gdn_log_decay_backward_dims, gdn_log_decay_forward_dims, kv_cache_write_dims,
    linear_backward_dims, linear_backward_weight_dims, linear_ce_dims, linear_forward_dims,
    mul_backward_dims, mul_forward_dims, muon_ns5_step_dims, paged_attention_dims,
    paged_kv_cache_write_dims, paged_kv_copy_blocks_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, residual_add_backward_dims,
    residual_add_forward_dims, resolve_paged_kv_slots, rms_norm_backward_dims,
    rms_norm_forward_dims, rms_qk_norm_backward_dims, rms_qk_norm_forward_dims,
    rope_half_split_backward_dims, rope_half_split_forward_dims, rope_partial_backward_dims,
    rope_partial_forward_dims, scale_grad_dims, sigmoid_backward_dims, sigmoid_forward_dims,
    silu_backward_dims, silu_forward_dims, swiglu_backward_dims, swiglu_forward_dims,
    topk_rows_dims, value_residual_blend_backward_dims, value_residual_blend_forward_dims,
    PartialRopeDims, RmsDims, RopeDims, SdpaDims,
};
use ojas_core::shapes::{chunked_gdn_backward_dims, chunked_gdn_forward_dims, GdnDims};
use ojas_core::{
    checked_product, AdamWConfig, AdamWScalars, AffineGrad, AffineSpec, AttentionGrad,
    AttentionOpts, BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, BatchNormOut, Budget, CeChunk, CeGrads, Conv2dParams, ConvGrad,
    ConvTranspose2dParams, DType, Fp8Spec, GatedRmsGrad, GdnDecayGrad, LinearCe, MuonNs5Config,
    Ns5Precision, Numerics, OjasError, OptimizerKind, PerHeadGateGrad, RopeLayout, Tensor,
    ValueResidualGrad,
};
use ojas_core::{GdnForward, GdnGrad, GdnInputs};
use ojas_device::DeviceError;
#[cfg(feature = "coop-matrix")]
use ojas_kernels::gemm_coop_grid;
use ojas_kernels::{
    attention_tiles, cached_attention_splits, clip_slots, fold_grid, gemm_coop_eligible, gemm_grid,
    gemm_tile, AttentionTiles, WgslModule, ATTENTION_MAX_HEAD_DIM, CLIP_MAX_SLOTS, CLIP_NORM_BASE,
    CLIP_SCALE_BASE, GEMM_BIG_TILE,
};

use crate::context::{
    Binding, FaultMask, Job, Kernel, Pipe, Slot, View, WgpuBuffer, WgpuContext, FAULT_OPS,
    FAULT_RANGE_BIT, HOLD_SLOT_BYTES,
};
use crate::ir_lower::{lower_to_wgsl, pack_ir_meta, WgpuIrMode, IR_WG_SIZE, WGPU_IR_CAPS};

/// Largest `k` the `topk_rows` kernel takes. It walks the whole row once per
/// leader, so its cost grows as `k * cols`; sampling's top-k sits far below
/// this, and a larger `k` belongs to a sort, not `k` selection rounds.
pub const WGPU_TOPK_MAX_K: usize = 1024;

/// One fault bit per op, by index. The fault words hold a 224-bit mask
/// ([`FAULT_OPS`]); `OP_NAMES` may grow to that many, and the build refuses
/// more.
const OP_NAMES: [&str; 161] = [
    "embedding_forward",
    "embedding_backward",
    "linear_forward",
    "linear_backward",
    "rms_norm_forward",
    "rms_norm_backward",
    "rope_half_split_forward",
    "rope_half_split_backward",
    "rms_qk_norm_forward",
    "rms_qk_norm_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "per_head_sigmoid_gate_forward",
    "per_head_sigmoid_gate_backward",
    "value_residual_blend_forward",
    "value_residual_blend_backward",
    "silu_forward",
    "silu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "clip_grad_norm",
    "adamw_step",
    "permute",
    "muon_ns5_step",
    "accumulate_grad",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "kv_cache_write",
    "cast_bf16",
    "argmax_rows",
    "topk_rows",
    "to_bf16",
    "to_f32",
    "scale_grad",
    "sigmoid_forward",
    "sigmoid_backward",
    "gdn_log_decay_forward",
    "gdn_log_decay_backward",
    "causal_conv1d_silu_forward",
    "causal_conv1d_silu_backward",
    "gated_rms_norm_forward",
    "gated_rms_norm_backward",
    "rope_partial_forward",
    "rope_partial_backward",
    "chunked_gdn_forward",
    "chunked_gdn_backward",
    "relu_forward",
    "relu_backward",
    "gelu_erf_forward",
    "gelu_erf_backward",
    "gelu_tanh_forward",
    "gelu_tanh_backward",
    "tanh_forward",
    "tanh_backward",
    "scale_forward",
    "fill",
    "broadcast_add_forward",
    "broadcast_add_backward",
    "broadcast_mul_forward",
    "broadcast_mul_backward",
    "linear_bias_forward",
    "linear_bias_backward",
    "concat",
    "slice",
    "slice_backward",
    "reduce_sum",
    "reduce_sum_backward",
    "reduce_mean",
    "reduce_mean_backward",
    "seq_mean_forward",
    "seq_mean_backward",
    "layer_norm_forward",
    "layer_norm_backward",
    "softmax_forward",
    "softmax_backward",
    "l2_normalize_forward",
    "l2_normalize_backward",
    "attention_forward",
    "attention_forward_saving",
    "attention_backward",
    "batch_norm_forward",
    "batch_norm_backward",
    "group_norm_forward",
    "group_norm_backward",
    "channel_layer_norm_forward",
    "channel_layer_norm_backward",
    "conv2d_forward",
    "conv2d_backward",
    "conv_transpose2d_forward",
    "conv_transpose2d_backward",
    "max_pool2d_forward",
    "max_pool2d_backward",
    "avg_pool2d_forward",
    "avg_pool2d_backward",
    "interpolate_bilinear_forward",
    "interpolate_bilinear_backward",
    "rope_interleaved_forward",
    "rope_interleaved_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "sub_forward",
    "sub_backward",
    "div_forward",
    "div_backward",
    "pow_forward",
    "pow_backward",
    "sqrt_forward",
    "sqrt_backward",
    "exp_forward",
    "exp_backward",
    "log_forward",
    "log_backward",
    "dropout_forward",
    "dropout_backward",
    "mse_loss_forward",
    "mse_loss_backward",
    "l1_loss_forward",
    "l1_loss_backward",
    "huber_loss_forward",
    "huber_loss_backward",
    "adamw_step_batch",
    "check_grads_finite",
    "dequant_affine_bf16",
    "sgd_step",
    "adam_step",
    "rmsprop_step",
    "dequant_fp8_bf16",
    "paged_kv_cache_write",
    "paged_attention_forward",
    "execute_ir",
    "causal_conv1d_silu_packed_forward",
    "causal_conv1d_silu_packed_backward",
    "log_softmax_forward",
    "log_softmax_backward",
    "bce_loss_forward",
    "bce_loss_backward",
    "bce_loss_with_opts_forward",
    "bce_loss_with_opts_backward",
    "bce_with_logits_forward",
    "bce_with_logits_backward",
    "bce_with_logits_with_opts_forward",
    "bce_with_logits_with_opts_backward",
    "kl_div_forward",
    "kl_div_backward",
    "nll_loss_forward",
    "nll_loss_backward",
    "paged_kv_copy_blocks",
    "log_sigmoid_forward",
    "log_sigmoid_backward",
    "cached_attention_masked_forward",
    "swiglu_forward",
    "swiglu_backward",
    "softplus_forward",
    "softplus_backward",
    "sequence_log_probs_forward",
    "sequence_log_probs_backward",
    "linear_quant_forward",
];

const _: () = assert!(
    OP_NAMES.len() as u32 <= FAULT_OPS,
    "more ops than the fault words hold"
);

#[derive(Clone, Copy)]
struct Op(u32);

impl Op {
    fn name(self) -> &'static str {
        OP_NAMES.get(self.0 as usize).copied().unwrap_or("wgpu")
    }

    /// The id its kernels raise: index + 1, so 0 stays "reports nothing".
    fn fault_id(self) -> u32 {
        self.0 + 1
    }
}

const EMBED_F: Op = Op(0);
const EMBED_B: Op = Op(1);
const LINEAR_F: Op = Op(2);
const LINEAR_B: Op = Op(3);
const RMS_F: Op = Op(4);
const RMS_B: Op = Op(5);
const ROPE_F: Op = Op(6);
const ROPE_B: Op = Op(7);
const SDPA_F: Op = Op(10);
const SDPA_B: Op = Op(11);
const GATE_F: Op = Op(12);
const GATE_B: Op = Op(13);
const VR_F: Op = Op(14);
const VR_B: Op = Op(15);
const SILU_F: Op = Op(16);
const SILU_B: Op = Op(17);
const MUL_F: Op = Op(18);
const MUL_B: Op = Op(19);
const ADD_F: Op = Op(20);
const ADD_B: Op = Op(21);
const CE_F: Op = Op(22);
const CE_B: Op = Op(23);
const CLIP: Op = Op(24);
const ADAM: Op = Op(25);
const PERMUTE: Op = Op(26);
const MUON: Op = Op(27);
const ACC: Op = Op(28);
const LCE: Op = Op(29);
const CATTN: Op = Op(30);
const KVW: Op = Op(31);
/// Past the low mask word: its bit is bit 0 of fault word 1.
const CAST: Op = Op(32);
const ARGMAX: Op = Op(33);
const TOPK: Op = Op(34);
const TO_BF16: Op = Op(35);
const TO_F32: Op = Op(36);
const SCALE: Op = Op(37);
const SIGMOID_F: Op = Op(38);
const SIGMOID_B: Op = Op(39);
const DECAY_F: Op = Op(40);
const DECAY_B: Op = Op(41);
const CONV_F: Op = Op(42);
const CONV_B: Op = Op(43);
const GRMS_F: Op = Op(44);
const GRMS_B: Op = Op(45);
const ROPEP_F: Op = Op(46);
const ROPEP_B: Op = Op(47);
const GDN_F: Op = Op(48);
const GDN_B: Op = Op(49);
const RELU_F: Op = Op(50);
const RELU_B: Op = Op(51);
const GELU_ERF_F: Op = Op(52);
const GELU_ERF_B: Op = Op(53);
const GELU_TANH_F: Op = Op(54);
const GELU_TANH_B: Op = Op(55);
const TANH_F: Op = Op(56);
const TANH_B: Op = Op(57);
const SCALE_F: Op = Op(58);
const FILL_OP: Op = Op(59);
const BCAST_ADD_F: Op = Op(60);
const BCAST_ADD_B: Op = Op(61);
const BCAST_MUL_F: Op = Op(62);
const BCAST_MUL_B: Op = Op(63);
const LINEAR_BIAS_F: Op = Op(64);
const LINEAR_BIAS_B: Op = Op(65);
const CONCAT_OP: Op = Op(66);
const SLICE_OP: Op = Op(67);
const SLICE_B: Op = Op(68);
const REDUCE_SUM: Op = Op(69);
const REDUCE_SUM_B: Op = Op(70);
const REDUCE_MEAN: Op = Op(71);
const REDUCE_MEAN_B: Op = Op(72);
const SEQ_MEAN_F: Op = Op(73);
const SEQ_MEAN_B: Op = Op(74);
const LN_F: Op = Op(75);
const LN_B: Op = Op(76);
const SOFTMAX_F: Op = Op(77);
const SOFTMAX_B: Op = Op(78);
const L2_NORM_F: Op = Op(79);
const L2_NORM_B: Op = Op(80);
const ATTN_F: Op = Op(81);
const ATTN_FS: Op = Op(82);
const ATTN_B: Op = Op(83);
const BN_F: Op = Op(84);
const BN_B: Op = Op(85);
const GN_F: Op = Op(86);
const GN_B: Op = Op(87);
const CLN_F: Op = Op(88);
const CLN_B: Op = Op(89);
const CONV2D_F: Op = Op(90);
const CONV2D_B: Op = Op(91);
const CONVT2D_F: Op = Op(92);
const CONVT2D_B: Op = Op(93);
const MAXPOOL2D_F: Op = Op(94);
const MAXPOOL2D_B: Op = Op(95);
const AVGPOOL2D_F: Op = Op(96);
const AVGPOOL2D_B: Op = Op(97);
const BILINEAR_F: Op = Op(98);
const BILINEAR_B: Op = Op(99);
const ROPE_INT_F: Op = Op(100);
const ROPE_INT_B: Op = Op(101);
const LINEAR_B_IN: Op = Op(102);
const LINEAR_B_W: Op = Op(103);
const SUB_F: Op = Op(104);
const SUB_B: Op = Op(105);
const DIV_F: Op = Op(106);
const DIV_B: Op = Op(107);
const POW_F: Op = Op(108);
const POW_B: Op = Op(109);
const SQRT_F: Op = Op(110);
const SQRT_B: Op = Op(111);
const EXP_F: Op = Op(112);
const EXP_B: Op = Op(113);
const LOG_F: Op = Op(114);
const LOG_B: Op = Op(115);
const DROPOUT_F: Op = Op(116);
const DROPOUT_B: Op = Op(117);
const MSE_F: Op = Op(118);
const MSE_B: Op = Op(119);
const L1_F: Op = Op(120);
const L1_B: Op = Op(121);
const HUBER_F: Op = Op(122);
const HUBER_B: Op = Op(123);
const ADAM_BATCH: Op = Op(124);
const CHECK_GRADS_FINITE_OP: Op = Op(125);
const DEQUANT_AFFINE: Op = Op(126);
const SGD_OP: Op = Op(127);
const ADAM_L2_OP: Op = Op(128);
const RMSPROP_OP: Op = Op(129);
const DEQUANT_FP8: Op = Op(130);
const PAGED_KVW: Op = Op(131);
const PAGED_ATTN: Op = Op(132);
const EXECUTE_IR: Op = Op(133);
const CONV_PACKED_F: Op = Op(134);
const CONV_PACKED_B: Op = Op(135);
const LOG_SOFTMAX_F: Op = Op(136);
const LOG_SOFTMAX_B: Op = Op(137);
const BCE_F: Op = Op(138);
const BCE_B: Op = Op(139);
const BCE_OPTS_F: Op = Op(140);
const BCE_OPTS_B: Op = Op(141);
const BWL_F: Op = Op(142);
const BWL_B: Op = Op(143);
const BWL_OPTS_F: Op = Op(144);
const BWL_OPTS_B: Op = Op(145);
const KL_F: Op = Op(146);
const KL_B: Op = Op(147);
const NLL_F: Op = Op(148);
const NLL_B: Op = Op(149);
const PAGED_KVCB: Op = Op(150);
const LOG_SIGMOID_F: Op = Op(151);
const LOG_SIGMOID_B: Op = Op(152);
const CACHED_ATTN_MASKED: Op = Op(153);
const SWIGLU_F: Op = Op(154);
const SWIGLU_B: Op = Op(155);
const SOFTPLUS_F: Op = Op(156);
const SOFTPLUS_B: Op = Op(157);
const SEQ_LOG_PROBS_F: Op = Op(158);
const SEQ_LOG_PROBS_B: Op = Op(159);
const LINEAR_QUANT_F: Op = Op(160);

const fn k(module: WgslModule, entry: &'static str, slots: &'static [Slot]) -> Kernel {
    Kernel {
        module,
        entry,
        slots,
    }
}

use Slot::{R, W};
use WgslModule::{
    CachedAttention, Gdn, Gemm, GemmBf16, Hybrid, Layout, Loss, Norm, Optim, PagedKv, PagedKvBlock,
    Pointwise, Quant, QuantUnified, Reduce,
};

const PERMUTE_K: Kernel = k(Layout, "permute", &[R(2), R(3), W(4)]);
const KV_WRITE: Kernel = k(Layout, "kv_write", &[R(2), W(4), R(5)]);
const LINEAR_QUANT_K: Kernel = k(
    QuantUnified,
    "linear_quant_fwd",
    &[R(2), R(3), R(4), R(5), W(6)],
);
const PAGED_KV_WRITE_F32_K: Kernel = k(PagedKvBlock, "paged_kv_write_f32", &[R(2), R(5), W(7)]);
const PAGED_KV_WRITE_BF16_K: Kernel = k(PagedKvBlock, "paged_kv_write_bf16", &[R(2), R(5), W(7)]);
const PAGED_KV_WRITE_Q8_K: Kernel = k(PagedKvBlock, "paged_kv_write_q8", &[R(2), R(5), W(7)]);
const PAGED_ATTN_FWD_K: Kernel = k(
    PagedKvBlock,
    "paged_attn_fwd",
    &[R(2), R(3), R(4), R(5), R(6), W(8)],
);
const WIDEN_BF16: Kernel = k(Layout, "widen_bf16", &[R(2), W(4)]);
const WIDEN_F16: Kernel = k(Layout, "widen_f16", &[R(2), W(4)]);
const NARROW_BF16: Kernel = k(Layout, "narrow_bf16", &[R(2), W(4)]);
const NARROW_F16: Kernel = k(Layout, "narrow_f16", &[R(2), W(4)]);
const CATTN_SPLIT: Kernel = k(CachedAttention, "cattn_split", &[R(2), R(3), R(4), W(5)]);
const CATTN_MERGE: Kernel = k(CachedAttention, "cattn_merge", &[W(6), R(7)]);
const DEQUANT_AFFINE_K: Kernel = k(Quant, "dequant_affine_bf16_flex", &[R(2), R(3), R(4), W(5)]);
const DEQUANT_FP8_K: Kernel = k(Quant, "dequant_fp8_bf16", &[R(2), R(3), W(5)]);
const KV_WRITE_TYPED_K: Kernel = k(PagedKv, "kv_write_typed", &[R(2), R(5), W(8)]);
const CATTN_TYPED_SPLIT_K: Kernel = k(PagedKv, "cattn_typed_split", &[R(2), R(3), R(4), W(9)]);
const PAGED_KV_WRITE_K: Kernel = k(PagedKv, "paged_kv_write", &[R(2), R(3), R(5), W(8)]);
const PAGED_KV_COPY_BLOCKS_K: Kernel = k(PagedKv, "paged_kv_copy_blocks", &[R(3), W(8)]);
const PAGED_ATTN_K: Kernel = k(
    PagedKv,
    "paged_attn",
    &[R(2), R(3), R(4), R(5), R(6), R(7), W(9)],
);

const GEMM_NT: Kernel = k(Gemm, "gemm_nt", &[R(2), R(3), W(4)]);
const GEMM_NN: Kernel = k(Gemm, "gemm_nn", &[R(2), R(3), W(4)]);
const GEMM_TN: Kernel = k(Gemm, "gemm_tn", &[R(2), R(3), W(4)]);
const GEMM_NT_BIG: Kernel = k(Gemm, "gemm_nt_big", &[R(2), R(3), W(4)]);
const GEMM_NN_BIG: Kernel = k(Gemm, "gemm_nn_big", &[R(2), R(3), W(4)]);
const GEMM_TN_BIG: Kernel = k(Gemm, "gemm_tn_big", &[R(2), R(3), W(4)]);
#[cfg(feature = "coop-matrix")]
const GEMM_NT_COOP: Kernel = k(WgslModule::GemmCoop, "gemm_nt_coop", &[R(2), R(3), W(4)]);
#[cfg(feature = "coop-matrix")]
const GEMM_NN_COOP: Kernel = k(WgslModule::GemmCoop, "gemm_nn_coop", &[R(2), R(3), W(4)]);
#[cfg(feature = "coop-matrix")]
const GEMM_TN_COOP: Kernel = k(WgslModule::GemmCoop, "gemm_tn_coop", &[R(2), R(3), W(4)]);
const GEMM_NT_BF16: Kernel = k(GemmBf16, "gemm_nt_bf16", &[R(2), R(3), W(4)]);
const GEMM_NN_BF16: Kernel = k(GemmBf16, "gemm_nn_bf16", &[R(2), R(3), W(4)]);
const GEMM_TN_BF16: Kernel = k(GemmBf16, "gemm_tn_bf16", &[R(2), R(3), W(4)]);
const GEMM_NT_BIG_BF16: Kernel = k(GemmBf16, "gemm_nt_big_bf16", &[R(2), R(3), W(4)]);
const GEMM_NN_BIG_BF16: Kernel = k(GemmBf16, "gemm_nn_big_bf16", &[R(2), R(3), W(4)]);
const GEMM_TN_BIG_BF16: Kernel = k(GemmBf16, "gemm_tn_big_bf16", &[R(2), R(3), W(4)]);
const ROUND_BF16: Kernel = k(Pointwise, "round_bf16", &[R(2), W(6)]);
const SILU_FWD: Kernel = k(Pointwise, "silu_fwd", &[R(2), W(6)]);
const SILU_BWD: Kernel = k(Pointwise, "silu_bwd", &[R(2), R(3), W(6)]);
const SWIGLU_FWD: Kernel = k(Pointwise, "swiglu_fwd", &[R(2), R(3), W(6)]);
const SWIGLU_BWD: Kernel = k(Pointwise, "swiglu_bwd", &[R(2), R(3), R(4), W(6), W(7)]);
const SIGMOID_FWD: Kernel = k(Pointwise, "sigmoid_fwd", &[R(2), W(6)]);
const SIGMOID_BWD: Kernel = k(Pointwise, "sigmoid_bwd", &[R(2), R(3), W(6)]);
const DECAY_FWD: Kernel = k(Pointwise, "decay_fwd", &[R(2), R(3), R(4), W(6)]);
const DECAY_BWD: Kernel = k(
    Pointwise,
    "decay_bwd",
    &[R(2), R(3), R(4), R(5), W(6), W(7)],
);
const CONV1D_FWD: Kernel = k(Hybrid, "conv1d_fwd", &[R(2), R(3), W(6)]);
const CONV1D_DPRE: Kernel = k(Hybrid, "conv1d_dpre", &[R(2), R(3), R(4), W(6)]);
const CONV1D_DX: Kernel = k(Hybrid, "conv1d_dx", &[R(2), R(3), W(6)]);
const CONV1D_DW: Kernel = k(Hybrid, "conv1d_dw", &[R(2), R(3), W(6)]);
const CONV1D_PACKED_FWD: Kernel = k(Hybrid, "conv1d_packed_fwd", &[R(2), R(3), R(9), W(6)]);
const CONV1D_PACKED_DPRE: Kernel = k(
    Hybrid,
    "conv1d_packed_dpre",
    &[R(2), R(3), R(4), R(9), W(6)],
);
const CONV1D_PACKED_DX: Kernel = k(Hybrid, "conv1d_packed_dx", &[R(2), R(3), R(9), W(6)]);
const CONV1D_PACKED_DW: Kernel = k(Hybrid, "conv1d_packed_dw", &[R(2), R(3), R(9), W(6)]);
const GATED_RMS_FWD: Kernel = k(Hybrid, "gated_rms_fwd", &[R(2), R(3), R(4), W(6)]);
/// Seven data bindings: the most any kernel here binds.
const GATED_RMS_BWD: Kernel = k(
    Hybrid,
    "gated_rms_bwd",
    &[R(2), R(3), R(4), R(5), W(6), W(7), W(8)],
);
const GATED_DW_TERM: Kernel = k(Hybrid, "gated_dw_term", &[R(2), R(3), R(4), R(5), W(6)]);
const ROPE_PARTIAL: Kernel = k(Hybrid, "rope_partial", &[R(2), R(3), R(4), W(6)]);
const GDN_PREP: Kernel = k(Gdn, "gdn_prep", &[R(2), R(3), R(4), R(5), R(6), W(7), W(8)]);
const GDN_INIT: Kernel = k(Gdn, "gdn_init_state", &[R(2), W(7)]);
const GDN_FWD_STEP: Kernel = k(Gdn, "gdn_fwd_step", &[R(2), R(3), W(7), W(8), W(9)]);
const GDN_BWD_STATES: Kernel = k(Gdn, "gdn_bwd_states", &[R(2), R(3), R(4), W(7)]);
const GDN_BWD_CHUNK: Kernel = k(Gdn, "gdn_bwd_chunk", &[R(2), R(3), R(4), R(5), W(7), W(8)]);
const GDN_L2_BWD: Kernel = k(Gdn, "gdn_l2_bwd", &[R(2), R(3), R(4), W(7), W(8)]);
const GDN_UNPACK: Kernel = k(Gdn, "gdn_unpack", &[R(2), W(7), W(8), W(9)]);
const GDN_WY_PREP: Kernel = k(Gdn, "gdn_wy_prep", &[R(2), W(7), W(8), W(9)]);
const GDN_WY_FWD_R: Kernel = k(Gdn, "gdn_wy_fwd_r", &[R(2), R(3), R(4), W(7), W(8)]);
const GDN_WY_FWD_D: Kernel = k(Gdn, "gdn_wy_fwd_d", &[R(2), R(3), W(7)]);
const GDN_WY_FWD_O: Kernel = k(Gdn, "gdn_wy_fwd_o", &[R(2), R(3), R(4), R(5), R(6), W(7)]);
const GDN_WY_FWD_S: Kernel = k(Gdn, "gdn_wy_fwd_s", &[R(2), R(3), R(4), W(7)]);
const GDN_WY_BWD_XYR: Kernel = k(Gdn, "gdn_wy_bwd_xyr", &[R(2), R(3), R(4), W(7), W(8), W(9)]);
const GDN_WY_BWD_DD: Kernel = k(
    Gdn,
    "gdn_wy_bwd_dd",
    &[R(2), R(3), R(4), R(5), R(6), W(7), W(8)],
);
const GDN_WY_BWD_DR: Kernel = k(Gdn, "gdn_wy_bwd_dr", &[R(2), R(3), W(7)]);
const GDN_WY_BWD_P_O: Kernel = k(Gdn, "gdn_wy_bwd_p_o", &[R(2), R(3), R(4), R(5), W(7), W(8)]);
const GDN_WY_BWD_P_R: Kernel = k(Gdn, "gdn_wy_bwd_p_r", &[R(2), R(3), R(4), W(7), W(8)]);
const GDN_WY_BWD_GTERMS_A: Kernel = k(
    Gdn,
    "gdn_wy_bwd_gterms_a",
    &[R(2), R(3), R(4), R(5), W(7), W(8)],
);
const GDN_WY_BWD_GTERMS_B: Kernel = k(
    Gdn,
    "gdn_wy_bwd_gterms_b",
    &[R(2), R(3), R(4), R(5), R(6), W(7)],
);
const GDN_WY_BWD_DQ: Kernel = k(Gdn, "gdn_wy_bwd_dq", &[R(2), R(3), R(4), R(5), R(6), W(7)]);
const GDN_WY_BWD_DK1: Kernel = k(Gdn, "gdn_wy_bwd_dk1", &[R(2), R(3), R(4), R(5), W(7)]);
const GDN_WY_BWD_DK2: Kernel = k(
    Gdn,
    "gdn_wy_bwd_dk2",
    &[R(2), R(3), R(4), R(5), R(6), W(7), W(8)],
);
const GDN_WY_BWD_GATES: Kernel = k(Gdn, "gdn_wy_bwd_gates", &[R(2), R(3), R(4), R(5), W(7)]);
const GDN_WY_BWD_DS: Kernel = k(Gdn, "gdn_wy_bwd_ds", &[R(2), R(3), R(4), R(5), W(7)]);

/// Kernel implementation for GDN training on [`WgpuBackend`].
///
/// [`Self::Sequential`] is retained as the token-sequential parity oracle;
/// [`Self::Chunked`] dispatches 64-token workgroup-tiled WY matrix products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnWgpuKernel {
    /// `Sequential` variant (sequential).
    Sequential,
    /// `Chunked` variant (chunked).
    Chunked,
}

/// Production GDN kernel route for `ojas-wgpu`.
pub const GDN_WGPU_PRODUCTION: GdnWgpuKernel = GdnWgpuKernel::Chunked;
const MUL_FWD: Kernel = k(Pointwise, "mul_fwd", &[R(2), R(3), W(6)]);
const MUL_BWD: Kernel = k(Pointwise, "mul_bwd", &[R(2), R(3), R(4), W(6), W(7)]);
const ADD_FWD: Kernel = k(Pointwise, "add_fwd", &[R(2), R(3), W(6)]);
const ADD_BWD: Kernel = k(Pointwise, "add_bwd", &[R(2), R(3), R(4), W(6), W(7)]);
const ADD_INPLACE: Kernel = k(Pointwise, "add_inplace", &[R(2), W(6)]);
const SCALE_K: Kernel = k(Pointwise, "scale", &[R(2), W(6)]);
const CHECK_FINITE: Kernel = k(Pointwise, "check_finite", &[R(2)]);
const CHECK_BIAS_NEG_INF: Kernel = k(Pointwise, "check_bias_neg_inf", &[R(2)]);
const CHECK_FINITE_BF16: Kernel = k(Pointwise, "check_finite_bf16", &[R(8)]);
const VR_FWD: Kernel = k(Pointwise, "vr_fwd", &[R(2), R(3), R(4), W(6)]);
const VR_BWD: Kernel = k(Pointwise, "vr_bwd", &[R(2), R(4), W(6), W(7)]);
const GATE_FWD: Kernel = k(Pointwise, "gate_fwd", &[R(2), R(3), R(4), W(6)]);
const GATE_BWD: Kernel = k(Pointwise, "gate_bwd", &[R(2), R(3), R(4), R(5), W(6), W(7)]);
const GATE_FWD_SAVE: Kernel = k(Pointwise, "gate_fwd_save", &[R(2), R(3), R(4), W(6), W(7)]);
const GATE_BWD_SAVED: Kernel = k(Pointwise, "gate_bwd_saved", &[R(2), R(4), R(5), W(6), W(7)]);
const ROPE: Kernel = k(Pointwise, "rope", &[R(2), R(3), R(4), W(6)]);
const SUM_PARTIAL: Kernel = k(Reduce, "sum_partial", &[R(2), R(3), R(4), W(5)]);
const SUM_FINISH: Kernel = k(Reduce, "sum_finish", &[R(2), R(3), W(5)]);
const ARGMAX_ROWS: Kernel = k(Reduce, "argmax_rows", &[R(2), W(6)]);
const TOPK_ROWS: Kernel = k(Reduce, "topk_rows", &[R(2), W(5), W(6)]);
const COL_PARTIAL: Kernel = k(Reduce, "col_partial", &[R(2), R(3), R(4), W(5)]);
const COL_FINISH: Kernel = k(Reduce, "col_finish", &[R(2), W(5)]);
const RMS_FWD: Kernel = k(Norm, "rms_fwd", &[R(2), R(3), W(5)]);
const RMS_BWD: Kernel = k(Norm, "rms_bwd", &[R(2), R(3), R(4), W(5), W(6)]);
const EMBED_FWD: Kernel = k(Loss, "embed_fwd", &[R(2), R(3), W(6)]);
const EMBED_BWD: Kernel = k(Loss, "embed_bwd", &[R(2), R(3), R(4), R(5), W(6)]);
const CE_FWD: Kernel = k(Loss, "ce_fwd", &[R(2), R(3), W(6)]);
const CE_BWD: Kernel = k(Loss, "ce_bwd", &[R(2), R(3), W(6)]);
const SEQ_LOG_PROBS_FWD: Kernel = k(Loss, "seq_log_probs_fwd", &[R(2), R(3), W(6)]);
const SEQ_LOG_PROBS_BWD: Kernel = k(Loss, "seq_log_probs_bwd", &[R(2), R(3), R(7), W(6)]);
const LCE_STATS: Kernel = k(Loss, "lce_stats", &[R(2), R(3), W(6)]);
const LCE_FINISH: Kernel = k(Loss, "lce_finish", &[R(2), R(3), W(6)]);
const LCE_GRAD: Kernel = k(Loss, "lce_grad", &[R(2), R(3), W(6)]);
/// `norm_partial`'s bindings: the partials, the slot table, the status
/// words, then [`CLIP_MAX_SLOTS`] gradients from [`CLIP_NORM_BASE`]; a
/// device binding `k` gradients takes the first `3 + k`.
const CLIP_NORM_SLOTS: [Slot; 3 + CLIP_MAX_SLOTS as usize] = [
    W(2),
    R(3),
    W(4),
    R(10),
    R(11),
    R(12),
    R(13),
    R(14),
    R(15),
    R(16),
    R(17),
    R(18),
    R(19),
    R(20),
    R(21),
    R(22),
    R(23),
    R(24),
    R(25),
];
/// `scale_multi`'s: the slot table, then the gradients from
/// [`CLIP_SCALE_BASE`], read-write; `1 + k` are bound.
const CLIP_SCALE_SLOTS: [Slot; 1 + CLIP_MAX_SLOTS as usize] = [
    R(3),
    W(26),
    W(27),
    W(28),
    W(29),
    W(30),
    W(31),
    W(32),
    W(33),
    W(34),
    W(35),
    W(36),
    W(37),
    W(38),
    W(39),
    W(40),
    W(41),
];
const _: () = assert!(
    CLIP_NORM_BASE == 10 && CLIP_SCALE_BASE == 26,
    "the clip slot lists above spell out the template's binding numbers"
);
const ADAM_CHECK: Kernel = k(Optim, "adam_check", &[R(2), W(5), W(6), W(7), W(8)]);
const ADAM_APPLY: Kernel = k(Optim, "adam_apply", &[R(2), W(5), W(6), W(7), R(9)]);
const SGD_CHECK: Kernel = k(Optim, "sgd_check", &[R(2), W(5), W(6), W(8)]);
const SGD_APPLY: Kernel = k(Optim, "sgd_apply", &[R(2), W(5), W(6), R(9)]);
const ADAM_L2_CHECK: Kernel = k(Optim, "adam_l2_check", &[R(2), W(5), W(6), W(7), W(8)]);
const ADAM_L2_APPLY: Kernel = k(Optim, "adam_l2_apply", &[R(2), W(5), W(6), W(7), R(9)]);
const RMSPROP_CHECK: Kernel = k(
    Optim,
    "rmsprop_check",
    &[R(2), W(5), W(6), W(7), W(8), W(10)],
);
const RMSPROP_APPLY: Kernel = k(
    Optim,
    "rmsprop_apply",
    &[R(2), W(5), W(6), W(7), R(9), W(10)],
);
const EXACT_GEMM: Kernel = k(WgslModule::Exact, "exact_gemm", &[R(2), R(3), W(5)]);
const EXACT_RMS_FWD: Kernel = k(WgslModule::Exact, "exact_rms_fwd", &[R(2), R(3), W(5)]);
const EXACT_RMS_BWD_DX: Kernel = k(
    WgslModule::Exact,
    "exact_rms_bwd_dx",
    &[R(2), R(3), R(4), W(5), W(6)],
);
const EXACT_RMS_BWD_DW: Kernel = k(
    WgslModule::Exact,
    "exact_rms_bwd_dw",
    &[R(2), R(3), R(4), W(5)],
);
const EXACT_SOFTMAX_FWD: Kernel = k(WgslModule::Exact, "exact_softmax_fwd", &[R(2), W(5)]);
const EXACT_SOFTMAX_BWD: Kernel = k(WgslModule::Exact, "exact_softmax_bwd", &[R(2), R(3), W(5)]);
const EXACT_SDPA_FWD: Kernel = k(
    WgslModule::Exact,
    "exact_sdpa_fwd",
    &[R(2), R(3), R(4), W(5), W(6)],
);
const EXACT_SDPA_BWD_DELTA: Kernel = k(
    WgslModule::Exact,
    "exact_sdpa_bwd_delta",
    &[R(2), R(3), W(5)],
);
const EXACT_SDPA_BWD_DQ: Kernel = k(
    WgslModule::Exact,
    "exact_sdpa_bwd_dq",
    &[R(2), R(3), R(4), R(11), R(12), R(13), W(5)],
);
const EXACT_SDPA_BWD_DK: Kernel = k(
    WgslModule::Exact,
    "exact_sdpa_bwd_dk",
    &[R(2), R(3), R(4), R(11), R(12), R(13), W(5)],
);
const EXACT_SDPA_BWD_DV: Kernel = k(
    WgslModule::Exact,
    "exact_sdpa_bwd_dv",
    &[R(2), R(3), R(11), R(12), W(5)],
);
const EXACT_CE_FWD_ROWS: Kernel = k(WgslModule::Exact, "exact_ce_fwd_rows", &[R(2), R(8), W(5)]);
const EXACT_CE_FWD_MEAN: Kernel = k(WgslModule::Exact, "exact_ce_fwd_mean", &[R(2), W(5)]);
const EXACT_CE_BWD: Kernel = k(WgslModule::Exact, "exact_ce_bwd", &[R(2), R(8), W(5)]);
const EXACT_SILU_FWD: Kernel = k(WgslModule::Exact, "exact_silu_fwd", &[R(2), W(5)]);
const EXACT_SILU_BWD: Kernel = k(WgslModule::Exact, "exact_silu_bwd", &[R(2), R(3), W(5)]);
const EXACT_SIGMOID_FWD: Kernel = k(WgslModule::Exact, "exact_sigmoid_fwd", &[R(2), W(5)]);
const EXACT_SIGMOID_BWD: Kernel = k(WgslModule::Exact, "exact_sigmoid_bwd", &[R(2), R(3), W(5)]);
const EXACT_ADAMW_CHECK: Kernel = k(
    WgslModule::Exact,
    "exact_adamw_check",
    &[R(2), W(5), W(6), W(7), R(8), W(9)],
);
const EXACT_ADAMW_APPLY: Kernel = k(
    WgslModule::Exact,
    "exact_adamw_apply",
    &[R(2), W(5), W(6), W(7), R(8), R(10)],
);
const CHECK_GRADS_FINITE: Kernel = k(Optim, "check_grads_finite", &[R(2), W(8)]);
const MUON_MOMENTUM: Kernel = k(Optim, "muon_momentum", &[R(2), R(3), W(5), W(6)]);
const MUON_NORMALIZE: Kernel = k(Optim, "muon_normalize", &[R(2), W(5), R(9)]);
const MUON_LINCOMB: Kernel = k(Optim, "muon_lincomb", &[R(2), R(3), W(5)]);
const MUON_NORMALIZE_BF16: Kernel = k(Optim, "muon_normalize_bf16", &[R(2), W(5), R(9)]);
const MUON_ROUND: Kernel = k(Optim, "muon_round", &[W(5)]);
const MUON_LINCOMB_BF16: Kernel = k(Optim, "muon_lincomb_bf16", &[R(2), R(3), W(5)]);
const MUON_APPLY: Kernel = k(Optim, "muon_apply", &[R(2), R(3), W(5)]);
const MUON_COMMIT: Kernel = k(Optim, "muon_commit", &[R(2), R(3), W(5), W(6), R(9)]);

// Native packed-BF16 Transformer kernels (`WgslModule::Bf16Transformer`).
const PERMUTE_BF16_K: Kernel = k(Layout, "permute_bf16", &[R(2), R(3), W(4)]);
const SILU_FWD_BF16: Kernel = k(WgslModule::Bf16Transformer, "silu_fwd_bf16", &[R(2), W(8)]);
const SILU_BWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "silu_bwd_bf16",
    &[R(2), R(3), W(8)],
);
const SWIGLU_FWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "swiglu_fwd_bf16",
    &[R(2), R(3), W(8)],
);
const SWIGLU_BWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "swiglu_bwd_bf16",
    &[R(2), R(3), R(4), W(8), W(9)],
);
const ROPE_HALF_SPLIT_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rope_half_split_bf16",
    &[R(2), R(6), R(7), W(8)],
);
const ROPE_PARTIAL_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rope_partial_bf16",
    &[R(2), R(6), R(7), W(8)],
);
const ROPE_INTERLEAVED_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rope_interleaved_bf16",
    &[R(2), R(6), R(7), W(8)],
);
const EMBED_FWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "embed_fwd_bf16",
    &[R(2), R(3), W(10)],
);
const RMS_FWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rms_fwd_bf16",
    &[R(2), R(3), W(10)],
);
const RMS_BWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rms_bwd_bf16",
    &[R(2), R(3), R(4), W(10), W(11)],
);
const RMS_COL_PARTIAL_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "rms_col_partial_bf16",
    &[R(2), R(3), R(6), W(10)],
);
const GATED_RMS_FWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "gated_rms_fwd_bf16",
    &[R(2), R(3), R(4), W(10)],
);
const GATED_RMS_BWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "gated_rms_bwd_bf16",
    &[R(2), R(3), R(4), R(5), W(10), W(11), W(12)],
);
const GATED_DW_TERM_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "gated_dw_term_bf16",
    &[R(2), R(3), R(4), R(6), W(10)],
);
const LAYER_NORM_FWD_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "layer_norm_fwd_bf16",
    &[R(2), R(3), R(4), W(10)],
);
const LAYER_NORM_BWD_ROWS_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "layer_norm_bwd_rows_bf16",
    &[R(2), R(3), R(4), W(10), W(11)],
);
const LN_COL_PARTIAL_BF16: Kernel = k(
    WgslModule::Bf16Transformer,
    "ln_col_partial_bf16",
    &[R(2), R(3), R(6), W(10), W(11)],
);

fn attn_kernel(module: WgslModule, entry: &'static str) -> Kernel {
    let slots: &'static [Slot] = match entry {
        "attn_fwd" | "attn_fwd_bf16" => &[R(2), R(3), R(4), W(7), W(8)],
        "attn_bwd_dr" | "attn_bwd_dr_bf16" => &[R(2), R(5), R(6), W(7)],
        "attn_bwd_dq" | "attn_bwd_dq_bf16" => &[R(2), R(3), R(4), R(5), R(6), W(7)],
        _ => &[R(2), R(3), R(4), R(5), R(6), W(7), W(8)],
    };
    k(module, entry, slots)
}

/// One SDPA call: its planes, the tile plan, and the rows one workgroup owns
/// in the forward and in the dQ/dK/dV kernels.
struct SdpaPlan {
    bh: usize,
    time: usize,
    dim: usize,
    /// Query heads per KV head: query plane `bh` reads KV plane `bh / rep`.
    rep: usize,
    /// Keys a query sees, counting itself; `0` is every earlier key. Always
    /// below `time` when set.
    window: usize,
    scale: f32,
    tiles: AttentionTiles,
    fwd_rows: usize,
    bwd_rows: usize,
}

impl SdpaPlan {
    /// The attention kernels' words: time, scale bits, `bh * time`, D, rep,
    /// window.
    fn words(&self, op: Op) -> Result<[u32; 6], OjasError> {
        Ok([
            u(op, self.time)?,
            self.scale.to_bits(),
            u(op, product(op, &[self.bh, self.time])?)?,
            u(op, self.dim)?,
            u(op, self.rep)?,
            u(op, self.window)?,
        ])
    }

    /// Extended words for `AttentionBf16`: the 6 base words plus `flags`
    /// (bits 0..3 for `aq`, `ak`, `av`, `ado`) and their half-word offsets.
    fn words_bf16(&self, op: Op, flags: u32, first: [u32; 4]) -> Result<[u32; 11], OjasError> {
        let base = self.words(op)?;
        Ok([
            base[0], base[1], base[2], base[3], base[4], base[5], flags, first[0], first[1],
            first[2], first[3],
        ])
    }
}

/// Largest key or value dim of the gated delta rule (the size of `gdn.wgsl`'s
/// workgroup arrays).
const GDN_MAX_DIM: usize = 256;

/// Elements one stage-one reduction group covers (`CHUNK` in the WGSL).
const CHUNK: usize = 4096;

/// Words of the global norm's partials per [`CHUNK`]: its max |g| and its
/// sum of (g / max)^2.
const NORM_WORDS_PER_CHUNK: usize = 2;

/// Words of the global norm's slot table per tensor: its count and the index
/// of its first chunk.
const NORM_WORDS_PER_PART: usize = 2;

/// Budget bytes [`WgpuBackend::global_norm`] charges for `parts` tensors
/// covering `chunks` chunks: the partials and the uploaded slot table.
fn norm_scratch(parts: u64, chunks: u64) -> Option<u64> {
    let partials = chunks.checked_mul(4 * NORM_WORDS_PER_CHUNK as u64)?;
    let table = parts.checked_mul(4 * NORM_WORDS_PER_PART as u64)?;
    partials.checked_add(table)
}

fn shape(op: Op, detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op: op.name(),
        detail: detail.into(),
    }
}

/// A count that does not fit: [`OjasError::OutOfRange`], the shape
/// contract's variant for every overflow (decision 1).
fn overflow(op: Op, detail: impl Into<String>) -> OjasError {
    OjasError::OutOfRange {
        op: op.name(),
        detail: detail.into(),
    }
}

fn product(op: Op, dims: &[usize]) -> Result<usize, OjasError> {
    checked_product(op.name(), dims)
}

fn u(op: Op, value: usize) -> Result<u32, OjasError> {
    u32::try_from(value).map_err(|_| OjasError::OutOfRange {
        op: op.name(),
        detail: format!("{value} does not fit in u32"),
    })
}

/// A validated input: a tensor of this context, contiguous and non-empty.
struct In<'t> {
    t: &'t Tensor,
    buf: &'t WgpuBuffer,
    elems: usize,
}

impl In<'_> {
    fn shape(&self) -> &[usize] {
        self.t.shape()
    }
}

/// A bound matmul-class operand: its storage buffer view, whether its storage
/// holds packed `Bf16` pairs, and the half-word start offset (`0` or `1`) when
/// `bf16` is true.
struct Operand {
    view: View,
    bf16: bool,
    first: u32,
}

/// What a kernel binds for `a`: its elements in place, or a compacted copy.
fn bind(op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<View, OjasError> {
    let off = a.t.byte_offset();
    if !off.is_multiple_of(4) {
        return Err(shape(
            op,
            format!("byte_offset {off} is not 4-byte aligned"),
        ));
    }
    view_at(job, a.buf.raw()?, off as u64, a.elems)
}

fn bind_any(op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<View, OjasError> {
    if a.t.dtype() == DType::Bf16 {
        let (view, first) = bf16_words(op, job, a)?;
        if first != 0 {
            return Err(shape(
                op,
                "bf16 tensor byte_offset is not 4-byte aligned".to_string(),
            ));
        }
        Ok(view)
    } else {
        bind(op, job, a)
    }
}

fn bool_words(op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<View, OjasError> {
    let off = a.t.byte_offset();
    if !off.is_multiple_of(4) {
        return Err(shape(
            op,
            format!("bool mask byte_offset {off} is not 4-byte aligned"),
        ));
    }
    let words = a.elems.div_ceil(4);
    view_at(job, a.buf.raw()?, off as u64, words)
}

/// The words holding `a`'s bf16 elements, and the half (0 low, 1 high) of the
/// first word its first element sits in. A bf16 window may start mid-word;
/// its byte offset is even.
fn bf16_words(op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<(View, u32), OjasError> {
    let off = a.t.byte_offset();
    if !off.is_multiple_of(2) {
        return Err(shape(
            op,
            format!("bf16 byte_offset {off} is not 2-byte aligned"),
        ));
    }
    let first = (off / 2) % 2;
    let words = (first + a.elems).div_ceil(2);
    let view = view_at(job, a.buf.raw()?, (off - first * 2) as u64, words)?;
    Ok((view, first as u32))
}

fn fp8_words(job: &mut Job<'_>, a: &In<'_>) -> Result<(View, u32), OjasError> {
    let off = a.t.byte_offset();
    let first = off % 4;
    let words = (first + a.elems).div_ceil(4);
    let view = view_at(job, a.buf.raw()?, (off - first) as u64, words)?;
    Ok((view, first as u32))
}

fn kv_cache_view(op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<(View, u32), OjasError> {
    let off = a.t.byte_offset();
    if !off.is_multiple_of(4) {
        return Err(shape(
            op,
            format!("KV cache byte_offset {off} is not 4-byte aligned"),
        ));
    }
    let (words, tag) = match a.t.dtype() {
        DType::F32 => (a.elems, 0u32),
        DType::Bf16 => (a.elems.div_ceil(2), 1u32),
        DType::Fp8E4M3 => (a.elems.div_ceil(4), 2u32),
        other => {
            return Err(OjasError::Dtype {
                op: op.name(),
                expected: DType::F32,
                got: other,
            });
        }
    };
    let view = view_at(job, a.buf.raw()?, off as u64, words)?;
    Ok((view, tag))
}

/// The binding of `elems` words at byte `off` of `raw`: in place when `off`
/// meets the device's storage-offset alignment, otherwise copied into job
/// scratch (counted in [`crate::CacheStats::offset_copies`]). `off` is a
/// multiple of 4.
fn view_at(
    job: &mut Job<'_>,
    raw: &wgpu::Buffer,
    off: u64,
    elems: usize,
) -> Result<View, OjasError> {
    let bytes = (elems as u64) * 4;
    if off.is_multiple_of(job.storage_offset_alignment()) {
        return Ok(View::at(raw, off, bytes));
    }
    let dst = job.scratch(bytes)?;
    job.copy(raw, off, &dst, bytes);
    job.note_offset_copy();
    Ok(View::whole(&dst))
}

/// The global count of targets that are not `ignore`, each checked against
/// `vocab` on the host copy. No valid target is `NonFinite`, as in the CPU
/// reference: the mean would divide by zero.
fn valid_targets(op: Op, ids: &[u32], vocab: usize, ignore: Option<u32>) -> Result<u32, OjasError> {
    let mut valid: u32 = 0;
    for (n, &tgt) in ids.iter().enumerate() {
        if ignore == Some(tgt) {
            continue;
        }
        if (tgt as usize) >= vocab {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("target {tgt} at {n} is outside vocab {vocab}"),
            });
        }
        valid = valid.checked_add(1).ok_or_else(|| OjasError::OutOfRange {
            op: op.name(),
            detail: "valid target count overflows".to_string(),
        })?;
    }
    if valid == 0 {
        return Err(OjasError::NonFinite { op: op.name() });
    }
    Ok(valid)
}

/// The raw buffer of a tensor this call may overwrite: sole owner, offset 0.
fn exclusive(op: Op, t: &mut Tensor) -> Result<wgpu::Buffer, OjasError> {
    if t.byte_offset() != 0 {
        return Err(shape(op, "in-place update needs a view starting at byte 0"));
    }
    let dev = t.device_buffer_mut()?;
    let buf = dev
        .as_any()
        .downcast_ref::<WgpuBuffer>()
        .ok_or(OjasError::Placement {
            op: op.name(),
            expected: Some(BackendId::Wgpu),
            found: Some(dev.backend()),
        })?;
    Ok(buf.raw()?.clone())
}

/// Lanes per RMSNorm row: the row length rounded up to a power of two, at
/// most 256, so `256 / width` rows share a workgroup (see `norm.wgsl`).
fn rms_width(dim: usize) -> usize {
    dim.next_power_of_two().min(256)
}

/// A validated, allocated `rms_norm_forward`, ready to record.
struct RmsFwd<'t> {
    xv: In<'t>,
    wv: In<'t>,
    rows: usize,
    dim: usize,
    y: Tensor,
    yb: wgpu::Buffer,
}

/// A validated, allocated `rms_norm_backward`, ready to record.
struct RmsBwd<'t> {
    xv: In<'t>,
    wv: In<'t>,
    gv: In<'t>,
    rows: usize,
    dim: usize,
    gx: Tensor,
    gxb: wgpu::Buffer,
    gw: Tensor,
    gwb: wgpu::Buffer,
}

/// Cached lowered IR pipeline entry.
struct CachedIrPipe {
    pipe: Arc<Pipe>,
    entry: &'static str,
    slots: Vec<Slot>,
    mode: WgpuIrMode,
}

/// Device-resident GPU backend. See the module docs for the upload policy.
#[derive(Clone)]
pub struct WgpuBackend {
    ctx: WgpuContext,
    budget: Budget,
    numerics: Numerics,
    ir_cache: Arc<Mutex<ojas_core::IrPipelineCache<Arc<CachedIrPipe>>>>,
}

/// Where a GEMM's operands sit in their buffers, and whether C accumulates.
#[derive(Clone, Copy, Default)]
struct Place {
    offsets: [usize; 3],
    accumulate: bool,
}

#[derive(Clone, Copy)]
enum Mm {
    Nt,
    Nn,
    Tn,
}

impl WgpuBackend {
    /// Executes or returns open.
    pub fn open(budget: Budget) -> Result<Self, DeviceError> {
        Ok(Self::with_context(WgpuContext::open()?, budget))
    }

    /// Run on an existing context (for example one opened with capped limits).
    pub fn with_context(ctx: WgpuContext, budget: Budget) -> Self {
        Self {
            ctx,
            budget,
            numerics: Numerics::Fast,
            ir_cache: Arc::new(Mutex::new(ojas_core::IrPipelineCache::with_defaults())),
        }
    }

    /// Replace the IR shader pipeline cache bounds (entry cap, byte cap,
    /// compile deadline) under Gusset bounded-resource limits.
    pub fn with_ir_cache_bounds(
        mut self,
        max_entries: usize,
        max_bytes: u64,
        compile_deadline: Option<std::time::Duration>,
    ) -> Result<Self, OjasError> {
        self.ir_cache = Arc::new(Mutex::new(ojas_core::IrPipelineCache::new(
            max_entries,
            max_bytes,
            compile_deadline,
        )?));
        Ok(self)
    }

    /// Snapshot of the bounded IR pipeline cache statistics.
    pub fn ir_cache_stats(&self) -> ojas_core::IrCacheStats {
        match self.ir_cache.lock() {
            Ok(g) => g.stats(),
            Err(p) => p.into_inner().stats(),
        }
    }

    /// Same context and budget, different arithmetic contract.
    ///
    /// Under [`Numerics::Exact`], every op in [`WGPU_EXACT_OPS`] dispatches
    /// fixed-order, non-FMA WGSL kernels (or bit-exact transfers), and any op
    /// outside [`WGPU_EXACT_OPS`] fails closed with [`OjasError::Unsupported`].
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Fail closed under [`Numerics::Exact`] for any op outside
    /// [`WGPU_EXACT_OPS`].
    fn require_exact(&self, op: &'static str) -> Result<(), OjasError> {
        if self.numerics == Numerics::Exact && !WGPU_EXACT_OPS.contains(&op) {
            return Err(OjasError::Unsupported {
                op,
                detail: format!("{op} does not have a Numerics::Exact kernel on WgpuBackend"),
            });
        }
        Ok(())
    }

    fn refuse_bf16_exact(&self, op: &'static str) -> Result<(), OjasError> {
        if self.numerics == Numerics::Exact {
            return Err(OjasError::Unsupported {
                op,
                detail: format!("{op} does not have a BF16 Numerics::Exact kernel on WgpuBackend"),
            });
        }
        Ok(())
    }

    /// Executes or returns context.
    pub fn context(&self) -> &WgpuContext {
        &self.ctx
    }

    /// The shared pair, taken (once) and merged with `own`, the mask of a read
    /// the caller itself made ([`WgpuContext::read_observing`]): `Ok` when
    /// both are empty, otherwise [`OjasError::NonFinite`] naming the first
    /// op. The pair's first op, observed earlier, wins over `own`'s.
    fn fault_error(&self, own: (FaultMask, u32)) -> Result<(), OjasError> {
        let (pending_bits, pending_first) = self.ctx.take_faults();
        let bits = own.0 | pending_bits;
        let first = if pending_first != 0 {
            pending_first
        } else {
            own.1
        };
        if bits.is_empty() && first == 0 {
            return Ok(());
        }
        // The first op in recording order; the lowest set bit only if the
        // first-op record is somehow absent.
        let is_range = (first & FAULT_RANGE_BIT) != 0;
        let op_id = first & !FAULT_RANGE_BIT;
        let index = match op_id.checked_sub(1) {
            Some(index) => index,
            None => bits.trailing_zeros(),
        };
        // An id the kernels raised that names no op is a host bug, not a
        // value fault; report it rather than a made-up op name.
        if index as usize >= OP_NAMES.len() {
            return Err(OjasError::Backend {
                id: BackendId::Wgpu,
                detail: format!("fault words name op index {index}, past the op table"),
            });
        }
        let op = Op(index).name();
        if is_range {
            Err(OjasError::OutOfRange {
                op,
                detail: format!("{op}: out-of-range input value"),
            })
        } else {
            Err(OjasError::NonFinite { op })
        }
    }

    /// Refuse an op while the context already holds an uncaptured wgpu error
    /// or a lost device ([`WgpuContext::check_errors`], sticky) or a numeric
    /// fault a boundary deferred to the shared pair (`Tensor::to_host`, the
    /// public `WgpuContext::sync`). The refusal consumes the entry it refuses
    /// on: it is reported once, to this caller, and the next call proceeds. It
    /// waits for nothing: a fault still on the device is found at the next
    /// sync point.
    fn refuse_if_pending(&self) -> Result<(), OjasError> {
        self.ctx.check_errors()?;
        self.faults()
    }

    /// [`Self::fault_error`] for a caller that made no read of its own: it
    /// reports, and so consumes, whatever the shared pair holds.
    fn faults(&self) -> Result<(), OjasError> {
        self.fault_error((FaultMask::ZERO, 0))
    }

    /// Placement and contiguity of an operand the op's `ojas_core::shapes`
    /// validator has already accepted, so its dtype, extents and counts are
    /// not checked again here: a tensor of this context, contiguous.
    fn placed<'t>(&self, op: Op, t: &'t Tensor) -> Result<In<'t>, OjasError> {
        let placement = |found| OjasError::Placement {
            op: op.name(),
            expected: Some(BackendId::Wgpu),
            found,
        };
        let dev = t.device_buffer().ok_or_else(|| placement(None))?;
        let buf = dev
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| placement(Some(dev.backend())))?;
        if !self.ctx.same(buf.context()) {
            return Err(placement(Some(BackendId::Wgpu)));
        }
        if !t.is_contiguous()? {
            return Err(shape(op, "non-contiguous view is not supported"));
        }
        let elems = t.num_elements()?;
        Ok(In { t, buf, elems })
    }

    /// Placement check for strided / broadcasted IR operands on this context.
    /// Does not require contiguity because `ir_meta` carries strides and offsets.
    fn placed_strided<'t>(&self, op: Op, t: &'t Tensor) -> Result<&'t WgpuBuffer, OjasError> {
        let placement = |found| OjasError::Placement {
            op: op.name(),
            expected: Some(BackendId::Wgpu),
            found,
        };
        let dev = t.device_buffer().ok_or_else(|| placement(None))?;
        let buf = dev
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| placement(Some(dev.backend())))?;
        if !self.ctx.same(buf.context()) {
            return Err(placement(Some(BackendId::Wgpu)));
        }
        Ok(buf)
    }

    /// Execute a validated [`ojas_core::IrGraph`] on this wgpu device under
    /// fault id `op`, caching the lowered WGSL pipeline in the bounded
    /// [`ojas_core::IrPipelineCache`].
    fn execute_ir_with_op(
        &self,
        op: Op,
        op_name: &'static str,
        graph: &ojas_core::IrGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, OjasError> {
        graph.validate(op_name)?;
        graph.check_capabilities(op_name, &WGPU_IR_CAPS)?;
        if inputs.len() != graph.inputs.len() {
            return Err(OjasError::Shape {
                op: op_name,
                detail: format!(
                    "IR graph expects {} inputs, got {}",
                    graph.inputs.len(),
                    inputs.len()
                ),
            });
        }
        let mut in_raws: Vec<wgpu::Buffer> = Vec::with_capacity(inputs.len());
        for (i, (&t, layout)) in inputs.iter().zip(&graph.inputs).enumerate() {
            if t.dtype() != layout.dtype {
                return Err(OjasError::Dtype {
                    op: op_name,
                    expected: layout.dtype,
                    got: t.dtype(),
                });
            }
            let actual = ojas_core::IrLayout::from_tensor(op_name, t)?
                .broadcast_to(op_name, &graph.out_shape)?;
            if actual.shape != layout.shape {
                return Err(OjasError::Shape {
                    op: op_name,
                    detail: format!(
                        "IR input {i} broadcast shape {:?} does not match graph layout {:?}",
                        actual.shape, layout.shape
                    ),
                });
            }
            let wb = self.placed_strided(op, t)?;
            in_raws.push(wb.raw()?.clone());
        }

        let total_elems = product(op, &graph.out_shape)?;
        let meta = pack_ir_meta(op_name, graph, total_elems)?;

        let key = graph.cache_key();
        let cached: Arc<CachedIrPipe> = {
            let mut cache = self.ir_cache.lock().map_err(|_| OjasError::Backend {
                id: BackendId::Wgpu,
                detail: "IR pipeline cache mutex poisoned".to_string(),
            })?;
            cache.get_or_compile(op_name, key, Some(&self.budget), || {
                let lowered = lower_to_wgsl(op_name, graph)?;
                let est_bytes = (lowered.wgsl.len() as u64)
                    .saturating_mul(4)
                    .saturating_add(4096);
                let pipe = self.ctx.compile_ir_pipe(
                    op_name,
                    &lowered.wgsl,
                    lowered.entry,
                    &lowered.slots,
                )?;
                Ok((
                    Arc::new(CachedIrPipe {
                        pipe,
                        entry: lowered.entry,
                        slots: lowered.slots,
                        mode: lowered.mode,
                    }),
                    est_bytes,
                ))
            })?
        };

        let mut out_tensors: Vec<Tensor> = Vec::with_capacity(graph.outputs.len());
        let mut out_raws: Vec<wgpu::Buffer> = Vec::with_capacity(graph.outputs.len());
        let mut reduce_axis_out_elems = total_elems;
        let mut reduce_axis_stage_dtype: Option<DType> = None;
        for out_spec in &graph.outputs {
            let (dims, dtype) = match *out_spec {
                ojas_core::IrOutput::Elementwise { dtype, .. } => (graph.out_shape.clone(), dtype),
                ojas_core::IrOutput::ReduceAll { dtype, .. } => (vec![1], dtype),
                ojas_core::IrOutput::ReduceAxis { axis, dtype, .. } => {
                    let mut d = graph.out_shape.clone();
                    d.remove(axis);
                    if d.is_empty() {
                        d.push(1);
                    }
                    reduce_axis_out_elems = product(op, &d)?;
                    if matches!(dtype, DType::Bf16 | DType::F16) {
                        reduce_axis_stage_dtype = Some(dtype);
                    }
                    (d, dtype)
                }
            };
            let elems = product(op, &dims)?;
            let raw_bytes = (elems as u64)
                .checked_mul(dtype.size() as u64)
                .ok_or_else(|| overflow(op, "IR output byte length overflows"))?;
            let padded_bytes = raw_bytes.div_ceil(4) * 4;
            self.ctx.check_bytes(padded_bytes, &self.budget)?;
            let charge = self.ctx.reserve(&self.budget, padded_bytes)?;
            let wb = self
                .ctx
                .tensor_buffer(padded_bytes)
                .map_err(|e| self.refused(e, padded_bytes))?;
            let raw = wb.raw()?.clone();
            let t = Tensor::from_device_reserved(Arc::new(wb), &dims, dtype, charge)?;
            out_tensors.push(t);
            out_raws.push(raw);
        }

        let mut job = self.job(op);
        let meta_buf = job.upload_u32(&meta)?;
        let stage_scratch = if reduce_axis_stage_dtype.is_some() {
            let scratch_bytes = (reduce_axis_out_elems as u64)
                .checked_mul(4)
                .ok_or_else(|| overflow(op, "IR ReduceAxis scratch byte length overflows"))?;
            Some(job.scratch(scratch_bytes)?)
        } else {
            None
        };
        let mut bufs: Vec<&dyn Binding> = Vec::with_capacity(1 + in_raws.len() + out_raws.len());
        bufs.push(&meta_buf);
        for b in &in_raws {
            bufs.push(b);
        }
        if let Some(ref scratch_buf) = stage_scratch {
            bufs.push(scratch_buf);
        } else {
            for b in &out_raws {
                bufs.push(b);
            }
        }

        let (grid, dispatch_count) = match cached.mode {
            WgpuIrMode::Elementwise1 => (
                self.groups(total_elems.div_ceil(IR_WG_SIZE as usize))?,
                u(op, total_elems)?,
            ),
            WgpuIrMode::Elementwise2 => (
                self.groups(total_elems.div_ceil(2).div_ceil(IR_WG_SIZE as usize))?,
                u(op, total_elems)?,
            ),
            WgpuIrMode::ReduceAll => ((1, 1, 1), u(op, total_elems)?),
            WgpuIrMode::ReduceAxis { .. } => (
                self.groups(reduce_axis_out_elems.div_ceil(IR_WG_SIZE as usize))?,
                u(op, reduce_axis_out_elems)?,
            ),
        };

        job.dispatch_ir(
            Arc::clone(&cached.pipe),
            cached.entry,
            &cached.slots,
            &[dispatch_count],
            &bufs,
            grid,
        )?;
        if let (Some(stage_dtype), Some(ref scratch_buf)) = (reduce_axis_stage_dtype, stage_scratch)
        {
            let narrow_kernel = match stage_dtype {
                DType::Bf16 => &NARROW_BF16,
                DType::F16 => &NARROW_F16,
                _ => unreachable!("only Bf16 and F16 ReduceAxis stage through f32"),
            };
            let words = reduce_axis_out_elems.div_ceil(2);
            job.dispatch(
                narrow_kernel,
                &[u(op, reduce_axis_out_elems)?, 1u32],
                &[scratch_buf, &out_raws[0]],
                self.lanes(words)?,
            )?;
        }
        job.commit()?;
        Ok(out_tensors)
    }

    /// Host copy of a U32 tensor's values, kept since its upload.
    fn ids<'t>(&self, op: Op, a: &In<'t>) -> Result<&'t [u32], OjasError> {
        let shadow = a.buf.shadow().ok_or_else(|| OjasError::Unsupported {
            op: op.name(),
            detail: "U32 tensor was not created by WgpuBackend::upload; its ids cannot be \
                     range-checked without a readback"
                .to_string(),
        })?;
        let start = a.t.byte_offset() / 4;
        shadow
            .get(start..start + a.elems)
            .ok_or_else(|| shape(op, "U32 view lies outside its upload"))
    }

    /// Range-check a U32 tensor's ids against `vocab`: from its upload's
    /// host copy, or, for ids a kernel produced, from their bound.
    fn check_ids_in(&self, op: Op, a: &In<'_>, vocab: usize) -> Result<(), OjasError> {
        if a.buf.shadow().is_none() {
            if let Some(bound) = a.buf.below() {
                if bound as usize > vocab {
                    return Err(OjasError::OutOfRange {
                        op: op.name(),
                        detail: format!(
                            "device-produced ids are only known to be below {bound}, past vocab {vocab}"
                        ),
                    });
                }
                return Ok(());
            }
        }
        check_ids(op, self.ids(op, a)?, vocab)
    }

    /// `err` from a buffer creation the budget already charged `held` bytes
    /// for, the refused request among them: a capacity refusal reports the
    /// bytes the budget holds besides that charge as `live`, as every other
    /// backend does, in place of the device's own figure. A budget that
    /// cannot say fails the call with its error.
    fn refused(&self, err: OjasError, held: u64) -> OjasError {
        match err {
            OjasError::CapacityExceeded {
                requested,
                cap,
                detail,
                ..
            } => match self.budget.live_bytes() {
                Ok(live) => OjasError::CapacityExceeded {
                    requested,
                    cap,
                    live: live.saturating_sub(held),
                    detail,
                },
                Err(broken) => broken,
            },
            other => other,
        }
    }

    /// A new device tensor. The budget is charged before the buffer exists.
    fn out(&self, op: Op, dims: &[usize]) -> Result<(Tensor, wgpu::Buffer), OjasError> {
        let elems = product(op, dims)?;
        let bytes = (elems as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        // Room is made by submitting earlier calls' pending scratch, as for a
        // scratch of the same size ([`WgpuContext::reserve`]).
        let charge = self.ctx.reserve(&self.budget, bytes)?;
        let wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?;
        let raw = wb.raw()?.clone();
        let t = Tensor::from_device_reserved(Arc::new(wb), dims, DType::F32, charge)?;
        Ok((t, raw))
    }

    /// A new device BF16 tensor (padded to a 4-byte storage multiple).
    fn out_bf16(&self, op: Op, dims: &[usize]) -> Result<(Tensor, wgpu::Buffer), OjasError> {
        let elems = product(op, dims)?;
        let words = elems.div_ceil(2);
        let bytes = (words as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let charge = self.ctx.reserve(&self.budget, bytes)?;
        let wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?;
        let raw = wb.raw()?.clone();
        let t = Tensor::from_device_reserved(Arc::new(wb), dims, DType::Bf16, charge)?;
        Ok((t, raw))
    }

    /// Refuse a scratch or output length before anything is recorded.
    fn fits(&self, op: Op, elems: usize) -> Result<(), OjasError> {
        let bytes = (elems as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)
    }

    fn groups(&self, groups: usize) -> Result<(u32, u32, u32), OjasError> {
        let (x, y) = fold_grid(
            groups as u64,
            self.ctx.limits().max_compute_workgroups_per_dimension,
        )?;
        Ok((x, y, 1))
    }

    fn lanes(&self, n: usize) -> Result<(u32, u32, u32), OjasError> {
        self.groups(n.div_ceil(256))
    }

    fn job(&self, op: Op) -> Job<'_> {
        self.ctx.job(&self.budget, op.fault_id())
    }

    /// A matmul-class operand ([`ojas_core::BackendCore::bf16_operands`]) as f32 words: an
    /// `F32` operand's own ([`bind`]); a `Bf16` one's widened exactly by
    /// `widen_bf16` into job scratch charged to the budget, raising `op`'s
    /// fault bit on a NaN or an infinity. For kernels that read f32 storage
    /// only (general attention, the SAM ops); the GEMM and the causal attention
    /// unpack bf16 inline through [`Self::operand_raw`].
    fn operand(&self, op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<View, OjasError> {
        let widen_kernel = match a.t.dtype() {
            DType::Bf16 => &WIDEN_BF16,
            DType::F16 => &WIDEN_F16,
            _ => return bind(op, job, a),
        };
        let (src, first) = bf16_words(op, job, a)?;
        let dst = job.scratch((a.elems as u64) * 4)?;
        job.dispatch(
            widen_kernel,
            &[u(op, a.elems)?, first, 1],
            &[&src, &dst],
            self.lanes(a.elems)?,
        )?;
        Ok(View::whole(&dst))
    }

    /// A matmul-class operand ([`ojas_core::BackendCore::bf16_operands`]) bound
    /// directly with no widening dispatch or F32 scratch allocation for `Bf16`
    /// (inline unpack) and widened via `widen_f16` into budget-charged F32
    /// scratch for `F16` (F32 accumulation).
    fn operand_raw(&self, op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<Operand, OjasError> {
        if a.t.dtype() == DType::Bf16 {
            if self.numerics == Numerics::Exact {
                let view = self.operand(op, job, a)?;
                return Ok(Operand {
                    view,
                    bf16: false,
                    first: 0,
                });
            }
            let (view, first) = bf16_words(op, job, a)?;
            return Ok(Operand {
                view,
                bf16: true,
                first,
            });
        }
        if a.t.dtype() == DType::F16 {
            let view = self.operand(op, job, a)?;
            return Ok(Operand {
                view,
                bf16: false,
                first: 0,
            });
        }
        Ok(Operand {
            view: bind(op, job, a)?,
            bf16: false,
            first: 0,
        })
    }

    /// The gate forward: `z = x @ W^T` on the GEMM, then the gated product,
    /// and with `save` the per-head sigmoid `[rows, heads]` as well.
    fn gate_forward(
        &self,
        [input, weight, bias, attn_out]: [&Tensor; 4],
        save: bool,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        let op = GATE_F;
        let d = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
        let (rows, din, heads, dh) = (d.rows, d.d_model, d.heads, d.head_dim);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let av = self.placed(op, attn_out)?;
        let zlen = product(op, &[rows, heads])?;
        self.fits(op, zlen)?;
        let grid = self.lanes(av.elems)?;
        let (y, yb) = self.out(op, av.shape())?;
        let saved = if save {
            Some(self.out(op, &[rows, heads])?)
        } else {
            None
        };
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let ab = bind(op, &mut job, &av)?;
        let z = job.scratch((zlen as u64) * 4)?;
        self.gemm(
            op,
            &mut job,
            Mm::Nt,
            &xb,
            &wb,
            &z,
            (rows, heads, din),
            [din, 1, 1, din],
        )?;
        let words = [u(op, av.elems)?, u(op, heads)?, u(op, dh)?];
        match &saved {
            Some((_, sb)) => {
                job.dispatch(&GATE_FWD_SAVE, &words, &[&z, &bb, &ab, &yb, sb], grid)?
            }
            None => job.dispatch(&GATE_FWD, &words, &[&z, &bb, &ab, &yb], grid)?,
        }
        job.commit()?;
        Ok((y, saved.map(|(s, _)| s)))
    }

    /// The gate backward. With `scales` (a saving forward's sigmoid) the
    /// logits GEMM is skipped and the bias is not read; it is still checked
    /// finite, as the recomputing kernel's read of it checks it.
    fn gate_backward(
        &self,
        [input, weight, bias, attn_out, grad_output]: [&Tensor; 5],
        scales: Option<&Tensor>,
    ) -> Result<PerHeadGateGrad, OjasError> {
        let op = GATE_B;
        let d = per_head_sigmoid_gate_backward_dims(input, weight, bias, attn_out, grad_output)?;
        let (rows, din, heads, dh) = (d.rows, d.d_model, d.heads, d.head_dim);
        if let Some(s) = scales {
            if s.shape() != [rows, heads] || s.dtype() != DType::F32 {
                return Err(shape(
                    op,
                    format!(
                        "saved scales {:?} {:?}, expected F32 [{rows}, {heads}]",
                        s.dtype(),
                        s.shape()
                    ),
                ));
            }
        }
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let av = self.placed(op, attn_out)?;
        let gv = self.placed(op, grad_output)?;
        let sv = scales.map(|s| self.placed(op, s)).transpose()?;
        let zlen = product(op, &[rows, heads])?;
        self.fits(op, zlen)?;
        let grid = self.lanes(zlen)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let (gbias, gbb) = self.out(op, bv.shape())?;
        let (ga, gab) = self.out(op, av.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let ab = bind(op, &mut job, &av)?;
        let gb = bind(op, &mut job, &gv)?;
        let gz = job.scratch((zlen as u64) * 4)?;
        let words = [u(op, zlen)?, u(op, heads)?, u(op, dh)?];
        match &sv {
            Some(sv) => {
                let sb = bind(op, &mut job, sv)?;
                self.check_finite(op, &mut job, &bb, heads)?;
                job.dispatch(&GATE_BWD_SAVED, &words, &[&sb, &ab, &gb, &gab, &gz], grid)?;
            }
            None => {
                let z = job.scratch((zlen as u64) * 4)?;
                self.gemm(
                    op,
                    &mut job,
                    Mm::Nt,
                    &xb,
                    &wb,
                    &z,
                    (rows, heads, din),
                    [din, 1, 1, din],
                )?;
                job.dispatch(&GATE_BWD, &words, &[&z, &bb, &ab, &gb, &gab, &gz], grid)?;
            }
        }
        self.gemm(
            op,
            &mut job,
            Mm::Nn,
            &gz,
            &wb,
            &gxb,
            (rows, din, heads),
            [heads, 1, din, 1],
        )?;
        self.gemm(
            op,
            &mut job,
            Mm::Tn,
            &gz,
            &xb,
            &gwb,
            (heads, din, rows),
            [1, heads, din, 1],
        )?;
        self.col_sum(op, &mut job, &gz, None, rows, heads, &gbb)?;
        job.commit()?;
        Ok(PerHeadGateGrad {
            input: gx,
            weight: gw,
            bias: gbias,
            attn_out: ga,
        })
    }

    /// `C[m, n] = A(m, k) B(k, n)` where `a` and `b` may each be `F32` or
    /// packed `Bf16`. Dispatches the pure-F32 GEMM when both are `F32` and
    /// `GemmBf16` (unpacking inline) when either is `Bf16`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_operands(
        &self,
        op: Op,
        job: &mut Job<'_>,
        kind: Mm,
        a: &Operand,
        b: &Operand,
        c: &dyn Binding,
        mnk: (usize, usize, usize),
        strides: [usize; 4],
    ) -> Result<(), OjasError> {
        self.gemm_bf16_at(
            op,
            job,
            kind,
            &a.view,
            (a.bf16, a.first),
            &b.view,
            (b.bf16, b.first),
            c,
            mnk,
            strides,
            Place::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_at(
        &self,
        op: Op,
        job: &mut Job<'_>,
        kind: Mm,
        a: &dyn Binding,
        (a_bf16, a_first): (bool, u32),
        b: &dyn Binding,
        (b_bf16, b_first): (bool, u32),
        c: &dyn Binding,
        mnk: (usize, usize, usize),
        strides: [usize; 4],
        place: Place,
    ) -> Result<(), OjasError> {
        if !a_bf16 && !b_bf16 {
            return self.gemm_at(op, job, kind, a, b, c, mnk, strides, place);
        }
        let (m, n, kk) = mnk;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let big = gemm_tile(m, n) == GEMM_BIG_TILE;
        let (gx, gy) = gemm_grid(m, n, max)?;
        let kernel = match (kind, big) {
            (Mm::Nt, false) => &GEMM_NT_BF16,
            (Mm::Nn, false) => &GEMM_NN_BF16,
            (Mm::Tn, false) => &GEMM_TN_BF16,
            (Mm::Nt, true) => &GEMM_NT_BIG_BF16,
            (Mm::Nn, true) => &GEMM_NN_BIG_BF16,
            (Mm::Tn, true) => &GEMM_TN_BIG_BF16,
        };
        let flags = u32::from(a_bf16) | (u32::from(b_bf16) << 1);
        let a_off = (a_first as usize)
            .checked_add(place.offsets[0])
            .ok_or_else(|| overflow(op, "gemm a offset"))?;
        let b_off = (b_first as usize)
            .checked_add(place.offsets[1])
            .ok_or_else(|| overflow(op, "gemm b offset"))?;
        let words = [
            u(op, m)?,
            u(op, n)?,
            u(op, kk)?,
            u(op, strides[0])?,
            u(op, strides[1])?,
            u(op, strides[2])?,
            u(op, strides[3])?,
            u(op, a_off)?,
            u(op, b_off)?,
            u(op, place.offsets[2])?,
            u32::from(place.accumulate),
            flags,
        ];
        job.dispatch(kernel, &words, &[a, b, c], (gx, gy, 1))
    }

    fn narrow_bf16_checked(
        &self,
        op: Op,
        job: &mut Job<'_>,
        src: &dyn Binding,
        dst: &dyn Binding,
        n: usize,
    ) -> Result<(), OjasError> {
        let words = n.div_ceil(2);
        job.dispatch(
            &NARROW_BF16,
            &[u(op, n)?, 1],
            &[src, dst],
            self.lanes(words)?,
        )
    }

    /// `C[m, n] = A(m, k) B(k, n)` with element strides `[a_rs, a_cs, b_rs, b_cs]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        op: Op,
        job: &mut Job<'_>,
        kind: Mm,
        a: &dyn Binding,
        b: &dyn Binding,
        c: &dyn Binding,
        mnk: (usize, usize, usize),
        strides: [usize; 4],
    ) -> Result<(), OjasError> {
        self.gemm_at(op, job, kind, a, b, c, mnk, strides, Place::default())
    }

    /// [`WgpuBackend::gemm`] on sub-matrices: A, B and C start at element
    /// offsets `place.offsets` of their buffers (C's row stride stays `n`),
    /// and with `place.accumulate` the product is added to C.
    #[allow(clippy::too_many_arguments)]
    fn gemm_at(
        &self,
        op: Op,
        job: &mut Job<'_>,
        kind: Mm,
        a: &dyn Binding,
        b: &dyn Binding,
        c: &dyn Binding,
        (m, n, kk): (usize, usize, usize),
        strides: [usize; 4],
        place: Place,
    ) -> Result<(), OjasError> {
        if self.numerics == Numerics::Exact {
            let elems = m
                .checked_mul(n)
                .ok_or_else(|| overflow(op, "exact gemm output elements"))?;
            let grid = self.lanes(elems)?;
            let words = [
                u(op, m)?,
                u(op, n)?,
                u(op, kk)?,
                u(op, strides[0])?,
                u(op, strides[1])?,
                u(op, strides[2])?,
                u(op, strides[3])?,
                u(op, place.offsets[0])?,
                u(op, place.offsets[1])?,
                u(op, place.offsets[2])?,
                u32::from(place.accumulate),
            ];
            return job.dispatch(&EXACT_GEMM, &words, &[a, b, c], grid);
        }
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let path = select_gemm_path(self.ctx.has_coop_matrix_f32_8x8(), m, n, kk, max);
        let (kernel, gx, gy) = match path {
            #[cfg(feature = "coop-matrix")]
            GemmPath::Coop => {
                let (gx, gy) = gemm_coop_grid(m, n, max)?;
                let kernel = match kind {
                    Mm::Nt => &GEMM_NT_COOP,
                    Mm::Nn => &GEMM_NN_COOP,
                    Mm::Tn => &GEMM_TN_COOP,
                };
                (kernel, gx, gy)
            }
            #[cfg(not(feature = "coop-matrix"))]
            GemmPath::Coop => unreachable!("coop-matrix feature is disabled"),
            GemmPath::PortableSmall | GemmPath::PortableBig => {
                let big = path == GemmPath::PortableBig;
                let (gx, gy) = gemm_grid(m, n, max)?;
                let kernel = match (kind, big) {
                    (Mm::Nt, false) => &GEMM_NT,
                    (Mm::Nn, false) => &GEMM_NN,
                    (Mm::Tn, false) => &GEMM_TN,
                    (Mm::Nt, true) => &GEMM_NT_BIG,
                    (Mm::Nn, true) => &GEMM_NN_BIG,
                    (Mm::Tn, true) => &GEMM_TN_BIG,
                };
                (kernel, gx, gy)
            }
        };
        let words = [
            u(op, m)?,
            u(op, n)?,
            u(op, kk)?,
            u(op, strides[0])?,
            u(op, strides[1])?,
            u(op, strides[2])?,
            u(op, strides[3])?,
            u(op, place.offsets[0])?,
            u(op, place.offsets[1])?,
            u(op, place.offsets[2])?,
            u32::from(place.accumulate),
        ];
        job.dispatch(kernel, &words, &[a, b, c], (gx, gy, 1))
    }

    /// `out[0] = finish(sum of terms)`, two stages with a fixed chunk.
    /// Mode 0 sums `x0` and divides by `divisor`; mode 1 is the value-residual
    /// lambda gradient and reads `lambda`.
    #[allow(clippy::too_many_arguments)]
    fn sum(
        &self,
        op: Op,
        job: &mut Job<'_>,
        n: usize,
        terms: [&dyn Binding; 3],
        mode: u32,
        divisor: f32,
        lambda: Option<&dyn Binding>,
        out: &dyn Binding,
    ) -> Result<(), OjasError> {
        let groups = n.div_ceil(CHUNK);
        let grid = self.groups(groups)?;
        let partial = job.scratch((groups as u64) * 4)?;
        job.dispatch(
            &SUM_PARTIAL,
            &[u(op, n)?, mode],
            &[terms[0], terms[1], terms[2], &partial],
            grid,
        )?;
        job.dispatch(
            &SUM_FINISH,
            &[u(op, groups)?, mode, divisor.to_bits()],
            &[&partial, lambda.unwrap_or(&partial), out],
            (1, 1, 1),
        )
    }

    /// Column sums of `[rows, cols]`; with `extra` the term is `x0 * (x1 * x2[row])`.
    #[allow(clippy::too_many_arguments)]
    fn col_sum(
        &self,
        op: Op,
        job: &mut Job<'_>,
        src: &dyn Binding,
        extra: Option<(&dyn Binding, &dyn Binding)>,
        rows: usize,
        cols: usize,
        out: &dyn Binding,
    ) -> Result<(), OjasError> {
        // Chunk size depends only on `rows`, never on the adapter's per-axis
        // workgroup cap, so every GPU builds the same reduction tree.
        let per = rows.div_ceil(1024).max(64);
        let chunks = rows.div_ceil(per);
        let col_groups = cols.div_ceil(256);
        let total_groups = col_groups
            .checked_mul(chunks)
            .ok_or_else(|| overflow(op, "column sum grid overflows"))?;
        let grid = self.groups(total_groups)?;
        let partial_len = chunks
            .checked_mul(cols)
            .ok_or_else(|| overflow(op, "column partials overflow"))?;
        let partial = job.scratch((partial_len as u64) * 4)?;
        let (x1, x2, mode) = match extra {
            Some((a, b)) => (a, b, 1u32),
            None => (src, src, 0u32),
        };
        job.dispatch(
            &COL_PARTIAL,
            &[u(op, rows)?, u(op, cols)?, u(op, per)?, mode],
            &[src, x1, x2, &partial],
            grid,
        )?;
        job.dispatch(
            &COL_FINISH,
            &[u(op, chunks)?, u(op, cols)?],
            &[&partial, out],
            self.lanes(cols)?,
        )
    }

    /// Record `dst = permute(src)`, where `src` is contiguous with `shape` and
    /// output axis `a` is input axis `dims[a]`. The caller has validated
    /// `dims` with [`permute_dims`]. Words move as `u32`, so the bits
    /// are unchanged; a non-finite one raises `op`'s fault bit, as any op's
    /// non-finite output does.
    #[allow(clippy::too_many_arguments)]
    fn permute_into(
        &self,
        op: Op,
        job: &mut Job<'_>,
        src: &dyn Binding,
        dst: &dyn Binding,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<(), OjasError> {
        let rank = shape.len();
        let n = product(op, shape)?;
        let grid = self.lanes(n)?;
        let mut strides = vec![1usize; rank];
        for a in (0..rank.saturating_sub(1)).rev() {
            strides[a] = strides[a + 1] * shape[a + 1];
        }
        let mut geom = Vec::with_capacity(2 * rank + 1);
        for &axis in dims {
            geom.push(u(op, shape[axis])?);
        }
        for &axis in dims {
            geom.push(u(op, strides[axis])?);
        }
        // A rank-0 move still needs a non-empty binding.
        if geom.is_empty() {
            geom.push(0);
        }
        let geom = job.upload_u32(&geom)?;
        job.dispatch(
            &PERMUTE_K,
            &[u(op, n)?, u(op, rank)?],
            &[src, &geom, dst],
            grid,
        )
    }

    /// Gradients one multi-tensor norm or scale dispatch binds here.
    fn clip_slots(&self) -> Result<usize, OjasError> {
        Ok(clip_slots(self.ctx.limits().max_storage_buffers_per_shader_stage)? as usize)
    }

    /// The slot table of a multi-tensor norm or scale over tensors of
    /// `sizes` elements: per tensor its count and the index of its first
    /// [`CHUNK`]-value chunk, and the chunk total.
    fn clip_table(&self, op: Op, sizes: &[usize]) -> Result<(Vec<u32>, usize), OjasError> {
        let mut tbl = Vec::with_capacity(NORM_WORDS_PER_PART * sizes.len());
        let mut total = 0usize;
        for &n in sizes {
            tbl.push(u(op, n)?);
            tbl.push(u(op, total)?);
            total = total
                .checked_add(n.div_ceil(CHUNK))
                .ok_or_else(|| overflow(op, "norm chunks overflow"))?;
        }
        u(op, total)?;
        Ok((tbl, total))
    }

    /// Global L2 norm of `parts` (binding, element count) into `status`:
    /// word 0 the norm bits, 1 a non-finite flag, 2 the abs-max bits. One
    /// read of every value: `ceil(len / k)` dispatches of `norm_partial`
    /// (each binding `k` gradients, [`Self::clip_slots`]) give every chunk
    /// its max |g| and its sum of (g / max)^2, and `norm_finish` rescales
    /// the chunks to the global max, so the norm is
    /// `amax * sqrt(sum((x / amax)^2))` and the f32 sum of squares cannot
    /// overflow while the norm itself is finite.
    fn global_norm(
        &self,
        op: Op,
        job: &mut Job<'_>,
        parts: &[(&dyn Binding, usize)],
        status: &wgpu::Buffer,
    ) -> Result<(), OjasError> {
        let k = self.clip_slots()?;
        let module = WgslModule::Clip(k as u32);
        let sizes: Vec<usize> = parts.iter().map(|&(_, n)| n).collect();
        let (tbl, total) = self.clip_table(op, &sizes)?;
        let pairs = total
            .checked_mul(NORM_WORDS_PER_CHUNK)
            .ok_or_else(|| overflow(op, "norm partials overflow"))?;
        self.fits(op, pairs)?;
        let partial = job.scratch((pairs as u64) * 4)?;
        let table = job.upload_u32(&tbl)?;
        job.clear(status);
        let kernel = Kernel {
            module,
            entry: "norm_partial",
            slots: &CLIP_NORM_SLOTS[..3 + k],
        };
        for (g, group) in parts.chunks(k).enumerate() {
            let t0 = g * k;
            let first = tbl[2 * t0 + 1] as usize;
            let end = match tbl.get(2 * (t0 + group.len()) + 1) {
                Some(&next) => next as usize,
                None => total,
            };
            // The gradient slots are read-only, so a short group repeats its
            // first gradient in the unused ones and charges nothing beyond
            // `norm_scratch`.
            let mut bufs: Vec<&dyn Binding> = vec![&partial as &dyn Binding, &table, status];
            for slot in 0..k {
                bufs.push(group.get(slot).unwrap_or(&group[0]).0);
            }
            job.dispatch(
                &kernel,
                &[u(op, t0)?, u(op, group.len())?, u(op, first)?, u(op, end)?],
                &bufs,
                self.groups(end - first)?,
            )?;
        }
        job.dispatch(
            &Kernel {
                module,
                entry: "norm_finish",
                slots: &[W(2), W(4)],
            },
            &[u(op, total)?],
            &[&partial, status],
            (1, 1, 1),
        )
    }

    /// Every buffer of `raws` (element counts `sizes`) times `scale` in
    /// place: `ceil(len / k)` dispatches of `scale_multi`, each binding `k`
    /// buffers read-write ([`Self::clip_slots`]). A non-finite product
    /// raises `op`'s fault.
    fn scale_multi(
        &self,
        op: Op,
        raws: &[wgpu::Buffer],
        sizes: &[usize],
        scale: f32,
    ) -> Result<(), OjasError> {
        let k = self.clip_slots()?;
        let (tbl, chunks) = self.clip_table(op, sizes)?;
        self.groups(chunks)?;
        let mut job = self.job(op);
        let table = job.upload_u32(&tbl)?;
        for (g, group) in raws.chunks(k).enumerate() {
            let t0 = g * k;
            let first = tbl[2 * t0 + 1] as usize;
            let end = match tbl.get(2 * (t0 + group.len()) + 1) {
                Some(&next) => next as usize,
                None => chunks,
            };
            // A short last group gets the module with exactly its count of
            // read-write slots, so no slot is left to fill with a repeat of
            // a gradient (one buffer bound writable twice, which stricter
            // WebGPU implementations refuse) or with an uncharged spare.
            let kernel = Kernel {
                module: WgslModule::Clip(u(op, group.len())?),
                entry: "scale_multi",
                slots: &CLIP_SCALE_SLOTS[..1 + group.len()],
            };
            let mut bufs: Vec<&dyn Binding> = vec![&table as &dyn Binding];
            for b in group {
                bufs.push(b);
            }
            job.dispatch(
                &kernel,
                &[
                    u(op, t0)?,
                    u(op, group.len())?,
                    u(op, first)?,
                    scale.to_bits(),
                    u(op, end)?,
                ],
                &bufs,
                self.groups(end - first)?,
            )?;
        }
        job.commit()
    }

    /// One elementwise `y = s0 * x0 + s1 * x1` over `n` values.
    #[allow(clippy::too_many_arguments)]
    fn lincomb(
        &self,
        op: Op,
        job: &mut Job<'_>,
        n: usize,
        s0: f32,
        x0: &dyn Binding,
        s1: f32,
        x1: &dyn Binding,
        y: &dyn Binding,
    ) -> Result<(), OjasError> {
        job.dispatch(
            &MUON_LINCOMB,
            &[u(op, n)?, s0.to_bits(), s1.to_bits()],
            &[x0, x1, y],
            self.lanes(n)?,
        )
    }

    /// [`Self::lincomb`] under `Ns5Precision::Bf16`:
    /// `y = r(r(s0 x0) + r(s1 x1))`, `r` rounding to bf16.
    #[allow(clippy::too_many_arguments)]
    fn lincomb_bf16(
        &self,
        op: Op,
        job: &mut Job<'_>,
        n: usize,
        s0: f32,
        x0: &dyn Binding,
        s1: f32,
        x1: &dyn Binding,
        y: &dyn Binding,
    ) -> Result<(), OjasError> {
        job.dispatch(
            &MUON_LINCOMB_BF16,
            &[u(op, n)?, s0.to_bits(), s1.to_bits()],
            &[x0, x1, y],
            self.lanes(n)?,
        )
    }

    /// Round the first `n` values of `buf` to bf16 in place.
    fn round_in_place(
        &self,
        op: Op,
        job: &mut Job<'_>,
        n: usize,
        buf: &dyn Binding,
    ) -> Result<(), OjasError> {
        job.dispatch(&MUON_ROUND, &[u(op, n)?], &[buf], self.lanes(n)?)
    }

    /// Raise `op`'s fault bit if any of the first `n` values of `buf` is not
    /// finite. Used for inputs whose values need not reach an output.
    fn check_finite(
        &self,
        op: Op,
        job: &mut Job<'_>,
        buf: &dyn Binding,
        n: usize,
    ) -> Result<(), OjasError> {
        job.dispatch(&CHECK_FINITE, &[u(op, n)?], &[buf], self.lanes(n)?)
    }

    /// Raise `op`'s fault bit if any element of `a` (`F32` or `Bf16`) is not
    /// finite, without allocating F32 widening scratch.
    fn check_finite_operand(&self, op: Op, job: &mut Job<'_>, a: &In<'_>) -> Result<(), OjasError> {
        let bound = self.operand_raw(op, job, a)?;
        if bound.bf16 {
            job.dispatch(
                &CHECK_FINITE_BF16,
                &[u(op, a.elems)?, bound.first],
                &[&bound.view],
                self.lanes(a.elems)?,
            )
        } else {
            self.check_finite(op, job, &bound.view, a.elems)
        }
    }

    /// Raise `op`'s fault bit if any of the first `a.elems` values of `buf` is
    /// not finite, when `a` is `F32`. `Bf16` operands are already scanned by
    /// `WIDEN_BF16` inside [`Self::operand`], so skipping them avoids a
    /// redundant scan.
    fn check_finite_f32(
        &self,
        op: Op,
        job: &mut Job<'_>,
        a: &In<'_>,
        buf: &dyn Binding,
    ) -> Result<(), OjasError> {
        if a.t.dtype() == DType::F32 {
            self.check_finite(op, job, buf, a.elems)?;
        }
        Ok(())
    }

    /// Raise `op`'s fault bit if any of the first `a.elems` values of `buf` is
    /// `NaN` or `+inf`, permitting `-inf` for additive attention bias masking.
    fn check_bias_neg_inf_f32(
        &self,
        op: Op,
        job: &mut Job<'_>,
        a: &In<'_>,
        buf: &dyn Binding,
    ) -> Result<(), OjasError> {
        if a.t.dtype() == DType::F32 {
            job.dispatch(
                &CHECK_BIAS_NEG_INF,
                &[u(op, a.elems)?],
                &[buf],
                self.lanes(a.elems)?,
            )?;
        }
        Ok(())
    }

    /// One elementwise kernel over `ins`, writing `outs` tensors shaped like
    /// `ins[0]`. Word 0 is the element count; `extra` follows. Supports both
    /// Elementwise kernel over `ins` producing `outs` outputs of the same shape.
    fn pointwise(
        &self,
        op: Op,
        kernel: &Kernel,
        ins: &[&In<'_>],
        outs: usize,
        extra: &[u32],
    ) -> Result<Vec<Tensor>, OjasError> {
        let first = ins.first().ok_or_else(|| shape(op, "no operands"))?;
        let n = first.elems;
        let grid = self.lanes(n)?;
        let mut tensors = Vec::with_capacity(outs);
        let mut out_bufs = Vec::with_capacity(outs);
        for _ in 0..outs {
            let (t, b) = self.out(op, first.shape())?;
            tensors.push(t);
            out_bufs.push(b);
        }
        let mut job = self.job(op);
        let mut bound = Vec::with_capacity(ins.len());
        for a in ins {
            bound.push(bind(op, &mut job, a)?);
        }
        let mut words = vec![u(op, n)?];
        words.extend_from_slice(extra);
        let bufs: Vec<&dyn Binding> = bound
            .iter()
            .map(|b| b as &dyn Binding)
            .chain(out_bufs.iter().map(|b| b as &dyn Binding))
            .collect();
        job.dispatch(kernel, &words, &bufs, grid)?;
        job.commit()?;
        Ok(tensors)
    }

    /// Workgroups for `rows` rows of `dim`, [`rms_width`] lanes per row.
    fn rms_grid(&self, rows: usize, dim: usize) -> Result<(u32, u32, u32), OjasError> {
        self.groups(rows.div_ceil(256 / rms_width(dim)))
    }

    /// Placement, device limits and outputs of an `rms_norm_forward` whose
    /// shapes [`rms_norm_forward_dims`] accepted, before recording.
    fn rms_fwd_plan<'t>(
        &self,
        d: RmsDims,
        x: &'t Tensor,
        w: &'t Tensor,
    ) -> Result<RmsFwd<'t>, OjasError> {
        let op = RMS_F;
        if x.dtype() == DType::Bf16 {
            self.refuse_bf16_exact(op.name())?;
        }
        let xv = self.placed(op, x)?;
        let wv = self.placed(op, w)?;
        let RmsDims { rows, dim } = d;
        self.rms_grid(rows, dim)?;
        let (y, yb) = if x.dtype() == DType::Bf16 {
            self.fits(op, product(op, &[rows, dim])?)?;
            self.out_bf16(op, xv.shape())?
        } else {
            self.out(op, xv.shape())?
        };
        Ok(RmsFwd {
            xv,
            wv,
            rows,
            dim,
            y,
            yb,
        })
    }

    fn rms_fwd_record(&self, job: &mut Job<'_>, p: &RmsFwd<'_>, eps: f32) -> Result<(), OjasError> {
        let op = RMS_F;
        if p.xv.t.dtype() == DType::Bf16 {
            let n = product(op, &[p.rows, p.dim])?;
            let (xb, x_off) = bf16_words(op, job, &p.xv)?;
            let (wb, w_off) = bf16_words(op, job, &p.wv)?;
            let y_f32 = job.scratch((n as u64) * 4)?;
            job.dispatch(
                &RMS_FWD_BF16,
                &[
                    u(op, p.rows)?,
                    u(op, p.dim)?,
                    eps.to_bits(),
                    u(op, rms_width(p.dim))?,
                    x_off,
                    w_off,
                ],
                &[&xb, &wb, &y_f32],
                self.rms_grid(p.rows, p.dim)?,
            )?;
            return self.narrow_bf16_checked(op, job, &y_f32, &p.yb, n);
        }
        let xb = bind(op, job, &p.xv)?;
        let wb = bind(op, job, &p.wv)?;
        if self.numerics == Numerics::Exact {
            let grid = self.lanes(p.rows)?;
            return job.dispatch(
                &EXACT_RMS_FWD,
                &[u(op, p.rows)?, u(op, p.dim)?, eps.to_bits()],
                &[&xb, &wb, &p.yb],
                grid,
            );
        }
        job.dispatch(
            &RMS_FWD,
            &[
                u(op, p.rows)?,
                u(op, p.dim)?,
                eps.to_bits(),
                u(op, rms_width(p.dim))?,
            ],
            &[&xb, &wb, &p.yb],
            self.rms_grid(p.rows, p.dim)?,
        )
    }

    /// Placement, device limits and outputs of an `rms_norm_backward` whose
    /// shapes [`rms_norm_backward_dims`] accepted, before recording.
    fn rms_bwd_plan<'t>(
        &self,
        d: RmsDims,
        x: &'t Tensor,
        w: &'t Tensor,
        g: &'t Tensor,
    ) -> Result<RmsBwd<'t>, OjasError> {
        let op = RMS_B;
        if x.dtype() == DType::Bf16 {
            self.refuse_bf16_exact(op.name())?;
        }
        let xv = self.placed(op, x)?;
        let wv = self.placed(op, w)?;
        let gv = self.placed(op, g)?;
        let RmsDims { rows, dim } = d;
        self.rms_grid(rows, dim)?;
        self.fits(op, rows)?;
        let (gx, gxb, gw, gwb) = if x.dtype() == DType::Bf16 {
            self.fits(op, product(op, &[rows, dim])?)?;
            let (gx, gxb) = self.out_bf16(op, xv.shape())?;
            let (gw, gwb) = self.out_bf16(op, wv.shape())?;
            (gx, gxb, gw, gwb)
        } else {
            let (gx, gxb) = self.out(op, xv.shape())?;
            let (gw, gwb) = self.out(op, wv.shape())?;
            (gx, gxb, gw, gwb)
        };
        Ok(RmsBwd {
            xv,
            wv,
            gv,
            rows,
            dim,
            gx,
            gxb,
            gw,
            gwb,
        })
    }

    fn rms_bwd_record(&self, job: &mut Job<'_>, p: &RmsBwd<'_>, eps: f32) -> Result<(), OjasError> {
        let op = RMS_B;
        let rstd = job.scratch((p.rows as u64) * 4)?;
        if p.xv.t.dtype() == DType::Bf16 {
            let n = product(op, &[p.rows, p.dim])?;
            let (xb, x_off) = bf16_words(op, job, &p.xv)?;
            let (wb, w_off) = bf16_words(op, job, &p.wv)?;
            let (gb, gy_off) = bf16_words(op, job, &p.gv)?;
            let gx_f32 = job.scratch((n as u64) * 4)?;
            let gw_f32 = job.scratch((p.dim as u64) * 4)?;
            job.dispatch(
                &RMS_BWD_BF16,
                &[
                    u(op, p.rows)?,
                    u(op, p.dim)?,
                    eps.to_bits(),
                    u(op, rms_width(p.dim))?,
                    x_off,
                    w_off,
                    gy_off,
                ],
                &[&xb, &wb, &gb, &gx_f32, &rstd],
                self.rms_grid(p.rows, p.dim)?,
            )?;
            let per = p.rows.div_ceil(1024).max(64);
            let chunks = p.rows.div_ceil(per);
            let col_groups = p.dim.div_ceil(256);
            let total_groups = col_groups
                .checked_mul(chunks)
                .ok_or_else(|| overflow(op, "column sum grid overflows"))?;
            let grid = self.groups(total_groups)?;
            let partial_len = chunks
                .checked_mul(p.dim)
                .ok_or_else(|| overflow(op, "column partials overflow"))?;
            let partial = job.scratch((partial_len as u64) * 4)?;
            job.dispatch(
                &RMS_COL_PARTIAL_BF16,
                &[u(op, p.rows)?, u(op, p.dim)?, u(op, per)?, gy_off, x_off],
                &[&gb, &xb, &rstd, &partial],
                grid,
            )?;
            job.dispatch(
                &COL_FINISH,
                &[u(op, chunks)?, u(op, p.dim)?],
                &[&partial, &gw_f32],
                self.lanes(p.dim)?,
            )?;
            self.narrow_bf16_checked(op, job, &gx_f32, &p.gxb, n)?;
            return self.narrow_bf16_checked(op, job, &gw_f32, &p.gwb, p.dim);
        }
        let xb = bind(op, job, &p.xv)?;
        let wb = bind(op, job, &p.wv)?;
        let gb = bind(op, job, &p.gv)?;
        if self.numerics == Numerics::Exact {
            let row_grid = self.lanes(p.rows)?;
            let col_grid = self.lanes(p.dim)?;
            job.dispatch(
                &EXACT_RMS_BWD_DX,
                &[u(op, p.rows)?, u(op, p.dim)?, eps.to_bits()],
                &[&xb, &wb, &gb, &p.gxb, &rstd],
                row_grid,
            )?;
            return job.dispatch(
                &EXACT_RMS_BWD_DW,
                &[u(op, p.rows)?, u(op, p.dim)?],
                &[&xb, &rstd, &gb, &p.gwb],
                col_grid,
            );
        }
        job.dispatch(
            &RMS_BWD,
            &[
                u(op, p.rows)?,
                u(op, p.dim)?,
                eps.to_bits(),
                u(op, rms_width(p.dim))?,
            ],
            &[&xb, &wb, &gb, &p.gxb, &rstd],
            self.rms_grid(p.rows, p.dim)?,
        )?;
        self.col_sum(op, job, &gb, Some((&xb, &rstd)), p.rows, p.dim, &p.gwb)
    }

    /// The gated delta rule's operand limits: Dk and Dv at most 256 (the
    /// backward's workgroup arrays), refused in both directions before
    /// anything is recorded so a forward never runs that its backward cannot.
    fn gdn_caps(&self, op: Op, d: &GdnDims) -> Result<(), OjasError> {
        if d.key_dim > GDN_MAX_DIM || d.value_dim > GDN_MAX_DIM {
            return Err(OjasError::Unsupported {
                op: op.name(),
                detail: format!(
                    "wgpu takes key and value dims up to {GDN_MAX_DIM}; got Dk {} Dv {}",
                    d.key_dim, d.value_dim
                ),
            });
        }
        Ok(())
    }

    /// GDN forward selecting [`GdnWgpuKernel::Sequential`] or [`GdnWgpuKernel::Chunked`].
    pub fn chunked_gdn_forward_with(
        &self,
        kernel: GdnWgpuKernel,
        inputs: GdnInputs<'_>,
    ) -> Result<GdnForward, OjasError> {
        let op = GDN_F;
        let d = chunked_gdn_forward_dims(inputs)?;
        let qv = self.placed(op, inputs.q)?;
        let kv = self.placed(op, inputs.k)?;
        let vv = self.placed(op, inputs.v)?;
        let gv = self.placed(op, inputs.g)?;
        let bv = self.placed(op, inputs.beta)?;
        let sv = inputs
            .initial_state
            .map(|s| self.placed(op, s))
            .transpose()?;
        self.gdn_caps(op, &d)?;
        let packed = inputs.cu_seqlens.is_some();
        let segments: Vec<(usize, usize, usize)> = match inputs.cu_seqlens {
            None => vec![(0, d.seq, 0)],
            Some(cu) => {
                let mut out = Vec::with_capacity(cu.len() - 1);
                let mut ck_base = 0usize;
                for w in cu.windows(2) {
                    let s0 = w[0] as usize;
                    let s1 = w[1] as usize;
                    out.push((s0, s1, ck_base));
                    ck_base += (s1 - s0).div_ceil(GDN_CHECKPOINT_TOKENS);
                }
                out
            }
        };
        let bh = product(op, &[d.batch, d.heads])?;
        let rows = d.rows();
        let tok_elems = product(op, &[rows, 2 * d.key_dim + d.value_dim + 2])?;
        let state_per_seg = product(op, &[bh, d.key_dim, d.value_dim])?;
        self.fits(op, tok_elems)?;
        self.fits(op, product(op, &[rows, 4])?)?;
        self.fits(op, state_per_seg)?;
        let ck_stride = d.seq.min(GDN_CHECKPOINT_TOKENS);
        let wy_mat = product(op, &[bh, 4096])?;
        let wy_gb = product(op, &[bh, 256])?;
        let wy_dv = product(op, &[bh, ck_stride, d.value_dim])?;
        if kernel == GdnWgpuKernel::Chunked {
            for elems in [wy_mat, wy_gb, wy_dv] {
                self.fits(op, elems)?;
            }
        }
        let (rows_grid, state_grid, lane_grid, bh_grid) = (
            self.groups(rows)?,
            self.lanes(state_per_seg)?,
            self.lanes(product(op, &[bh, d.value_dim])?)?,
            self.groups(bh)?,
        );
        let scale = sdpa_scale(u(op, d.key_dim)?)?;
        let (out, outb) = self.out(op, inputs.v.shape())?;
        let (fin, finb) = self.out(op, &d.state_shape())?;
        let (ckpt, ckptb) = self.out(op, &d.checkpoint_shape())?;
        let mut job = self.job(op);
        let qb = bind(op, &mut job, &qv)?;
        let kb = bind(op, &mut job, &kv)?;
        let vb = bind(op, &mut job, &vv)?;
        let gb = bind(op, &mut job, &gv)?;
        let betab = bind(op, &mut job, &bv)?;
        let sb_in = match &sv {
            Some(s) => Some(bind(op, &mut job, s)?),
            None => None,
        };
        let tok = job.scratch((tok_elems as u64) * 4)?;
        let rs = job.scratch((rows as u64) * 16)?;
        job.dispatch(
            &GDN_PREP,
            &[u(op, rows)?, u(op, d.key_dim)?, u(op, d.value_dim)?],
            &[&qb, &kb, &vb, &gb, &betab, &tok, &rs],
            rows_grid,
        )?;
        let cur_state_buf = if packed {
            Some(job.scratch((state_per_seg as u64) * 4)?)
        } else {
            None
        };
        let state_buf: &dyn Binding = match &cur_state_buf {
            Some(b) => b,
            None => &finb,
        };
        let (gc_bt, aq, wm, rbuf, dbuf) = if kernel == GdnWgpuKernel::Chunked {
            (
                Some(job.scratch((wy_gb as u64) * 4)?),
                Some(job.scratch((wy_mat as u64) * 4)?),
                Some(job.scratch((wy_mat as u64) * 4)?),
                Some(job.scratch((wy_dv as u64) * 4)?),
                Some(job.scratch((wy_dv as u64) * 4)?),
            )
        } else {
            (None, None, None, None, None)
        };
        let (bh_u, dk_u, dv_u, h_u, t_u, nc_u, cks_u) = (
            u(op, bh)?,
            u(op, d.key_dim)?,
            u(op, d.value_dim)?,
            u(op, d.heads)?,
            u(op, d.seq)?,
            u(op, d.checkpoints)?,
            u(op, ck_stride)?,
        );
        let sb = scale.to_bits();
        let lanes_u = u(op, bh * d.value_dim)?;
        let state_u = u(op, state_per_seg)?;
        for (seg_idx, &(seg_start, seg_end, ck_base)) in segments.iter().enumerate() {
            match &sb_in {
                Some(sb) => {
                    let src_off = u(op, seg_idx * state_per_seg)?;
                    job.dispatch(
                        &GDN_INIT,
                        &[state_u, 1, src_off, 0],
                        &[sb, state_buf],
                        state_grid,
                    )?;
                }
                None => job.dispatch(
                    &GDN_INIT,
                    &[state_u, 0, 0, 0],
                    &[&tok, state_buf],
                    state_grid,
                )?,
            }
            let seg_chunks = (seg_end - seg_start).div_ceil(GDN_CHECKPOINT_TOKENS);
            for local_c in 0..seg_chunks {
                let t0 = seg_start + local_c * GDN_CHECKPOINT_TOKENS;
                let t1 = seg_end.min(t0 + GDN_CHECKPOINT_TOKENS);
                let len = t1 - t0;
                let c = ck_base + local_c;
                let (t0_u, t1_u, len_u, c_u) = (u(op, t0)?, u(op, t1)?, u(op, len)?, u(op, c)?);
                match kernel {
                    GdnWgpuKernel::Sequential => {
                        job.dispatch(
                            &GDN_FWD_STEP,
                            &[lanes_u, dk_u, dv_u, h_u, t_u, t0_u, t1_u, nc_u, sb, 0, c_u],
                            &[&tok, &tok, state_buf, &outb, &ckptb],
                            lane_grid,
                        )?;
                    }
                    GdnWgpuKernel::Chunked => {
                        let (gc_bt, aq, wm, rbuf, dbuf) = (
                            gc_bt.as_ref().unwrap(),
                            aq.as_ref().unwrap(),
                            wm.as_ref().unwrap(),
                            rbuf.as_ref().unwrap(),
                            dbuf.as_ref().unwrap(),
                        );
                        job.dispatch(
                            &GDN_WY_PREP,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, sb],
                            &[&tok, gc_bt, aq, wm],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_FWD_R,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, nc_u, c_u, cks_u],
                            &[&tok, gc_bt, state_buf, rbuf, &ckptb],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_FWD_D,
                            &[bh_u, len_u, dv_u, cks_u],
                            &[wm, rbuf, dbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_FWD_O,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, sb, cks_u],
                            &[&tok, gc_bt, state_buf, aq, dbuf, &outb],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_FWD_S,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, cks_u],
                            &[&tok, gc_bt, dbuf, state_buf],
                            bh_grid,
                        )?;
                        // Predicated sequential fallback for heads with any g > 0 in this chunk.
                        job.dispatch(
                            &GDN_FWD_STEP,
                            &[lanes_u, dk_u, dv_u, h_u, t_u, t0_u, t1_u, nc_u, sb, 1, c_u],
                            &[&tok, gc_bt, state_buf, &outb, &ckptb],
                            lane_grid,
                        )?;
                    }
                }
            }
            if packed {
                let dst_off = u(op, seg_idx * state_per_seg)?;
                job.dispatch(
                    &GDN_INIT,
                    &[state_u, 1, 0, dst_off],
                    &[state_buf, &finb],
                    state_grid,
                )?;
            }
        }
        job.commit()?;
        Ok(GdnForward {
            output: out,
            final_state: fin,
            checkpoints: ckpt,
        })
    }

    /// GDN backward selecting [`GdnWgpuKernel::Sequential`] or [`GdnWgpuKernel::Chunked`].
    pub fn chunked_gdn_backward_with(
        &self,
        kernel: GdnWgpuKernel,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        let op = GDN_B;
        let d = chunked_gdn_backward_dims(inputs, checkpoints, grad_output, grad_final_state)?;
        let qv = self.placed(op, inputs.q)?;
        let kv = self.placed(op, inputs.k)?;
        let vv = self.placed(op, inputs.v)?;
        let gv = self.placed(op, inputs.g)?;
        let bv = self.placed(op, inputs.beta)?;
        let sv = inputs
            .initial_state
            .map(|s| self.placed(op, s))
            .transpose()?;
        let cv = self.placed(op, checkpoints)?;
        let dov = self.placed(op, grad_output)?;
        let dfv = grad_final_state.map(|s| self.placed(op, s)).transpose()?;
        self.gdn_caps(op, &d)?;
        let packed = inputs.cu_seqlens.is_some();
        let segments: Vec<(usize, usize, usize)> = match inputs.cu_seqlens {
            None => vec![(0, d.seq, 0)],
            Some(cu) => {
                let mut out = Vec::with_capacity(cu.len() - 1);
                let mut ck_base = 0usize;
                for w in cu.windows(2) {
                    let s0 = w[0] as usize;
                    let s1 = w[1] as usize;
                    out.push((s0, s1, ck_base));
                    ck_base += (s1 - s0).div_ceil(GDN_CHECKPOINT_TOKENS);
                }
                out
            }
        };
        let bh = product(op, &[d.batch, d.heads])?;
        let rows = d.rows();
        let tok_elems = product(op, &[rows, 2 * d.key_dim + d.value_dim + 2])?;
        let state = product(op, &[bh, d.key_dim, d.value_dim])?;
        let total_state = product(op, &d.state_shape())?;
        let ck_stride = d.seq.min(GDN_CHECKPOINT_TOKENS);
        self.fits(op, tok_elems)?;
        self.fits(op, product(op, &[rows, 4])?)?;
        let ws_per_bh = product(op, &[ck_stride, d.key_dim, d.value_dim])?;
        let ws_elems = product(op, &[bh, ws_per_bh])?;
        let max_ws_bytes = self.ctx.limits().max_storage_buffer_binding_size;
        let ws_per_bh_bytes = (ws_per_bh as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        let ws_heads = bh.min((max_ws_bytes / ws_per_bh_bytes).max(1) as usize);
        let ws_chunk_elems = product(op, &[ws_heads, ws_per_bh])?;
        let wy_mat = product(op, &[bh, 4096])?;
        let wy_gb = product(op, &[bh, 256])?;
        let wy_dv = product(op, &[bh, ck_stride, d.value_dim])?;
        match kernel {
            GdnWgpuKernel::Sequential => self.fits(op, ws_elems)?,
            GdnWgpuKernel::Chunked => {
                for elems in [wy_mat, wy_gb, wy_dv, ws_chunk_elems] {
                    self.fits(op, elems)?;
                }
            }
        }
        let (rows_grid, state_grid, bh_grid, lane_grid, unpack_grid) = (
            self.groups(rows)?,
            self.lanes(state)?,
            self.groups(bh)?,
            self.lanes(product(op, &[bh, d.value_dim])?)?,
            self.lanes(product(op, &[rows, d.value_dim])?)?,
        );
        let scale = sdpa_scale(u(op, d.key_dim)?)?;
        let (dq, dqb) = self.out(op, inputs.q.shape())?;
        let (dk, dkb) = self.out(op, inputs.k.shape())?;
        let (dv, dvb) = self.out(op, inputs.v.shape())?;
        let (dg, dgb) = self.out(op, inputs.g.shape())?;
        let (dbeta, dbetab) = self.out(op, inputs.beta.shape())?;
        let ds0 = match &sv {
            Some(_) => Some(self.out(op, &d.state_shape())?),
            None => None,
        };
        let mut job = self.job(op);
        let qb = bind(op, &mut job, &qv)?;
        let kb = bind(op, &mut job, &kv)?;
        let vb = bind(op, &mut job, &vv)?;
        let gb = bind(op, &mut job, &gv)?;
        let betab = bind(op, &mut job, &bv)?;
        let cb = bind(op, &mut job, &cv)?;
        let dob = bind(op, &mut job, &dov)?;
        let dfb = match &dfv {
            Some(f) => Some(bind(op, &mut job, f)?),
            None => None,
        };
        // The initial state is not read, but a non-finite one is refused as
        // the CPU's operand scan refuses it.
        if let Some(s) = &sv {
            let sb = bind(op, &mut job, s)?;
            self.check_finite(op, &mut job, &sb, total_state)?;
        }
        let tok = job.scratch((tok_elems as u64) * 4)?;
        let dtok = job.scratch((tok_elems as u64) * 4)?;
        let rs = job.scratch((rows as u64) * 16)?;
        let ds_tmp = if packed || ds0.is_none() {
            Some(job.scratch((state as u64) * 4)?)
        } else {
            None
        };
        let ds: &dyn Binding = match (&ds_tmp, &ds0) {
            (Some(t), _) => t,
            (None, Some((_, b))) => b,
            (None, None) => return Err(shape(op, "no state gradient buffer")),
        };
        job.dispatch(
            &GDN_PREP,
            &[u(op, rows)?, u(op, d.key_dim)?, u(op, d.value_dim)?],
            &[&qb, &kb, &vb, &gb, &betab, &tok, &rs],
            rows_grid,
        )?;
        let ws = match kernel {
            GdnWgpuKernel::Sequential => job.scratch((ws_elems as u64) * 4)?,
            GdnWgpuKernel::Chunked => job.scratch((ws_chunk_elems as u64) * 4)?,
        };
        let wy_bufs = if kernel == GdnWgpuKernel::Chunked {
            Some((
                job.scratch((wy_gb as u64) * 4)?,
                job.scratch((wy_gb as u64) * 4)?,
                job.scratch((wy_mat as u64) * 4)?,
                job.scratch((wy_mat as u64) * 4)?,
                job.scratch((wy_mat as u64) * 4)?,
                job.scratch((wy_mat as u64) * 4)?,
                job.scratch((wy_mat as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
                job.scratch((wy_dv as u64) * 4)?,
            ))
        } else {
            None
        };
        let (bh_u, dk_u, dv_u, h_u, t_u, nc_u, cks_u) = (
            u(op, bh)?,
            u(op, d.key_dim)?,
            u(op, d.value_dim)?,
            u(op, d.heads)?,
            u(op, d.seq)?,
            u(op, d.checkpoints)?,
            u(op, ck_stride)?,
        );
        let sb = scale.to_bits();
        let state_u = u(op, state)?;
        let lanes_u = u(op, bh * d.value_dim)?;
        for (seg_idx, &(seg_start, seg_end, ck_base)) in segments.iter().enumerate().rev() {
            match &dfb {
                Some(fb) => {
                    let src_off = u(op, seg_idx * state)?;
                    job.dispatch(&GDN_INIT, &[state_u, 1, src_off, 0], &[fb, ds], state_grid)?;
                }
                None => job.dispatch(&GDN_INIT, &[state_u, 0, 0, 0], &[&tok, ds], state_grid)?,
            }
            let seg_chunks = (seg_end - seg_start).div_ceil(GDN_CHECKPOINT_TOKENS);
            for local_c in (0..seg_chunks).rev() {
                let t0 = seg_start + local_c * GDN_CHECKPOINT_TOKENS;
                let t1 = seg_end.min(t0 + GDN_CHECKPOINT_TOKENS);
                let len = t1 - t0;
                let c = ck_base + local_c;
                let (t0_u, t1_u, len_u, c_u) = (u(op, t0)?, u(op, t1)?, u(op, len)?, u(op, c)?);
                match kernel {
                    GdnWgpuKernel::Sequential => {
                        let words = [
                            lanes_u, dk_u, dv_u, h_u, t_u, t0_u, t1_u, nc_u, c_u, cks_u, 0, 0,
                        ];
                        job.dispatch(&GDN_BWD_STATES, &words, &[&tok, &cb, &tok, &ws], lane_grid)?;
                        job.dispatch(
                            &GDN_BWD_CHUNK,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, t1_u, sb, cks_u, 0, 0],
                            &[&tok, &dob, &ws, &tok, ds, &dtok],
                            bh_grid,
                        )?;
                    }
                    GdnWgpuKernel::Chunked => {
                        let (
                            gc_bt,
                            gterms,
                            aq,
                            wm,
                            dscore,
                            das_sym,
                            gbuf,
                            xbuf,
                            ybuf,
                            rbuf,
                            dbuf,
                            kds,
                            drbuf,
                        ) = wy_bufs.as_ref().unwrap();
                        job.dispatch(
                            &GDN_WY_PREP,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, sb],
                            &[&tok, gc_bt, aq, wm],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_XYR,
                            &[
                                bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, nc_u, c_u, sb, cks_u,
                            ],
                            &[&tok, gc_bt, &cb, xbuf, ybuf, rbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_FWD_D,
                            &[bh_u, len_u, dv_u, cks_u],
                            &[wm, rbuf, dbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DD,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, cks_u],
                            &[&tok, gc_bt, &dob, aq, ds, rbuf, kds],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DR,
                            &[bh_u, len_u, dv_u, cks_u],
                            &[wm, rbuf, drbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_P_O,
                            &[bh_u, dv_u, h_u, t_u, t0_u, len_u, cks_u],
                            &[&dob, dbuf, gc_bt, aq, dscore, gbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_P_R,
                            &[bh_u, dv_u, len_u, cks_u],
                            &[drbuf, dbuf, gc_bt, das_sym, gbuf],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_GTERMS_A,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, cks_u],
                            &[&tok, gc_bt, xbuf, drbuf, gterms, &dtok],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_GTERMS_B,
                            &[bh_u, dv_u, h_u, t_u, t0_u, len_u, cks_u],
                            &[&dob, ybuf, kds, dbuf, gc_bt, gterms],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DQ,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, nc_u, c_u, sb],
                            &[&tok, gc_bt, dscore, &dob, &cb, &dtok],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DK1,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, sb],
                            &[&tok, dscore, das_sym, gc_bt, &dtok],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DK2,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, nc_u, c_u, cks_u],
                            &[gc_bt, dbuf, drbuf, &cb, ds, &dtok, gterms],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_GATES,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u],
                            &[&tok, gc_bt, gbuf, gterms, &dtok],
                            bh_grid,
                        )?;
                        job.dispatch(
                            &GDN_WY_BWD_DS,
                            &[bh_u, dk_u, dv_u, h_u, t_u, t0_u, len_u, sb, cks_u],
                            &[&tok, gc_bt, &dob, drbuf, ds],
                            bh_grid,
                        )?;
                        // Predicated sequential fallback for heads with any g > 0 in this chunk.
                        let mut bh_off = 0usize;
                        while bh_off < bh {
                            let batch = (bh - bh_off).min(ws_heads);
                            let b_lanes = self.lanes(product(op, &[batch, d.value_dim])?)?;
                            let b_groups = self.groups(batch)?;
                            let bh_off_u = u(op, bh_off)?;
                            job.dispatch(
                                &GDN_BWD_STATES,
                                &[
                                    u(op, batch * d.value_dim)?,
                                    dk_u,
                                    dv_u,
                                    h_u,
                                    t_u,
                                    t0_u,
                                    t1_u,
                                    nc_u,
                                    c_u,
                                    cks_u,
                                    1,
                                    bh_off_u,
                                ],
                                &[&tok, &cb, gc_bt, &ws],
                                b_lanes,
                            )?;
                            job.dispatch(
                                &GDN_BWD_CHUNK,
                                &[
                                    u(op, batch)?,
                                    dk_u,
                                    dv_u,
                                    h_u,
                                    t_u,
                                    t0_u,
                                    t1_u,
                                    sb,
                                    cks_u,
                                    1,
                                    bh_off_u,
                                ],
                                &[&tok, &dob, &ws, gc_bt, ds, &dtok],
                                b_groups,
                            )?;
                            bh_off += batch;
                        }
                    }
                }
            }
            if packed {
                if let Some((_, b)) = &ds0 {
                    let dst_off = u(op, seg_idx * state)?;
                    job.dispatch(&GDN_INIT, &[state_u, 1, 0, dst_off], &[ds, b], state_grid)?;
                }
            }
        }
        // The CPU scans the initial-state gradient like its other outputs; with no
        // initial state the gradient is scratch and is not an output.
        if let Some((_, b)) = &ds0 {
            self.check_finite(op, &mut job, b, total_state)?;
        }
        let dims = [u(op, rows)?, u(op, d.key_dim)?, u(op, d.value_dim)?];
        job.dispatch(
            &GDN_L2_BWD,
            &dims,
            &[&tok, &dtok, &rs, &dqb, &dkb],
            rows_grid,
        )?;
        let unpack = [u(op, rows * d.value_dim)?, dims[1], dims[2]];
        job.dispatch(
            &GDN_UNPACK,
            &unpack,
            &[&dtok, &dvb, &dgb, &dbetab],
            unpack_grid,
        )?;
        job.commit()?;
        Ok(GdnGrad {
            q: dq,
            k: dk,
            v: dv,
            g: dg,
            beta: dbeta,
            initial_state: ds0.map(|(t, _)| t),
        })
    }

    /// Partial RoPE in `direction` 0 (forward) or 1 (backward) for a call whose
    /// shapes the op's validator accepted as `d`: one lane per element of
    /// `x` `[B, T, H, D]`, the tables `[T, R]` or `[B, T, R]`.
    fn rope_partial(
        &self,
        op: Op,
        d: PartialRopeDims,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        direction: u32,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, x)?;
        let cv = self.placed(op, cos)?;
        let sv = self.placed(op, sin)?;
        let n = product(op, &[d.rows, d.dim])?;
        if x.dtype() == DType::Bf16 {
            let words = n.div_ceil(2);
            let grid = self.lanes(words)?;
            let (y, yb) = self.out_bf16(op, xv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let cb = bind(op, &mut job, &cv)?;
            let sb = bind(op, &mut job, &sv)?;
            job.dispatch(
                &ROPE_PARTIAL_BF16,
                &[
                    u(op, n)?,
                    u(op, d.dim)?,
                    u(op, d.rotary)?,
                    u(op, d.heads)?,
                    u(op, d.time)?,
                    direction,
                    x_off,
                ],
                &[&xb, &cb, &sb, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        let grid = self.lanes(n)?;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let cb = bind(op, &mut job, &cv)?;
        let sb = bind(op, &mut job, &sv)?;
        job.dispatch(
            &ROPE_PARTIAL,
            &[
                u(op, n)?,
                u(op, d.dim)?,
                u(op, d.rotary)?,
                u(op, d.heads)?,
                u(op, d.time)?,
                direction,
            ],
            &[&xb, &cb, &sb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// RoPE in `direction` 0 (forward) or 1 (backward) for a call whose
    /// shapes the op's validator accepted as `d`. Kernel layout 0 is a table
    /// shaped like `x`; layout 1 is `x` `[B, T, H, D]` with `[T, D]` tables;
    /// layout 2 is `x` `[B, T, H, D]` with `[B, T, D]` tables.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &self,
        op: Op,
        d: RopeDims,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        direction: u32,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, x)?;
        let cv = self.placed(op, cos)?;
        let sv = self.placed(op, sin)?;
        let RopeDims { rows, dim, layout } = d;
        let (layout, heads, time) = match layout {
            RopeLayout::Same => (0u32, 1usize, 1usize),
            RopeLayout::TimeDim { time, heads } => (1, heads, time),
            RopeLayout::BatchTimeDim { time, heads, .. } => (2, heads, time),
        };
        if x.dtype() == DType::Bf16 {
            let n = product(op, &[rows, dim])?;
            let words = n.div_ceil(2);
            let grid = self.lanes(words)?;
            let (y, yb) = self.out_bf16(op, xv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let cb = bind(op, &mut job, &cv)?;
            let sb = bind(op, &mut job, &sv)?;
            job.dispatch(
                &ROPE_HALF_SPLIT_BF16,
                &[
                    u(op, n)?,
                    u(op, dim)?,
                    layout,
                    u(op, heads)?,
                    u(op, time)?,
                    direction,
                    x_off,
                ],
                &[&xb, &cb, &sb, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        let half_lanes = rows
            .checked_mul(dim / 2)
            .ok_or_else(|| overflow(op, "rope lanes overflow"))?;
        let grid = self.lanes(half_lanes)?;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let cb = bind(op, &mut job, &cv)?;
        let sb = bind(op, &mut job, &sv)?;
        job.dispatch(
            &ROPE,
            &[
                u(op, half_lanes)?,
                u(op, dim)?,
                layout,
                u(op, heads)?,
                u(op, time)?,
                direction,
            ],
            &[&xb, &cb, &sb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// The plan of a call whose shapes the op's validator accepted as `d`:
    /// this device's head-dim and shared-memory limits. A window of 0 is
    /// refused; one of at least `T` sees every earlier key and is dropped.
    fn sdpa_plan(&self, op: Op, d: SdpaDims, window: Option<usize>) -> Result<SdpaPlan, OjasError> {
        if window == Some(0) {
            return Err(shape(op, "sdpa window must be at least 1"));
        }
        let dim = d.head_dim;
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| overflow(op, format!("head dim {dim} does not fit in u32")))?;
        let scale = sdpa_scale(dim_u32)?;
        if dim_u32 > ATTENTION_MAX_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim: dim_u32,
                limit: ATTENTION_MAX_HEAD_DIM,
            });
        }
        let shared = self.ctx.limits().max_compute_workgroup_storage_size;
        let bh = product(op, &[d.batch, d.heads])?;
        // `1` when the counts match, including both zero, so this never
        // divides by zero. Any other grouping the validator missed is a
        // shape error here, before a launch.
        let rep = if d.kv_heads == d.heads {
            1
        } else if d.kv_heads == 0 || !d.heads.is_multiple_of(d.kv_heads) {
            return Err(shape(
                op,
                format!("sdpa query heads {} over kv heads {}", d.heads, d.kv_heads),
            ));
        } else {
            d.heads / d.kv_heads
        };
        let tiles = attention_tiles(dim_u32, shared)?;
        Ok(SdpaPlan {
            bh,
            time: d.seq,
            dim,
            rep,
            window: window.filter(|&w| w < d.seq).unwrap_or(0),
            scale,
            tiles,
            fwd_rows: tiles.fwd_rows as usize,
            bwd_rows: tiles.bwd_block as usize,
        })
    }

    /// Causal SDPA forward after its validator: the output and the
    /// `[B, H, T]` row log-sum-exp. Grouped-query heads read their KV head
    /// in place and `Bf16` operands unpack inline, so nothing beyond the two
    /// outputs is allocated.
    fn sdpa_forward(
        &self,
        op: Op,
        d: SdpaDims,
        window: Option<usize>,
        [q, k, v]: [&Tensor; 3],
    ) -> Result<(Tensor, Tensor), OjasError> {
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k)?;
        let vv = self.placed(op, v)?;
        let plan = self.sdpa_plan(op, d, window)?;
        let grid = self.attn_grid(op, plan.bh, plan.time, plan.fwd_rows)?;
        let (y, yb) = self.out(op, qv.shape())?;
        let (lse, lb) = self.out(op, &qv.shape()[..qv.shape().len().saturating_sub(1)])?;
        let mut job = self.job(op);
        let qb = self.operand_raw(op, &mut job, &qv)?;
        let kb = self.operand_raw(op, &mut job, &kv)?;
        let vb = self.operand_raw(op, &mut job, &vv)?;
        let flags = u32::from(qb.bf16) | (u32::from(kb.bf16) << 1) | (u32::from(vb.bf16) << 2);
        if flags != 0 {
            let words = plan.words_bf16(op, flags, [qb.first, kb.first, vb.first, 0])?;
            job.dispatch(
                &attn_kernel(WgslModule::AttentionBf16(plan.tiles), "attn_fwd_bf16"),
                &words,
                &[&qb.view, &kb.view, &vb.view, &yb, &lb],
                grid,
            )?;
        } else {
            job.dispatch(
                &attn_kernel(WgslModule::Attention(plan.tiles), "attn_fwd"),
                &plan.words(op)?,
                &[&qb.view, &kb.view, &vb.view, &yb, &lb],
                grid,
            )?;
        }
        job.commit()?;
        Ok((y, lse))
    }

    /// Causal SDPA backward after its validator, from the forward's output
    /// and log-sum-exp: `[q, k, v, output, lse, grad_output]`. The only
    /// scratch is the `2 * B * H * T` row statistics; grouped-query
    /// gradients are summed onto their KV head inside `attn_bwd_dkv` and
    /// `Bf16` operands unpack inline.
    fn sdpa_backward(
        &self,
        op: Op,
        d: SdpaDims,
        window: Option<usize>,
        [q, k, v, o, lse, grad_output]: [&Tensor; 6],
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k)?;
        let vv = self.placed(op, v)?;
        let ov = self.placed(op, o)?;
        let lv = self.placed(op, lse)?;
        let gv = self.placed(op, grad_output)?;
        let plan = self.sdpa_plan(op, d, window)?;
        let bht = product(op, &[plan.bh, plan.time])?;
        let stats_len = product(op, &[bht, 2])?;
        self.fits(op, stats_len)?;
        let q_grid = self.attn_grid(op, plan.bh, plan.time, plan.bwd_rows)?;
        let kv_grid = self.attn_grid(op, plan.bh / plan.rep, plan.time, plan.bwd_rows)?;
        let (gq, gqb) = self.out(op, qv.shape())?;
        let (gk, gkb) = self.out(op, kv.shape())?;
        let (gvv, gvb) = self.out(op, vv.shape())?;
        let mut job = self.job(op);
        let qb = self.operand_raw(op, &mut job, &qv)?;
        let kb = self.operand_raw(op, &mut job, &kv)?;
        let vb = self.operand_raw(op, &mut job, &vv)?;
        let ob = self.operand_raw(op, &mut job, &ov)?;
        let lb = bind(op, &mut job, &lv)?;
        let gb = self.operand_raw(op, &mut job, &gv)?;
        let stats = job.scratch((stats_len as u64) * 4)?;
        let base_words = plan.words(op)?;
        let dr_flags = u32::from(ob.bf16) | (u32::from(gb.bf16) << 3);
        if dr_flags != 0 {
            let dr_words = plan.words_bf16(op, dr_flags, [ob.first, 0, 0, gb.first])?;
            job.dispatch(
                &attn_kernel(WgslModule::AttentionBf16(plan.tiles), "attn_bwd_dr_bf16"),
                &dr_words,
                &[&ob.view, &gb.view, &lb, &stats],
                self.lanes(bht)?,
            )?;
        } else {
            job.dispatch(
                &attn_kernel(WgslModule::Attention(plan.tiles), "attn_bwd_dr"),
                &base_words,
                &[&ob.view, &gb.view, &lb, &stats],
                self.lanes(bht)?,
            )?;
        }
        let qkvg_flags = u32::from(qb.bf16)
            | (u32::from(kb.bf16) << 1)
            | (u32::from(vb.bf16) << 2)
            | (u32::from(gb.bf16) << 3);
        if qkvg_flags != 0 {
            let words =
                plan.words_bf16(op, qkvg_flags, [qb.first, kb.first, vb.first, gb.first])?;
            let module = WgslModule::AttentionBf16(plan.tiles);
            job.dispatch(
                &attn_kernel(module, "attn_bwd_dq_bf16"),
                &words,
                &[&qb.view, &kb.view, &vb.view, &gb.view, &stats, &gqb],
                q_grid,
            )?;
            job.dispatch(
                &attn_kernel(module, "attn_bwd_dkv_bf16"),
                &words,
                &[&qb.view, &kb.view, &vb.view, &gb.view, &stats, &gkb, &gvb],
                kv_grid,
            )?;
        } else {
            let module = WgslModule::Attention(plan.tiles);
            job.dispatch(
                &attn_kernel(module, "attn_bwd_dq"),
                &base_words,
                &[&qb.view, &kb.view, &vb.view, &gb.view, &stats, &gqb],
                q_grid,
            )?;
            job.dispatch(
                &attn_kernel(module, "attn_bwd_dkv"),
                &base_words,
                &[&qb.view, &kb.view, &vb.view, &gb.view, &stats, &gkb, &gvb],
                kv_grid,
            )?;
        }
        job.commit()?;
        Ok((gq, gk, gvv))
    }

    /// `(ceil(time / rows), batch * heads)` workgroups.
    fn attn_grid(
        &self,
        op: Op,
        bh: usize,
        time: usize,
        rows: usize,
    ) -> Result<(u32, u32, u32), OjasError> {
        let gx = u(op, time.div_ceil(rows))?;
        let gy = u(op, bh)?;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        if gx > max || gy > max {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("attention grid ({gx}, {gy}) exceeds {max} per axis"),
            });
        }
        Ok((gx, gy, 1))
    }

    /// `(ignore word, valid count)` of targets the op's validator accepted
    /// against logits of width `vocab`: each target range-checked on the
    /// upload's host copy, and the global valid count.
    fn ce_targets(
        &self,
        op: Op,
        targets: &In<'_>,
        vocab: usize,
        ignore: Option<u32>,
    ) -> Result<(u32, u32), OjasError> {
        let ids = self.ids(op, targets)?;
        let valid = valid_targets(op, ids, vocab, ignore)?;
        Ok((ignore.unwrap_or(0), valid))
    }

    fn seq_log_prob_targets(
        &self,
        op: Op,
        targets: &In<'_>,
        vocab: usize,
        ignore: Option<u32>,
    ) -> Result<u32, OjasError> {
        let ids = self.ids(op, targets)?;
        for (n, &id) in ids.iter().enumerate() {
            if ignore == Some(id) {
                continue;
            }
            if (id as usize) >= vocab {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!("target {id} at {n} is outside vocab {vocab}"),
                });
            }
        }
        Ok(ignore.unwrap_or(0))
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_quant_wgpu(
        &self,
        op: Op,
        input: &Tensor,
        packed: &Tensor,
        scales: Option<&Tensor>,
        biases: Option<&Tensor>,
        scheme: ojas_core::QuantScheme,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, OjasError> {
        let dims = ojas_core::shapes::linear_quant_forward_dims(
            input, packed, scales, biases, scheme, rows, cols,
        )?;
        let iv = self.placed(op, input)?;
        let pv = self.placed(op, packed)?;
        let sv = match scales {
            Some(s) => Some(self.placed(op, s)?),
            None => None,
        };
        let bv = match biases {
            Some(b) => Some(self.placed(op, b)?),
            None => None,
        };
        let m = dims.linear.rows;
        let total = product(op, &[m, dims.rows])?;
        let (out, raw) = self.out(op, &dims.linear.out_shape)?;
        let (scheme_tag, bits, gs) = match scheme {
            ojas_core::QuantScheme::Affine(spec) => {
                (0u32, spec.bits().bits(), u(op, spec.group_size())?)
            }
            ojas_core::QuantScheme::GgufQ4K => (1u32, 4u32, 32u32),
            ojas_core::QuantScheme::GgufQ6K => (2u32, 6u32, 16u32),
            ojas_core::QuantScheme::Int8PerChannel => (3u32, 8u32, 1u32),
        };
        let in_bf16 = u32::from(input.dtype() == DType::Bf16);
        let words = [
            u(op, m)?,
            u(op, dims.rows)?,
            u(op, dims.cols)?,
            u(op, dims.words_per_row)?,
            scheme_tag,
            bits,
            gs,
            in_bf16,
        ];
        let mut job = self.job(op);
        let ib = bind_any(op, &mut job, &iv)?;
        let pb = bind(op, &mut job, &pv)?;
        let sb = match sv.as_ref() {
            Some(v) => Some(bind_any(op, &mut job, v)?),
            None => None,
        };
        let bb = match bv.as_ref() {
            Some(v) => Some(bind_any(op, &mut job, v)?),
            None => None,
        };
        let sb_ref = sb.as_ref().unwrap_or(&pb);
        let bb_ref = bb.as_ref().unwrap_or(&pb);
        job.dispatch(
            &LINEAR_QUANT_K,
            &words,
            &[&ib, &pb, sb_ref, bb_ref, &raw],
            self.lanes(total)?,
        )?;
        job.commit()?;
        Ok(out)
    }
}

/// Every token id below `vocab`, on the upload's host copy.
fn check_ids(op: Op, ids: &[u32], vocab: usize) -> Result<(), OjasError> {
    for (n, &id) in ids.iter().enumerate() {
        if (id as usize) >= vocab {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("token id {id} at {n} is outside vocab {vocab}"),
            });
        }
    }
    Ok(())
}

/// The most budget bytes (`job.scratch` and `job.upload_u32`) one optimizer
/// step on a `[rows, cols]` parameter charges, with `n = rows * cols`,
/// `b = 4n` and `r = min(rows, cols)`. Both steps may first copy a gradient
/// view that sits at a byte offset (`bind`, `b`). Then:
/// - AdamW: a 16-byte status word, nothing else (`adam_check` decides,
///   `adam_apply` writes in place): `16`.
/// - Muon: its local fault word ([`HOLD_SLOT_BYTES`]: four mask words, the
///   first-op word and three spare) and a 16-byte norm word; six `b`-byte
///   planes (momentum buffer, update, X, X', BX, new parameter); three
///   `r × r` f32 matrices; the global norm over one tensor
///   ([`norm_scratch`]: 8 bytes per [`CHUNK`] values and an 8-byte slot
///   table); and for a tall matrix (`rows > cols`) two
///   `b`-byte transposes, each with a 16-byte geometry upload:
///   `48 + 6b + 12 r² + 8 ceil(n / CHUNK) + 8 [+ 2b + 32]`.
///
/// `adamw_step` and `muon_ns5_step` reserve exactly these pieces; the test
/// `reported_optimizer_scratch_bounds_the_measured_peak` compares them.
fn optimizer_scratch(kind: OptimizerKind, rows: usize, cols: usize) -> Result<u64, OjasError> {
    let overflow = || OjasError::OutOfRange {
        op: "optimizer_scratch_bytes",
        detail: format!("[{rows}, {cols}] scratch overflows u64"),
    };
    let n = (rows as u64)
        .checked_mul(cols as u64)
        .ok_or_else(overflow)?;
    let b = n.checked_mul(4).ok_or_else(overflow)?;
    let sum = |terms: &[Option<u64>]| {
        terms
            .iter()
            .try_fold(0u64, |acc, t| acc.checked_add((*t)?))
            .ok_or_else(overflow)
    };
    match kind {
        OptimizerKind::AdamW
        | OptimizerKind::Adam
        | OptimizerKind::RMSprop
        | OptimizerKind::Adagrad => sum(&[Some(b), Some(16)]),
        OptimizerKind::MuonNs5 => {
            let r = rows.min(cols) as u64;
            let norm = norm_scratch(1, n.div_ceil(CHUNK as u64));
            let tall = if rows > cols {
                b.checked_mul(2).and_then(|t| t.checked_add(32))
            } else {
                Some(0)
            };
            sum(&[
                Some(b),
                HOLD_SLOT_BYTES.checked_add(16),
                b.checked_mul(6),
                r.checked_mul(r).and_then(|rr| rr.checked_mul(12)),
                norm,
                tall,
            ])
        }
    }
}

/// Trait `op` methods supported by [`WgpuBackend`]: every op except `rms_qkv_norm_forward`,
/// and the ops not yet ported to wgpu (which keep the refusing trait default). Includes the
/// working trait defaults
/// (`lend_host`, `scan_f32_grads`, `upload_from`, `causal_sdpa_backward_recompute`,
/// `linear_accumulate`, `adamw_step_scaled`,
/// `linear_q_backward_input`, `autocast_region`, and `adam_step_batch` and
/// `rmsprop_step_batch`, whose defaults run the native `adam_step` and
/// `rmsprop_step` once per entry).
pub const WGPU_SUPPORTED_OPS: &[&str] = &[
    "upload",
    "download",
    "lend_host",
    "scan_f32_grads",
    "upload_from",
    "permute",
    "embedding_forward",
    "embedding_backward",
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "rms_norm_forward",
    "rms_norm_backward",
    "rope_half_split_forward",
    "rope_half_split_backward",
    "rms_qk_norm_forward",
    "rms_qk_norm_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "causal_sdpa_backward_recompute",
    "attention_forward",
    "attention_forward_saving",
    "attention_backward",
    "per_head_sigmoid_gate_forward",
    "per_head_sigmoid_gate_backward",
    "per_head_sigmoid_gate_forward_saving",
    "per_head_sigmoid_gate_backward_saved",
    "value_residual_blend_forward",
    "value_residual_blend_backward",
    "chunked_gdn_forward",
    "chunked_gdn_backward",
    "causal_conv1d_silu_forward",
    "causal_conv1d_silu_backward",
    "causal_conv1d_silu_packed_forward",
    "causal_conv1d_silu_packed_backward",
    "gated_rms_norm_forward",
    "gated_rms_norm_backward",
    "rope_partial_forward",
    "rope_partial_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "gdn_log_decay_forward",
    "gdn_log_decay_backward",
    "conv2d_forward",
    "conv_transpose2d_forward",
    "max_pool2d_forward",
    "conv2d_backward",
    "conv_transpose2d_backward",
    "max_pool2d_backward",
    "avg_pool2d_forward",
    "avg_pool2d_backward",
    "batch_norm_forward",
    "batch_norm_backward",
    "interpolate_bilinear_forward",
    "interpolate_bilinear_backward",
    "rope_interleaved_forward",
    "rope_interleaved_backward",
    "silu_forward",
    "silu_backward",
    "swiglu_forward",
    "swiglu_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "layer_norm_forward",
    "layer_norm_backward",
    "channel_layer_norm_forward",
    "channel_layer_norm_backward",
    "group_norm_forward",
    "group_norm_backward",
    "gelu_erf_forward",
    "gelu_erf_backward",
    "gelu_tanh_forward",
    "gelu_tanh_backward",
    "relu_forward",
    "relu_backward",
    "tanh_forward",
    "tanh_backward",
    "reduce_sum",
    "reduce_sum_backward",
    "reduce_mean",
    "reduce_mean_backward",
    "concat",
    "slice",
    "slice_backward",
    "fill",
    "linear_bias_forward",
    "linear_bias_backward",
    "broadcast_add_forward",
    "broadcast_add_backward",
    "broadcast_mul_forward",
    "broadcast_mul_backward",
    "scale_forward",
    "softmax_forward",
    "softmax_backward",
    "log_softmax_forward",
    "log_softmax_backward",
    "seq_mean_forward",
    "seq_mean_backward",
    "l2_normalize_forward",
    "l2_normalize_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "mse_loss_forward",
    "mse_loss_backward",
    "l1_loss_forward",
    "l1_loss_backward",
    "huber_loss_forward",
    "huber_loss_backward",
    "log_sigmoid_forward",
    "log_sigmoid_backward",
    "bce_loss_forward",
    "bce_loss_backward",
    "bce_loss_with_opts_forward",
    "bce_loss_with_opts_backward",
    "bce_with_logits_forward",
    "bce_with_logits_backward",
    "bce_with_logits_with_opts_forward",
    "bce_with_logits_with_opts_backward",
    "kl_div_forward",
    "kl_div_backward",
    "nll_loss_forward",
    "nll_loss_backward",
    "sub_forward",
    "sub_backward",
    "div_forward",
    "div_backward",
    "pow_forward",
    "pow_backward",
    "sqrt_forward",
    "sqrt_backward",
    "exp_forward",
    "exp_backward",
    "log_forward",
    "log_backward",
    "dropout_forward",
    "dropout_backward",
    "clip_grad_norm",
    "adamw_step",
    "adamw_step_batch",
    "adam_step_batch",
    "rmsprop_step_batch",
    "check_grads_finite",
    "muon_ns5_step",
    "sgd_step",
    "adam_step",
    "rmsprop_step",
    "sync",
    "accumulate_grad",
    "linear_accumulate",
    "scale_grad",
    "adamw_step_scaled",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "cached_attention_masked_forward",
    "kv_cache_write",
    "paged_kv_write",
    "paged_kv_attention_forward",
    "paged_kv_cache_write",
    "paged_kv_copy_blocks",
    "paged_attention_forward",
    "dequant_affine_bf16",
    "dequant_fp8_bf16",
    "linear_q_forward",
    "linear_q_backward_input",
    "linear_quant_forward",
    "argmax_rows",
    "topk_rows",
    "cast_bf16",
    "to_bf16",
    "to_f32",
    "autocast_region",
    "execute_ir",
    "softplus_forward",
    "softplus_backward",
    "sequence_log_probs_forward",
    "sequence_log_probs_backward",
];

/// Ops on [`WgpuBackend`] that execute fixed-order, non-FMA kernels (or
/// bit-exact transfers) under [`Numerics::Exact`].
pub const WGPU_EXACT_OPS: &[&str] = &[
    "upload",
    "upload_from",
    "download",
    "lend_host",
    "scan_f32_grads",
    "sync",
    "cast_bf16",
    "to_bf16",
    "to_f32",
    "autocast_region",
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "linear_bias_forward",
    "linear_accumulate",
    "rms_norm_forward",
    "rms_norm_backward",
    "softmax_forward",
    "softmax_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "silu_forward",
    "silu_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "relu_forward",
    "relu_backward",
    "scale_forward",
    "fill",
    "accumulate_grad",
    "scale_grad",
    "adamw_step",
    "adamw_step_scaled",
];

impl WgpuBackend {
    /// Static capability descriptor for [`WgpuBackend`] under [`Numerics::Fast`].
    pub const CAPABILITIES: BackendCapabilities = Self::capabilities_for(Numerics::Fast);

    /// Capability descriptor for a [`WgpuBackend`] configured with `numerics`.
    ///
    /// Under [`Numerics::Exact`], every op in [`WGPU_EXACT_OPS`] runs a
    /// fixed-order, non-FMA WGSL kernel (or bit-exact transfer), and every
    /// other op fails closed with [`OjasError::Unsupported`].
    pub const fn capabilities_for(numerics: Numerics) -> BackendCapabilities {
        BackendCapabilities {
            supported_ops: WGPU_SUPPORTED_OPS,
            exact_ops: match numerics {
                Numerics::Exact => WGPU_EXACT_OPS,
                Numerics::Fast => &[],
            },
            supported_dtypes: &[DType::F32, DType::Bf16, DType::F16, DType::U32],
            subnormals: ojas_core::SubnormalMode::FlushToZero,
        }
    }
}

impl BackendCore for WgpuBackend {
    fn id(&self) -> BackendId {
        BackendId::Wgpu
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        self.numerics
    }

    fn capabilities(&self) -> BackendCapabilities {
        Self::capabilities_for(self.numerics)
    }

    fn execute_ir(
        &self,
        op: &'static str,
        graph: &ojas_core::IrGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, OjasError> {
        self.require_exact("execute_ir")?;
        self.execute_ir_with_op(EXECUTE_IR, op, graph, inputs)
    }

    /// For GEMM (`linear_forward`, `linear_backward`, `linear_cross_entropy_mean`),
    /// SDPA (`sdpa_forward`, `sdpa_backward`), and Transformer kernels (RMSNorm,
    /// gated RMSNorm, LayerNorm, RoPE, SwiGLU, SiLU, embeddings), `Bf16` operands
    /// are bound directly as packed `u32` words and unpacked inline inside the
    /// shader with F32 internal compute and IEEE RNE rounding on BF16 store.
    fn bf16_operands(&self) -> bool {
        true
    }

    /// On the device, under its own op: `narrow_bf16` rounds and packs two
    /// values a word. A NaN is a value here (the rule of
    /// [`ojas_core::f32_to_bf16`]), so this never raises. A host tensor is
    /// [`OjasError::Placement`].
    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let op = TO_BF16;
        match tensor.dtype() {
            DType::Bf16 => return Ok(tensor.clone()),
            DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::F32,
                    got,
                })
            }
        }
        let a = self.placed(op, tensor)?;
        if a.elems == 0 || tensor.shape().contains(&0) {
            return Err(shape(op, "empty tensor"));
        }
        let words = a.elems.div_ceil(2);
        let bytes = (words as u64) * 4;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let charge = self.budget.try_reserve(bytes)?;
        let wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?;
        let raw = wb.raw()?.clone();
        let out = Tensor::from_device_reserved(Arc::new(wb), tensor.shape(), DType::Bf16, charge)?;
        let mut job = self.job(op);
        let src = bind(op, &mut job, &a)?;
        job.dispatch(
            &NARROW_BF16,
            &[u(op, a.elems)?],
            &[&src, &raw],
            self.lanes(words)?,
        )?;
        job.commit()?;
        Ok(out)
    }

    /// On the device, under its own op: `widen_bf16`, exact, with no fault
    /// on a NaN or an infinity. A host tensor is [`OjasError::Placement`].
    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let op = TO_F32;
        let widen_kernel = match tensor.dtype() {
            DType::F32 => return Ok(tensor.clone()),
            DType::Bf16 => &WIDEN_BF16,
            DType::F16 => &WIDEN_F16,
            got => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::Bf16,
                    got,
                })
            }
        };
        let a = self.placed(op, tensor)?;
        if a.elems == 0 || tensor.shape().contains(&0) {
            return Err(shape(op, "empty tensor"));
        }
        let (y, yb) = self.out(op, tensor.shape())?;
        let mut job = self.job(op);
        let (src, first) = bf16_words(op, &mut job, &a)?;
        job.dispatch(
            widen_kernel,
            &[u(op, a.elems)?, first, 0],
            &[&src, &yb],
            self.lanes(a.elems)?,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// Submit everything recorded, wait for it, and report a deferred fault
    /// as [`OjasError::NonFinite`] or a wgpu error (a lost device included)
    /// as [`OjasError::Backend`]. The only `sync`: an inherent twin would
    /// leave `Arc<WgpuBackend>` and generic callers on the trait default.
    fn sync(&self) -> Result<(), OjasError> {
        let seen = self.ctx.sync_observed()?;
        self.fault_error(seen)
    }

    /// Host -> device copy. A tensor already on this context is a clone;
    /// another device's or context's tensor is [`OjasError::Placement`].
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "WgpuBackend::upload";
        if let Some(dev) = tensor.device_buffer() {
            let ours = dev
                .as_any()
                .downcast_ref::<WgpuBuffer>()
                .is_some_and(|b| self.ctx.same(b.context()));
            if ours {
                return Ok(tensor.clone());
            }
            return Err(OjasError::Placement {
                op: OP,
                expected: Some(BackendId::Wgpu),
                found: Some(dev.backend()),
            });
        }
        if !tensor.is_contiguous()? {
            return Err(OjasError::Shape {
                op: OP,
                detail: "non-contiguous view is not supported".to_string(),
            });
        }
        if tensor.num_elements()? == 0 || tensor.shape().contains(&0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: "empty tensor".to_string(),
            });
        }
        // Contiguous and non-empty (checked above), so the window is the
        // element count times the dtype size and fits the host storage.
        let len = tensor.num_elements()? * tensor.dtype().size();
        let padded = (len as u64).div_ceil(4) * 4;
        self.ctx.check_bytes(padded, &self.budget)?;
        let charge = self.budget.try_reserve(padded)?;
        let shadow: Option<Arc<[u32]>> = if tensor.dtype() == DType::U32 {
            Some(tensor.u32_slice()?.into())
        } else {
            None
        };
        let wb = self
            .ctx
            .upload_tensor(tensor, shadow)
            .map_err(|e| self.refused(e, padded))?;
        Tensor::from_device_reserved(Arc::new(wb), tensor.shape(), tensor.dtype(), charge)
    }

    /// The checked readback (`Tensor::to_host` is the raw one). A fault
    /// deferred by any earlier op is reported here.
    /// A tensor of any wgpu context, in any layout (a view included), is read
    /// through [`Tensor::to_host_via`] on the context that owns its buffer,
    /// so the fault mask that read observed comes back to this caller and is
    /// reported by it, whichever thread raised the fault and whichever
    /// backend asked. The pair deferred on this backend's context is taken
    /// with it. A host tensor, or a buffer of another backend, goes through
    /// `Tensor::to_host` and its owner's boundary. The readback is counted in
    /// `Budget::device_readbacks` by `ojas-core`, once.
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let Some(buf) = tensor
            .device_buffer()
            .and_then(|d| d.as_any().downcast_ref::<WgpuBuffer>())
        else {
            let host = tensor.to_host(&self.budget)?;
            if tensor.device().is_some() {
                self.faults()?;
            }
            return Ok(host);
        };
        let owner = buf.owner();
        let raw = buf.raw()?;
        let mut seen = (FaultMask::ZERO, 0u32);
        let read = tensor.to_host_via(&self.budget, |offset, len| {
            let (bytes, bits, first) = owner.read_observing(raw, offset as u64, len as u64)?;
            seen.0 |= bits;
            if seen.1 == 0 {
                seen.1 = first;
            }
            Ok(bytes)
        });
        match read {
            Ok(host) => {
                self.fault_error(seen)?;
                Ok(host)
            }
            Err(err) => {
                // An `Err` carries no mask: what earlier pieces saw is deferred.
                if seen != (FaultMask::ZERO, 0) {
                    owner.defer_faults(seen.0, seen.1);
                }
                Err(err)
            }
        }
    }

    /// Device round under its own fault bit (`CAST`, in the high mask
    /// word). `round_bf16` never raises: a NaN stays a value, as the CPU's
    /// cast keeps it. A host tensor is [`OjasError::Placement`].
    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_bf16";
        let placement = |found| OjasError::Placement {
            op: OP,
            expected: Some(BackendId::Wgpu),
            found,
        };
        let dev = tensor.device_buffer().ok_or_else(|| placement(None))?;
        let buf = dev
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| placement(Some(dev.backend())))?;
        if !self.ctx.same(buf.context()) {
            return Err(placement(Some(BackendId::Wgpu)));
        }
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        if !tensor.is_contiguous()? {
            return Err(OjasError::Shape {
                op: OP,
                detail: "non-contiguous view is not supported".to_string(),
            });
        }
        let elems = tensor.num_elements()?;
        if elems == 0 || tensor.shape().contains(&0) {
            return Err(OjasError::Shape {
                op: OP,
                detail: "empty tensor".to_string(),
            });
        }
        let n = u32::try_from(elems).map_err(|_| OjasError::OutOfRange {
            op: OP,
            detail: format!("{elems} does not fit in u32"),
        })?;
        let bytes = (elems as u64)
            .checked_mul(4)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "byte length overflows".to_string(),
            })?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let charge = self.budget.try_reserve(bytes)?;
        let wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?;
        let raw_out = wb.raw()?.clone();
        let out = Tensor::from_device_reserved(Arc::new(wb), tensor.shape(), DType::F32, charge)?;
        let mut job = self.job(CAST);
        let off = tensor.byte_offset();
        if !off.is_multiple_of(4) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("byte_offset {off} is not 4-byte aligned"),
            });
        }
        let src = view_at(&mut job, buf.raw()?, off as u64, elems)?;
        let groups = elems.div_ceil(256);
        let (gx, gy) = fold_grid(
            groups as u64,
            self.ctx.limits().max_compute_workgroups_per_dimension,
        )
        .map_err(|err| match err {
            OjasError::OutOfRange { detail, .. } => OjasError::OutOfRange { op: OP, detail },
            other => other,
        })?;
        job.dispatch(&ROUND_BF16, &[n], &[&src, &raw_out], (gx, gy, 1))
            .map_err(|err| match err {
                OjasError::OutOfRange { detail, .. } => OjasError::OutOfRange { op: OP, detail },
                other => other,
            })?;
        job.commit()?;
        Ok(out)
    }

    fn optimizer_scratch_bytes(
        &self,
        kind: OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        optimizer_scratch(kind, rows, cols).map(Some)
    }
}

impl BackendFloat for WgpuBackend {
    /// Device to device, bit-exact. F32 only: a U32 tensor's host copy of its
    /// ids could not follow the move without a readback. A non-finite input
    /// is moved unchanged and reported as [`OjasError::NonFinite`] naming
    /// `permute` at the next sync point (the module docs' contract).
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.require_exact("permute")?;
        let op = PERMUTE;
        // dtype, zero axis and axes, before placement or contiguity (D17).
        let out_shape = permute_dims(input, dims)?;
        let x = self.placed(op, input)?;
        if input.dtype() == DType::Bf16 {
            let rank = x.shape().len();
            let n = product(op, x.shape())?;
            let grid = self.lanes(n.div_ceil(2))?;
            let mut strides = vec![1usize; rank];
            for a in (0..rank.saturating_sub(1)).rev() {
                strides[a] = strides[a + 1] * x.shape()[a + 1];
            }
            let mut geom = Vec::with_capacity(2 * rank + 1);
            for &axis in dims {
                geom.push(u(op, x.shape()[axis])?);
            }
            for &axis in dims {
                geom.push(u(op, strides[axis])?);
            }
            if geom.is_empty() {
                geom.push(0);
            }
            let (y, yb) = self.out_bf16(op, &out_shape)?;
            let mut job = self.job(op);
            let (xb, src_off) = bf16_words(op, &mut job, &x)?;
            let geom = job.upload_u32(&geom)?;
            job.dispatch(
                &PERMUTE_BF16_K,
                &[u(op, n)?, u(op, rank)?, src_off],
                &[&xb, &geom, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &x)?;
        self.permute_into(op, &mut job, &xb, &yb, x.shape(), dims)?;
        job.commit()?;
        Ok(y)
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SILU_F;
        silu_forward_dims(input)?;
        if input.dtype() == DType::Bf16 && input.is_contiguous()? {
            self.refuse_bf16_exact(op.name())?;
            let x = self.placed(op, input)?;
            let n = x.elems;
            let grid = self.lanes(n.div_ceil(2))?;
            let (y, yb) = self.out_bf16(op, x.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &x)?;
            job.dispatch(&SILU_FWD_BF16, &[u(op, n)?, x_off], &[&xb, &yb], grid)?;
            job.commit()?;
            return Ok(y);
        }
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.placed(op, input)?;
            let kernel = if self.numerics == Numerics::Exact {
                &EXACT_SILU_FWD
            } else {
                &SILU_FWD
            };
            let mut out = self.pointwise(op, kernel, &[&x], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, math_ops::UNARY_SILU, 0)
        }
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let op = SILU_B;
        silu_backward_dims(input, grad_output)?;
        if input.dtype() == DType::Bf16 {
            self.refuse_bf16_exact(op.name())?;
            let x = self.placed(op, input)?;
            let gy = self.placed(op, grad_output)?;
            let n = x.elems;
            let grid = self.lanes(n.div_ceil(2))?;
            let (gx, gxb) = self.out_bf16(op, x.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &x)?;
            let (gb, gy_off) = bf16_words(op, &mut job, &gy)?;
            job.dispatch(
                &SILU_BWD_BF16,
                &[u(op, n)?, x_off, gy_off],
                &[&xb, &gb, &gxb],
                grid,
            )?;
            job.commit()?;
            return Ok(gx);
        }
        let x = self.placed(op, input)?;
        let gy = self.placed(op, grad_output)?;
        let kernel = if self.numerics == Numerics::Exact {
            &EXACT_SILU_BWD
        } else {
            &SILU_BWD
        };
        let mut out = self.pointwise(op, kernel, &[&x, &gy], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SIGMOID_F;
        sigmoid_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.placed(op, input)?;
            let kernel = if self.numerics == Numerics::Exact {
                &EXACT_SIGMOID_FWD
            } else {
                &SIGMOID_FWD
            };
            let mut out = self.pointwise(op, kernel, &[&x], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(op, &dims, input, math_ops::UNARY_SIGMOID, 0)
        }
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let op = SIGMOID_B;
        sigmoid_backward_dims(input, grad_output)?;
        let x = self.placed(op, input)?;
        let gy = self.placed(op, grad_output)?;
        let kernel = if self.numerics == Numerics::Exact {
            &EXACT_SIGMOID_BWD
        } else {
            &SIGMOID_BWD
        };
        let mut out = self.pointwise(op, kernel, &[&x, &gy], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let op = MUL_F;
        let dims = mul_forward_dims(a, b)?;
        refuse_bf16_pointwise(op.name(), &[a, b])?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let mut out = self.pointwise(op, &MUL_FWD, &[&av, &bv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            self.strided_binary_impl(op, &dims, a, b, math_ops::BIN_MUL)
        }
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = MUL_B;
        let dims = mul_backward_dims(a, b, grad_output)?;
        refuse_bf16_pointwise(op.name(), &[a, b, grad_output])?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let av = self.placed(op, a)?;
            let bv = self.placed(op, b)?;
            let gy = self.placed(op, grad_output)?;
            let mut out = self.pointwise(op, &MUL_BWD, &[&av, &bv, &gy], 2, &[])?;
            let gb = out.pop().ok_or_else(|| shape(op, "no output"))?;
            let ga = out.pop().ok_or_else(|| shape(op, "no output"))?;
            Ok((ga, gb))
        } else {
            self.broadcast_mul_backward_impl(a, b, grad_output)
        }
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        let op = ADD_F;
        let dims = residual_add_forward_dims(x, y)?;
        refuse_bf16_pointwise(op.name(), &[x, y])?;
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
        {
            let xv = self.placed(op, x)?;
            let yv = self.placed(op, y)?;
            let mut out = self.pointwise(op, &ADD_FWD, &[&xv, &yv], 1, &[])?;
            out.pop().ok_or_else(|| shape(op, "no output"))
        } else {
            self.strided_binary_impl(op, &dims, x, y, math_ops::BIN_ADD)
        }
    }

    /// Two fresh copies of `grad_output`, so each can be clipped in place,
    /// written by one kernel that also scans `x` and `y` for non-finite
    /// values, as the CPU does.
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = ADD_B;
        let dims = residual_add_backward_dims(x, y, grad_output)?;
        refuse_bf16_pointwise(op.name(), &[x, y, grad_output])?;
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
            && grad_output.is_contiguous()?
        {
            let xv = self.placed(op, x)?;
            let yv = self.placed(op, y)?;
            let gy = self.placed(op, grad_output)?;
            let mut out = self.pointwise(op, &ADD_BWD, &[&xv, &yv, &gy], 2, &[])?;
            let gyy = out.pop().ok_or_else(|| shape(op, "no output"))?;
            let gx = out.pop().ok_or_else(|| shape(op, "no output"))?;
            Ok((gx, gyy))
        } else {
            self.broadcast_add_backward_impl(x, y, grad_output)
        }
    }
    fn relu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.relu_forward_impl(input)
    }

    fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.relu_backward_impl(input, grad_output)
    }

    fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("tanh_forward")?;
        self.tanh_forward_impl(input)
    }

    fn tanh_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("tanh_backward")?;
        self.tanh_backward_impl(output, grad_output)
    }

    fn gelu_erf_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("gelu_erf_forward")?;
        self.gelu_erf_forward_impl(input)
    }

    fn gelu_erf_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("gelu_erf_backward")?;
        self.gelu_erf_backward_impl(input, grad_output)
    }

    fn gelu_tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("gelu_tanh_forward")?;
        self.gelu_tanh_forward_impl(input)
    }

    fn gelu_tanh_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("gelu_tanh_backward")?;
        self.gelu_tanh_backward_impl(input, grad_output)
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        self.scale_forward_impl(input, scale)
    }

    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        self.fill_impl(shape, dtype, value)
    }

    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("broadcast_add_forward")?;
        self.broadcast_add_forward_impl(a, b)
    }

    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("broadcast_add_backward")?;
        self.broadcast_add_backward_impl(a, b, grad_output)
    }

    fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("broadcast_mul_forward")?;
        self.broadcast_mul_forward_impl(a, b)
    }

    fn broadcast_mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("broadcast_mul_backward")?;
        self.broadcast_mul_backward_impl(a, b, grad_output)
    }

    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.require_exact("concat")?;
        self.concat_impl(inputs, axis)
    }

    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("slice")?;
        self.slice_impl(input, axis, start, len)
    }

    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("slice_backward")?;
        self.slice_backward_impl(grad_output, in_shape, axis, start)
    }

    fn reduce_sum(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.require_exact("reduce_sum")?;
        self.reduce_sum_impl(input, axis)
    }

    fn reduce_sum_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("reduce_sum_backward")?;
        self.reduce_sum_backward_impl(grad_output, in_shape, axis)
    }

    fn reduce_mean(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.require_exact("reduce_mean")?;
        self.reduce_mean_impl(input, axis)
    }

    fn reduce_mean_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("reduce_mean_backward")?;
        self.reduce_mean_backward_impl(grad_output, in_shape, axis)
    }

    fn seq_mean_forward(&self, x: &Tensor, key_lens: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("seq_mean_forward")?;
        self.seq_mean_forward_impl(x, key_lens)
    }

    fn seq_mean_backward(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("seq_mean_backward")?;
        self.seq_mean_backward_impl(x, key_lens, grad_output)
    }

    fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        if self.numerics == Numerics::Exact {
            let op = SOFTMAX_F;
            let d = ojas_core::shapes::softmax_forward_dims(input)?;
            let xv = self.placed(op, input)?;
            let grid = self.lanes(d.rows)?;
            let (y, yb) = self.out(op, xv.shape())?;
            let mut job = self.job(op);
            let xb = bind(op, &mut job, &xv)?;
            job.dispatch(
                &EXACT_SOFTMAX_FWD,
                &[u(op, d.rows)?, u(op, d.dim)?],
                &[&xb, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        self.softmax_forward_impl(input)
    }

    fn softmax_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        if self.numerics == Numerics::Exact {
            let op = SOFTMAX_B;
            let d = ojas_core::shapes::softmax_backward_dims(output, grad_output)?;
            let yv = self.placed(op, output)?;
            let gv = self.placed(op, grad_output)?;
            let grid = self.lanes(d.rows)?;
            let (dx, dxb) = self.out(op, yv.shape())?;
            let mut job = self.job(op);
            let yb = bind(op, &mut job, &yv)?;
            let gb = bind(op, &mut job, &gv)?;
            job.dispatch(
                &EXACT_SOFTMAX_BWD,
                &[u(op, d.rows)?, u(op, d.dim)?],
                &[&yb, &gb, &dxb],
                grid,
            )?;
            job.commit()?;
            return Ok(dx);
        }
        self.softmax_backward_impl(output, grad_output)
    }

    fn l2_normalize_forward(&self, x: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        self.require_exact("l2_normalize_forward")?;
        self.l2_normalize_forward_impl(x, eps)
    }

    fn l2_normalize_backward(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("l2_normalize_backward")?;
        self.l2_normalize_backward_impl(x, grad_output, eps)
    }
    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("sub_forward")?;
        self.sub_forward_impl(a, b)
    }

    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("sub_backward")?;
        self.sub_backward_impl(a, b, grad_output)
    }

    fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("div_forward")?;
        self.div_forward_impl(a, b)
    }

    fn div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("div_backward")?;
        self.div_backward_impl(a, b, grad_output)
    }

    fn pow_forward(&self, input: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        self.require_exact("pow_forward")?;
        self.pow_forward_impl(input, exponent)
    }

    fn pow_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("pow_backward")?;
        self.pow_backward_impl(input, grad_output, exponent)
    }

    fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("sqrt_forward")?;
        self.sqrt_forward_impl(input)
    }

    fn sqrt_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("sqrt_backward")?;
        self.sqrt_backward_impl(output, grad_output)
    }

    fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("log_softmax_forward")?;
        self.log_softmax_forward_impl(input)
    }

    fn log_softmax_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("log_softmax_backward")?;
        self.log_softmax_backward_impl(output, grad_output)
    }

    fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("exp_forward")?;
        self.exp_forward_impl(input)
    }

    fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("exp_backward")?;
        self.exp_backward_impl(output, grad_output)
    }

    fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("log_forward")?;
        self.log_forward_impl(input)
    }

    fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("log_backward")?;
        self.log_backward_impl(input, grad_output)
    }

    fn dropout_forward(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("dropout_forward")?;
        self.dropout_forward_impl(input, p, seed, stream)
    }

    fn dropout_backward(&self, mask: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("dropout_backward")?;
        self.dropout_backward_impl(mask, grad_output)
    }

    fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("softplus_forward")?;
        self.softplus_forward_impl(input)
    }

    fn softplus_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("softplus_backward")?;
        self.softplus_backward_impl(input, grad_output)
    }

    fn sequence_log_probs_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("sequence_log_probs_forward")?;
        let op = SEQ_LOG_PROBS_F;
        let d = ojas_core::shapes::sequence_log_probs_forward_dims(logits, targets)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lv = self.placed(op, logits)?;
        let tv = self.placed(op, targets)?;
        let ignore = self.seq_log_prob_targets(op, &tv, vocab, ignore_index)?;
        let grid = self.groups(rows)?;
        self.fits(op, rows)?;
        let (y, yb) = self.out(op, tv.shape())?;
        let mut job = self.job(op);
        let lb = bind(op, &mut job, &lv)?;
        let tb = bind(op, &mut job, &tv)?;
        job.dispatch(
            &SEQ_LOG_PROBS_FWD,
            &[
                u(op, rows)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
            ],
            &[&lb, &tb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    fn sequence_log_probs_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        grad_output: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("sequence_log_probs_backward")?;
        let op = SEQ_LOG_PROBS_B;
        let d = ojas_core::shapes::sequence_log_probs_backward_dims(logits, targets, grad_output)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lv = self.placed(op, logits)?;
        let tv = self.placed(op, targets)?;
        let gv = self.placed(op, grad_output)?;
        let ignore = self.seq_log_prob_targets(op, &tv, vocab, ignore_index)?;
        let grid = self.groups(rows)?;
        self.fits(op, rows)?;
        let (y, yb) = self.out(op, lv.shape())?;
        let mut job = self.job(op);
        let lb = bind(op, &mut job, &lv)?;
        let tb = bind(op, &mut job, &tv)?;
        let gb = bind(op, &mut job, &gv)?;
        job.dispatch(
            &SEQ_LOG_PROBS_BWD,
            &[
                u(op, rows)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
            ],
            &[&lb, &tb, &gb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }
}

impl BackendInt for WgpuBackend {
    /// `argmax_rows` in `reduce.wgsl`: one workgroup per row, the grid
    /// folded past the per-dimension limit. A non-finite input raises
    /// `ARGMAX`'s fault bit, reported at the next sync. The result has no
    /// host shadow; its values are bounded below `cols`, so it can feed
    /// `embedding_forward` with no readback.
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("argmax_rows")?;
        let op = ARGMAX;
        let (rows, cols) = argmax_rows_dims(x)?;
        let xv = self.placed(op, x)?;
        u(op, xv.elems)?;
        // The kernel's column walk steps by 256 in u32.
        if cols > (u32::MAX - 256) as usize {
            return Err(overflow(op, format!("{cols} columns")));
        }
        let words = [u(op, rows)?, u(op, cols)?];
        let bytes = (rows as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let charge = self.budget.try_reserve(bytes)?;
        let wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?
            .bounded(words[1]);
        let raw = wb.raw()?.clone();
        let y = Tensor::from_device_reserved(Arc::new(wb), &[rows], DType::U32, charge)?;
        let grid = self.groups(rows)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(&ARGMAX_ROWS, &words, &[&xb, &raw], grid)?;
        job.commit()?;
        Ok(y)
    }

    /// `topk_rows` in `reduce.wgsl`: one workgroup per row and `k` rounds
    /// over the row, the grid folded past the per-dimension limit. The
    /// kernel's cost grows as `k * cols / 256` reads per lane, so `k` past
    /// [`WGPU_TOPK_MAX_K`] is [`OjasError::Unsupported`]. A NaN or `+inf`
    /// input raises `TOPK`'s fault bit, reported at the next sync. The ids
    /// have no host shadow; they are bounded below `cols`, so they can feed
    /// `embedding_forward` with no readback.
    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("topk_rows")?;
        let op = TOPK;
        let (rows, cols) = topk_rows_dims(x, k)?;
        if k > WGPU_TOPK_MAX_K {
            return Err(OjasError::Unsupported {
                op: op.name(),
                detail: format!("k = {k} is past the wgpu kernel's {WGPU_TOPK_MAX_K}"),
            });
        }
        let xv = self.placed(op, x)?;
        u(op, xv.elems)?;
        // The kernel's column walk steps by 256 in u32.
        if cols > (u32::MAX - 256) as usize {
            return Err(overflow(op, format!("{cols} columns")));
        }
        let words = [u(op, rows)?, u(op, cols)?, u(op, k)?];
        let bytes = (rows as u64)
            .checked_mul(k as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let value_charge = self.budget.try_reserve(bytes)?;
        let id_charge = self.budget.try_reserve(bytes)?;
        let vb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes.saturating_mul(2)))?;
        let ib = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes.saturating_mul(2)))?
            .bounded(words[1]);
        let (v_raw, i_raw) = (vb.raw()?.clone(), ib.raw()?.clone());
        let values =
            Tensor::from_device_reserved(Arc::new(vb), &[rows, k], DType::F32, value_charge)?;
        let ids = Tensor::from_device_reserved(Arc::new(ib), &[rows, k], DType::U32, id_charge)?;
        let grid = self.groups(rows)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(&TOPK_ROWS, &words, &[&xb, &v_raw, &i_raw], grid)?;
        job.commit()?;
        Ok((values, ids))
    }
}

impl BackendModule for WgpuBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("embedding_forward")?;
        let op = EMBED_F;
        let d = embedding_forward_dims(table, token_ids)?;
        let tv = self.placed(op, table)?;
        let iv = self.placed(op, token_ids)?;
        self.check_ids_in(op, &iv, d.vocab)?;
        let n = product(op, &[d.tokens, d.dim])?;
        let dim = d.dim;
        let grid = self.lanes(n)?;
        let (y, yb) = self.out(op, &d.out_shape)?;
        let mut job = self.job(op);
        let ib = bind(op, &mut job, &iv)?;
        if table.dtype() == DType::Bf16 {
            self.check_finite_operand(op, &mut job, &tv)?;
            let (tb, t_off) = bf16_words(op, &mut job, &tv)?;
            job.dispatch(
                &EMBED_FWD_BF16,
                &[u(op, n)?, u(op, dim)?, t_off],
                &[&tb, &ib, &yb],
                grid,
            )?;
        } else {
            let tb = bind(op, &mut job, &tv)?;
            self.check_finite(op, &mut job, &tb, tv.elems)?;
            job.dispatch(
                &EMBED_FWD,
                &[u(op, n)?, u(op, dim)?],
                &[&tb, &ib, &yb],
                grid,
            )?;
        }
        job.commit()?;
        Ok(y)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("embedding_backward")?;
        let op = EMBED_B;
        let d = embedding_backward_dims(table, token_ids, grad_output)?;
        let (vocab, dim) = (d.vocab, d.dim);
        let tv = self.placed(op, table)?;
        let iv = self.placed(op, token_ids)?;
        let gv = self.placed(op, grad_output)?;
        let ids = self.ids(op, &iv)?;
        check_ids(op, ids, vocab)?;
        u(op, ids.len())?;
        let mut order: Vec<u32> = (0..ids.len() as u32).collect();
        order.sort_by_key(|&p| ids[p as usize]);
        let mut starts = Vec::new();
        let mut uniq = Vec::new();
        for (j, &p) in order.iter().enumerate() {
            let id = ids[p as usize];
            if uniq.last() != Some(&id) {
                uniq.push(id);
                starts.push(j as u32);
            }
        }
        starts.push(order.len() as u32);
        let lanes = product(op, &[uniq.len(), dim])?;
        let grid = self.lanes(lanes)?;
        let (y, yb) = self.out(op, &[vocab, dim])?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        self.check_finite_operand(op, &mut job, &tv)?;
        let perm = job.upload_u32(&order)?;
        let seg = job.upload_u32(&starts)?;
        let ub = job.upload_u32(&uniq)?;
        job.clear(&yb);
        job.dispatch(
            &EMBED_BWD,
            &[u(op, lanes)?, u(op, dim)?],
            &[&gb, &perm, &seg, &ub, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        let op = LINEAR_F;
        let d = linear_forward_dims(input, weight)?;
        let (rows, kin, nout) = (d.rows, d.in_features, d.out_features);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let (y, yb) = self.out(op, &d.out_shape)?;
        let mut job = self.job(op);
        let xb = self.operand_raw(op, &mut job, &xv)?;
        let wb = self.operand_raw(op, &mut job, &wv)?;
        self.gemm_operands(
            op,
            &mut job,
            Mm::Nt,
            &xb,
            &wb,
            &yb,
            (rows, nout, kin),
            [kin, 1, 1, kin],
        )?;
        job.commit()?;
        Ok(y)
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = LINEAR_B;
        let d = linear_backward_dims(input, weight, grad_output)?;
        let (rows, kin, nout) = (d.rows, d.in_features, d.out_features);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let mut job = self.job(op);
        let xb = self.operand_raw(op, &mut job, &xv)?;
        let wb = self.operand_raw(op, &mut job, &wv)?;
        let gb = self.operand_raw(op, &mut job, &gv)?;
        self.gemm_operands(
            op,
            &mut job,
            Mm::Nn,
            &gb,
            &wb,
            &gxb,
            (rows, kin, nout),
            [nout, 1, kin, 1],
        )?;
        self.gemm_operands(
            op,
            &mut job,
            Mm::Tn,
            &gb,
            &xb,
            &gwb,
            (nout, kin, rows),
            [1, nout, kin, 1],
        )?;
        job.commit()?;
        Ok((gx, gw))
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LINEAR_B_IN;
        let d = linear_backward_dims(input, weight, grad_output)?;
        let (rows, kin, nout) = (d.rows, d.in_features, d.out_features);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        self.check_finite_operand(op, &mut job, &xv)?;
        let wb = self.operand_raw(op, &mut job, &wv)?;
        let gb = self.operand_raw(op, &mut job, &gv)?;
        self.gemm_operands(
            op,
            &mut job,
            Mm::Nn,
            &gb,
            &wb,
            &gxb,
            (rows, kin, nout),
            [nout, 1, kin, 1],
        )?;
        job.commit()?;
        Ok(gx)
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LINEAR_B_W;
        let d = linear_backward_weight_dims(input, weight, grad_output)?;
        let (rows, kin, nout) = (d.rows, d.in_features, d.out_features);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let mut job = self.job(op);
        let xb = self.operand_raw(op, &mut job, &xv)?;
        self.check_finite_operand(op, &mut job, &wv)?;
        let gb = self.operand_raw(op, &mut job, &gv)?;
        self.gemm_operands(
            op,
            &mut job,
            Mm::Tn,
            &gb,
            &xb,
            &gwb,
            (nout, kin, rows),
            [1, nout, kin, 1],
        )?;
        job.commit()?;
        Ok(gw)
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let d = rms_norm_forward_dims(input, weight, eps)?;
        let p = self.rms_fwd_plan(d, input, weight)?;
        let mut job = self.job(RMS_F);
        self.rms_fwd_record(&mut job, &p, eps)?;
        job.commit()?;
        Ok(p.y)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let d = rms_norm_backward_dims(input, weight, grad_output, eps)?;
        let p = self.rms_bwd_plan(d, input, weight, grad_output)?;
        let mut job = self.job(RMS_B);
        self.rms_bwd_record(&mut job, &p, eps)?;
        job.commit()?;
        Ok((p.gx, p.gw))
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_half_split_forward")?;
        let d = rope_half_split_forward_dims(x, cos, sin)?;
        self.rope(ROPE_F, d, x, cos, sin, 0)
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_half_split_backward")?;
        let d = rope_half_split_backward_dims(grad_output, cos, sin)?;
        self.rope(ROPE_B, d, grad_output, cos, sin, 1)
    }

    fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        let op = SWIGLU_F;
        self.require_exact(op.name())?;
        swiglu_forward_dims(gate, up)?;
        let gv = self.placed(op, gate)?;
        let uv = self.placed(op, up)?;
        if gate.dtype() == DType::Bf16 {
            let n = gv.elems;
            let grid = self.lanes(n.div_ceil(2))?;
            let (y, yb) = self.out_bf16(op, gv.shape())?;
            let mut job = self.job(op);
            let (gb, g_off) = bf16_words(op, &mut job, &gv)?;
            let (ub, u_off) = bf16_words(op, &mut job, &uv)?;
            job.dispatch(
                &SWIGLU_FWD_BF16,
                &[u(op, n)?, g_off, u_off],
                &[&gb, &ub, &yb],
                grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        let mut out = self.pointwise(op, &SWIGLU_FWD, &[&gv, &uv], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    fn swiglu_backward(
        &self,
        gate: &Tensor,
        up: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = SWIGLU_B;
        self.require_exact(op.name())?;
        swiglu_backward_dims(gate, up, grad_output)?;
        let gv = self.placed(op, gate)?;
        let uv = self.placed(op, up)?;
        let gov = self.placed(op, grad_output)?;
        if gate.dtype() == DType::Bf16 {
            let n = gv.elems;
            let grid = self.lanes(n.div_ceil(2))?;
            let (gg, ggb) = self.out_bf16(op, gv.shape())?;
            let (gu, gub) = self.out_bf16(op, uv.shape())?;
            let mut job = self.job(op);
            let (gb, g_off) = bf16_words(op, &mut job, &gv)?;
            let (ub, u_off) = bf16_words(op, &mut job, &uv)?;
            let (gob, gy_off) = bf16_words(op, &mut job, &gov)?;
            job.dispatch(
                &SWIGLU_BWD_BF16,
                &[u(op, n)?, g_off, u_off, gy_off],
                &[&gb, &ub, &gob, &ggb, &gub],
                grid,
            )?;
            job.commit()?;
            return Ok((gg, gu));
        }
        let mut out = self.pointwise(op, &SWIGLU_BWD, &[&gv, &uv, &gov], 2, &[])?;
        let gu = out.pop().ok_or_else(|| shape(op, "no output"))?;
        let gg = out.pop().ok_or_else(|| shape(op, "no output"))?;
        Ok((gg, gu))
    }

    /// One job for both. [`rms_qk_norm_forward_dims`] checks both pairs, then
    /// q and k are planned (placement, limits, outputs), and only then is
    /// anything recorded: a refused call, q's or k's, records nothing.
    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("rms_qk_norm_forward")?;
        let (qd, kd) = rms_qk_norm_forward_dims(q, k, q_weight, k_weight, eps)?;
        let pq = self.rms_fwd_plan(qd, q, q_weight)?;
        let pk = self.rms_fwd_plan(kd, k, k_weight)?;
        let mut job = self.job(RMS_F);
        self.rms_fwd_record(&mut job, &pq, eps)?;
        self.rms_fwd_record(&mut job, &pk, eps)?;
        job.commit()?;
        Ok((pq.y, pk.y))
    }

    /// One job for both; as the forward, a refused call records nothing.
    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        self.require_exact("rms_qk_norm_backward")?;
        let (qd, kd) = rms_qk_norm_backward_dims(q, k, q_weight, k_weight, grad_q, grad_k, eps)?;
        let pq = self.rms_bwd_plan(qd, q, q_weight, grad_q)?;
        let pk = self.rms_bwd_plan(kd, k, k_weight, grad_k)?;
        let mut job = self.job(RMS_B);
        self.rms_bwd_record(&mut job, &pq, eps)?;
        self.rms_bwd_record(&mut job, &pk, eps)?;
        job.commit()?;
        Ok((pq.gx, pk.gx, pq.gw, pk.gw))
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let d = causal_sdpa_forward_dims(q, k, v, window)?;
        if self.numerics == Numerics::Exact {
            let op = SDPA_F;
            let qv = self.placed(op, q)?;
            let kv = self.placed(op, k)?;
            let vv = self.placed(op, v)?;
            let total_heads = d
                .batch
                .checked_mul(d.heads)
                .ok_or_else(|| overflow(op, "exact sdpa total heads"))?;
            let total_rows = total_heads
                .checked_mul(d.seq)
                .ok_or_else(|| overflow(op, "exact sdpa total rows"))?;
            let grid = self.lanes(total_rows)?;
            let (out, outb) = self.out(op, qv.shape())?;
            let (lse, lseb) = self.out(op, &[d.batch, d.heads, d.seq])?;
            let mut job = self.job(op);
            let qb = bind(op, &mut job, &qv)?;
            let kb = bind(op, &mut job, &kv)?;
            let vb = bind(op, &mut job, &vv)?;
            let win = window.unwrap_or(0);
            let scale = sdpa_scale(u(op, d.head_dim)?)?;
            job.dispatch(
                &EXACT_SDPA_FWD,
                &[
                    u(op, total_heads)?,
                    u(op, d.seq)?,
                    u(op, d.head_dim)?,
                    scale.to_bits(),
                    u(op, d.kv_heads)?,
                    u(op, d.heads)?,
                    u(op, win)?,
                ],
                &[&qb, &kb, &vb, &outb, &lseb],
                grid,
            )?;
            job.commit()?;
            return Ok((out, lse));
        }
        self.sdpa_forward(SDPA_F, d, window, [q, k, v])
    }

    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let d = causal_sdpa_backward_dims(q, k, v, output, lse, grad_output, window)?;
        if self.numerics == Numerics::Exact {
            let op = SDPA_B;
            let qv = self.placed(op, q)?;
            let kv = self.placed(op, k)?;
            let vv = self.placed(op, v)?;
            let ov = self.placed(op, output)?;
            let lv = self.placed(op, lse)?;
            let gyv = self.placed(op, grad_output)?;
            let (gq, gqb) = self.out(op, qv.shape())?;
            let (gk, gkb) = self.out(op, kv.shape())?;
            let (gv, gvb) = self.out(op, vv.shape())?;
            if d.batch == 0 || d.seq == 0 || d.head_dim == 0 {
                return Ok((gq, gk, gv));
            }
            let total_heads = d
                .batch
                .checked_mul(d.heads)
                .ok_or_else(|| overflow(op, "exact sdpa bwd total heads"))?;
            let total_kv_heads = d
                .batch
                .checked_mul(d.kv_heads)
                .ok_or_else(|| overflow(op, "exact sdpa bwd total kv heads"))?;
            let total_q_rows = total_heads
                .checked_mul(d.seq)
                .ok_or_else(|| overflow(op, "exact sdpa bwd total q rows"))?;
            let total_kv_rows = total_kv_heads
                .checked_mul(d.seq)
                .ok_or_else(|| overflow(op, "exact sdpa bwd total kv rows"))?;
            let q_grid = self.lanes(total_q_rows)?;
            let kv_grid = self.lanes(total_kv_rows)?;
            let (_delta, deltab) = self.out(op, &[d.batch, d.heads, d.seq])?;
            let mut job = self.job(op);
            let qb = bind(op, &mut job, &qv)?;
            let kb = bind(op, &mut job, &kv)?;
            let vb = bind(op, &mut job, &vv)?;
            let ob = bind(op, &mut job, &ov)?;
            let lb = bind(op, &mut job, &lv)?;
            let gyb = bind(op, &mut job, &gyv)?;
            let win = window.unwrap_or(0);
            let scale = sdpa_scale(u(op, d.head_dim)?)?;
            job.dispatch(
                &EXACT_SDPA_BWD_DELTA,
                &[u(op, total_q_rows)?, u(op, d.head_dim)?],
                &[&gyb, &ob, &deltab],
                q_grid,
            )?;
            job.dispatch(
                &EXACT_SDPA_BWD_DQ,
                &[
                    u(op, total_heads)?,
                    u(op, d.seq)?,
                    u(op, d.head_dim)?,
                    scale.to_bits(),
                    u(op, d.kv_heads)?,
                    u(op, d.heads)?,
                    u(op, win)?,
                ],
                &[&qb, &kb, &vb, &gyb, &lb, &deltab, &gqb],
                q_grid,
            )?;
            job.dispatch(
                &EXACT_SDPA_BWD_DK,
                &[
                    u(op, total_kv_heads)?,
                    u(op, d.seq)?,
                    u(op, d.head_dim)?,
                    scale.to_bits(),
                    u(op, d.kv_heads)?,
                    u(op, d.heads)?,
                    u(op, win)?,
                ],
                &[&qb, &kb, &vb, &gyb, &lb, &deltab, &gkb],
                kv_grid,
            )?;
            job.dispatch(
                &EXACT_SDPA_BWD_DV,
                &[
                    u(op, total_kv_heads)?,
                    u(op, d.seq)?,
                    u(op, d.head_dim)?,
                    scale.to_bits(),
                    u(op, d.kv_heads)?,
                    u(op, d.heads)?,
                    u(op, win)?,
                ],
                &[&qb, &kb, &gyb, &lb, &gvb],
                kv_grid,
            )?;
            job.commit()?;
            return Ok((gq, gk, gv));
        }
        self.sdpa_backward(SDPA_B, d, window, [q, k, v, output, lse, grad_output])
    }

    fn causal_sdpa_backward_recompute(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.require_exact("causal_sdpa_backward_recompute")?;
        let (output, lse) = self.causal_sdpa_forward(q, k, v, window)?;
        self.causal_sdpa_backward(q, k, v, &output, &lse, grad_output, window)
    }

    fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        self.require_exact("chunked_gdn_forward")?;
        self.chunked_gdn_forward_with(GDN_WGPU_PRODUCTION, inputs)
    }

    fn chunked_gdn_backward(
        &self,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        self.require_exact("chunked_gdn_backward")?;
        self.chunked_gdn_backward_with(
            GDN_WGPU_PRODUCTION,
            inputs,
            checkpoints,
            grad_output,
            grad_final_state,
        )
    }

    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("causal_conv1d_silu_forward")?;
        let op = CONV_F;
        let d = causal_conv1d_silu_forward_dims(input, weight)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let extra = [u(op, d.time)?, u(op, d.channels)?, u(op, d.width)?];
        let mut out = self.pointwise(op, &CONV1D_FWD, &[&xv, &wv], 1, &extra)?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    /// `da = gy * silu'(pre)` into scratch, then `gx` and `gw` from it. `gw`
    /// is one lane per (tap, channel) summing over every row in the CPU's
    /// ascending order; it is serial in B * T, so a long sequence leaves it
    /// bound by that loop (no throughput claim is made).
    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("causal_conv1d_silu_backward")?;
        let op = CONV_B;
        let d = causal_conv1d_silu_backward_dims(input, weight, grad_output)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let n = product(op, &[d.batch, d.time, d.channels])?;
        let nw = product(op, &[d.channels, d.width])?;
        self.fits(op, n)?;
        let (grid_n, grid_w) = (self.lanes(n)?, self.lanes(nw)?);
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let gb = bind(op, &mut job, &gv)?;
        let da = job.scratch((n as u64) * 4)?;
        let words = [
            u(op, n)?,
            u(op, d.time)?,
            u(op, d.channels)?,
            u(op, d.width)?,
        ];
        job.dispatch(&CONV1D_DPRE, &words, &[&xb, &wb, &gb, &da], grid_n)?;
        job.dispatch(&CONV1D_DX, &words, &[&da, &wb, &gxb], grid_n)?;
        let dw_words = [
            u(op, nw)?,
            u(op, d.time)?,
            u(op, d.channels)?,
            u(op, d.width)?,
            u(op, d.batch)?,
        ];
        job.dispatch(&CONV1D_DW, &dw_words, &[&da, &xb, &gwb], grid_w)?;
        job.commit()?;
        Ok((gx, gw))
    }

    fn causal_conv1d_silu_packed_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        self.require_exact("causal_conv1d_silu_packed_forward")?;
        let op = CONV_PACKED_F;
        let d = causal_conv1d_silu_packed_forward_dims(input, weight, cu_seqlens)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let n = product(op, &[d.time, d.channels])?;
        let grid_n = self.lanes(n)?;
        let (out, outb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let cub = job.upload_u32(cu_seqlens)?;
        let words = [
            u(op, n)?,
            u(op, d.time)?,
            u(op, d.channels)?,
            u(op, d.width)?,
            u(op, cu_seqlens.len() - 1)?,
        ];
        job.dispatch(&CONV1D_PACKED_FWD, &words, &[&xb, &wb, &cub, &outb], grid_n)?;
        job.commit()?;
        Ok(out)
    }

    fn causal_conv1d_silu_packed_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("causal_conv1d_silu_packed_backward")?;
        let op = CONV_PACKED_B;
        let d = causal_conv1d_silu_packed_backward_dims(input, weight, cu_seqlens, grad_output)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let n = product(op, &[d.time, d.channels])?;
        let nw = product(op, &[d.channels, d.width])?;
        self.fits(op, n)?;
        let (grid_n, grid_w) = (self.lanes(n)?, self.lanes(nw)?);
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let gb = bind(op, &mut job, &gv)?;
        let cub = job.upload_u32(cu_seqlens)?;
        let da = job.scratch((n as u64) * 4)?;
        let num_segs = u(op, cu_seqlens.len() - 1)?;
        let words = [
            u(op, n)?,
            u(op, d.time)?,
            u(op, d.channels)?,
            u(op, d.width)?,
            num_segs,
        ];
        job.dispatch(
            &CONV1D_PACKED_DPRE,
            &words,
            &[&xb, &wb, &gb, &cub, &da],
            grid_n,
        )?;
        job.dispatch(&CONV1D_PACKED_DX, &words, &[&da, &wb, &cub, &gxb], grid_n)?;
        let dw_words = [
            u(op, nw)?,
            u(op, d.time)?,
            u(op, d.channels)?,
            u(op, d.width)?,
            num_segs,
        ];
        job.dispatch(
            &CONV1D_PACKED_DW,
            &dw_words,
            &[&da, &xb, &cub, &gwb],
            grid_w,
        )?;
        job.commit()?;
        Ok((gx, gw))
    }

    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("gated_rms_norm_forward")?;
        let op = GRMS_F;
        let d = gated_rms_norm_forward_dims(input, gate, weight, eps)?;
        let xv = self.placed(op, input)?;
        let zv = self.placed(op, gate)?;
        let wv = self.placed(op, weight)?;
        let grid = self.groups(d.rows)?;
        if input.dtype() == DType::Bf16 {
            let n = product(op, &[d.rows, d.dim])?;
            self.fits(op, n)?;
            let (y, yb) = self.out_bf16(op, xv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let (zb, z_off) = bf16_words(op, &mut job, &zv)?;
            let (wb, w_off) = bf16_words(op, &mut job, &wv)?;
            let y_f32 = job.scratch((n as u64) * 4)?;
            job.dispatch(
                &GATED_RMS_FWD_BF16,
                &[
                    u(op, d.rows)?,
                    u(op, d.dim)?,
                    eps.to_bits(),
                    x_off,
                    z_off,
                    w_off,
                ],
                &[&xb, &zb, &wb, &y_f32],
                grid,
            )?;
            self.narrow_bf16_checked(op, &mut job, &y_f32, &yb, n)?;
            job.commit()?;
            return Ok(y);
        }
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let zb = bind(op, &mut job, &zv)?;
        let wb = bind(op, &mut job, &wv)?;
        job.dispatch(
            &GATED_RMS_FWD,
            &[u(op, d.rows)?, u(op, d.dim)?, eps.to_bits()],
            &[&xb, &zb, &wb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// `dx`, `dgate` and each row's rstd in one row kernel; `dweight` is the
    /// column sum of the CPU's own term `(gy * (x * rstd[row])) * silu(gate)`, on the backend's
    /// chunked column reduction (a tolerance match to the CPU's ascending sum).
    fn gated_rms_norm_backward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        self.require_exact("gated_rms_norm_backward")?;
        let op = GRMS_B;
        let d = gated_rms_norm_backward_dims(input, gate, weight, grad_output, eps)?;
        let xv = self.placed(op, input)?;
        let zv = self.placed(op, gate)?;
        let wv = self.placed(op, weight)?;
        let gv = self.placed(op, grad_output)?;
        let n = product(op, &[d.rows, d.dim])?;
        self.fits(op, n)?;
        let (rows_grid, term_grid) = (self.groups(d.rows)?, self.lanes(n)?);
        if input.dtype() == DType::Bf16 {
            let (gx, gxb) = self.out_bf16(op, xv.shape())?;
            let (gz, gzb) = self.out_bf16(op, zv.shape())?;
            let (gw, gwb) = self.out_bf16(op, wv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let (zb, z_off) = bf16_words(op, &mut job, &zv)?;
            let (wb, w_off) = bf16_words(op, &mut job, &wv)?;
            let (gb, gy_off) = bf16_words(op, &mut job, &gv)?;
            let gx_f32 = job.scratch((n as u64) * 4)?;
            let gz_f32 = job.scratch((n as u64) * 4)?;
            let gw_f32 = job.scratch((d.dim as u64) * 4)?;
            let rstd = job.scratch((d.rows as u64) * 4)?;
            let term = job.scratch((n as u64) * 4)?;
            job.dispatch(
                &GATED_RMS_BWD_BF16,
                &[
                    u(op, d.rows)?,
                    u(op, d.dim)?,
                    eps.to_bits(),
                    x_off,
                    z_off,
                    w_off,
                    gy_off,
                ],
                &[&xb, &zb, &wb, &gb, &gx_f32, &gz_f32, &rstd],
                rows_grid,
            )?;
            job.dispatch(
                &GATED_DW_TERM_BF16,
                &[u(op, n)?, u(op, d.dim)?, gy_off, z_off, x_off],
                &[&gb, &zb, &xb, &rstd, &term],
                term_grid,
            )?;
            self.col_sum(op, &mut job, &term, None, d.rows, d.dim, &gw_f32)?;
            self.narrow_bf16_checked(op, &mut job, &gx_f32, &gxb, n)?;
            self.narrow_bf16_checked(op, &mut job, &gz_f32, &gzb, n)?;
            self.narrow_bf16_checked(op, &mut job, &gw_f32, &gwb, d.dim)?;
            job.commit()?;
            return Ok(GatedRmsGrad {
                input: gx,
                gate: gz,
                weight: gw,
            });
        }
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gz, gzb) = self.out(op, zv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let zb = bind(op, &mut job, &zv)?;
        let wb = bind(op, &mut job, &wv)?;
        let gb = bind(op, &mut job, &gv)?;
        let rstd = job.scratch((d.rows as u64) * 4)?;
        let term = job.scratch((n as u64) * 4)?;
        job.dispatch(
            &GATED_RMS_BWD,
            &[u(op, d.rows)?, u(op, d.dim)?, eps.to_bits()],
            &[&xb, &zb, &wb, &gb, &gxb, &gzb, &rstd],
            rows_grid,
        )?;
        job.dispatch(
            &GATED_DW_TERM,
            &[u(op, n)?, u(op, d.dim)?],
            &[&gb, &zb, &xb, &rstd, &term],
            term_grid,
        )?;
        self.col_sum(op, &mut job, &term, None, d.rows, d.dim, &gwb)?;
        job.commit()?;
        Ok(GatedRmsGrad {
            input: gx,
            gate: gz,
            weight: gw,
        })
    }

    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_partial_forward")?;
        let d = rope_partial_forward_dims(x, cos, sin)?;
        self.rope_partial(ROPEP_F, d, x, cos, sin, 0)
    }

    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_partial_backward")?;
        let d = rope_partial_backward_dims(grad_output, cos, sin)?;
        self.rope_partial(ROPEP_B, d, grad_output, cos, sin, 1)
    }

    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("gdn_log_decay_forward")?;
        let op = DECAY_F;
        let d = gdn_log_decay_forward_dims(a, a_log, dt_bias)?;
        let av = self.placed(op, a)?;
        let lv = self.placed(op, a_log)?;
        let tv = self.placed(op, dt_bias)?;
        let mut out = self.pointwise(op, &DECAY_FWD, &[&av, &lv, &tv], 1, &[u(op, d.heads)?])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    /// `da` and the `gy * g` terms in one elementwise kernel; `da_log` and
    /// `ddt_bias` are the column sums of those two over rows, on the
    /// backend's chunked column reduction (not the CPU's ascending sum, so they
    /// match it at a tolerance, not bit for bit).
    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        self.require_exact("gdn_log_decay_backward")?;
        let op = DECAY_B;
        let d = gdn_log_decay_backward_dims(a, a_log, dt_bias, grad_output)?;
        let av = self.placed(op, a)?;
        let lv = self.placed(op, a_log)?;
        let tv = self.placed(op, dt_bias)?;
        let gv = self.placed(op, grad_output)?;
        let n = product(op, &[d.rows, d.heads])?;
        self.fits(op, n)?;
        let grid = self.lanes(n)?;
        let (da, dab) = self.out(op, av.shape())?;
        let (dlog, dlogb) = self.out(op, lv.shape())?;
        let (ddt, ddtb) = self.out(op, tv.shape())?;
        let mut job = self.job(op);
        let ab = bind(op, &mut job, &av)?;
        let lb = bind(op, &mut job, &lv)?;
        let tb = bind(op, &mut job, &tv)?;
        let gb = bind(op, &mut job, &gv)?;
        let term = job.scratch((n as u64) * 4)?;
        job.dispatch(
            &DECAY_BWD,
            &[u(op, n)?, u(op, d.heads)?],
            &[&ab, &lb, &tb, &gb, &dab, &term],
            grid,
        )?;
        self.col_sum(op, &mut job, &term, None, d.rows, d.heads, &dlogb)?;
        self.col_sum(op, &mut job, &dab, None, d.rows, d.heads, &ddtb)?;
        job.commit()?;
        Ok(GdnDecayGrad {
            input: da,
            a_log: dlog,
            dt_bias: ddt,
        })
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("per_head_sigmoid_gate_forward")?;
        self.gate_forward([input, weight, bias, attn_out], false)
            .map(|(y, _)| y)
    }

    /// The forward and the per-head sigmoid `[rows, heads]` it multiplied
    /// by, bit for bit the value the recomputing backward forms.
    fn per_head_sigmoid_gate_forward_saving(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        self.require_exact("per_head_sigmoid_gate_forward_saving")?;
        self.gate_forward([input, weight, bias, attn_out], true)
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.require_exact("per_head_sigmoid_gate_backward")?;
        self.gate_backward([input, weight, bias, attn_out, grad_output], None)
    }

    /// The backward with the saving forward's sigmoid: no logits GEMM and
    /// no bias read (the bias is still checked finite). `scales` must be
    /// this context's `[rows, heads]` F32.
    fn per_head_sigmoid_gate_backward_saved(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.require_exact("per_head_sigmoid_gate_backward_saved")?;
        self.gate_backward([input, weight, bias, attn_out, grad_output], Some(scales))
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("value_residual_blend_forward")?;
        let op = VR_F;
        value_residual_blend_forward_dims(value, value0, lambda)?;
        let v = self.placed(op, value)?;
        let v0 = self.placed(op, value0)?;
        let lam = self.placed(op, lambda)?;
        let mut out = self.pointwise(op, &VR_FWD, &[&v, &v0, &lam], 1, &[])?;
        out.pop().ok_or_else(|| shape(op, "no output"))
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        self.require_exact("value_residual_blend_backward")?;
        let op = VR_B;
        let n = value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        let v = self.placed(op, value)?;
        let v0 = self.placed(op, value0)?;
        let lam = self.placed(op, lambda)?;
        let gy = self.placed(op, grad_output)?;
        let grid = self.lanes(n)?;
        self.fits(op, n.div_ceil(CHUNK))?;
        let (gv, gvb) = self.out(op, v.shape())?;
        let (gv0, gv0b) = self.out(op, v0.shape())?;
        let (gl, glb) = self.out(op, lam.shape())?;
        let mut job = self.job(op);
        let vb = bind(op, &mut job, &v)?;
        let v0b = bind(op, &mut job, &v0)?;
        let lb = bind(op, &mut job, &lam)?;
        let gb = bind(op, &mut job, &gy)?;
        job.dispatch(&VR_BWD, &[u(op, n)?], &[&gb, &lb, &gvb, &gv0b], grid)?;
        self.sum(op, &mut job, n, [&vb, &v0b, &gb], 1, 1.0, Some(&lb), &glb)?;
        job.commit()?;
        Ok(ValueResidualGrad {
            value: gv,
            value0: gv0,
            lambda: gl,
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let op = CE_F;
        let d = cross_entropy_mean_forward_dims(logits, targets)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lv = self.placed(op, logits)?;
        let tv = self.placed(op, targets)?;
        let (ignore, valid) = self.ce_targets(op, &tv, vocab, ignore_index)?;
        let grid = self.groups(rows)?;
        self.fits(op, rows)?;
        let (y, yb) = self.out(op, &[])?;
        let mut job = self.job(op);
        let lb = bind(op, &mut job, &lv)?;
        let tb = bind(op, &mut job, &tv)?;
        let row_loss = job.scratch((rows as u64) * 4)?;
        let denom = valid as f32;
        if self.numerics == Numerics::Exact {
            let row_grid = self.lanes(rows)?;
            job.dispatch(
                &EXACT_CE_FWD_ROWS,
                &[
                    u(op, rows)?,
                    u(op, vocab)?,
                    u32::from(ignore_index.is_some()),
                    ignore,
                ],
                &[&lb, &tb, &row_loss],
                row_grid,
            )?;
            job.dispatch(
                &EXACT_CE_FWD_MEAN,
                &[u(op, rows)?, denom.to_bits()],
                &[&row_loss, &yb],
                (1, 1, 1),
            )?;
            job.commit()?;
            return Ok(y);
        }
        job.dispatch(
            &CE_FWD,
            &[
                u(op, rows)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
                denom.to_bits(),
            ],
            &[&lb, &tb, &row_loss],
            grid,
        )?;
        self.sum(
            op,
            &mut job,
            rows,
            [&row_loss, &row_loss, &row_loss],
            0,
            denom,
            None,
            &yb,
        )?;
        job.commit()?;
        Ok(y)
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let op = CE_B;
        let d = cross_entropy_mean_backward_dims(logits, targets)?;
        let (rows, vocab) = (d.rows, d.vocab);
        let lv = self.placed(op, logits)?;
        let tv = self.placed(op, targets)?;
        let (ignore, valid) = self.ce_targets(op, &tv, vocab, ignore_index)?;
        let grid = self.groups(rows)?;
        let (y, yb) = self.out(op, lv.shape())?;
        let mut job = self.job(op);
        let lb = bind(op, &mut job, &lv)?;
        let tb = bind(op, &mut job, &tv)?;
        if self.numerics == Numerics::Exact {
            let row_grid = self.lanes(rows)?;
            job.dispatch(
                &EXACT_CE_BWD,
                &[
                    u(op, rows)?,
                    u(op, vocab)?,
                    u32::from(ignore_index.is_some()),
                    ignore,
                    (valid as f32).to_bits(),
                ],
                &[&lb, &tb, &yb],
                row_grid,
            )?;
            job.commit()?;
            return Ok(y);
        }
        job.dispatch(
            &CE_BWD,
            &[
                u(op, rows)?,
                u(op, vocab)?,
                u32::from(ignore_index.is_some()),
                ignore,
                (valid as f32).to_bits(),
            ],
            &[&lb, &tb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// Copy `src` `[B, Tn, Hkv, D]` into the ring `cache` `[B, Tcap, Hkv,
    /// D]`, position `at + t` in slot `(at + t) % Tcap`. Everything [`kv_cache_write_dims`] checks, placement, and a
    /// cache shared with another handle are refused before anything is
    /// recorded. `src` is checked for non-finite values on the device into
    /// a per-call fault word, and the copy runs only if that word is clear,
    /// so the cache is unchanged on every error; a non-finite source
    /// surfaces as `NonFinite` naming this op at the next sync point. Words
    /// move as `u32`, so the cache holds `src`'s bits exactly.
    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        self.require_exact("kv_cache_write")?;
        let op = KVW;
        let dims = kv_cache_write_dims(cache, src, at)?;
        self.placed(op, cache)?;
        let sv = self.placed(op, src)?;
        let row = product(op, &[dims.kv_heads, dims.head_dim])?;
        let per_src = product(op, &[dims.new, row])?;
        let per_dst = product(op, &[dims.capacity, row])?;
        u(op, product(op, &[dims.batch, per_dst])?)?;
        let n = sv.elems;
        let cache_dtype = cache.dtype();
        let cb = exclusive(op, cache)?;
        let mut job = self.job(op);
        let sb = bind(op, &mut job, &sv)?;
        let status = job.scratch(HOLD_SLOT_BYTES)?;
        job.local_fault(&status);
        self.check_finite(op, &mut job, &sb, n)?;
        job.global_fault();
        match cache_dtype {
            DType::F32 => {
                let grid = self.lanes(n)?;
                let words = [
                    u(op, n)?,
                    u(op, per_src)?,
                    u(op, per_dst)?,
                    u(op, at % dims.capacity)?,
                    u(op, row)?,
                    u(op, dims.capacity)?,
                ];
                job.dispatch(&KV_WRITE, &words, &[&sb, &cb, &status], grid)?;
            }
            DType::Bf16 | DType::Fp8E4M3 => {
                let (dtype_tag, epw) = match cache_dtype {
                    DType::Bf16 => (1u32, 2usize),
                    DType::Fp8E4M3 => (2u32, 4usize),
                    _ => unreachable!(),
                };
                if !row.is_multiple_of(epw) {
                    return Err(OjasError::Unsupported {
                        op: op.name(),
                        detail: format!(
                            "wgpu {cache_dtype:?} kv_cache_write requires kv_heads * head_dim ({row}) \
                             to be a multiple of {epw}"
                        ),
                    });
                }
                let row_words = row / epw;
                let per_src_words = product(op, &[dims.new, row_words])?;
                let per_dst_words = product(op, &[dims.capacity, row_words])?;
                let total_words = product(op, &[dims.batch, per_src_words])?;
                let grid = self.lanes(total_words)?;
                let words = [
                    u(op, total_words)?,
                    u(op, per_src_words)?,
                    u(op, per_dst_words)?,
                    u(op, at % dims.capacity)?,
                    u(op, row_words)?,
                    u(op, dims.capacity)?,
                    dtype_tag,
                    epw as u32,
                ];
                job.dispatch(&KV_WRITE_TYPED_K, &words, &[&sb, &status, &cb], grid)?;
            }
            other => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::F32,
                    got: other,
                });
            }
        }
        job.commit()
    }

    fn paged_kv_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
        block_size: usize,
        page_dtype: ojas_core::KvPageDType,
    ) -> Result<(), OjasError> {
        self.require_exact("paged_kv_write")?;
        let op = PAGED_KVW;
        let dims = ojas_core::shapes::paged_kv_write_dims(
            cache_pool,
            src,
            slot_mapping,
            block_size,
            page_dtype,
        )?;
        self.placed(op, cache_pool)?;
        let sv = self.placed(op, src)?;
        let mv = self.placed(op, slot_mapping)?;
        let total_slots = dims
            .num_blocks
            .checked_mul(dims.block_size)
            .ok_or_else(|| OjasError::OutOfRange {
                op: op.name(),
                detail: "num_blocks * block_size overflows".to_string(),
            })?;
        let cb = exclusive(op, cache_pool)?;
        let mut job = self.job(op);
        let sb = bind(op, &mut job, &sv)?;
        let mb = bind(op, &mut job, &mv)?;
        match page_dtype {
            ojas_core::KvPageDType::F32 => {
                let tok_stride = product(op, &[dims.kv_heads, dims.head_dim])?;
                let total = product(op, &[dims.num_tokens, tok_stride])?;
                let words = [u(op, total)?, u(op, tok_stride)?, u(op, total_slots)?];
                job.dispatch(
                    &PAGED_KV_WRITE_F32_K,
                    &words,
                    &[&sb, &mb, &cb],
                    self.lanes(total)?,
                )?;
            }
            ojas_core::KvPageDType::Bf16 => {
                let tok_elems = product(op, &[dims.kv_heads, dims.head_dim])?;
                if !tok_elems.is_multiple_of(2) {
                    return Err(OjasError::Unsupported {
                        op: op.name(),
                        detail: format!(
                            "wgpu Bf16 paged_kv_write requires even kv_heads * head_dim, got {tok_elems}"
                        ),
                    });
                }
                let words_per_tok = tok_elems / 2;
                let total_pairs = product(op, &[dims.num_tokens, words_per_tok])?;
                let words = [
                    u(op, total_pairs)?,
                    u(op, words_per_tok)?,
                    u(op, total_slots)?,
                ];
                job.dispatch(
                    &PAGED_KV_WRITE_BF16_K,
                    &words,
                    &[&sb, &mb, &cb],
                    self.lanes(total_pairs)?,
                )?;
            }
            ojas_core::KvPageDType::Q8 => {
                let total = product(op, &[dims.num_tokens, dims.kv_heads])?;
                let last_dim = page_dtype.last_dim(dims.head_dim);
                let words = [
                    u(op, total)?,
                    u(op, dims.kv_heads)?,
                    u(op, dims.head_dim)?,
                    u(op, last_dim)?,
                    u(op, total_slots)?,
                ];
                job.dispatch(
                    &PAGED_KV_WRITE_Q8_K,
                    &words,
                    &[&sb, &mb, &cb],
                    self.lanes(total)?,
                )?;
            }
        }
        job.commit()
    }

    fn paged_kv_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        seq_lens: &Tensor,
        block_size: usize,
        page_dtype: ojas_core::KvPageDType,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("paged_kv_attention_forward")?;
        let op = PAGED_ATTN;
        let dims = ojas_core::shapes::paged_kv_attention_dims(
            q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            block_size,
            page_dtype,
            window,
        )?;
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k_pool)?;
        let vv = self.placed(op, v_pool)?;
        let btv = self.placed(op, block_tables)?;
        let slv = self.placed(op, seq_lens)?;
        let scale = sdpa_scale(u(op, dims.head_dim)?)?;
        let total_rows = product(op, &[dims.batch, dims.tq, dims.heads])?;
        let out_shape = [dims.batch, dims.tq, dims.heads, dims.head_dim];
        let (out, ob) = self.out(op, &out_shape)?;
        let dtype_tag = match page_dtype {
            ojas_core::KvPageDType::F32 => 0u32,
            ojas_core::KvPageDType::Bf16 => 1u32,
            ojas_core::KvPageDType::Q8 => 2u32,
        };
        let words = [
            u(op, total_rows)?,
            u(op, dims.tq)?,
            u(op, dims.heads)?,
            u(op, dims.kv_heads)?,
            u(op, dims.head_dim)?,
            u(op, dims.block_size)?,
            u(op, dims.max_blocks_per_seq)?,
            u(op, dims.num_blocks)?,
            dtype_tag,
            u(op, window.unwrap_or(0))?,
            scale.to_bits(),
        ];
        let mut job = self.job(op);
        let qb = bind(op, &mut job, &qv)?;
        let kb = bind_any(op, &mut job, &kv)?;
        let vb = bind_any(op, &mut job, &vv)?;
        let btb = bind(op, &mut job, &btv)?;
        let slb = bind(op, &mut job, &slv)?;
        job.dispatch(
            &PAGED_ATTN_FWD_K,
            &words,
            &[&qb, &kb, &vb, &btb, &slb, &ob],
            self.lanes(total_rows)?,
        )?;
        job.commit()?;
        Ok(out)
    }

    fn linear_q_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("linear_q_forward")?;
        let dims = ojas_core::shapes::linear_q_forward_dims(input, packed, scales, biases, spec)?;
        self.linear_quant_wgpu(
            LINEAR_QUANT_F,
            input,
            packed,
            Some(scales),
            Some(biases),
            ojas_core::QuantScheme::Affine(spec),
            dims.affine.rows,
            dims.affine.cols,
        )
    }

    fn linear_quant_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: Option<&Tensor>,
        biases: Option<&Tensor>,
        scheme: ojas_core::QuantScheme,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("linear_quant_forward")?;
        self.linear_quant_wgpu(
            LINEAR_QUANT_F,
            input,
            packed,
            scales,
            biases,
            scheme,
            rows,
            cols,
        )
    }

    /// Mean cross-entropy of `input @ weight^T` with at most `chunk.rows x
    /// chunk.cols` logits alive: one scratch tile, reused. For each block
    /// of rows, every vocabulary tile is computed by the GEMM and folded
    /// into the rows' running max and sum (an online softmax); with a
    /// gradient asked for, each tile is then turned into its seed-1 gradient
    /// in place and fed to an accumulating GEMM per gradient asked for,
    /// `grad_input[rows] += G W` and `grad_weight[cols] += G^T x`. A row block whose vocabulary fits
    /// in one tile reuses that tile; otherwise its tiles are recomputed.
    /// Targets are checked on the host and the valid count is global; an
    /// all-ignored batch is `NonFinite`, synchronously. A non-finite logit,
    /// loss or gradient is reported at the next sync point.
    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        self.require_exact("linear_cross_entropy_mean")?;
        let op = LCE;
        let dims = linear_ce_dims(input, weight, targets, chunk)?;
        let (n, d, vocab) = (dims.rows, dims.model_dim, dims.vocab);
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let tv = self.placed(op, targets)?;
        let valid = valid_targets(op, self.ids(op, &tv)?, vocab, ignore_index)?;
        let (rc, cc) = (chunk.rows.min(n), chunk.cols.min(vocab));
        let tile_elems = product(op, &[rc, cc])?;
        u(op, product(op, &[n, d])?)?;
        u(op, product(op, &[vocab, d])?)?;
        u(op, product(op, &[4, n])?)?;
        self.fits(op, tile_elems)?;
        self.fits(op, 4 * n)?;
        self.groups(rc)?;
        self.lanes(tile_elems)?;
        let (has_ignore, ignore) = (u32::from(ignore_index.is_some()), ignore_index.unwrap_or(0));
        let denom = valid as f32;
        let (loss, loss_b) = self.out(op, &[])?;
        let gx = grads.input.then(|| self.out(op, &[n, d])).transpose()?;
        let gw = grads
            .weight
            .then(|| self.out(op, &[vocab, d]))
            .transpose()?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = self.operand_raw(op, &mut job, &wv)?;
        let tb = bind(op, &mut job, &tv)?;
        let tile = job.scratch((tile_elems as u64) * 4)?;
        let stats = job.scratch((4 * n as u64) * 4)?;
        let row_loss = job.scratch((n as u64) * 4)?;
        let single = cc == vocab;
        let logits = |job: &mut Job<'_>, r0: usize, rr: usize, c0: usize, cw: usize| {
            self.gemm_bf16_at(
                op,
                job,
                Mm::Nt,
                &xb,
                (false, 0),
                &wb.view,
                (wb.bf16, wb.first),
                &tile,
                (rr, cw, d),
                [d, 1, 1, d],
                Place {
                    offsets: [r0 * d, c0 * d, 0],
                    accumulate: false,
                },
            )
        };
        for r0 in (0..n).step_by(rc) {
            let rr = rc.min(n - r0);
            for c0 in (0..vocab).step_by(cc) {
                let cw = cc.min(vocab - c0);
                logits(&mut job, r0, rr, c0, cw)?;
                job.dispatch(
                    &LCE_STATS,
                    &[
                        u(op, rr)?,
                        u(op, cw)?,
                        has_ignore,
                        ignore,
                        u(op, c0)?,
                        u(op, r0)?,
                        u32::from(c0 == 0),
                        u(op, n)?,
                    ],
                    &[&tile, &tb, &stats],
                    self.groups(rr)?,
                )?;
            }
            if !grads.any() {
                continue;
            }
            for c0 in (0..vocab).step_by(cc) {
                let cw = cc.min(vocab - c0);
                if !single {
                    logits(&mut job, r0, rr, c0, cw)?;
                }
                let elems = rr * cw;
                job.dispatch(
                    &LCE_GRAD,
                    &[
                        u(op, elems)?,
                        u(op, cw)?,
                        has_ignore,
                        ignore,
                        u(op, c0)?,
                        u(op, r0)?,
                        denom.to_bits(),
                        u(op, n)?,
                    ],
                    &[&stats, &tb, &tile],
                    self.lanes(elems)?,
                )?;
                if let Some((_, gxb)) = &gx {
                    self.gemm_bf16_at(
                        op,
                        &mut job,
                        Mm::Nn,
                        &tile,
                        (false, 0),
                        &wb.view,
                        (wb.bf16, wb.first),
                        gxb,
                        (rr, d, cw),
                        [cw, 1, d, 1],
                        Place {
                            offsets: [0, c0 * d, r0 * d],
                            accumulate: c0 > 0,
                        },
                    )?;
                }
                if let Some((_, gwb)) = &gw {
                    self.gemm_at(
                        op,
                        &mut job,
                        Mm::Tn,
                        &tile,
                        &xb,
                        gwb,
                        (cw, d, rr),
                        [1, cw, d, 1],
                        Place {
                            offsets: [0, r0 * d, c0 * d],
                            accumulate: r0 > 0,
                        },
                    )?;
                }
            }
        }
        job.dispatch(
            &LCE_FINISH,
            &[u(op, n)?, 0, has_ignore, ignore],
            &[&stats, &tb, &row_loss],
            self.lanes(n)?,
        )?;
        self.sum(
            op,
            &mut job,
            n,
            [&row_loss, &row_loss, &row_loss],
            0,
            denom,
            None,
            &loss_b,
        )?;
        job.commit()?;
        Ok(LinearCe {
            loss,
            grad_input: gx.map(|(t, _)| t),
            grad_weight: gw.map(|(t, _)| t),
        })
    }

    /// Split-key attention against a time-major cache: a pass over key
    /// ranges (sized by [`cached_attention_splits`], so one decode query
    /// still fills the GPU) and a merge that combines the ranges in
    /// ascending order. Rows never read keys past their own position.
    /// Every score and output is checked; a non-finite one is reported at
    /// the next sync point.
    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("cached_attention_forward")?;
        let op = CATTN;
        let dims = cached_attention_dims(q, k_cache, v_cache, kv_len, window)?;
        let head_dim = u(op, dims.head_dim)?;
        if head_dim > ATTENTION_MAX_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim,
                limit: ATTENTION_MAX_HEAD_DIM,
            });
        }
        let scale = sdpa_scale(head_dim)?;
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k_cache)?;
        let vv = self.placed(op, v_cache)?;
        u(op, kv.elems)?;
        let row_heads = product(op, &[dims.new, dims.heads])?;
        let rows = product(op, &[dims.batch, row_heads])?;
        // Splits cover the positions some query reads: from query 0's
        // first key (`origin`) to `kv_len`.
        let origin = dims.visible(kv_len, 0).start;
        let (split, splits) = cached_attention_splits(rows, kv_len - origin)?;
        let partial = cached_attention_partial_elems(rows, splits, dims.head_dim)
            .ok_or_else(|| overflow(op, "shape product overflows"))?;
        u(op, partial)?;
        self.fits(op, partial)?;
        // The (query row * head) axis is cut into dispatches of at most
        // `max` groups (word 10 is each one's first index); the split and
        // batch axes must fit one dispatch.
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let (splits_g, row_heads_g, batch_g) =
            (u(op, splits)?, u(op, row_heads)?, u(op, dims.batch)?);
        if splits_g > max || batch_g > max || max == 0 {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!(
                    "grid ({splits_g}, {row_heads_g}, {batch_g}) exceeds {max} on the split or \
                     batch axis"
                ),
            });
        }
        let mut words = [
            u(op, dims.batch)?,
            u(op, dims.new)?,
            u(op, dims.heads)?,
            u(op, dims.kv_heads)?,
            head_dim,
            u(op, dims.capacity)?,
            u(op, kv_len)?,
            u(op, split)?,
            u(op, splits)?,
            scale.to_bits(),
            0,
            u(op, dims.window.unwrap_or(0))?,
            u(op, origin)?,
            0,
        ];
        let (y, yb) = self.out(op, qv.shape())?;
        let mut job = self.job(op);
        let qb = bind(op, &mut job, &qv)?;
        let part = job.scratch((partial as u64) * 4)?;
        if k_cache.dtype() == DType::F32 {
            let kb = bind(op, &mut job, &kv)?;
            let vb = bind(op, &mut job, &vv)?;
            let mut first = 0u32;
            while first < row_heads_g {
                let count = (row_heads_g - first).min(max);
                words[10] = first;
                job.dispatch(
                    &CATTN_SPLIT,
                    &words[..13],
                    &[&qb, &kb, &vb, &part],
                    (splits_g, count, batch_g),
                )?;
                job.dispatch(
                    &CATTN_MERGE,
                    &words[..13],
                    &[&yb, &part],
                    (count, batch_g, 1),
                )?;
                first += count;
            }
        } else {
            let (kb, dtype_tag) = kv_cache_view(op, &mut job, &kv)?;
            let (vb, _) = kv_cache_view(op, &mut job, &vv)?;
            words[13] = dtype_tag;
            let mut first = 0u32;
            while first < row_heads_g {
                let count = (row_heads_g - first).min(max);
                words[10] = first;
                job.dispatch(
                    &CATTN_TYPED_SPLIT_K,
                    &words,
                    &[&qb, &kb, &vb, &part],
                    (splits_g, count, batch_g),
                )?;
                job.dispatch(
                    &CATTN_MERGE,
                    &words[..13],
                    &[&yb, &part],
                    (count, batch_g, 1),
                )?;
                first += count;
            }
        }
        job.commit()?;
        Ok(y)
    }

    fn cached_attention_masked_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, OjasError> {
        let op = CACHED_ATTN_MASKED;
        self.require_exact(op.name())?;
        let (dims, _) = ojas_core::shapes::cached_attention_masked_dims(
            q, k_cache, v_cache, kv_len, window, mask,
        )?;
        let Some(mask_t) = mask else {
            return self.cached_attention_forward(q, k_cache, v_cache, kv_len, window);
        };
        let _ = self.placed(op, q)?;
        let _ = self.placed(op, k_cache)?;
        let _ = self.placed(op, v_cache)?;
        let _ = self.placed(op, mask_t)?;
        if kv_len > dims.capacity {
            return Err(OjasError::Unsupported {
                op: "cached_attention_masked_forward",
                detail: "wgpu cached_attention_masked_forward requires kv_len <= capacity"
                    .to_string(),
            });
        }
        let (k_f32, v_f32) = match k_cache.dtype() {
            DType::F32 => (k_cache.clone(), v_cache.clone()),
            DType::Bf16 => (self.to_f32(k_cache)?, self.to_f32(v_cache)?),
            other => {
                return Err(OjasError::Unsupported {
                    op: "cached_attention_masked_forward",
                    detail: format!(
                        "wgpu cached_attention_masked_forward does not support {other:?} cache"
                    ),
                });
            }
        };
        let k_seq = self.slice(&k_f32, 1, 0, kv_len)?;
        let v_seq = self.slice(&v_f32, 1, 0, kv_len)?;
        let q_bhtd = self.permute(q, &[0, 2, 1, 3])?;
        let k_bhtd = self.permute(&k_seq, &[0, 2, 1, 3])?;
        let v_bhtd = self.permute(&v_seq, &[0, 2, 1, 3])?;
        let out_bhtd = self.attention_forward(
            &q_bhtd,
            &k_bhtd,
            &v_bhtd,
            AttentionOpts {
                causal: true,
                window: dims.window,
                mask: Some(mask_t),
                ..Default::default()
            },
        )?;
        self.permute(&out_bhtd, &[0, 2, 1, 3])
    }

    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: AffineSpec,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("dequant_affine_bf16")?;
        let op = DEQUANT_AFFINE;
        let dims = dequant_affine_bf16_dims(packed, scales, biases, spec)?;
        let pv = self.placed(op, packed)?;
        let sv = self.placed(op, scales)?;
        let bv = self.placed(op, biases)?;
        let elems = product(op, &[dims.rows, dims.cols])?;
        let pairs = elems.div_ceil(2);
        let grid = self.lanes(pairs)?;
        let (y, yb) = self.out_bf16(op, &[dims.rows, dims.cols])?;
        let mut job = self.job(op);
        let pb = bind(op, &mut job, &pv)?;
        let (sb, s_off) = bf16_words(op, &mut job, &sv)?;
        let (bb, b_off) = bf16_words(op, &mut job, &bv)?;
        let words = [
            u(op, pairs)?,
            u(op, dims.rows)?,
            u(op, dims.cols)?,
            spec.bits().bits(),
            spec.group_size() as u32,
            u(op, dims.words)?,
            u(op, dims.groups)?,
            0u32,
            s_off,
            b_off,
        ];
        job.dispatch(&DEQUANT_AFFINE_K, &words, &[&pb, &sb, &bb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    fn dequant_fp8_bf16(
        &self,
        data: &Tensor,
        scales: &Tensor,
        spec: Fp8Spec,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("dequant_fp8_bf16")?;
        let op = DEQUANT_FP8;
        let dims = dequant_fp8_bf16_dims(data, scales, spec)?;
        let dv = self.placed(op, data)?;
        let sv = self.placed(op, scales)?;
        let elems = product(op, &[dims.rows, dims.cols])?;
        let pairs = elems.div_ceil(2);
        let grid = self.lanes(pairs)?;
        let (y, yb) = self.out_bf16(op, &[dims.rows, dims.cols])?;
        let mut job = self.job(op);
        let (db, d_off) = fp8_words(&mut job, &dv)?;
        let (sb, s_off) = bf16_words(op, &mut job, &sv)?;
        let words = [
            u(op, pairs)?,
            u(op, elems)?,
            u(op, dims.cols)?,
            u(op, spec.group_size())?,
            u(op, dims.groups)?,
            d_off,
            s_off,
        ];
        job.dispatch(&DEQUANT_FP8_K, &words, &[&db, &sb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    fn paged_kv_cache_write(
        &self,
        pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.require_exact("paged_kv_cache_write")?;
        let op = PAGED_KVW;
        let dims = paged_kv_cache_write_dims(pool, src, slot_mapping)?;
        self.placed(op, pool)?;
        let sv = self.placed(op, src)?;
        let smv = self.placed(op, slot_mapping)?;
        let total_slots = product(op, &[dims.num_blocks, dims.block_size])?;
        let slots = self.ids(op, &smv)?;
        let masked_slots = resolve_paged_kv_slots(op.name(), slots, total_slots)?;
        let row = product(op, &[dims.kv_heads, dims.head_dim])?;
        let pool_dtype = pool.dtype();
        let (dtype_tag, epw) = match pool_dtype {
            DType::F32 => (0u32, 1usize),
            DType::Bf16 => (1u32, 2usize),
            DType::Fp8E4M3 => (2u32, 4usize),
            other => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::F32,
                    got: other,
                });
            }
        };
        if !row.is_multiple_of(epw) {
            return Err(OjasError::Unsupported {
                op: op.name(),
                detail: format!(
                    "wgpu {pool_dtype:?} paged_kv_cache_write requires kv_heads * head_dim ({row}) \
                     to be a multiple of {epw}"
                ),
            });
        }
        let row_words = row / epw;
        let total_words = product(op, &[dims.num_tokens, row_words])?;
        let grid = self.lanes(total_words)?;
        let pb = exclusive(op, pool)?;
        let mut job = self.job(op);
        let sb = bind(op, &mut job, &sv)?;
        let smb = match masked_slots {
            Some(ref masked) => View::whole(&job.upload_u32(masked)?),
            None => bind(op, &mut job, &smv)?,
        };
        let status = job.scratch(HOLD_SLOT_BYTES)?;
        job.local_fault(&status);
        self.check_finite(op, &mut job, &sb, sv.elems)?;
        job.global_fault();
        let words = [
            u(op, total_words)?,
            u(op, row_words)?,
            dtype_tag,
            epw as u32,
        ];
        job.dispatch(&PAGED_KV_WRITE_K, &words, &[&sb, &smb, &status, &pb], grid)?;
        job.commit()
    }

    fn paged_kv_copy_blocks(
        &self,
        pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.require_exact("paged_kv_copy_blocks")?;
        let op = PAGED_KVCB;
        let dims = paged_kv_copy_blocks_dims(pool, block_mapping)?;
        self.placed(op, pool)?;
        let bmv = self.placed(op, block_mapping)?;
        let mapping = self.ids(op, &bmv)?;
        let mut dst_seen = std::collections::BTreeSet::new();
        let mut src_seen = std::collections::BTreeSet::new();
        for p in 0..dims.num_pairs {
            let src_blk = mapping[p * 2];
            let dst_blk = mapping[p * 2 + 1];
            if (src_blk as usize) >= dims.num_blocks {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!(
                        "block_mapping[{p}, 0] = {src_blk} is outside num_blocks {}",
                        dims.num_blocks
                    ),
                });
            }
            if (dst_blk as usize) >= dims.num_blocks {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!(
                        "block_mapping[{p}, 1] = {dst_blk} is outside num_blocks {}",
                        dims.num_blocks
                    ),
                });
            }
            if !dst_seen.insert(dst_blk) {
                return Err(OjasError::Shape {
                    op: op.name(),
                    detail: format!("duplicate destination block {dst_blk} in block_mapping"),
                });
            }
            src_seen.insert(src_blk);
        }
        for &dst_blk in &dst_seen {
            if src_seen.contains(&dst_blk) {
                return Err(OjasError::Shape {
                    op: op.name(),
                    detail: format!(
                        "destination block {dst_blk} also appears as a source block in block_mapping"
                    ),
                });
            }
        }
        let block_elems = product(op, &[dims.block_size, dims.kv_heads, dims.head_dim])?;
        let pool_dtype = pool.dtype();
        let epw = match pool_dtype {
            DType::F32 => 1usize,
            DType::Bf16 => 2usize,
            DType::Fp8E4M3 => 4usize,
            other => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::F32,
                    got: other,
                });
            }
        };
        if !block_elems.is_multiple_of(epw) {
            return Err(OjasError::Unsupported {
                op: op.name(),
                detail: format!(
                    "wgpu {pool_dtype:?} paged_kv_copy_blocks requires block_size * kv_heads * head_dim ({block_elems}) \
                     to be a multiple of {epw}"
                ),
            });
        }
        let block_words = block_elems / epw;
        let total_words = product(op, &[dims.num_pairs, block_words])?;
        let grid = self.lanes(total_words)?;
        let pb = exclusive(op, pool)?;
        let mut job = self.job(op);
        let bmb = bind(op, &mut job, &bmv)?;
        let words = [u(op, total_words)?, u(op, block_words)?];
        job.dispatch(&PAGED_KV_COPY_BLOCKS_K, &words, &[&bmb, &pb], grid)?;
        job.commit()
    }

    fn paged_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        query_offsets: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("paged_attention_forward")?;
        let op = PAGED_ATTN;
        let dims = paged_attention_dims(
            q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        )?;
        let head_dim = u(op, dims.head_dim)?;
        if head_dim > ATTENTION_MAX_HEAD_DIM {
            return Err(OjasError::UnsupportedHeadDim {
                head_dim,
                limit: ATTENTION_MAX_HEAD_DIM,
            });
        }
        let scale = sdpa_scale(head_dim)?;
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k_pool)?;
        let vv = self.placed(op, v_pool)?;
        let btv = self.placed(op, block_tables)?;
        let clv = self.placed(op, context_lens)?;
        let qov = self.placed(op, query_offsets)?;

        // Validate indices on the host shadow copies before dispatching.
        let bt = self.ids(op, &btv)?;
        let cl = self.ids(op, &clv)?;
        let qo = self.ids(op, &qov)?;
        if qo[0] != 0 || qo[dims.num_seqs] as usize != dims.total_q {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!(
                    "query_offsets must start at 0 and end at total_q {}, got [{}..{}]",
                    dims.total_q, qo[0], qo[dims.num_seqs]
                ),
            });
        }
        let max_ctx = product(op, &[dims.max_blocks_per_seq, dims.block_size])?;
        for s in 0..dims.num_seqs {
            let q_start = qo[s] as usize;
            let q_end = qo[s + 1] as usize;
            if q_end < q_start {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!("query_offsets not monotonic at seq {s}: {q_start} > {q_end}"),
                });
            }
            let tq = q_end - q_start;
            let ctx_len = cl[s] as usize;
            if ctx_len < tq {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!("seq {s}: context_len {ctx_len} < query count {tq}"),
                });
            }
            if ctx_len > max_ctx {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!(
                        "seq {s}: context_len {ctx_len} exceeds block table capacity {max_ctx}"
                    ),
                });
            }
            if tq > 0 {
                let needed_blocks = ctx_len.div_ceil(dims.block_size);
                let bt_base = s * dims.max_blocks_per_seq;
                for lb in 0..needed_blocks {
                    let blk = bt[bt_base + lb] as usize;
                    if blk >= dims.num_blocks {
                        return Err(OjasError::OutOfRange {
                            op: op.name(),
                            detail: format!(
                                "block_tables[{s}, {lb}] = {blk} >= num_blocks {}",
                                dims.num_blocks
                            ),
                        });
                    }
                }
            }
        }

        let total_rows = product(op, &[dims.total_q, dims.heads])?;
        let grid = self.groups(total_rows)?;
        let (y, yb) = self.out(op, qv.shape())?;
        let mut job = self.job(op);
        let qb = bind(op, &mut job, &qv)?;
        let (kb, dtype_tag) = kv_cache_view(op, &mut job, &kv)?;
        let (vb, _) = kv_cache_view(op, &mut job, &vv)?;
        let btb = bind(op, &mut job, &btv)?;
        let clb = bind(op, &mut job, &clv)?;
        let qob = bind(op, &mut job, &qov)?;
        let words = [
            u(op, total_rows)?,
            u(op, dims.heads)?,
            u(op, dims.kv_heads)?,
            head_dim,
            u(op, dims.block_size)?,
            u(op, dims.max_blocks_per_seq)?,
            scale.to_bits(),
            u(op, dims.window.unwrap_or(0))?,
            dtype_tag,
            u(op, dims.num_seqs)?,
        ];
        job.dispatch(
            &PAGED_ATTN_K,
            &words,
            &[&qb, &kb, &vb, &btb, &clb, &qob, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    fn linear_bias_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.linear_bias_forward_impl(input, weight, bias)
    }

    fn linear_bias_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        self.require_exact("linear_bias_backward")?;
        self.linear_bias_backward_impl(input, weight, bias, grad_output)
    }

    fn layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("layer_norm_forward")?;
        self.layer_norm_forward_impl(input, weight, bias, eps)
    }

    fn layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.require_exact("layer_norm_backward")?;
        self.layer_norm_backward_impl(input, weight, bias, grad_output, eps)
    }

    fn channel_layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("channel_layer_norm_forward")?;
        self.channel_layer_norm_forward_impl(input, weight, bias, eps)
    }

    fn channel_layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.require_exact("channel_layer_norm_backward")?;
        self.channel_layer_norm_backward_impl(input, weight, bias, grad_output, eps)
    }

    fn group_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("group_norm_forward")?;
        self.group_norm_forward_impl(input, weight, bias, groups, eps)
    }

    fn group_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.require_exact("group_norm_backward")?;
        self.group_norm_backward_impl(input, weight, bias, grad_output, groups, eps)
    }

    fn batch_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<BatchNormOut, OjasError> {
        self.require_exact("batch_norm_forward")?;
        self.batch_norm_forward_impl(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        )
    }

    fn batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<AffineGrad, OjasError> {
        self.require_exact("batch_norm_backward")?;
        self.batch_norm_backward_impl(
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        )
    }

    fn attention_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("attention_forward")?;
        self.attention_forward_impl(q, k, v, opts)
    }

    fn attention_forward_saving(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.require_exact("attention_forward_saving")?;
        self.attention_forward_saving_impl(q, k, v, opts)
    }

    fn attention_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        opts: AttentionOpts<'_>,
        bias_grad: bool,
    ) -> Result<AttentionGrad, OjasError> {
        self.require_exact("attention_backward")?;
        self.attention_backward_impl(q, k, v, output, lse, grad_output, opts, bias_grad)
    }

    fn conv2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("conv2d_forward")?;
        self.conv2d_forward_impl(input, weight, bias, params)
    }

    fn conv2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.require_exact("conv2d_backward")?;
        self.conv2d_backward_impl(input, weight, bias, grad_output, params)
    }

    fn conv_transpose2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("conv_transpose2d_forward")?;
        self.conv_transpose2d_forward_impl(input, weight, bias, params)
    }

    fn conv_transpose2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.require_exact("conv_transpose2d_backward")?;
        self.conv_transpose2d_backward_impl(input, weight, bias, grad_output, params)
    }

    fn max_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.require_exact("max_pool2d_forward")?;
        self.max_pool2d_forward_impl(input, kernel, stride)
    }

    fn max_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.require_exact("max_pool2d_backward")?;
        self.max_pool2d_backward_impl(input, grad_output, kernel, stride)
    }

    fn avg_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.require_exact("avg_pool2d_forward")?;
        self.avg_pool2d_forward_impl(input, kernel, stride)
    }

    fn avg_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.require_exact("avg_pool2d_backward")?;
        self.avg_pool2d_backward_impl(input, grad_output, kernel, stride)
    }

    fn interpolate_bilinear_forward(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("interpolate_bilinear_forward")?;
        self.interpolate_bilinear_forward_impl(input, out_size, align_corners)
    }

    fn interpolate_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("interpolate_bilinear_backward")?;
        self.interpolate_bilinear_backward_impl(input, grad_output, align_corners)
    }

    fn rope_interleaved_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_interleaved_forward")?;
        self.rope_interleaved_forward_impl(x, cos, sin)
    }

    fn rope_interleaved_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("rope_interleaved_backward")?;
        self.rope_interleaved_backward_impl(grad_output, cos, sin)
    }
    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("mse_loss_forward")?;
        self.mse_loss_forward_impl(pred, target)
    }

    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("mse_loss_backward")?;
        self.mse_loss_backward_impl(pred, target)
    }

    fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("l1_loss_forward")?;
        self.l1_loss_forward_impl(pred, target)
    }

    fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("l1_loss_backward")?;
        self.l1_loss_backward_impl(pred, target)
    }

    fn huber_loss_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("huber_loss_forward")?;
        self.huber_loss_forward_impl(pred, target, delta)
    }

    fn huber_loss_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("huber_loss_backward")?;
        self.huber_loss_backward_impl(pred, target, delta)
    }

    fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("log_sigmoid_forward")?;
        self.log_sigmoid_forward_impl(input)
    }

    fn log_sigmoid_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("log_sigmoid_backward")?;
        self.log_sigmoid_backward_impl(input, grad_output)
    }

    fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("bce_loss_forward")?;
        self.bce_loss_forward_impl(pred, target)
    }

    fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("bce_loss_backward")?;
        self.bce_loss_backward_impl(pred, target)
    }

    fn bce_loss_with_opts_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_loss_with_opts_forward")?;
        self.bce_loss_with_opts_forward_impl(pred, target, opts)
    }

    fn bce_loss_with_opts_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_loss_with_opts_backward")?;
        self.bce_loss_with_opts_backward_impl(pred, target, grad_output, opts)
    }

    fn bce_with_logits_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_with_logits_forward")?;
        self.bce_with_logits_forward_impl(logits, target)
    }

    fn bce_with_logits_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_with_logits_backward")?;
        self.bce_with_logits_backward_impl(logits, target)
    }

    fn bce_with_logits_with_opts_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_with_logits_with_opts_forward")?;
        self.bce_with_logits_with_opts_forward_impl(logits, target, opts)
    }

    fn bce_with_logits_with_opts_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("bce_with_logits_with_opts_backward")?;
        self.bce_with_logits_with_opts_backward_impl(logits, target, grad_output, opts)
    }

    fn kl_div_forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("kl_div_forward")?;
        self.kl_div_forward_impl(log_probs, targets)
    }

    fn kl_div_backward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.require_exact("kl_div_backward")?;
        self.kl_div_backward_impl(log_probs, targets)
    }

    fn nll_loss_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("nll_loss_forward")?;
        self.nll_loss_forward_impl(log_probs, targets, ignore_index)
    }

    fn nll_loss_backward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.require_exact("nll_loss_backward")?;
        self.nll_loss_backward_impl(log_probs, targets, ignore_index)
    }
}

impl BackendOptim for WgpuBackend {
    /// The global norm in one read of every gradient (`Self::global_norm`:
    /// `ceil(len / k)` fused dispatches and a finish), then four words read
    /// back (the norm and a non-finite flag), then, when the norm is over
    /// `max_norm`, every gradient scaled in place in `ceil(len / k)` more
    /// dispatches. Any fault deferred by an earlier op is reported here,
    /// before anything is scaled. `max_norm` is checked after the norm, by
    /// [`clip_scale`], as the CPU and Metal do (shape contract D13):
    /// non-finite gradients outrank a bad `max_norm`.
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        self.require_exact("clip_grad_norm")?;
        let op = CLIP;
        clip_grad_norm_dims(grads)?;
        let mut sizes = Vec::with_capacity(grads.len());
        for g in grads.iter() {
            sizes.push(self.placed(op, g)?.elems);
        }
        let (_, chunks) = self.clip_table(op, &sizes)?;
        self.groups(chunks)?;
        self.fits(op, 2 * chunks)?;
        // The status words are read in a later submission. Job scratch goes
        // back to the pool at the next submit by any thread, where another
        // caller could take and overwrite it before that read; a tensor's
        // buffer is held until `_held` drops, after the read.
        let (_held, status) = self.out(op, &[4])?;
        {
            let mut job = self.job(op);
            let mut bound = Vec::with_capacity(grads.len());
            for g in grads.iter() {
                let gv = self.placed(op, g)?;
                bound.push(bind(op, &mut job, &gv)?);
            }
            let parts: Vec<(&dyn Binding, usize)> = bound
                .iter()
                .map(|b| b as &dyn Binding)
                .zip(sizes.iter().copied())
                .collect();
            self.global_norm(op, &mut job, &parts, &status)?;
            job.commit()?;
        }
        let (words, bits, first) = self.ctx.read_observing(&status, 0, 8)?;
        self.fault_error((bits, first))?;
        let word = |i: usize| -> Result<u32, OjasError> {
            let bytes = words
                .get(i * 4..i * 4 + 4)
                .ok_or_else(|| shape(op, "short status read"))?;
            let mut raw = [0u8; 4];
            raw.copy_from_slice(bytes);
            Ok(u32::from_le_bytes(raw))
        };
        let norm = f32::from_bits(word(0)?);
        if word(1)? != 0 {
            return Err(OjasError::NonFinite { op: op.name() });
        }
        let scale = clip_scale(max_norm, norm)?;
        if scale < 1.0 {
            let mut raws = Vec::with_capacity(grads.len());
            for g in grads.iter_mut() {
                raws.push(exclusive(op, g)?);
            }
            self.scale_multi(op, &raws, &sizes, scale)?;
        }
        Ok(norm)
    }

    /// In place on the device when `grad` solely owns its buffer from byte
    /// 0; a shared `grad` (or a view further in) is replaced by the product,
    /// as the trait default does, and the buffer it shared is not written.
    /// A non-finite product surfaces as `NonFinite` naming `scale_grad` at
    /// the next sync point.
    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        let op = SCALE;
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: op.name() });
        }
        let n = scale_grad_dims(grad)?;
        self.placed(op, grad)?;
        if grad.byte_offset() == 0 && grad.device_buffer_mut().is_ok() {
            let raw = exclusive(op, grad)?;
            return self.scale_multi(op, &[raw], &[n], scale);
        }
        let mut out = {
            let gv = self.placed(op, grad)?;
            self.pointwise(op, &SCALE_K, &[&gv], 1, &[scale.to_bits()])?
        };
        *grad = out.pop().ok_or_else(|| shape(op, "no output"))?;
        Ok(())
    }

    /// `acc += grad` in `acc`'s own buffer when `acc` solely owns it from
    /// byte 0; otherwise the sum goes to a new buffer that replaces `acc`
    /// (other handles keep the old values). A non-finite sum is deferred like
    /// every wgpu fault: `Ok` here, `NonFinite` naming this op at the next
    /// sync point, and `acc` is then invalid (the trait's rule for a
    /// deferring backend). Shape, dtype and placement are refused first.
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        let op = ACC;
        let n = accumulate_grad_dims(acc, grad)?;
        self.placed(op, acc)?;
        let gv = self.placed(op, grad)?;
        let grid = self.lanes(n)?;
        match exclusive(op, acc) {
            Ok(ab) => {
                let mut job = self.job(op);
                let gb = bind(op, &mut job, &gv)?;
                job.dispatch(&ADD_INPLACE, &[u(op, n)?], &[&gb, &ab], grid)?;
                job.commit()
            }
            // Shared, or a view that does not start at byte 0.
            Err(OjasError::Shape { .. }) => {
                let av = self.placed(op, acc)?;
                let mut out = self.pointwise(op, &ADD_FWD, &[&av, &gv], 1, &[])?;
                *acc = out.pop().ok_or_else(|| shape(op, "no output"))?;
                Ok(())
            }
            Err(other) => Err(other),
        }
    }

    /// In place on `param`, `moment1` and `moment2`, which must each be the
    /// sole owner of their device buffer. `adam_check` computes every
    /// element's step into a per-call status word and `adam_apply` writes
    /// only if that word is clear, so a step with any non-finite value
    /// changes nothing and copies nothing. A non-finite value of this call
    /// still returns `Ok(())` and surfaces as [`OjasError::NonFinite`] at the
    /// next sync point, naming `adamw_step` unless an op recorded earlier
    /// faulted first (see the module docs). A call made while the context
    /// already holds an uncaptured wgpu error, a lost device, or a fault a
    /// boundary deferred to the shared pair is refused with that error
    /// before anything is recorded: the parameter and moments are unchanged.
    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        let op = ADAM;
        let n = adamw_step_dims(param, grad, moment1, moment2)?;
        self.placed(op, param)?;
        let gv = self.placed(op, grad)?;
        self.placed(op, moment1)?;
        self.placed(op, moment2)?;
        let s = AdamWScalars::new(config, step)?;
        let grid = self.lanes(n)?;
        // Bit 0: the decay multiply runs. Bit 1: torch's low-weight `lerp`.
        // The branch is torch's, tested on the f32 weight the kernel holds
        // (word 5), and word 4 is `1 - weight` in f32: Metal's form
        // (ft-9c13f472 D5), not `f32(beta1)`.
        let flags = u32::from(s.decays) | (u32::from(s.lerp_low_f32()) << 1);
        let words = [
            u(op, n)?,
            (s.step_size as f32).to_bits(),
            (s.bc2_sqrt as f32).to_bits(),
            (s.eps as f32).to_bits(),
            s.lerp_high_f32().to_bits(),
            s.lerp_weight_f32().to_bits(),
            (s.beta2 as f32).to_bits(),
            (s.one_minus_b2 as f32).to_bits(),
            (s.decay as f32).to_bits(),
            flags,
            1.0f32.to_bits(),
        ];
        let pb = exclusive(op, param)?;
        let mb = exclusive(op, moment1)?;
        let vb = exclusive(op, moment2)?;
        // Nothing is recorded while an error or a fault is already pending.
        self.refuse_if_pending()?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let status = job.scratch(16)?;
        job.clear(&status);
        if self.numerics == Numerics::Exact {
            // Fixed-order f64 scalars, as `CpuBackend` under `Numerics::Exact`
            // forms them, so the update is bit-identical to the host.
            let f64_scalars: [f64; 8] = [
                s.step_size,
                s.bc2_sqrt,
                s.eps,
                1.0 - s.one_minus_b1,
                s.one_minus_b1,
                s.beta2,
                s.one_minus_b2,
                s.decay,
            ];
            let mut bytes = [0u8; 64];
            for (idx, val) in f64_scalars.iter().enumerate() {
                let bits = val.to_bits();
                let hi = (bits >> 32) as u32;
                let lo = bits as u32;
                bytes[idx * 8..idx * 8 + 4].copy_from_slice(&hi.to_ne_bytes());
                bytes[idx * 8 + 4..idx * 8 + 8].copy_from_slice(&lo.to_ne_bytes());
            }
            let coeff_buf = job.scratch(64)?;
            self.ctx.queue().write_buffer(&coeff_buf, 0, &bytes);
            let exact_flags = u32::from(s.decays) | (u32::from(s.one_minus_b1 < 0.5) << 1);
            let exact_words = [u(op, n)?, exact_flags];
            job.dispatch(
                &EXACT_ADAMW_CHECK,
                &exact_words,
                &[&gb, &pb, &mb, &vb, &coeff_buf, &status],
                grid,
            )?;
            job.dispatch(
                &EXACT_ADAMW_APPLY,
                &exact_words,
                &[&gb, &pb, &mb, &vb, &coeff_buf, &status],
                grid,
            )?;
        } else {
            job.dispatch(&ADAM_CHECK, &words, &[&gb, &pb, &mb, &vb, &status], grid)?;
            job.dispatch(&ADAM_APPLY, &words, &[&gb, &pb, &mb, &vb, &status], grid)?;
        }
        job.commit()
    }

    fn adamw_step_batch(
        &self,
        entries: &mut [ojas_core::AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.require_exact("adamw_step_batch")?;
        let op = ADAM_BATCH;
        let lens = adamw_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        let mut prepared = Vec::with_capacity(entries.len());
        for (e, &n) in entries.iter().zip(lens.iter()) {
            self.placed(op, e.param)?;
            self.placed(op, e.grad)?;
            self.placed(op, e.moment1)?;
            self.placed(op, e.moment2)?;
            let s = AdamWScalars::new(e.config, step)?;
            let grid = self.lanes(n)?;
            let flags = u32::from(s.decays) | (u32::from(s.lerp_low_f32()) << 1);
            let words = [
                u(op, n)?,
                (s.step_size as f32).to_bits(),
                (s.bc2_sqrt as f32).to_bits(),
                (s.eps as f32).to_bits(),
                s.lerp_high_f32().to_bits(),
                s.lerp_weight_f32().to_bits(),
                (s.beta2 as f32).to_bits(),
                (s.one_minus_b2 as f32).to_bits(),
                (s.decay as f32).to_bits(),
                flags,
                grad_scale.to_bits(),
            ];
            prepared.push((words, grid));
        }
        let mut bufs = Vec::with_capacity(entries.len());
        for e in entries.iter_mut() {
            let pb = exclusive(op, e.param)?;
            let mb = exclusive(op, e.moment1)?;
            let vb = exclusive(op, e.moment2)?;
            bufs.push((pb, mb, vb));
        }
        self.refuse_if_pending()?;
        let mut job = self.job(op);
        let mut gbs = Vec::with_capacity(entries.len());
        for e in entries.iter() {
            let gv = self.placed(op, e.grad)?;
            gbs.push(bind(op, &mut job, &gv)?);
        }
        let status = job.scratch(16)?;
        job.clear(&status);
        // Pass 1: check every entry into one shared status word before writing anything.
        for (((words, grid), (pb, mb, vb)), gb) in prepared.iter().zip(bufs.iter()).zip(gbs.iter())
        {
            job.dispatch(&ADAM_CHECK, words, &[gb, pb, mb, vb, &status], *grid)?;
        }
        // Pass 2: apply all entries in place only if status[0] == 0.
        for (((words, grid), (pb, mb, vb)), gb) in prepared.iter().zip(bufs.iter()).zip(gbs.iter())
        {
            job.dispatch(&ADAM_APPLY, words, &[gb, pb, mb, vb, &status], *grid)?;
        }
        job.commit()
    }

    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.require_exact("check_grads_finite")?;
        let op = CHECK_GRADS_FINITE_OP;
        let lens = check_grads_finite_dims(grads, max_abs)?;
        if grads.is_empty() {
            return Ok(());
        }
        let mut grids = Vec::with_capacity(grads.len());
        for (&g, &n) in grads.iter().zip(lens.iter()) {
            self.placed(op, g)?;
            grids.push((u(op, n)?, self.lanes(n)?));
        }
        let (has_limit, limit_bits) = match max_abs {
            Some(limit) => (1u32, limit.to_bits()),
            None => (0u32, 0u32),
        };
        let (_held, status) = self.out(op, &[4])?;
        {
            let mut job = self.job(op);
            job.clear(&status);
            for (&g, &(n_u, grid)) in grads.iter().zip(grids.iter()) {
                let gv = self.placed(op, g)?;
                let gb = bind(op, &mut job, &gv)?;
                job.dispatch(
                    &CHECK_GRADS_FINITE,
                    &[n_u, has_limit, limit_bits],
                    &[&gb, &status],
                    grid,
                )?;
            }
            job.commit()?;
        }
        let (words, bits, first) = self.ctx.read_observing(&status, 0, 4)?;
        self.fault_error((bits, first))?;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(
            words
                .get(0..4)
                .ok_or_else(|| shape(op, "short status read"))?,
        );
        if u32::from_le_bytes(raw) != 0 {
            return Err(OjasError::NonFinite { op: op.name() });
        }
        Ok(())
    }

    /// Newton-Schulz with the CPU reference's semantics: Nesterov
    /// momentum, Frobenius normalization with [`MUON_NS_EPS`] added to the
    /// norm, five steps with [`MUON_NS5_A`]/[`MUON_NS5_B`]/[`MUON_NS5_C`] on
    /// the wide orientation (a tall matrix is transposed first and back
    /// after), scale `max(1, rows/cols)^0.5`, and decoupled decay.
    /// [`Ns5Precision::Bf16`] is stock nanolab's iteration as the CPU runs
    /// it: the update, the norm, `norm + eps`, the division, each GEMM
    /// output and each scalar multiple and sum rounded to bf16, with the
    /// f32 GEMMs on those bf16 values. Only a GEMM's summation order differs
    /// from the CPU's.
    ///
    /// In place on `param` and `momentum`, which must each be the sole owner
    /// of their device buffer. Everything is computed into scratch with a
    /// per-call fault word; a final kernel writes the new state only if that
    /// word is clear. Otherwise nothing changes and the fault surfaces as
    /// [`OjasError::NonFinite`] at the next sync point, as for AdamW.
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.require_exact("muon_ns5_step")?;
        let op = MUON;
        let d = muon_ns5_step_dims(param, grad, momentum)?;
        let (rows, cols) = (d.rows, d.cols);
        require_ns5(5)?;
        let bf16 = config.ns5 == Ns5Precision::Bf16;
        self.placed(op, param)?;
        let gv = self.placed(op, grad)?;
        self.placed(op, momentum)?;
        let scalars = [config.lr, config.momentum, config.weight_decay];
        if scalars.iter().any(|v| !v.is_finite()) {
            return Err(OjasError::NonFinite { op: op.name() });
        }
        for (name, value) in [
            ("lr", config.lr),
            ("momentum", config.momentum),
            ("weight_decay", config.weight_decay),
        ] {
            if value < 0.0 {
                return Err(OjasError::OutOfRange {
                    op: op.name(),
                    detail: format!("{name} {value} is negative"),
                });
            }
        }
        let n = product(op, &[rows, cols])?;
        // Newton-Schulz runs on the wide orientation [r, c], r <= c.
        let tall = rows > cols;
        let (r, c) = if tall { (cols, rows) } else { (rows, cols) };
        let rr = product(op, &[r, r])?;
        let grid = self.lanes(n)?;
        self.lanes(rr)?;
        self.fits(op, n)?;
        self.fits(op, rr)?;
        let scale = (rows as f64 / cols as f64).max(1.0).sqrt();
        let alpha = (-config.lr * scale) as f32;
        let decays = config.weight_decay != 0.0;
        let decay = (1.0 - config.lr * config.weight_decay) as f32;
        let mom = config.momentum as f32;
        let (a, b, cc) = (MUON_NS5_A as f32, MUON_NS5_B as f32, MUON_NS5_C as f32);

        let pb = exclusive(op, param)?;
        let mb = exclusive(op, momentum)?;
        // Nothing is recorded while an error or a fault is already pending.
        self.refuse_if_pending()?;
        let bytes = (n as u64) * 4;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let local = job.scratch(HOLD_SLOT_BYTES)?;
        let norm = job.scratch(16)?;
        let buf = job.scratch(bytes)?;
        let upd = job.scratch(bytes)?;
        let mut x = job.scratch(bytes)?;
        let mut x_next = job.scratch(bytes)?;
        let bx = job.scratch(bytes)?;
        let am = job.scratch((rr as u64) * 4)?;
        let a2 = job.scratch((rr as u64) * 4)?;
        let bm = job.scratch((rr as u64) * 4)?;

        job.local_fault(&local);
        job.dispatch(
            &MUON_MOMENTUM,
            &[u(op, n)?, mom.to_bits(), u32::from(config.nesterov)],
            &[&gb, &mb, &buf, &upd],
            grid,
        )?;
        // `X = G.bfloat16()`: the update is rounded before its norm.
        if bf16 {
            self.round_in_place(op, &mut job, n, &upd)?;
        }
        let src = if tall {
            let t = job.scratch(bytes)?;
            self.permute_into(op, &mut job, &upd, &t, &[rows, cols], &[1, 0])?;
            t
        } else {
            upd.clone()
        };
        self.global_norm(op, &mut job, &[(&src, n)], &norm)?;
        job.dispatch(
            if bf16 {
                &MUON_NORMALIZE_BF16
            } else {
                &MUON_NORMALIZE
            },
            &[u(op, n)?, (MUON_NS_EPS as f32).to_bits()],
            &[&src, &x, &norm],
            grid,
        )?;
        // Under bf16 each GEMM output is rounded before the combination
        // reads it, and each combination rounds its products and its sum:
        // B = r(r(b A) + r(c r(A A))), X' = r(r(a X) + r(B X)), the CPU's
        // order (ojas-cpu/src/optim.rs `newton_schulz`).
        let comb = if bf16 {
            Self::lincomb_bf16
        } else {
            Self::lincomb
        };
        for _ in 0..5 {
            // A = X X^T, A2 = A A, B = b A + c A2, X' = a X + B X.
            self.gemm(op, &mut job, Mm::Nt, &x, &x, &am, (r, r, c), [c, 1, 1, c])?;
            if bf16 {
                self.round_in_place(op, &mut job, rr, &am)?;
            }
            self.gemm(op, &mut job, Mm::Nn, &am, &am, &a2, (r, r, r), [r, 1, r, 1])?;
            if bf16 {
                self.round_in_place(op, &mut job, rr, &a2)?;
            }
            comb(self, op, &mut job, rr, b, &am, cc, &a2, &bm)?;
            self.gemm(op, &mut job, Mm::Nn, &bm, &x, &bx, (r, c, r), [r, 1, c, 1])?;
            if bf16 {
                self.round_in_place(op, &mut job, n, &bx)?;
            }
            comb(self, op, &mut job, n, a, &x, 1.0, &bx, &x_next)?;
            std::mem::swap(&mut x, &mut x_next);
        }
        let ortho = if tall {
            let t = job.scratch(bytes)?;
            self.permute_into(op, &mut job, &x, &t, &[r, c], &[1, 0])?;
            t
        } else {
            x
        };
        let new_p = job.scratch(bytes)?;
        job.dispatch(
            &MUON_APPLY,
            &[
                u(op, n)?,
                alpha.to_bits(),
                decay.to_bits(),
                u32::from(decays),
            ],
            &[&pb, &ortho, &new_p],
            grid,
        )?;
        job.global_fault();
        job.dispatch(
            &MUON_COMMIT,
            &[u(op, n)?],
            &[&new_p, &buf, &pb, &mb, &local],
            grid,
        )?;
        job.commit()
    }

    fn sgd_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum_buf: Option<&mut Tensor>,
        step: u64,
        config: ojas_core::SgdConfig,
    ) -> Result<(), OjasError> {
        self.require_exact("sgd_step")?;
        let op = SGD_OP;
        let n = ojas_core::shapes::sgd_step_dims(param, grad, momentum_buf.as_deref())?;
        self.placed(op, param)?;
        let gv = self.placed(op, grad)?;
        if let Some(buf) = momentum_buf.as_deref() {
            self.placed(op, buf)?;
        }
        ojas_core::backend_contract::check_sgd(config, momentum_buf.is_some())?;
        let grid = self.lanes(n)?;
        let use_mom = config.momentum != 0.0;
        let flags = u32::from(config.weight_decay != 0.0)
            | (u32::from(use_mom) << 1)
            | (u32::from(step == 0) << 2)
            | (u32::from(config.nesterov) << 3);
        let words = [
            u(op, n)?,
            (config.lr as f32).to_bits(),
            (config.momentum as f32).to_bits(),
            ((1.0 - config.dampening) as f32).to_bits(),
            (config.weight_decay as f32).to_bits(),
            flags,
        ];
        let pb = exclusive(op, param)?;
        let mb = if use_mom {
            Some(exclusive(op, momentum_buf.expect("checked"))?)
        } else {
            None
        };
        self.refuse_if_pending()?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let status = job.scratch(16)?;
        job.clear(&status);
        let dummy = if mb.is_none() {
            Some(job.scratch(4)?)
        } else {
            None
        };
        let mb_ref = mb.as_ref().or(dummy.as_ref()).expect("bound");
        job.dispatch(&SGD_CHECK, &words, &[&gb, &pb, mb_ref, &status], grid)?;
        job.dispatch(&SGD_APPLY, &words, &[&gb, &pb, mb_ref, &status], grid)?;
        job.commit()
    }

    fn adam_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: ojas_core::AdamConfig,
    ) -> Result<(), OjasError> {
        self.require_exact("adam_step")?;
        let op = ADAM_L2_OP;
        let n = ojas_core::shapes::adam_step_dims(param, grad, moment1, moment2)?;
        self.placed(op, param)?;
        let gv = self.placed(op, grad)?;
        self.placed(op, moment1)?;
        self.placed(op, moment2)?;
        let s = AdamWScalars::from_adam(config, step)?;
        let grid = self.lanes(n)?;
        let flags = u32::from(config.weight_decay != 0.0) | (u32::from(s.lerp_low_f32()) << 1);
        let words = [
            u(op, n)?,
            (s.step_size as f32).to_bits(),
            (s.bc2_sqrt as f32).to_bits(),
            (s.eps as f32).to_bits(),
            s.lerp_high_f32().to_bits(),
            s.lerp_weight_f32().to_bits(),
            (s.beta2 as f32).to_bits(),
            (s.one_minus_b2 as f32).to_bits(),
            (config.weight_decay as f32).to_bits(),
            flags,
        ];
        let pb = exclusive(op, param)?;
        let mb = exclusive(op, moment1)?;
        let vb = exclusive(op, moment2)?;
        self.refuse_if_pending()?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let status = job.scratch(16)?;
        job.clear(&status);
        job.dispatch(&ADAM_L2_CHECK, &words, &[&gb, &pb, &mb, &vb, &status], grid)?;
        job.dispatch(&ADAM_L2_APPLY, &words, &[&gb, &pb, &mb, &vb, &status], grid)?;
        job.commit()
    }

    fn rmsprop_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        square_avg: &mut Tensor,
        momentum_buf: Option<&mut Tensor>,
        grad_avg: Option<&mut Tensor>,
        config: ojas_core::RmspropConfig,
    ) -> Result<(), OjasError> {
        self.require_exact("rmsprop_step")?;
        let op = RMSPROP_OP;
        let n = ojas_core::shapes::rmsprop_step_dims(
            param,
            grad,
            square_avg,
            momentum_buf.as_deref(),
            grad_avg.as_deref(),
        )?;
        self.placed(op, param)?;
        let gv = self.placed(op, grad)?;
        self.placed(op, square_avg)?;
        if let Some(buf) = momentum_buf.as_deref() {
            self.placed(op, buf)?;
        }
        if let Some(ga) = grad_avg.as_deref() {
            self.placed(op, ga)?;
        }
        ojas_core::backend_contract::check_rmsprop(
            config,
            momentum_buf.is_some(),
            grad_avg.is_some(),
        )?;
        let grid = self.lanes(n)?;
        let use_mom = config.momentum > 0.0;
        let flags = u32::from(config.weight_decay != 0.0)
            | (u32::from(use_mom) << 1)
            | (u32::from(config.centered) << 2);
        let words = [
            u(op, n)?,
            (config.lr as f32).to_bits(),
            (config.alpha as f32).to_bits(),
            ((1.0 - config.alpha) as f32).to_bits(),
            (config.eps as f32).to_bits(),
            (config.weight_decay as f32).to_bits(),
            (config.momentum as f32).to_bits(),
            flags,
        ];
        let pb = exclusive(op, param)?;
        let vb = exclusive(op, square_avg)?;
        let mb = if use_mom {
            Some(exclusive(op, momentum_buf.expect("checked"))?)
        } else {
            None
        };
        let gab = if config.centered {
            Some(exclusive(op, grad_avg.expect("checked"))?)
        } else {
            None
        };
        self.refuse_if_pending()?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let status = job.scratch(16)?;
        job.clear(&status);
        let dummy_m = if mb.is_none() {
            Some(job.scratch(4)?)
        } else {
            None
        };
        let dummy_g = if gab.is_none() {
            Some(job.scratch(4)?)
        } else {
            None
        };
        let mb_ref = mb.as_ref().or(dummy_m.as_ref()).expect("bound");
        let gab_ref = gab.as_ref().or(dummy_g.as_ref()).expect("bound");
        job.dispatch(
            &RMSPROP_CHECK,
            &words,
            &[&gb, &pb, &vb, mb_ref, &status, gab_ref],
            grid,
        )?;
        job.dispatch(
            &RMSPROP_APPLY,
            &words,
            &[&gb, &pb, &vb, mb_ref, &status, gab_ref],
            grid,
        )?;
        job.commit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::backend_contract::RMS_NORM_EPS;
    use ojas_cpu::CpuBackend;

    const ELEMENT_ABS_TOL: f64 = 1.0e-4;

    /// The shared comparator: a non-finite value never measures as close.
    fn max_abs(a: &[f32], b: &[f32]) -> f64 {
        ojas_kernels::max_abs(a, b).expect("equal lengths")
    }

    #[test]
    fn a_failed_read_keeps_the_fault_for_the_next_sync() {
        // Pre-fix, the read cleared the device fault word in the submission
        // that copied it, so a read that failed afterwards lost the fault and
        // the next sync reported Ok.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let x = gpu
            .upload(&Tensor::from_f32(&[f32::INFINITY, 1.0], &[2], &budget).unwrap())
            .unwrap();
        let _y = gpu.silu_forward(&x).unwrap();
        gpu.ctx.fail_next_read();
        assert!(matches!(gpu.sync(), Err(OjasError::Backend { .. })));
        match gpu.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "silu_forward"),
            other => panic!("the fault was lost with the failed read: {other:?}"),
        }
        gpu.sync().expect("reported once, then clear");
    }

    #[test]
    fn rms_backward_weight_matches_cpu() {
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let x = Tensor::from_f32(
            &[0.5, -0.25, 1.0, 0.0, 0.2, -0.7, 0.3, -1.2],
            &[2, 4],
            &budget,
        )
        .unwrap();
        let w = Tensor::from_f32(&[1.0, 0.5, -0.5, 2.0], &[4], &budget).unwrap();
        let gy = Tensor::from_f32(
            &[0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.0, 0.5],
            &[2, 4],
            &budget,
        )
        .unwrap();
        let (cpu_dx, cpu_dw) = cpu.rms_norm_backward(&x, &w, &gy, RMS_NORM_EPS).unwrap();
        let before = budget.device_readbacks();
        let (gpu_dx, gpu_dw) = gpu
            .rms_norm_backward(
                &gpu.upload(&x).unwrap(),
                &gpu.upload(&w).unwrap(),
                &gpu.upload(&gy).unwrap(),
                RMS_NORM_EPS,
            )
            .unwrap();
        assert_eq!(
            budget.device_readbacks(),
            before,
            "rms backward read a tensor back"
        );
        let dw = gpu.download(&gpu_dw).unwrap().to_f32_vec().unwrap();
        let dx = gpu.download(&gpu_dx).unwrap().to_f32_vec().unwrap();
        // Positive control: the two downloads are counted on this budget.
        assert_eq!(budget.device_readbacks().0, before.0 + 2);
        assert!(
            dw.iter().any(|value| value.abs() > 1e-6),
            "weight gradient is all zeros: {dw:?}"
        );
        let cpu_dw = cpu_dw.to_f32_vec().unwrap();
        let cpu_dx = cpu_dx.to_f32_vec().unwrap();
        assert!(
            max_abs(&dw, &cpu_dw) <= ELEMENT_ABS_TOL,
            "dW {dw:?} vs {cpu_dw:?}"
        );
        assert!(
            max_abs(&dx, &cpu_dx) <= ELEMENT_ABS_TOL,
            "dx {dx:?} vs {cpu_dx:?}"
        );
    }

    /// The raw buffer behind a tensor this backend uploaded.
    fn raw_of(t: &Tensor) -> wgpu::Buffer {
        t.device_buffer()
            .and_then(|d| d.as_any().downcast_ref::<WgpuBuffer>())
            .expect("a wgpu tensor")
            .raw()
            .expect("a live buffer")
            .clone()
    }

    /// Record `check_finite` over the first `n` floats of `buf` under fault
    /// id `id`, as an op of that index would raise.
    fn raise_as(gpu: &WgpuBackend, id: u32, buf: &wgpu::Buffer, n: usize) {
        let mut job = gpu.ctx.job(&gpu.budget, id);
        job.dispatch(&CHECK_FINITE, &[n as u32], &[buf], gpu.lanes(n).unwrap())
            .unwrap();
        job.commit().unwrap();
    }

    /// A job of more dispatches than the parameter ring holds is split
    /// into submissions, and every dispatch still runs with its own words:
    /// values move between two buffers, each step scaled alternately by 2
    /// and 0.5, so an odd count leaves them doubled in the second buffer,
    /// and any dispatch that read another's slot would not.
    #[test]
    fn a_job_past_the_parameter_ring_keeps_every_dispatchs_words() {
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let up = |v: &[f32]| {
            gpu.upload(&Tensor::from_f32(v, &[v.len()], &budget).unwrap())
                .unwrap()
        };
        let (a, b) = (up(&[3.0, -5.0]), up(&[0.0, 0.0]));
        let (ra, rb) = (raw_of(&a), raw_of(&b));
        let n = 2 * crate::context::PARAM_SLOTS + 501;
        let before = gpu.ctx.stats().submits;
        let mut job = gpu.ctx.job(&gpu.budget, 0);
        for i in 0..n {
            let s: f32 = if i % 2 == 0 { 2.0 } else { 0.5 };
            let (src, dst) = if i % 2 == 0 { (&ra, &rb) } else { (&rb, &ra) };
            job.dispatch(
                &MUON_LINCOMB,
                &[2, s.to_bits(), 0f32.to_bits()],
                &[src, src, dst],
                (1, 1, 1),
            )
            .unwrap();
        }
        job.commit().unwrap();
        gpu.sync().unwrap();
        assert!(
            gpu.ctx.stats().submits - before >= 3,
            "the ring split the job"
        );
        assert_eq!(
            gpu.download(&b).unwrap().to_f32_vec().unwrap(),
            [6.0, -10.0]
        );
    }

    #[test]
    fn fault_ids_at_both_ends_of_both_mask_words_land_on_their_own_bit() {
        // Pre-fix, the fault word was one u32 mask holding exactly 32 ops:
        // an op of index 32 had no bit, so cast_bf16 ran with mask 0 and a
        // 33rd op could never report a fault.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let bad = gpu
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap())
            .unwrap();
        let buf = raw_of(&bad);
        for id in [
            1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 192, FAULT_OPS,
        ] {
            raise_as(&gpu, id, &buf, 2);
            gpu.ctx.sync().unwrap();
            let (bits, first) = gpu.ctx.take_faults();
            assert_eq!(bits, FaultMask::bit(id), "id {id}: mask {bits:#x}");
            assert_eq!(first, id, "id {id}");
        }
        // Every read released exactly what it saw: nothing is held over.
        gpu.ctx.sync().unwrap();
        assert_eq!(gpu.ctx.take_faults(), (FaultMask::ZERO, 0));
    }

    #[test]
    fn a_read_that_saw_a_fault_reports_it_to_its_own_caller_whatever_another_clone_does() {
        // Pre-fix, whichever clone took the one shared pair first emptied it
        // and the reader whose copy held faulted values returned Ok.
        let budget = Budget::new(1 << 20);
        let a = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let b = WgpuBackend::with_context(a.ctx.clone(), budget.clone());
        a.sync().unwrap();
        let bad = a
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap())
            .unwrap();
        let id = CAST.fault_id();
        raise_as(&a, id, &raw_of(&bad), 2);
        // A's read observes the fault and hands it to A.
        let seen = a.ctx.sync_observed().unwrap();
        assert_eq!(seen, (FaultMask::bit(id), id));
        // Another clone syncs before A reports: the observation is A's, not
        // shared, so B is not told it and the pair holds nothing to take.
        let other = std::thread::scope(|s| s.spawn(|| b.sync()).join().unwrap());
        assert!(other.is_ok(), "{other:?}");
        let own = a.fault_error(seen);
        assert!(
            matches!(own, Err(OjasError::NonFinite { op: "cast_bf16" })),
            "the reader returned Ok with faulted values: {own:?}"
        );
        a.sync().expect("reported once");
    }

    #[test]
    fn a_direct_read_without_a_report_leaves_nothing_stale() {
        // Pre-fix, `Tensor::to_host` kept a per-thread copy that nothing took:
        // after another thread reported the fault, this thread's unrelated
        // sync returned a false NonFinite. (Adversary A1.)
        let budget = Budget::new(1 << 20);
        let a = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let b = WgpuBackend::with_context(a.ctx.clone(), budget.clone());
        a.sync().unwrap();
        let bad = a
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap())
            .unwrap();
        raise_as(&a, CAST.fault_id(), &raw_of(&bad), 2);
        let _host = bad.to_host(&budget).expect("a direct read");
        let other = std::thread::scope(|s| s.spawn(|| b.sync()).join().unwrap());
        assert!(
            matches!(other, Err(OjasError::NonFinite { .. })),
            "{other:?}"
        );
        let mine = a.sync();
        assert!(mine.is_ok(), "a stale copy gave a false Err: {mine:?}");
    }

    #[test]
    fn a_direct_read_without_a_report_does_not_refuse_an_adamw_step() {
        // Adversary A1b: the same stale copy refused a step.
        let budget = Budget::new(1 << 20);
        let a = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let b = WgpuBackend::with_context(a.ctx.clone(), budget.clone());
        a.sync().unwrap();
        let up = |v: &[f32]| {
            a.upload(&Tensor::from_f32(v, &[v.len()], &budget).unwrap())
                .unwrap()
        };
        let (mut p, g) = (up(&[1.0; 8]), up(&[0.5; 8]));
        let (mut m, mut v) = (up(&[0.0; 8]), up(&[0.0; 8]));
        let bad = up(&[f32::NAN, 1.0]);
        raise_as(&a, CAST.fault_id(), &raw_of(&bad), 2);
        let _host = bad.to_host(&budget).expect("a direct read");
        let other = std::thread::scope(|s| s.spawn(|| b.sync()).join().unwrap());
        assert!(
            matches!(other, Err(OjasError::NonFinite { .. })),
            "{other:?}"
        );
        let cfg = AdamWConfig::nanolab(1e-2, 0.1);
        let r = a.adamw_step(&mut p, &g, &mut m, &mut v, 1, cfg);
        assert!(r.is_ok(), "the step was refused by a stale fault: {r:?}");
    }

    #[test]
    fn a_refused_adamw_step_records_and_charges_nothing() {
        // Adversary A6, which held: a refusal touches no counter.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let up = |v: &[f32]| {
            gpu.upload(&Tensor::from_f32(v, &[v.len()], &budget).unwrap())
                .unwrap()
        };
        let (mut p, g) = (up(&[1.0; 8]), up(&[0.5; 8]));
        let (mut m, mut v) = (up(&[0.0; 8]), up(&[0.0; 8]));
        gpu.ctx.push_uncaptured("pending");
        let (s0, live0) = (gpu.ctx.stats(), budget.live_bytes().unwrap());
        for _ in 0..3 {
            let cfg = AdamWConfig::nanolab(1e-2, 0.1);
            assert!(gpu.adamw_step(&mut p, &g, &mut m, &mut v, 1, cfg).is_err());
        }
        let (s1, live1) = (gpu.ctx.stats(), budget.live_bytes().unwrap());
        assert_eq!(s0.dispatches, s1.dispatches);
        assert_eq!(s0.submits, s1.submits);
        assert_eq!(s0.reads, s1.reads);
        assert_eq!(live0, live1);
    }

    #[test]
    fn download_counts_one_readback_of_its_bytes() {
        // The direct read must keep the accounting `Tensor::to_host` does.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let x = gpu
            .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap())
            .unwrap();
        let (calls0, bytes0) = budget.device_readbacks();
        let host = gpu.download(&x).unwrap();
        let (calls1, bytes1) = budget.device_readbacks();
        assert_eq!(host.to_f32_vec().unwrap(), [1.0, 2.0]);
        assert_eq!((calls1 - calls0, bytes1 - bytes0), (1, 8));
    }

    #[test]
    fn raisers_and_syncers_over_one_context_never_tear_or_lose_a_fault() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let bad = gpu
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap())
            .unwrap();
        let buf = raw_of(&bad);
        let ids = [1u32, 9, 33, 64, 65, 97, 128, 129, FAULT_OPS];
        let done = AtomicBool::new(false);
        let mut reports: Vec<(FaultMask, u32)> = Vec::new();
        std::thread::scope(|s| {
            let syncers: Vec<_> = (0..3)
                .map(|_| {
                    s.spawn(|| {
                        let mut seen = Vec::new();
                        while !done.load(Ordering::Acquire) {
                            let own = gpu.ctx.sync_observed().unwrap();
                            let (bits, first) = gpu.ctx.take_faults();
                            seen.push((own.0 | bits, if first != 0 { first } else { own.1 }));
                        }
                        seen
                    })
                })
                .collect();
            let raisers: Vec<_> = ids
                .iter()
                .map(|&id| {
                    let (gpu, buf) = (&gpu, &buf);
                    s.spawn(move || {
                        for _ in 0..25 {
                            raise_as(gpu, id, buf, 2);
                        }
                    })
                })
                .collect();
            for r in raisers {
                r.join().unwrap();
            }
            done.store(true, Ordering::Release);
            for t in syncers {
                reports.extend(t.join().unwrap());
            }
        });
        gpu.ctx.sync().unwrap();
        reports.push(gpu.ctx.take_faults());
        let raised = ids
            .iter()
            .fold(FaultMask::ZERO, |m, &id| m | FaultMask::bit(id));
        let mut union = FaultMask::ZERO;
        for (bits, first) in reports {
            assert_eq!(
                bits.is_empty(),
                first == 0,
                "torn pair ({bits:#x}, {first})"
            );
            if first != 0 {
                assert!(bits.contains_bit(first), "{first} not in {bits:#x}");
            }
            assert_eq!(
                bits & !raised,
                FaultMask::ZERO,
                "a fault nobody raised: {bits:#x}"
            );
            union |= bits;
        }
        assert_eq!(union, raised, "a raised fault was never reported");
    }

    #[test]
    fn adamw_step_refuses_while_a_fault_or_an_uncaptured_error_is_pending() {
        // Pre-fix, adamw_step ended at job.commit() and returned Ok whatever
        // was pending, and the step was recorded and applied.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let cfg = AdamWConfig::nanolab(1e-2, 0.1);
        let up = |v: &[f32]| {
            gpu.upload(&Tensor::from_f32(v, &[v.len()], &budget).unwrap())
                .unwrap()
        };
        let host = |t: &Tensor| gpu.download(t).unwrap().to_f32_vec().unwrap();
        let (mut p, g) = (up(&[1.0; 8]), up(&[0.5; 8]));
        let (mut m, mut v) = (up(&[0.0; 8]), up(&[0.0; 8]));
        let before = host(&p);
        let bad = up(&[f32::NAN, 1.0]);

        // A fault a read has already seen, and nobody has reported yet.
        raise_as(&gpu, CAST.fault_id(), &raw_of(&bad), 2);
        gpu.ctx.sync().unwrap();
        let r = gpu.adamw_step(&mut p, &g, &mut m, &mut v, 1, cfg);
        assert!(
            matches!(r, Err(OjasError::NonFinite { op: "cast_bf16" })),
            "{r:?}"
        );
        assert_eq!(host(&p), before, "a refused step changes nothing");

        // Nothing pending: the step applies.
        gpu.adamw_step(&mut p, &g, &mut m, &mut v, 1, cfg).unwrap();
        gpu.sync().unwrap();
        let applied = host(&p);
        assert_ne!(applied, before, "a clean step applies");

        // An uncaptured error is sticky for the context: every step refuses.
        gpu.ctx.push_uncaptured("queued-uncaptured-error");
        for _ in 0..2 {
            let r = gpu.adamw_step(&mut p, &g, &mut m, &mut v, 2, cfg);
            assert!(
                matches!(&r, Err(OjasError::Backend { detail, .. }) if detail.contains("queued-uncaptured-error")),
                "{r:?}"
            );
        }
        assert_eq!(gpu.ctx.take_faults(), (FaultMask::ZERO, 0));
    }

    #[test]
    fn muon_ns5_step_refuses_while_a_fault_or_an_uncaptured_error_is_pending() {
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let cfg = MuonNs5Config::nanolab_default();
        let up = |v: &[f32], shape: &[usize]| {
            gpu.upload(&Tensor::from_f32(v, shape, &budget).unwrap())
                .unwrap()
        };
        let host = |t: &Tensor| gpu.download(t).unwrap().to_f32_vec().unwrap();
        let (mut p, g, mut m) = (
            up(&[1.0; 16], &[4, 4]),
            up(&[0.5; 16], &[4, 4]),
            up(&[0.0; 16], &[4, 4]),
        );
        let before = host(&p);
        let bad = up(&[f32::NAN, 1.0], &[2]);

        // A fault a read has already seen, and nobody has reported yet.
        raise_as(&gpu, CAST.fault_id(), &raw_of(&bad), 2);
        gpu.ctx.sync().unwrap();
        let r = gpu.muon_ns5_step(&mut p, &g, &mut m, cfg);
        assert!(
            matches!(r, Err(OjasError::NonFinite { op: "cast_bf16" })),
            "{r:?}"
        );
        assert_eq!(host(&p), before, "a refused Muon step changes nothing");

        // Nothing pending: the step applies.
        gpu.muon_ns5_step(&mut p, &g, &mut m, cfg).unwrap();
        gpu.sync().unwrap();
        let applied = host(&p);
        assert_ne!(applied, before, "a clean Muon step applies");

        // An uncaptured error is sticky for the context: every step refuses.
        gpu.ctx.push_uncaptured("queued-uncaptured-error");
        for _ in 0..2 {
            let r = gpu.muon_ns5_step(&mut p, &g, &mut m, cfg);
            assert!(
                matches!(&r, Err(OjasError::Backend { detail, .. }) if detail.contains("queued-uncaptured-error")),
                "{r:?}"
            );
        }
        assert_eq!(gpu.ctx.take_faults(), (FaultMask::ZERO, 0));
    }

    #[test]
    fn a_backend_sharing_the_context_fails_with_the_uncaptured_error_too() {
        // `rebudget` backends share the context, so the sticky error is theirs too.
        let budget = Budget::new(1 << 20);
        let a = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let b = WgpuBackend::with_context(a.ctx.clone(), Budget::new(1 << 10));
        a.sync().unwrap();
        a.ctx.push_uncaptured("shared-uncaptured-error");
        assert!(a.sync().is_err(), "the first backend");
        assert!(b.sync().is_err(), "the backend sharing the context");
        assert!(a.sync().is_err(), "sticky for the first backend again");
    }

    #[test]
    fn a_fault_id_past_the_mask_is_refused_before_anything_is_recorded() {
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let bad = gpu
            .upload(&Tensor::from_f32(&[f32::NAN], &[1], &budget).unwrap())
            .unwrap();
        let mut job = gpu.ctx.job(&gpu.budget, FAULT_OPS + 1);
        let refused = job.dispatch(&CHECK_FINITE, &[1], &[&raw_of(&bad)], (1, 1, 1));
        assert!(
            matches!(refused, Err(OjasError::Backend { .. })),
            "{refused:?}"
        );
        drop(job);
        gpu.sync().expect("the refused dispatch recorded nothing");
    }

    #[test]
    fn first_fault_precedence_holds_across_the_two_mask_words() {
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let bad = gpu
            .upload(&Tensor::from_f32(&[f32::INFINITY, 1.0], &[2], &budget).unwrap())
            .unwrap();
        let buf = raw_of(&bad);
        let first_op = |gpu: &WgpuBackend| match gpu.sync() {
            Err(OjasError::NonFinite { op }) => op,
            other => panic!("expected a deferred fault, got {other:?}"),
        };

        // Low word (silu_forward, index 16), then high word (cast_bf16, 32).
        let _y = gpu.silu_forward(&bad).unwrap();
        raise_as(&gpu, CAST.fault_id(), &buf, 2);
        assert_eq!(first_op(&gpu), "silu_forward");
        gpu.sync().expect("both bits were reported by one sync");

        // High word first, then low.
        raise_as(&gpu, CAST.fault_id(), &buf, 2);
        let _y = gpu.silu_forward(&bad).unwrap();
        assert_eq!(first_op(&gpu), "cast_bf16");
        gpu.sync().unwrap();

        // A read that fails after its copy keeps a high-word fault held.
        raise_as(&gpu, CAST.fault_id(), &buf, 2);
        gpu.ctx.fail_next_read();
        assert!(matches!(gpu.sync(), Err(OjasError::Backend { .. })));
        let _y = gpu.silu_forward(&bad).unwrap();
        assert_eq!(first_op(&gpu), "cast_bf16");
        gpu.sync().unwrap();
    }

    #[test]
    fn kv_write_refuses_a_bad_source_under_an_op_in_the_high_mask_word() {
        // Pre-fix, kv_write read only word 0 of its per-call fault word, so
        // under an op whose bit is in word 1 a non-finite source was written.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let src = gpu
            .upload(&Tensor::from_f32(&[f32::NAN, 2.0, 3.0, 4.0], &[4], &budget).unwrap())
            .unwrap();
        let cache = gpu
            .upload(&Tensor::from_f32(&[0.0; 8], &[8], &budget).unwrap())
            .unwrap();
        let mut job = gpu.ctx.job(&gpu.budget, CAST.fault_id());
        let status = job.scratch(HOLD_SLOT_BYTES).unwrap();
        job.local_fault(&status);
        job.dispatch(&CHECK_FINITE, &[4], &[&raw_of(&src)], (1, 1, 1))
            .unwrap();
        job.global_fault();
        job.dispatch(
            &KV_WRITE,
            &[4, 4, 8, 0],
            &[&raw_of(&src), &raw_of(&cache), &status],
            (1, 1, 1),
        )
        .unwrap();
        job.commit().unwrap();
        match gpu.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "cast_bf16"),
            other => panic!("the refused write raised nothing: {other:?}"),
        }
        let after = gpu.download(&cache).unwrap().to_f32_vec().unwrap();
        assert_eq!(after, vec![0.0; 8], "a faulting source reached the cache");
    }

    #[test]
    fn muon_commit_refuses_a_bad_step_under_an_op_in_the_high_mask_word() {
        // Pre-fix, muon_commit read only word 0 of its per-call fault word.
        let budget = Budget::new(1 << 20);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        gpu.sync().unwrap();
        let up = |v: &[f32]| {
            gpu.upload(&Tensor::from_f32(v, &[v.len()], &budget).unwrap())
                .unwrap()
        };
        let new_p = up(&[f32::NAN, 9.0]);
        let new_m = up(&[9.0, 9.0]);
        let p = up(&[1.0, 2.0]);
        let m = up(&[3.0, 4.0]);
        let mut job = gpu.ctx.job(&gpu.budget, CAST.fault_id());
        let status = job.scratch(HOLD_SLOT_BYTES).unwrap();
        job.local_fault(&status);
        job.dispatch(&CHECK_FINITE, &[2], &[&raw_of(&new_p)], (1, 1, 1))
            .unwrap();
        job.global_fault();
        job.dispatch(
            &MUON_COMMIT,
            &[2],
            &[
                &raw_of(&new_p),
                &raw_of(&new_m),
                &raw_of(&p),
                &raw_of(&m),
                &status,
            ],
            (1, 1, 1),
        )
        .unwrap();
        job.commit().unwrap();
        match gpu.sync() {
            Err(OjasError::NonFinite { op }) => assert_eq!(op, "cast_bf16"),
            other => panic!("the refused commit raised nothing: {other:?}"),
        }
        assert_eq!(gpu.download(&p).unwrap().to_f32_vec().unwrap(), [1.0, 2.0]);
        assert_eq!(gpu.download(&m).unwrap().to_f32_vec().unwrap(), [3.0, 4.0]);
    }

    /// A backend whose device reports `max` workgroups per dimension, so a
    /// few chunks fold into a 2-D grid with spare workgroups.
    fn capped(max: u32) -> WgpuBackend {
        let cap = wgpu::Limits {
            max_compute_workgroups_per_dimension: max,
            ..wgpu::Limits::default()
        };
        let ctx = WgpuContext::open_capped(&cap).expect("wgpu adapter");
        assert_eq!(ctx.limits().max_compute_workgroups_per_dimension, max);
        WgpuBackend::with_context(ctx, Budget::new(1 << 30))
    }

    /// Positive values, the last chunk a thousand times the rest: a chunk
    /// that drops out of a sum or a norm moves it by orders of magnitude.
    fn spiked(n: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.125).collect();
        let from = (n - 1) / CHUNK * CHUNK;
        for x in &mut v[from..] {
            *x *= 1000.0;
        }
        v
    }

    /// `sum_partial` + `sum_finish` over `v`, divided by 1.
    fn sum_of(gpu: &WgpuBackend, v: &[f32]) -> f32 {
        let budget = &gpu.budget;
        let t = gpu
            .upload(&Tensor::from_f32(v, &[v.len()], budget).unwrap())
            .unwrap();
        let (out, raw_out) = gpu.out(CE_F, &[1]).unwrap();
        let src = raw_of(&t);
        let mut job = gpu.job(CE_F);
        gpu.sum(
            CE_F,
            &mut job,
            v.len(),
            [&src, &src, &src],
            0,
            1.0,
            None,
            &raw_out,
        )
        .unwrap();
        job.commit().unwrap();
        gpu.download(&out).unwrap().to_f32_vec().unwrap()[0]
    }

    /// `global_norm` (clip's and Muon's norm) over one tensor of `v`:
    /// `(norm, status[1])`.
    fn norm_of(gpu: &WgpuBackend, v: &[f32]) -> (f32, u32) {
        let t = gpu
            .upload(&Tensor::from_f32(v, &[v.len()], &gpu.budget).unwrap())
            .unwrap();
        let (held, status) = gpu.out(MUON, &[4]).unwrap();
        let src = raw_of(&t);
        let mut job = gpu.job(MUON);
        gpu.global_norm(MUON, &mut job, &[(&src, v.len())], &status)
            .unwrap();
        job.commit().unwrap();
        let words = gpu.ctx.read(&status, 0, 8).unwrap();
        drop(held);
        let w = |i: usize| u32::from_le_bytes(words[4 * i..4 * i + 4].try_into().unwrap());
        (f32::from_bits(w(0)), w(1))
    }

    /// Sizes that cover every grid shape under `cap`: exact multiples of a
    /// chunk, one more, one fewer, and one element.
    fn grid_sizes(cap: u32) -> Vec<usize> {
        let mut sizes = vec![1usize];
        for chunks in 1..=(cap * cap) as usize {
            sizes.extend([chunks * CHUNK - 1, chunks * CHUNK, (chunks - 1) * CHUNK + 1]);
        }
        sizes.sort_unstable();
        sizes.dedup();
        sizes
    }

    #[test]
    fn the_sum_stage_keeps_its_last_chunk_on_a_folded_grid() {
        let open = WgpuBackend::open(Budget::new(1 << 30)).expect("wgpu adapter");
        for cap in [2u32, 3, 4] {
            let gpu = capped(cap);
            for n in grid_sizes(cap) {
                let v = spiked(n);
                let want = v.iter().map(|&x| f64::from(x)).sum::<f64>();
                let first = sum_of(&gpu, &v);
                let rel = (f64::from(first) - want).abs() / want;
                assert!(rel < 1e-5, "cap {cap} n {n}: sum {first} vs f64 {want}");
                assert_eq!(
                    first.to_bits(),
                    sum_of(&open, &v).to_bits(),
                    "cap {cap} n {n}"
                );
                for run in 1..20 {
                    assert_eq!(
                        first.to_bits(),
                        sum_of(&gpu, &v).to_bits(),
                        "cap {cap} n {n} run {run}"
                    );
                }
            }
        }
    }

    /// `col_partial` + `col_finish` over a `[rows, cols]` matrix in mode 0 or mode 1.
    fn col_sum_of(
        gpu: &WgpuBackend,
        rows: usize,
        cols: usize,
        x0: &[f32],
        extra: Option<(&[f32], &[f32])>,
    ) -> Result<Vec<f32>, OjasError> {
        let budget = &gpu.budget;
        let t0 = gpu.upload(&Tensor::from_f32(x0, &[rows, cols], budget)?)?;
        let t_extra = match extra {
            Some((x1, x2)) => Some((
                gpu.upload(&Tensor::from_f32(x1, &[rows, cols], budget)?)?,
                gpu.upload(&Tensor::from_f32(x2, &[rows], budget)?)?,
            )),
            None => None,
        };
        let (out, raw_out) = gpu.out(RMS_B, &[cols])?;
        let src = raw_of(&t0);
        let extra_raw = t_extra.as_ref().map(|(a, b)| (raw_of(a), raw_of(b)));
        let extra_ref = extra_raw
            .as_ref()
            .map(|(a, b)| (a as &dyn Binding, b as &dyn Binding));
        let mut job = gpu.job(RMS_B);
        gpu.col_sum(RMS_B, &mut job, &src, extra_ref, rows, cols, &raw_out)?;
        job.commit()?;
        gpu.download(&out)?.to_f32_vec()
    }

    /// Deterministic varied-magnitude values so changing the row chunk boundary
    /// changes f32 rounding bits.
    fn col_pattern(seed: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let k = (i.wrapping_mul(37).wrapping_add(seed * 131)) % 997;
                let sign = if (k & 1) == 0 { 1.0f32 } else { -1.0f32 };
                sign * (0.1 + (k as f32) * 0.0137)
            })
            .collect()
    }

    #[test]
    fn col_sum_is_bit_identical_across_workgroup_caps() {
        let open = WgpuBackend::open(Budget::new(1 << 30)).expect("wgpu adapter");
        for cap in [2u32, 3, 4] {
            let gpu = capped(cap);
            let max_groups = (cap * cap) as usize;
            // Shapes that exercise single and multi-tile columns, folded grids
            // with spare workgroups, and folded `col_finish` (cols > 256 * cap).
            let cases: Vec<(usize, usize)> = [
                (1usize, 1usize),
                (64, 256),
                (65, 17),
                (129, 33),
                (193, 64),
                (64, 513),
                (65, 257),
                (129, 257),
                (257, 33),
                (513, 19),
            ]
            .into_iter()
            .filter(|&(rows, cols)| {
                let per = rows.div_ceil(1024).max(64);
                let chunks = rows.div_ceil(per);
                let col_groups = cols.div_ceil(256);
                col_groups * chunks <= max_groups
            })
            .collect();
            assert!(!cases.is_empty());

            for &(rows, cols) in &cases {
                let x0 = col_pattern(1, rows * cols);
                let x1 = col_pattern(2, rows * cols);
                let x2 = col_pattern(3, rows);

                // Mode 0: sum_r x0[r, c]
                let got0 = col_sum_of(&gpu, rows, cols, &x0, None).unwrap();
                let ref0 = col_sum_of(&open, rows, cols, &x0, None).unwrap();
                let got0_bits: Vec<u32> = got0.iter().map(|v| v.to_bits()).collect();
                let ref0_bits: Vec<u32> = ref0.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got0_bits, ref0_bits, "mode 0 cap {cap} ({rows}x{cols})");
                for (c, &got) in got0.iter().enumerate() {
                    let want: f64 = (0..rows).map(|r| f64::from(x0[r * cols + c])).sum();
                    let err = (f64::from(got) - want).abs();
                    assert!(
                        err <= 1e-3 * want.abs().max(1.0),
                        "mode 0 cap {cap} ({rows}x{cols}) col {c}: got {got} want {want}",
                    );
                }

                // Mode 1: sum_r x0[r, c] * (x1[r, c] * x2[r])
                let got1 = col_sum_of(&gpu, rows, cols, &x0, Some((&x1, &x2))).unwrap();
                let ref1 = col_sum_of(&open, rows, cols, &x0, Some((&x1, &x2))).unwrap();
                let got1_bits: Vec<u32> = got1.iter().map(|v| v.to_bits()).collect();
                let ref1_bits: Vec<u32> = ref1.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got1_bits, ref1_bits, "mode 1 cap {cap} ({rows}x{cols})");
                for (c, &got) in got1.iter().enumerate() {
                    let want: f64 = (0..rows)
                        .map(|r| {
                            let i = r * cols + c;
                            f64::from(x0[i]) * (f64::from(x1[i]) * f64::from(x2[r]))
                        })
                        .sum();
                    let err = (f64::from(got) - want).abs();
                    assert!(
                        err <= 1e-3 * want.abs().max(1.0),
                        "mode 1 cap {cap} ({rows}x{cols}) col {c}: got {got} want {want}",
                    );
                }
            }

            // Exceeding cap * cap total workgroups returns OutOfRange.
            let over_rows = (max_groups + 1) * 64;
            let over_x = vec![1.0f32; over_rows];
            let err = col_sum_of(&gpu, over_rows, 1, &over_x, None);
            assert!(
                matches!(err, Err(OjasError::OutOfRange { .. })),
                "cap {cap} expected OutOfRange for {over_rows} rows, got {err:?}"
            );

            // End-to-end backward op (`rms_norm_backward`) stays bit-identical
            // when `col_partial` folds across chunks.
            let rms_cases: Vec<(usize, usize)> = [(129usize, 4usize), (193, 4), (257, 2)]
                .into_iter()
                .filter(|&(rows, dim)| {
                    let per = rows.div_ceil(1024).max(64);
                    let chunks = rows.div_ceil(per);
                    let col_groups = dim.div_ceil(256);
                    let rms_groups = rows.div_ceil(256 / rms_width(dim));
                    col_groups * chunks <= max_groups && rms_groups <= max_groups
                })
                .collect();
            assert!(!rms_cases.is_empty());

            for &(rows, dim) in &rms_cases {
                let x = Tensor::from_f32(&col_pattern(11, rows * dim), &[rows, dim], &open.budget)
                    .unwrap();
                let w = Tensor::from_f32(&col_pattern(12, dim), &[dim], &open.budget).unwrap();
                let g = Tensor::from_f32(&col_pattern(13, rows * dim), &[rows, dim], &open.budget)
                    .unwrap();
                let eps = 1e-5;

                let (ref_gx, ref_gw) = open
                    .rms_norm_backward(
                        &open.upload(&x).unwrap(),
                        &open.upload(&w).unwrap(),
                        &open.upload(&g).unwrap(),
                        eps,
                    )
                    .unwrap();
                let (got_gx, got_gw) = gpu
                    .rms_norm_backward(
                        &gpu.upload(&x).unwrap(),
                        &gpu.upload(&w).unwrap(),
                        &gpu.upload(&g).unwrap(),
                        eps,
                    )
                    .unwrap();

                let to_bits = |b: &WgpuBackend, t: &Tensor| -> Vec<u32> {
                    b.download(t)
                        .unwrap()
                        .to_f32_vec()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                };
                assert_eq!(
                    to_bits(&gpu, &got_gx),
                    to_bits(&open, &ref_gx),
                    "rms_norm_backward gx cap {cap} ({rows}x{dim})"
                );
                assert_eq!(
                    to_bits(&gpu, &got_gw),
                    to_bits(&open, &ref_gw),
                    "rms_norm_backward gw cap {cap} ({rows}x{dim})"
                );
            }
        }
    }

    #[test]
    fn the_global_norm_keeps_its_last_chunk_on_a_folded_grid() {
        let open = WgpuBackend::open(Budget::new(1 << 30)).expect("wgpu adapter");
        for cap in [2u32, 3, 4] {
            let gpu = capped(cap);
            for n in grid_sizes(cap) {
                let v = spiked(n);
                let want = v
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    .sqrt();
                let (first, bad) = norm_of(&gpu, &v);
                assert_eq!(bad, 0, "cap {cap} n {n}: a finite gradient flagged");
                let rel = (f64::from(first) - want).abs() / want;
                assert!(rel < 1e-5, "cap {cap} n {n}: norm {first} vs f64 {want}");
                assert_eq!(
                    first.to_bits(),
                    norm_of(&open, &v).0.to_bits(),
                    "cap {cap} n {n}"
                );
                for run in 1..20 {
                    assert_eq!(
                        first.to_bits(),
                        norm_of(&gpu, &v).0.to_bits(),
                        "cap {cap} n {n} run {run}"
                    );
                }
            }
        }
    }

    /// Bits against `CpuBackend` (`Numerics::Exact`: ascending f64 sums)
    /// for the norm that clip and Muon share (`global_norm`), clip's public
    /// total, and the sum stage (a CPU backend has no sum op to compare
    /// with, so it is held to an f64 sum and to an f32 left-to-right sum).
    /// Bit equality does not hold: the CPU adds ascending in f64 and rounds
    /// once, the device sums f32 chunk partials scaled by their maximum. The
    /// distances measured on Apple M-series are at most 2 ulp for the norms
    /// and 1 ulp for the sum, and are asserted as such.
    #[test]
    fn norm_and_sum_stay_within_ulps_of_the_cpu() {
        let cpu = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
        let ulps =
            |a: f32, b: f32| (i64::from(a.to_bits() as i32) - i64::from(b.to_bits() as i32)).abs();
        for cap in [2u32, 3, 4] {
            let gpu = capped(cap);
            let (mut sizes, mut norm_unequal, mut clip_unequal, mut sum_f64_unequal) = (0, 0, 0, 0);
            let (mut worst_norm, mut worst_clip, mut worst_sum) = (0i64, 0i64, 0i64);
            for n in grid_sizes(cap) {
                sizes += 1;
                let v = spiked(n);
                let mut host = [Tensor::from_f32(&v, &[n], cpu.budget()).unwrap()];
                let want = cpu.clip_grad_norm(&mut host, f32::MAX).unwrap();
                let (got, _) = norm_of(&gpu, &v);
                worst_norm = worst_norm.max(ulps(got, want));
                norm_unequal += usize::from(got.to_bits() != want.to_bits());
                let mut dev = [gpu
                    .upload(&Tensor::from_f32(&v, &[n], &gpu.budget).unwrap())
                    .unwrap()];
                let clip = gpu.clip_grad_norm(&mut dev, f32::MAX).unwrap();
                worst_clip = worst_clip.max(ulps(clip, want));
                clip_unequal += usize::from(clip.to_bits() != want.to_bits());
                let sum = sum_of(&gpu, &v);
                let exact = v.iter().map(|&x| f64::from(x)).sum::<f64>() as f32;
                worst_sum = worst_sum.max(ulps(sum, exact));
                sum_f64_unequal += usize::from(sum.to_bits() != exact.to_bits());
            }
            eprintln!(
                "MEASURE cap {cap}: {sizes} sizes; global_norm vs cpu: {norm_unequal} unequal, worst {worst_norm} ulp; \
                 clip_grad_norm vs cpu: {clip_unequal} unequal, worst {worst_clip} ulp; \
                 sum vs f64: {sum_f64_unequal} unequal, worst {worst_sum} ulp"
            );
            assert!(
                worst_norm <= 2,
                "cap {cap}: global_norm {worst_norm} ulp from the cpu"
            );
            assert!(
                worst_clip <= 2,
                "cap {cap}: clip_grad_norm {worst_clip} ulp from the cpu"
            );
            assert!(worst_sum <= 1, "cap {cap}: sum {worst_sum} ulp from f64");
        }
    }

    #[test]
    fn gemm_path_falls_back_to_portable_when_coop_unavailable_or_small() {
        let max = 65_535;
        // Without adapter support, always portable regardless of feature flag.
        assert_eq!(
            select_gemm_path(false, 2048, 2048, 2048, max),
            GemmPath::PortableBig
        );
        assert_eq!(
            select_gemm_path(false, 64, 64, 64, max),
            GemmPath::PortableSmall
        );
        // Too small for cooperative-matrix tile even when adapter supports it.
        assert_eq!(
            select_gemm_path(true, 32, 256, 256, max),
            GemmPath::PortableSmall
        );
        assert_eq!(
            select_gemm_path(true, 256, 32, 256, max),
            GemmPath::PortableSmall
        );
        assert_eq!(
            select_gemm_path(true, 256, 256, 8, max),
            GemmPath::PortableBig
        );
        // Eligible shape: Coop only when the `coop-matrix` feature is compiled in.
        let want = if cfg!(feature = "coop-matrix") {
            GemmPath::Coop
        } else {
            GemmPath::PortableBig
        };
        assert_eq!(select_gemm_path(true, 2048, 2048, 2048, max), want);
        assert_eq!(select_gemm_path(true, 512, 768, 768, max), want);
        // On an adapter without EXPERIMENTAL_COOPERATIVE_MATRIX, a live backend
        // opens cleanly and executes GEMM on the portable path.
        let gpu = WgpuBackend::open(Budget::new(1 << 28)).expect("wgpu adapter");
        if !gpu.ctx.has_coop_matrix_f32_8x8() {
            assert_eq!(
                select_gemm_path(gpu.ctx.has_coop_matrix_f32_8x8(), 256, 256, 256, max),
                GemmPath::PortableBig
            );
            let x = Tensor::from_f32(&vec![0.25; 64 * 64], &[64, 64], gpu.budget()).unwrap();
            let w = Tensor::from_f32(&vec![0.5; 64 * 64], &[64, 64], gpu.budget()).unwrap();
            let dx = gpu.upload(&x).unwrap();
            let dw = gpu.upload(&w).unwrap();
            let dy = gpu.linear_forward(&dx, &dw).unwrap();
            let y = gpu.download(&dy).unwrap().to_f32_vec().unwrap();
            assert!((y[0] - 8.0).abs() < 1e-4);
        }
    }

    #[test]
    fn capabilities_for_reports_exact_ops_and_subnormal_mode() {
        let fast = WgpuBackend::capabilities_for(Numerics::Fast);
        assert!(fast.exact_ops.is_empty());
        assert_eq!(fast.subnormals, ojas_core::SubnormalMode::FlushToZero);

        let exact = WgpuBackend::capabilities_for(Numerics::Exact);
        assert_eq!(exact.exact_ops, WGPU_EXACT_OPS);
        assert_eq!(exact.subnormals, ojas_core::SubnormalMode::FlushToZero);
    }

    #[test]
    fn check_grads_finite_boundary_and_single_submit() {
        let budget = Budget::new(1 << 26);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let limit = 1e15f32;

        let ok1 = gpu
            .upload(&Tensor::from_f32(&[0.0, limit, -limit, 1.0], &[4], &budget).unwrap())
            .unwrap();
        let ok2 = gpu
            .upload(&Tensor::from_f32(&[-42.0, 3.5, 0.0, limit], &[2, 2], &budget).unwrap())
            .unwrap();
        let submits_before = gpu.ctx.stats().submits;
        gpu.check_grads_finite(&[&ok1, &ok2], Some(limit)).unwrap();
        assert_eq!(
            gpu.ctx.stats().submits - submits_before,
            1,
            "check_grads_finite across multiple tensors must use a single submit"
        );

        // Strictly above limit fails when bounded, passes when unbounded.
        let over = gpu
            .upload(&Tensor::from_f32(&[0.0, -limit * 1.001], &[2], &budget).unwrap())
            .unwrap();
        assert!(matches!(
            gpu.check_grads_finite(&[&ok1, &over], Some(limit)),
            Err(OjasError::NonFinite {
                op: "check_grads_finite"
            })
        ));
        gpu.check_grads_finite(&[&ok1, &over], None).unwrap();

        // Non-finite fails both bounded and unbounded.
        let nan_g = gpu
            .upload(&Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap())
            .unwrap();
        assert!(matches!(
            gpu.check_grads_finite(&[&ok1, &nan_g], Some(limit)),
            Err(OjasError::NonFinite {
                op: "check_grads_finite"
            })
        ));
        assert!(matches!(
            gpu.check_grads_finite(&[&ok1, &nan_g], None),
            Err(OjasError::NonFinite {
                op: "check_grads_finite"
            })
        ));
    }

    #[test]
    fn adamw_step_batch_fused_parity_single_submit_and_rollback() {
        use ojas_core::AdamWBatchEntry;
        let budget = Budget::new(1 << 26);
        let gpu = WgpuBackend::open(budget.clone()).expect("wgpu adapter");
        let cpu = ojas_cpu::CpuBackend::with_threads(budget.clone(), 1).unwrap();

        let shapes: [&[usize]; 3] = [&[4], &[2, 3], &[5]];
        let configs = [
            AdamWConfig::nanolab(1e-2, 0.0),
            AdamWConfig::nanolab(5e-3, 1e-2),
            AdamWConfig {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.05,
                grad_scale: 1.0,
            },
        ];

        for grad_scale in [1.0f32, 0.25f32] {
            let mut gp = Vec::new();
            let mut gm1 = Vec::new();
            let mut gm2 = Vec::new();
            let mut gg = Vec::new();
            let mut cp = Vec::new();
            let mut cm1 = Vec::new();
            let mut cm2 = Vec::new();
            let mut cg = Vec::new();

            for (i, shape) in shapes.iter().enumerate() {
                let n: usize = shape.iter().product();
                let pv: Vec<f32> = (0..n).map(|k| ((k + i * 3) as f32 - 2.0) * 0.1).collect();
                let gv: Vec<f32> = (0..n).map(|k| ((k * 5 + i) as f32 - 3.0) * 0.2).collect();
                let m1v: Vec<f32> = (0..n).map(|k| (k as f32) * 0.01).collect();
                let m2v: Vec<f32> = (0..n).map(|k| ((k + 1) as f32) * 0.001).collect();

                let tp = Tensor::from_f32(&pv, shape, &budget).unwrap();
                let tm1 = Tensor::from_f32(&m1v, shape, &budget).unwrap();
                let tm2 = Tensor::from_f32(&m2v, shape, &budget).unwrap();
                let tg = Tensor::from_f32(&gv, shape, &budget).unwrap();

                gp.push(gpu.upload(&tp).unwrap());
                gm1.push(gpu.upload(&tm1).unwrap());
                gm2.push(gpu.upload(&tm2).unwrap());
                gg.push(gpu.upload(&tg).unwrap());

                cp.push(tp);
                cm1.push(tm1);
                cm2.push(tm2);
                cg.push(tg);
            }

            let submits_before = gpu.ctx.stats().submits;
            {
                let mut entries: Vec<AdamWBatchEntry<'_>> = gp
                    .iter_mut()
                    .zip(gm1.iter_mut())
                    .zip(gm2.iter_mut())
                    .zip(gg.iter())
                    .zip(configs.iter())
                    .map(|((((p, m1), m2), g), &cfg)| AdamWBatchEntry {
                        param: p,
                        grad: g,
                        moment1: m1,
                        moment2: m2,
                        config: cfg,
                    })
                    .collect();
                gpu.adamw_step_batch(&mut entries, 2, grad_scale).unwrap();
            }
            assert_eq!(
                gpu.ctx.stats().submits - submits_before,
                0,
                "adamw_step_batch must not force a device sync/submit"
            );
            gpu.sync().unwrap();
            assert_eq!(
                gpu.ctx.stats().submits - submits_before,
                1,
                "adamw_step_batch across {} tensors must flush in a single submit",
                shapes.len()
            );

            {
                let mut cpu_entries: Vec<AdamWBatchEntry<'_>> = cp
                    .iter_mut()
                    .zip(cm1.iter_mut())
                    .zip(cm2.iter_mut())
                    .zip(cg.iter())
                    .zip(configs.iter())
                    .map(|((((p, m1), m2), g), &cfg)| AdamWBatchEntry {
                        param: p,
                        grad: g,
                        moment1: m1,
                        moment2: m2,
                        config: cfg,
                    })
                    .collect();
                cpu.adamw_step_batch(&mut cpu_entries, 2, grad_scale)
                    .unwrap();
            }

            for i in 0..shapes.len() {
                let got_p = gpu.download(&gp[i]).unwrap().to_f32_vec().unwrap();
                let want_p = cp[i].to_f32_vec().unwrap();
                for (a, b) in got_p.iter().zip(&want_p) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "param {i} scale {grad_scale}: gpu={a} cpu={b}"
                    );
                }
            }
        }

        // All-or-nothing rollback when a later entry has NaN.
        let mut p0 = gpu
            .upload(&Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &budget).unwrap())
            .unwrap();
        let mut m1_0 = gpu
            .upload(&Tensor::zeros(&[4], DType::F32, &budget).unwrap())
            .unwrap();
        let mut m2_0 = gpu
            .upload(&Tensor::zeros(&[4], DType::F32, &budget).unwrap())
            .unwrap();
        let g0 = gpu
            .upload(&Tensor::from_f32(&[0.5, 0.5, 0.5, 0.5], &[4], &budget).unwrap())
            .unwrap();

        let mut p1 = gpu
            .upload(&Tensor::from_f32(&[-1.0, -2.0], &[2], &budget).unwrap())
            .unwrap();
        let mut m1_1 = gpu
            .upload(&Tensor::zeros(&[2], DType::F32, &budget).unwrap())
            .unwrap();
        let mut m2_1 = gpu
            .upload(&Tensor::zeros(&[2], DType::F32, &budget).unwrap())
            .unwrap();
        let bad_g1 = gpu
            .upload(&Tensor::from_f32(&[0.1, f32::NAN], &[2], &budget).unwrap())
            .unwrap();

        let mut entries = [
            AdamWBatchEntry {
                param: &mut p0,
                grad: &g0,
                moment1: &mut m1_0,
                moment2: &mut m2_0,
                config: configs[0],
            },
            AdamWBatchEntry {
                param: &mut p1,
                grad: &bad_g1,
                moment1: &mut m1_1,
                moment2: &mut m2_1,
                config: configs[0],
            },
        ];
        gpu.adamw_step_batch(&mut entries, 1, 1.0).unwrap();
        assert!(matches!(
            gpu.sync(),
            Err(OjasError::NonFinite {
                op: "adamw_step_batch"
            })
        ));
        assert_eq!(
            gpu.download(&p0).unwrap().to_f32_vec().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0],
            "p0 must be rolled back untouched on batch fault"
        );
        assert_eq!(
            gpu.download(&p1).unwrap().to_f32_vec().unwrap(),
            vec![-1.0, -2.0],
            "p1 must be rolled back untouched on batch fault"
        );
    }
}

/// Which GEMM kernel family [`WgpuBackend::gemm_at`] dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GemmPath {
    PortableSmall,
    PortableBig,
    Coop,
}

fn select_gemm_path(
    coop_enabled: bool,
    m: usize,
    n: usize,
    k: usize,
    max_per_dim: u32,
) -> GemmPath {
    if cfg!(feature = "coop-matrix") && coop_enabled && gemm_coop_eligible(m, n, k, max_per_dim) {
        return GemmPath::Coop;
    }
    if gemm_tile(m, n) == GEMM_BIG_TILE {
        GemmPath::PortableBig
    } else {
        GemmPath::PortableSmall
    }
}

mod general_attn;
mod math;
mod math_ops;
mod sam;
mod spatial;
mod spatial_norm;

#[cfg(test)]
mod adv757b;

#[cfg(test)]
mod wgf;

#[cfg(test)]
mod wgfadv;
