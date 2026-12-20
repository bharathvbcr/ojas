//! [`MetalBackend`]: `ojas_core::Backend` on device-resident Metal tensors.
//!
//! Every input must already live on this backend's device (see
//! [`ojas_core::BackendCore::upload`]); a host tensor or another device's tensor is
//! [`OjasError::Placement`]. Outputs are fresh device buffers wrapped with
//! [`Tensor::from_device_reserved`], so nothing comes back to the host until
//! [`Tensor::to_host`] or [`ojas_core::BackendCore::download`].
//!
//! Each op reserves its output and scratch bytes in the [`Budget`] before the
//! device allocates anything, and refuses with
//! [`OjasError::CapacityExceeded`] when they do not fit. The budget charges
//! each tensor's logical bytes; the device holds a little more, and the gap
//! is bounded:
//!
//! - Rounding. Every buffer is a tessl `Cold` allocation, made at its pool
//!   bucket (tessl `GpuRuntime::allocated_bytes_for`): up to 1 MiB, the
//!   next power of two, at least 256 bytes, so under 512 KiB (and under the
//!   buffer's own size) uncharged per buffer; past 1 MiB, the next multiple
//!   of 16 KiB, Metal's own allocation granule, so under 16 KiB per buffer.
//!   `cold_rounding_stays_inside_the_documented_bound` pins this.
//! - The pool cache. Freed buffers tessl keeps for reuse are not charged.
//!   The cache is capped when the backend opens, at a quarter of its budget
//!   and at most 1 GiB (tessl's own default was 2 GiB whatever the budget),
//!   reported as [`crate::MetalMemory::pool_cache_cap`] and set aside from
//!   the device's room by `ojas_device::ResourcePlan`, together with the
//!   two memory caps below (`MetalMemory`'s `pool_cache_bytes` is the sum
//!   the plan reads). [`MetalBackend::trim_pool`]
//!   releases it, and a failed allocation does so before it gives up.
//! - Buffers dropped and not yet recycled. A dropped tensor's charge comes
//!   off the budget at once, but tessl returns its buffer to the pool only
//!   once a commit after the drop completes (an unwaited commit recycles
//!   what the GPU has finished; a waited one, everything). The device
//!   thread counts the bytes freed since the last waited commit and waits
//!   before a command that would start past the memory cap
//!   ([`WaitCounts::freed`]). An op's temporaries (its charged scratch,
//!   dropped when it returns) count toward the bytes allocated since the
//!   last waited commit, which wait after the command that passes the cap
//!   ([`WaitCounts::mem_cap`]). The memory cap starts at a quarter of the
//!   budget the backend opened with, at most 1 GiB, and
//!   [`MetalBackend::set_mem_cap`] moves it anywhere from 1 byte to that
//!   budget ([`MetalBackend::mem_cap`] reads it, as no command).
//!
//! So the device holds at most the budget's live bytes, plus the rounding
//! above, plus the pool cap, plus the backend's status slab (128 KiB), plus
//! dropped buffers awaiting a commit: under one memory cap of frees, and
//! under another of temporaries plus the last command's own. The plan sets
//! the pool cap and both memory caps aside, at the cap in force when the
//! probe is read ([`MetalBackend::memory`]); the rounding, the slab and the
//! last command's own are not in that figure.
//!
//! Numerics default to [`Numerics::Fast`]: GEMMs are tessl TensorOps with
//! their own reduction order, and reductions are threadgroup trees, not
//! ascending f32. [`MetalBackend::with_numerics`]`(Numerics::Exact)` enables
//! strict [`MetalNumerics::StrictExact`] mode: ops in [`METAL_EXACT_OPS`]
//! (`linear_forward`, `linear_backward`, `linear_backward_input`,
//! `linear_backward_weight`, `linear_bias_forward` and the non-depthwise
//! im2col/pointwise GEMMs of `conv2d_forward`, plus `conv2d_via_im2col`) run
//! tessl's fixed-order f32 GEMM (`matmul_fixed_order_*_f32`: one output per
//! thread, ascending k, a precise multiply then a precise add, not TensorOps
//! and not split-K; what [`ojas_core::GemmProvider::TesslFixedOrder`] names),
//! and every other compute op (including depthwise `conv2d_forward`) fails
//! closed with [`OjasError::Unsupported`] rather than silently running a fast
//! kernel. Callers that explicitly want fixed-order GEMMs for
//! [`METAL_EXACT_OPS`] while allowing all other ops to run their fast kernels
//! opt into [`MetalBackend::with_fixed_order_gemm`]
//! ([`MetalNumerics::FixedOrderGemm`]), under which
//! [`ojas_core::BackendCore::numerics`] reports [`Numerics::Fast`]. The
//! fixed-order GEMMs also flush every subnormal value to zero, so bit-identity
//! with CPU Exact holds only when no operand, product, partial sum or result
//! is subnormal (see [`MetalBackend::with_numerics`]).
//! A Fast linear GEMM whose two operands are both [`Tensor::bf16_exact`] (what
//! [`ojas_core::Autocast`] hands this backend in a bf16 region) runs on
//! tessl's bf16 lane, the 4-simdgroup cooperative kernels, instead of the
//! exact-f32 1-simdgroup tile, on a device with TensorOps
//! ([`MetalBackend::has_tensorops`]): the products are the same while they
//! stay in f32's normal range, and the f32 sums run in another order.
//! Untagged `F32` and `Bf16` operands keep the exact-f32 lane, so a `Bf16`
//! operand still gives its widened copy's bits.
//!
//! Faults are deferred (`docs/metal-deferred-faults.md`). Ops are recorded
//! into tessl's command buffer and return without waiting. A NaN or infinity
//! a kernel finds does not fail its op: the next [`ojas_core::BackendCore::sync`],
//! [`ojas_core::BackendCore::download`] or [`ojas_core::BackendOptim::clip_grad_norm`] on this backend
//! returns [`OjasError::NonFinite`] naming the first faulting op in
//! recording order, once. Everything the host can decide stays immediate:
//! shape, dtype, placement, capacity, limits, token ids (checked against the
//! host's copy of every U32 upload) and an all-ignored cross-entropy batch.
//! So an input that is both misshapen and non-finite reports the shape
//! error, and an out-of-range target is refused even beside a non-finite
//! logit, as on wgpu.
//!
//! Shape and dtype come first (`docs/shape-contract.md`): every op calls its
//! `ojas_core::shapes` validator before it checks placement or contiguity,
//! range-checks ids, applies a device limit (the head-dim cap, the 32-bit
//! index caps) or charges the budget, so a malformed call reports what the
//! CPU and wgpu report, whatever the budget holds and wherever its operands
//! live.

use std::any::Any;
use std::fmt;
use std::sync::{Arc, Weak};

use ojas_core::backend_contract::{
    attention_scale, cached_attention_partial_elems, clip_scale, refuse_bf16_pointwise,
    refuse_unsupported_metal_gdn, refuse_unsupported_metal_general_head_dim,
    refuse_unsupported_metal_head_dim, GDN_CHECKPOINT_TOKENS,
};
use ojas_core::shapes::{
    accumulate_grad_dims, adamw_step_batch_dims, adamw_step_dims, argmax_rows_dims,
    attention_forward_dims, attention_forward_saving_dims, broadcast_add_forward_dims,
    broadcast_mul_forward_dims, cached_attention_dims, cached_attention_masked_dims,
    causal_conv1d_silu_backward_dims, causal_conv1d_silu_forward_dims,
    causal_conv1d_silu_packed_backward_dims, causal_conv1d_silu_packed_forward_dims,
    causal_sdpa_backward_dims, causal_sdpa_forward_dims, channel_layer_norm_forward_dims,
    check_grads_finite_dims, chunked_gdn_backward_dims, chunked_gdn_forward_dims,
    clip_grad_norm_dims, concat_dims, cross_entropy_mean_backward_dims,
    cross_entropy_mean_forward_dims, embedding_backward_dims, embedding_forward_dims, fill_dims,
    gated_rms_norm_backward_dims, gated_rms_norm_forward_dims, gdn_log_decay_backward_dims,
    gdn_log_decay_forward_dims, gelu_erf_forward_dims, group_norm_backward_dims,
    group_norm_forward_dims, huber_loss_backward_dims, huber_loss_forward_dims,
    kv_cache_write_dims, l1_loss_backward_dims, l1_loss_forward_dims, layer_norm_forward_dims,
    linear_backward_dims, linear_backward_weight_dims, linear_bias_forward_dims, linear_ce_dims,
    linear_forward_dims, log_sigmoid_backward_dims, log_sigmoid_forward_dims,
    mse_loss_backward_dims, mse_loss_forward_dims, mul_backward_dims, mul_forward_dims,
    muon_ns5_step_dims, per_head_sigmoid_gate_backward_dims, per_head_sigmoid_gate_forward_dims,
    permute_dims, relu_forward_dims, residual_add_backward_dims, residual_add_forward_dims,
    rms_norm_backward_dims, rms_norm_forward_dims, rms_qk_norm_backward_dims,
    rms_qk_norm_forward_dims, rms_qkv_norm_forward_dims, rope_half_split_backward_dims,
    rope_half_split_forward_dims, rope_partial_backward_dims, rope_partial_forward_dims,
    scale_forward_dims, sigmoid_backward_dims, sigmoid_forward_dims, silu_backward_dims,
    silu_forward_dims, slice_dims, softmax_forward_dims, swiglu_backward_dims, swiglu_forward_dims,
    topk_rows_dims, value_residual_blend_backward_dims, value_residual_blend_forward_dims,
    AttentionDims, BroadcastDims, Conv1dDims, GateDims, GdnDims, PartialRopeDims, RmsDims,
    RopeDims, SdpaDims,
};
use ojas_core::spatial::{
    conv2d_forward_dims, conv_transpose2d_forward_dims, interpolate_bilinear_forward_dims,
    rope_interleaved_backward_dims, rope_interleaved_forward_dims, Conv2dDims, ConvTranspose2dDims,
    InterleavedRopeDims,
};
use ojas_core::{
    causal_sdpa_grad_shape, AdamWConfig, AdamWScalars, AffineGrad, AttentionOpts,
    BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule,
    BackendOptim, Budget, BudgetTrimHandler, CeChunk, CeGrads, Conv2dParams, ConvGrad,
    ConvTranspose2dParams, DType, DeviceBuffer, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad,
    GdnInputs, LinearCe, MuonNs5Config, Ns5Precision, Numerics, OjasError, OptimizerKind,
    PerHeadGateGrad, Reservation, RopeLayout, Tensor, ValueResidualGrad, MAX_PERMUTE_RANK,
};

use crate::layout::{CONV1D_BWD_ROWS, CONV1D_WIDTHS, GATED_RMS_BWD_MAX_DIM, GATED_RMS_BWD_ROWS};
use crate::link::{
    cached_attn_origin, cached_attn_part, cached_attn_splits, check_mem_cap,
    check_overlap_dispatches, copied_at, metal_err, norm_chunks, rms_w_chunks, Arg, AttnExtra,
    AttnGeom, BilinearGeom, Cmd, Conv1dGeom, ConvGeom, EmbedRows, GdnArgs, GroupNormGeom, KvDtype,
    Lane, LceGeom, Link, ReadAs, Reply, Res, RmsSide, RopeMode, SdpaGeom, UploadCounts, WaitCounts,
    Waits, SQ_OUT_WORDS,
};
use crate::link::{AttentionPrecision, Conv2dTensorOps};
use crate::permute;

mod attn_bwd;
mod cnn_host;
mod enc_bwd_host;
mod gemma_host;
mod pool;
mod spatial_bwd;
mod vision_bwd_host;
mod vision_host;
#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod wait_timeout_adv_tests;
#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod wait_timeout_tests;

/// A Metal allocation owned by the device thread, named by id.
pub struct MetalBuffer {
    id: u64,
    len: usize,
    link: Arc<Link>,
    /// What the host knows of a U32 buffer's values, so token ids are
    /// range-checked, and cross-entropy's valid rows counted, here rather
    /// than on the device. `None` for an F32 buffer.
    ids: Option<Ids>,
}

/// The host's knowledge of a U32 Metal buffer.
enum Ids {
    /// An upload: the values themselves.
    Host(Arc<[u32]>),
    /// Produced on the device (`argmax_rows`, `topk_rows`): every value is below this
    /// bound, by construction. Enough to range-check an embedding lookup;
    /// an op that needs the values (a valid-row count) refuses it.
    Below(u32),
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("id", &self.id)
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        self.link.post(Cmd::Free { id: self.id });
    }
}

impl DeviceBuffer for MetalBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Metal
    }

    fn byte_len(&self) -> usize {
        self.len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        match self.link.call(Cmd::Read {
            id: self.id,
            off: offset,
            len,
        })? {
            Reply::Bytes(bytes) => Ok(bytes),
            other => Err(metal_err(format!("read returned {other:?}"))),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Arithmetic dispatch mode on [`MetalBackend`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MetalNumerics {
    /// Default fast GPU kernels for every supported op.
    #[default]
    Fast,
    /// Explicit partial fixed-order GEMM mode: ops in [`METAL_EXACT_OPS`]
    /// (`linear_*` and non-depthwise `conv2d_forward`) run fixed-order f32
    /// GEMMs, while all other supported ops run their fast kernels.
    ///
    /// Because non-exact ops run fast kernels, [`BackendCore::numerics`]
    /// reports [`Numerics::Fast`] in this mode.
    FixedOrderGemm,
    /// Strict [`Numerics::Exact`] mode: ops in [`METAL_EXACT_OPS`] run
    /// fixed-order f32 GEMMs, and every other compute op fails closed with
    /// [`OjasError::Unsupported`] rather than silently running a fast kernel.
    ///
    /// [`BackendCore::numerics`] reports [`Numerics::Exact`] in this mode.
    StrictExact,
}

impl MetalNumerics {
    /// `true` when fixed-order GEMM kernels are used for [`METAL_EXACT_OPS`].
    #[inline(always)]
    pub const fn uses_fixed_order_gemm(self) -> bool {
        matches!(self, Self::FixedOrderGemm | Self::StrictExact)
    }

    /// The [`Numerics`] contract reported by [`BackendCore::numerics`].
    #[inline(always)]
    pub const fn backend_numerics(self) -> Numerics {
        match self {
            Self::Fast | Self::FixedOrderGemm => Numerics::Fast,
            Self::StrictExact => Numerics::Exact,
        }
    }
}

/// Immutable per-handle numerical execution policy for [`MetalBackend`].
///
/// Each handle carries its own `ExecutionPolicy`; clones and sibling handles
/// sharing a device link cannot mutate one another's rounding or kernel route.
/// Under [`MetalNumerics::StrictExact`] and [`MetalNumerics::FixedOrderGemm`],
/// `bf16_accum` is always `false`, `conv2d_tensorops` is always
/// [`Conv2dTensorOps::Off`], and `attention_precision` is always
/// [`AttentionPrecision::F32`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionPolicy {
    numerics: MetalNumerics,
    bf16_accum: bool,
    conv2d_tensorops: Conv2dTensorOps,
    attention_precision: AttentionPrecision,
}

impl ExecutionPolicy {
    fn new(
        numerics: Numerics,
        bf16_accum: bool,
        conv2d_tensorops: Conv2dTensorOps,
        attention_precision: AttentionPrecision,
    ) -> Self {
        let mode = match numerics {
            Numerics::Fast => MetalNumerics::Fast,
            Numerics::Exact => MetalNumerics::StrictExact,
        };
        Self::with_metal_numerics(mode, bf16_accum, conv2d_tensorops, attention_precision)
    }

    fn with_metal_numerics(
        numerics: MetalNumerics,
        bf16_accum: bool,
        conv2d_tensorops: Conv2dTensorOps,
        attention_precision: AttentionPrecision,
    ) -> Self {
        if numerics.uses_fixed_order_gemm() {
            Self {
                numerics,
                bf16_accum: false,
                conv2d_tensorops: Conv2dTensorOps::Off,
                attention_precision: AttentionPrecision::F32,
            }
        } else {
            Self {
                numerics,
                bf16_accum,
                conv2d_tensorops,
                attention_precision,
            }
        }
    }

    /// Arithmetic contract for this handle.
    pub fn numerics(&self) -> Numerics {
        self.numerics.backend_numerics()
    }

    /// Metal-specific arithmetic dispatch mode for this handle.
    pub fn metal_numerics(&self) -> MetalNumerics {
        self.numerics
    }

    /// Whether this handle runs with step-by-step bf16 accumulation.
    pub fn bf16_accumulation(&self) -> bool {
        self.bf16_accum
    }

    /// Which convolutions take tessl's matrix-unit op on this handle.
    pub fn conv2d_tensorops(&self) -> Conv2dTensorOps {
        self.conv2d_tensorops
    }

    /// Input precision for Metal TensorOps attention kernels on this handle.
    pub fn attention_precision(&self) -> AttentionPrecision {
        self.attention_precision
    }
}

/// Device-resident Metal backend. Clones share one device thread; any
/// number of threads may issue ops on one backend, and the device runs them
/// one at a time.
#[derive(Clone)]
pub struct MetalBackend {
    link: Arc<Link>,
    budget: Budget,
    policy: ExecutionPolicy,
}

impl fmt::Debug for MetalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBackend")
            .field("device", &self.link.device_name())
            .field("policy", &self.policy)
            .finish()
    }
}

/// Trims this backend's pool when a [`Budget`] it is registered on misses.
///
/// The trim is a blocking call to the device thread, so it is refused, and
/// frees 0, when the reserving thread is itself a Metal device thread (a
/// `with_runtime` closure, of this backend or another): waiting there could
/// deadlock. The reservation then fails closed with `CapacityExceeded`
/// instead of hanging.
pub(crate) struct MetalTrimHandler {
    link: Weak<Link>,
}

impl fmt::Debug for MetalTrimHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalTrimHandler")
            .field(
                "device",
                &self.link.upgrade().map(|l| l.device_name().to_string()),
            )
            .finish()
    }
}

impl BudgetTrimHandler for MetalTrimHandler {
    fn trim_memory(&self, _needed_bytes: u64) -> u64 {
        let Some(link) = self.link.upgrade() else {
            return 0;
        };
        match link.call(Cmd::TrimPool) {
            Ok(Reply::Trimmed(freed)) => freed,
            _ => 0,
        }
    }

    /// The pool is the link's device: two backends on one link (`with_budget`)
    /// are one pool.
    fn pool_key(&self) -> Option<usize> {
        Some(Weak::as_ptr(&self.link) as usize)
    }

    fn is_live(&self) -> bool {
        self.link.strong_count() > 0
    }
}

/// Every trait `op` method supported by [`MetalBackend`]: full parity across
/// all `BackendCore`, `BackendFloat`, `BackendInt`, and `BackendModule` ops.
/// `linear_q_forward` and `linear_q_backward_input` run through fused Metal
/// compute shaders without materialising full BF16 weights.
pub const METAL_SUPPORTED_OPS: &[&str] = &[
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
    "rms_qkv_norm_forward",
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
    "check_grads_finite",
    "muon_ns5_step",
    "sync",
    "accumulate_grad",
    "linear_accumulate",
    "scale_grad",
    "adamw_step_scaled",
    "linear_cross_entropy_mean",
    "cached_attention_forward",
    "cached_attention_masked_forward",
    "kv_cache_write",
    "paged_kv_cache_write",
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
    "softplus_forward",
    "softplus_backward",
    "sequence_log_probs_forward",
    "sequence_log_probs_backward",
];

/// Ops on [`MetalBackend`] that dispatch safe-math, fixed-order,
/// contraction-disabled kernels under [`Numerics::Exact`] when
/// [`Conv2dTensorOps::Off`] is active.
pub const METAL_EXACT_OPS: &[&str] = &[
    "upload",
    "upload_from",
    "download",
    "lend_host",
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
    "linear_q_forward",
    "linear_q_backward_input",
    "conv2d_forward",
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

/// Ops on [`MetalBackend`] that dispatch safe-math, fixed-order kernels under
/// [`Numerics::Exact`] when `conv2d_forward` TensorOps routing is enabled
/// (`conv2d_forward` is excluded and fails closed under `Numerics::Exact`).
const METAL_EXACT_OPS_TENSOROPS_CONV: &[&str] = &[
    "upload",
    "upload_from",
    "download",
    "lend_host",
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
    "linear_q_forward",
    "linear_q_backward_input",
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

/// Trait `op` methods supported by [`MetalBackend`] under strict
/// [`Numerics::Exact`]: device transfer/sync plumbing plus the fixed-order
/// GEMM ops in [`METAL_EXACT_OPS`]. Every other op fails closed with
/// [`OjasError::Unsupported`].
pub const METAL_STRICT_EXACT_SUPPORTED_OPS: &[&str] = &[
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
    "linear_q_forward",
    "linear_q_backward_input",
    "conv2d_forward",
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

/// Structured Metal numerics metadata for benchmark and parity reports.
///
/// Records Apple GPU subnormal flush-to-zero behavior and the exact/supported
/// op scope so cross-backend parity reports can flag subnormal-sensitive diffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalNumericsMetadata {
    /// Requested `BackendCore::numerics` mode (`Numerics::Fast` or `Numerics::Exact`).
    pub numerics: Numerics,
    /// Hardware subnormal handling mode (`SubnormalMode::FlushToZero` on Apple GPU).
    pub subnormals: ojas_core::SubnormalMode,
    /// Convenience boolean indicating whether subnormals are flushed to zero.
    pub subnormals_flushed_to_zero: bool,
    /// Ops covered by fixed-order exact kernels in this configuration.
    pub exact_ops: &'static [&'static str],
    /// Ops supported by `MetalBackend` in this configuration.
    pub supported_ops: &'static [&'static str],
    /// Human-readable caveat describing subnormal FTZ and `Numerics::Exact` scope.
    pub caveat: &'static str,
}

impl MetalBackend {
    /// Capability descriptor for a [`MetalBackend`] configured with `numerics`
    /// and `conv2d_tensorops`.
    ///
    /// Under strict [`Numerics::Exact`], only device transfer/sync plumbing
    /// and [`METAL_EXACT_OPS`] are supported (`METAL_STRICT_EXACT_SUPPORTED_OPS`);
    /// every other compute op fails closed with [`OjasError::Unsupported`].
    /// Under [`Numerics::Fast`] (including [`MetalNumerics::FixedOrderGemm`]),
    /// all [`METAL_SUPPORTED_OPS`] are supported and `exact_ops` is empty.
    pub const fn capabilities_for(
        numerics: Numerics,
        conv2d_tensorops: Conv2dTensorOps,
    ) -> BackendCapabilities {
        match numerics {
            Numerics::Exact => {
                let exact_ops = match conv2d_tensorops {
                    Conv2dTensorOps::Off => METAL_EXACT_OPS,
                    Conv2dTensorOps::F32 | Conv2dTensorOps::F16 => METAL_EXACT_OPS_TENSOROPS_CONV,
                };
                BackendCapabilities {
                    supported_ops: METAL_STRICT_EXACT_SUPPORTED_OPS,
                    exact_ops,
                    supported_dtypes: &[DType::F32, DType::Bf16, DType::F16, DType::U32],
                    subnormals: ojas_core::SubnormalMode::FlushToZero,
                }
            }
            Numerics::Fast => BackendCapabilities {
                supported_ops: METAL_SUPPORTED_OPS,
                exact_ops: &[],
                supported_dtypes: &[DType::F32, DType::Bf16, DType::F16, DType::U32],
                subnormals: ojas_core::SubnormalMode::FlushToZero,
            },
        }
    }

    /// Capability descriptor for a [`MetalBackend`] configured with a specific
    /// [`MetalNumerics`] mode and `conv2d_tensorops`.
    pub const fn capabilities_for_mode(
        mode: MetalNumerics,
        conv2d_tensorops: Conv2dTensorOps,
    ) -> BackendCapabilities {
        Self::capabilities_for(mode.backend_numerics(), conv2d_tensorops)
    }

    /// Structured Metal numerics metadata for benchmark and numerical parity
    /// reports, recording Apple GPU subnormal flush-to-zero behavior and the
    /// exact/supported op scope under the requested mode.
    pub const fn benchmark_numerics_metadata(
        numerics: Numerics,
        conv2d_tensorops: Conv2dTensorOps,
    ) -> MetalNumericsMetadata {
        let caps = Self::capabilities_for(numerics, conv2d_tensorops);
        MetalNumericsMetadata {
            numerics,
            subnormals: caps.subnormals,
            subnormals_flushed_to_zero: matches!(
                caps.subnormals,
                ojas_core::SubnormalMode::FlushToZero
            ),
            exact_ops: caps.exact_ops,
            supported_ops: caps.supported_ops,
            caveat: "Apple GPU fixed-order GEMMs flush subnormal values (operands, products, \
                     and results) to zero under Numerics::Exact, and cover only linear_* plus \
                     non-depthwise conv2d_forward; subnormal-sensitive parity diffs against \
                     CPU Exact are expected.",
        }
    }

    /// Open the default Metal device on its own thread. Off macOS, or without
    /// the `metal` feature, this is [`OjasError::Unsupported`].
    pub fn new(budget: Budget) -> Result<Self, OjasError> {
        let waits = Arc::new(Waits::default());
        let cancel = Arc::new(crate::link::CancelState::default());
        let (tx, device) =
            crate::device::spawn(Arc::clone(&waits), budget.clone(), Arc::clone(&cancel))?;
        let conv_tops = Conv2dTensorOps::from_env()?;
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));

        // Wire automatic cache trim hook: when host or backend reservations hit
        // capacity, evict idle pool freelist buffers to reclaim headroom.
        let trim_handler = Arc::new(MetalTrimHandler {
            link: Arc::downgrade(&link),
        });
        // Beside any handler another backend put on this budget, so pressure
        // trims every pool charged to it.
        budget.add_trim_handler(trim_handler);

        Ok(Self {
            link,
            budget,
            policy: ExecutionPolicy::new(Numerics::Fast, false, conv_tops, AttentionPrecision::F32),
        })
    }

    /// Install or clear a per-call cancellation callback polled between
    /// bounded Metal command batches and wait slices.
    pub fn set_cancel_poll(&self, poll: Option<crate::link::CancelPoll>) {
        self.link.set_cancel_poll(poll);
    }

    /// Mark whether the backend is currently in a non-abortable trainer commit
    /// phase (`adamw_step` / `muon_ns5_step` through closing `sync`/`download`).
    pub fn set_commit_phase(&self, in_commit: bool) {
        self.link.set_commit_phase(in_commit);
    }

    /// Configure the wait slice between cancellation polls on blocking Metal waits.
    pub fn set_chunk_wait(&self, wait: std::time::Duration) {
        self.link.set_chunk_wait(wait);
    }

    /// Current wait slice between cancellation polls.
    pub fn chunk_wait(&self) -> std::time::Duration {
        self.link.chunk_wait()
    }

    /// Configure the maximum compute dispatches encoded before committing a
    /// chunk while cancellation is armed.
    pub fn set_chunk_dispatches(&self, dispatches: usize) {
        self.link.set_chunk_dispatches(dispatches);
    }

    /// Same device and budget, different arithmetic contract.
    ///
    /// [`Numerics::Exact`] enables strict [`MetalNumerics::StrictExact`] mode:
    /// the GEMMs of `linear_forward`, `linear_backward`,
    /// `linear_backward_input`, `linear_backward_weight`, `linear_bias_forward`
    /// and non-depthwise `conv2d_forward` (its im2col and pointwise routes; the
    /// public `conv2d_via_im2col` reaches the same route) run tessl's
    /// fixed-order kernels, while every other compute op (including depthwise
    /// `conv2d_forward`, reductions, softmax, attention, norms, losses,
    /// optimizers, elementwise, rope, gate, embedding, and dtype casts) fails
    /// closed with [`OjasError::Unsupported`] rather than silently running a
    /// fast kernel.
    ///
    /// Callers that explicitly want fixed-order GEMMs for [`METAL_EXACT_OPS`]
    /// while allowing all other ops to run their fast kernels can opt into
    /// [`Self::with_fixed_order_gemm`] ([`MetalNumerics::FixedOrderGemm`]);
    /// [`ojas_core::BackendCore::numerics`] reports [`Numerics::Fast`] in that
    /// partial mode. Callers that need full bit-exact coverage across every op
    /// should use `CpuBackend::with_numerics(Numerics::Exact)`.
    ///
    /// Tests pin both modes:
    /// `exact_numerics_dispatches_fixed_order_only_for_the_documented_ops`
    /// checks strict fail-closed refusal and partial fixed-order dispatch
    /// counts per op, and `exact_numerics_lane_sites_are_the_documented_ones`
    /// pins the source sites for the ops that test does not drive.
    ///
    /// Subnormals: the fixed-order GEMMs flush every subnormal value to zero
    /// (operands, products, partial sums and results). That is a property of
    /// the Apple GPU path, hardware or driver, not of a build setting, and no
    /// compile option changes it (tessl card ft-02eec315). Bit-identity with
    /// CPU Exact therefore holds only when no operand, product, partial sum
    /// or result is subnormal.
    /// `metal_exact_matches_cpu_exact_except_for_flushed_subnormals` pins it:
    /// every divergence from CPU Exact must be a subnormal flushed to zero.
    ///
    /// The choice stays on this handle: clones share the device thread, and a
    /// Fast handle is not changed by an Exact one.
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.policy = ExecutionPolicy::new(
            numerics,
            self.policy.bf16_accum,
            self.policy.conv2d_tensorops,
            self.policy.attention_precision,
        );
        self
    }

    /// Opt into explicit partial fixed-order GEMM mode
    /// ([`MetalNumerics::FixedOrderGemm`]).
    ///
    /// Ops in [`METAL_EXACT_OPS`] (`linear_*` and non-depthwise
    /// `conv2d_forward`) run tessl's fixed-order f32 GEMM kernels, while all
    /// other supported ops run their fast kernels. Because non-exact ops run
    /// fast kernels, [`ojas_core::BackendCore::numerics`] reports
    /// [`Numerics::Fast`] on this handle.
    pub fn with_fixed_order_gemm(self) -> Self {
        self.with_metal_numerics(MetalNumerics::FixedOrderGemm)
    }

    /// Set the Metal-specific arithmetic dispatch mode directly.
    pub fn with_metal_numerics(mut self, mode: MetalNumerics) -> Self {
        self.policy = ExecutionPolicy::with_metal_numerics(
            mode,
            self.policy.bf16_accum,
            self.policy.conv2d_tensorops,
            self.policy.attention_precision,
        );
        self
    }

    /// Active Metal-specific arithmetic dispatch mode on this handle.
    pub fn metal_numerics(&self) -> MetalNumerics {
        self.policy.numerics
    }

    /// Return this handle's immutable execution policy.
    pub fn execution_policy(&self) -> ExecutionPolicy {
        self.policy
    }

    /// Return a handle sharing this device thread configured to run matmul,
    /// linear, convolution, attention forward, per-head gate and gradient/bias
    /// reductions with true bf16 accumulation (`enabled == true`) or f32
    /// accumulation (`enabled == false`). Attention backward is not among them:
    /// it refuses under this mode with `OjasError::Unsupported`.
    ///
    /// Under [`MetalNumerics::StrictExact`] and
    /// [`MetalNumerics::FixedOrderGemm`], `bf16_accum` is enforced to `false`.
    /// Sibling handles sharing the same device link are never affected.
    pub fn with_bf16_accumulation(&self, enabled: bool) -> Self {
        let mut next = self.clone();
        next.policy = ExecutionPolicy::with_metal_numerics(
            self.policy.numerics,
            enabled,
            self.policy.conv2d_tensorops,
            self.policy.attention_precision,
        );
        next
    }

    /// Whether this handle runs with true bf16 accumulation.
    pub fn bf16_accumulation(&self) -> bool {
        self.policy.bf16_accum
    }

    /// Return a handle sharing this device thread configured to use `mode` as
    /// the input precision for Metal TensorOps attention kernels
    /// ([`AttentionPrecision::F32`] or [`AttentionPrecision::Bf16Native`]).
    ///
    /// Under [`MetalNumerics::StrictExact`] and
    /// [`MetalNumerics::FixedOrderGemm`], `attention_precision` is enforced to
    /// [`AttentionPrecision::F32`]. Sibling handles sharing the same device
    /// link are never affected.
    pub fn with_attention_precision(&self, mode: AttentionPrecision) -> Self {
        let mut next = self.clone();
        next.policy = ExecutionPolicy::with_metal_numerics(
            self.policy.numerics,
            self.policy.bf16_accum,
            self.policy.conv2d_tensorops,
            mode,
        );
        next
    }

    /// Current input precision for Metal TensorOps attention kernels on this
    /// handle. Always [`AttentionPrecision::F32`] under [`Numerics::Exact`].
    pub fn attention_precision(&self) -> AttentionPrecision {
        self.policy.attention_precision
    }

    /// Whether TensorOps attention should run with native `bfloat` inputs and
    /// `f32` cooperative register accumulation.
    pub(super) fn attn_bf16_native(&self) -> bool {
        self.link.has_tensorops()
            && !self.bf16_accumulation()
            && self.attention_precision() == AttentionPrecision::Bf16Native
    }

    /// Prepare an attention operand for either native `Bf16` (4-byte-aligned
    /// `DType::Bf16` buffer, zero widening when already `Bf16`) or `F32`
    /// (widening `Bf16` to `F32`).
    pub(super) fn attn_operand(
        &self,
        op: &'static str,
        t: &Tensor,
        bf16_native: bool,
    ) -> Res<(Tensor, Arg)> {
        if bf16_native {
            let b = match t.dtype() {
                DType::Bf16 if t.byte_offset().is_multiple_of(4) => t.clone(),
                DType::Bf16 => {
                    let f = self.to_f32(t)?;
                    self.to_bf16(&f)?
                }
                DType::F32 => self.to_bf16(t)?,
                _ => t.clone(),
            };
            let arg = self.arg(op, &b, DType::Bf16)?;
            Ok((b, arg))
        } else {
            let w = self.widened(t)?;
            let arg = self.f32(op, &w)?;
            Ok((w, arg))
        }
    }

    /// Return a handle sharing this device thread that sends the convolutions
    /// tessl's matrix-unit op covers to it, in the precision given
    /// ([`Conv2dTensorOps`]), or keeps every convolution on the im2col route
    /// (`Off`).
    ///
    /// Under [`Numerics::Exact`], `conv2d_tensorops` is enforced to
    /// [`Conv2dTensorOps::Off`]. Sibling handles sharing the same device link
    /// are never affected.
    pub fn with_conv2d_tensorops(&self, mode: Conv2dTensorOps) -> Self {
        let mut next = self.clone();
        next.policy = ExecutionPolicy::with_metal_numerics(
            self.policy.numerics,
            self.policy.bf16_accum,
            mode,
            self.policy.attention_precision,
        );
        next
    }

    /// Which convolutions take tessl's matrix-unit op on this handle
    /// ([`Self::with_conv2d_tensorops`]).
    pub fn conv2d_tensorops(&self) -> Conv2dTensorOps {
        self.policy.conv2d_tensorops
    }

    /// Under [`Numerics::Exact`], `MetalBackend` only executes fixed-order
    /// kernels for the 6 covered GEMM ops (`linear_forward`,
    /// `linear_backward`, `linear_backward_input`, `linear_backward_weight`,
    /// `linear_bias_forward`, and non-depthwise `conv2d_forward`). Every
    /// other compute op fails closed with [`OjasError::Unsupported`] rather
    /// than silently running a fast kernel.
    ///
    /// Apple GPU fixed-order GEMMs flush subnormal values (operands, products,
    /// partial sums, and results) to zero, so Metal `Exact` matches CPU
    /// `Exact` bit-for-bit only on normal values.
    #[inline(always)]
    fn refuse_non_exact(&self, op: &'static str) -> Res<()> {
        if self.policy.numerics == MetalNumerics::StrictExact {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "{op} has no fixed-order kernel on Metal under Numerics::Exact; \
                     use Numerics::Fast, MetalBackend::with_fixed_order_gemm() for explicit \
                     partial fixed-order GEMM mode, or the CPU backend \
                     (note: Metal fixed-order GEMMs cover only linear_* and non-depthwise \
                     conv2d_forward, and Apple GPU flushes subnormals to zero so Metal Exact \
                     matches CPU Exact only on normal values)"
                ),
            });
        }
        Ok(())
    }

    /// Attention backward has no bf16-accumulation form that is correct: the
    /// kernels' P, dS and `rowsum(dO . O)` delta are bf16 there, so the
    /// score-gradient rows do not sum to zero. It refuses under the mode, under
    /// the caller's op name, before any widening or budget charge.
    fn refuse_bf16_attention_backward(&self, op: &'static str) -> Res<()> {
        if self.bf16_accumulation() {
            return Err(OjasError::Unsupported {
                op,
                detail: "attention backward under bf16 accumulation is refused: P, dS and the \
                         rowsum(dO . O) delta are bf16 there, so the score-gradient rows do \
                         not sum to zero; run the backward with with_bf16_accumulation(false) \
                         on a forward that was also run in f32"
                    .to_string(),
            });
        }
        Ok(())
    }

    fn call(&self, cmd: Cmd) -> Res<Reply> {
        self.link.call_with(cmd, self.bf16_accumulation())
    }

    fn lane_of(&self, a: &Tensor, b: &Tensor) -> Lane {
        if self.policy.numerics.uses_fixed_order_gemm() {
            return Lane::FixedOrder;
        }
        if self.bf16_accumulation() {
            Lane::Bf16Accum
        } else {
            self.link.lane(a.bf16_exact(), b.bf16_exact())
        }
    }

    /// Executes or returns device name.
    pub fn device_name(&self) -> &str {
        self.link.device_name()
    }

    /// Whether the device runs tessl's cooperative TensorOps kernels. Without
    /// them, bf16-exact operands take the exact-f32 lane like any other.
    pub fn has_tensorops(&self) -> bool {
        self.link.has_tensorops()
    }

    /// The device's recommended working set and what this process holds on
    /// it now. The result is an [`ojas_device::MemoryProbe`] for
    /// [`ojas_device::ResourcePlan::derive`]. Answered on a poisoned backend
    /// too; it records and commits nothing.
    pub fn memory(&self) -> Result<crate::MetalMemory, OjasError> {
        self.read_memory(false)
    }

    /// [`Self::memory`], then [`crate::MetalMemory::peak_allocated`]
    /// restarts from what is allocated now: the reading's peak covers the
    /// span since the backend opened or the last reset.
    pub fn memory_and_reset_peak(&self) -> Result<crate::MetalMemory, OjasError> {
        self.read_memory(true)
    }

    fn read_memory(&self, reset_peak: bool) -> Result<crate::MetalMemory, OjasError> {
        match self.link.call(Cmd::Memory { reset_peak })? {
            Reply::Memory(m) => Ok(m),
            other => Err(metal_err(format!("memory: device returned {other:?}"))),
        }
    }

    /// Run `f` on this backend's device thread with the thread's own tessl
    /// runtime: the one queue, buffer pool, pipeline cache and residency set
    /// every op of this backend (and its clones) already uses. A provider
    /// that builds its tessl objects from `rt` here (ojas-qwen35's
    /// `Qwen35Step::open_on`) shares that pool instead of opening a second
    /// `GpuRuntime`.
    ///
    /// `GpuRuntime` is `!Send`, so everything `f` builds from it must be
    /// built and dropped inside `f`; only `f` itself crosses threads. A
    /// provider that wants a handle across calls needs the device-thread
    /// registry sketched in `DESIGN-one-runtime.md`. Results leave through a
    /// channel the closure owns.
    ///
    /// The device is settled before `f` runs (a pending fault is returned
    /// instead of running it), runs `f` with `async_encode` off, and is
    /// waited idle after; see `Worker::run_provider`. A panic in `f`
    /// poisons this backend like any device-thread panic. Other ops queue
    /// behind `f` for as long as it runs.
    ///
    /// An [`OjasError::WaitTimeout`] from the final wait means `f` ran and
    /// its work is committed, not complete. The timeout is held: call
    /// `sync` until it returns `Ok` (the budget may need
    /// raising), and read `f`'s buffers only after that. **Never call
    /// `with_runtime` with the same `f` again**: it would run `f` a second
    /// time and apply its work twice.
    ///
    /// `f` may use the `MTLDevice` and queue objects directly, but it must
    /// not make a blocking call into any ojas Metal backend, its own or
    /// another's (an op, `sync`, `trim_pool`, `download`, or a budget
    /// reservation whose trim would call one): it runs on a device thread,
    /// and such a call is refused with an error, since two closures waiting
    /// on each other's backends would never return. Dropping a tensor (a
    /// free) is allowed, because it never waits.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn with_runtime<F>(&self, f: F) -> Result<(), OjasError>
    where
        F: FnOnce(&Arc<tessl::GpuRuntime>) -> Result<(), OjasError> + Send + 'static,
    {
        let job = crate::link::RunBox(Box::new(move |rt: &dyn Any| {
            let rt = rt
                .downcast_ref::<Arc<tessl::GpuRuntime>>()
                .ok_or_else(|| metal_err("with_runtime: the device thread passed no runtime"))?;
            f(rt)
        }));
        match self.link.call(Cmd::Run(job))? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!(
                "with_runtime: device returned {other:?}"
            ))),
        }
    }

    /// Release every freed buffer the device keeps cached for reuse, after
    /// a waited commit returns the ones freed since the last. Live tensors
    /// are untouched, and later frees cache as before. The cache is not
    /// charged to the budget (see the module docs); this hands its memory
    /// back, as wgpu's `WgpuContext::trim_pool` does. An allocation that
    /// fails for want of device memory does it on its own before giving up.
    pub fn trim_pool(&self) -> Result<(), OjasError> {
        match self.link.call(Cmd::TrimPool)? {
            Reply::Done | Reply::Trimmed(_) => Ok(()),
            other => Err(metal_err(format!("trim_pool: device returned {other:?}"))),
        }
    }

    /// Commit everything this device has recorded and wait for it on the
    /// device thread, without reporting a fault: a fault found stays pending
    /// for the next sync point, as after a raw read (the wait counts as
    /// `Wait::Read`).
    ///
    /// A host lease on a mapped buffer this device has bound (an adopted
    /// tessl `SharedBuf`, `Tensor::from_mapped` then `upload`) waits for the
    /// bind's stamp, and a stamp the device has not submitted is refused with
    /// `NotSubmitted`, never waited on (`ojas_core::hal`, "Never wait on an
    /// uncommitted value"). The caller that holds such a tensor flushes, then
    /// reads: `flush` and then `Tensor::to_host` is a raw read that leaves its
    /// fault pending. The wait is the device thread's, so a slow GPU is a
    /// retryable [`OjasError::WaitTimeout`] here, and the lease that follows
    /// finds its stamp complete. [`BackendCore::download`] of a mapped tensor
    /// flushes on its own.
    pub fn flush(&self) -> Result<(), OjasError> {
        match self.link.call(Cmd::Flush)? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("flush: device returned {other:?}"))),
        }
    }

    /// Declare `tensor` a frozen parameter, once, at load: its values are
    /// scanned for NaN and infinity now (an `F32` or `Bf16` device tensor),
    /// and from then on no matmul, embedding gather or fused cross-entropy
    /// that reads it (or an exact `f32` widening of it) scans it again. A
    /// step over a frozen 2B base otherwise re-reads every weight once per
    /// use for nothing: the weights cannot change.
    ///
    /// The mark is on the device buffer, so every view of the tensor shares
    /// it, and it holds only while nothing writes that buffer: an
    /// `adamw_step`, `muon_ns5_step`, `accumulate_grad`, `scale_grad` or
    /// `kv_cache_write` that targets it is refused with
    /// [`OjasError::Backend`] before it records anything. The scan is
    /// recorded like any other: a NaN or infinity is [`OjasError::NonFinite`]
    /// at the next [`ojas_core::BackendCore::sync`], and the mark is then withdrawn, so a
    /// buffer that was not finite is scanned by every later op as before.
    /// Freed with its buffer. Freezing a window of a buffer marks only that
    /// window.
    pub fn freeze_checked(&self, tensor: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "freeze_checked";
        let half = match tensor.dtype() {
            DType::F32 => false,
            DType::Bf16 => true,
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got,
                })
            }
        };
        let x = self.arg(OP, tensor, tensor.dtype())?;
        match self.link.call(Cmd::Freeze { x, half })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    /// Waited GPU commits this backend's device thread has made since it
    /// opened, shared by every clone. Telemetry for tests and benches, not a
    /// stable API.
    #[doc(hidden)]
    pub fn waits(&self) -> u64 {
        self.link.wait_counts().total()
    }

    /// Compute dispatches this backend's device thread has encoded since it
    /// opened, shared by every clone, counted when each command finishes.
    /// Telemetry for tests and benches, not a stable API.
    #[doc(hidden)]
    pub fn dispatches(&self) -> u64 {
        self.link.dispatches()
    }

    /// The fewest threadgroups (32 query rows of a plane each) a non-causal,
    /// unwindowed call with no key lengths and no bias, at a head dim in
    /// `FLASH_CROSS_HEAD_DIMS` (16, 32, 64, 128, 256), must launch for the
    /// dispatcher to run it on the flash kernel (`FLASH_MIN_GROUPS`; with a
    /// bias the floor is `FLASH_MIN_GROUPS_WITH_BIAS`); fewer stays on split-K or the scalar kernel.
    /// The routing test pins both sides of it. Not a stable API.
    #[doc(hidden)]
    pub fn flash_min_groups() -> u64 {
        FLASH_MIN_GROUPS
    }

    /// Dispatches of the kernel (pipeline) named `name` this backend's device
    /// thread has encoded since it opened, shared by every clone: what ran,
    /// where a planner query such as `attention_saving_kernel` says what would.
    /// Counted when the kernel is encoded, so read it after `sync`. It counts
    /// only Ojas's own pipelines, the ones the device thread's `k1`, `k2` and
    /// `ktg` helpers dispatch; kernels tessl dispatches (`encoder_attn`, the
    /// GEMMs) are not counted and read 0 here. Telemetry for tests and
    /// benches, not a stable API.
    #[doc(hidden)]
    pub fn kernel_dispatches(&self, name: &str) -> u64 {
        self.link.kernel_dispatches(name)
    }

    /// [`ojas_core::BackendFloat::permute`] on the generic one-thread-per-element kernel
    /// whatever the pattern planner would pick: the reference arm of the
    /// pattern tests and the permute bench. Not a stable API.
    #[doc(hidden)]
    pub fn permute_generic(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        let (out, cmd) = self.permute_cmd(input, dims, true)?;
        self.one("permute", &out, 0, cmd)
    }

    /// [`ojas_core::BackendModule::conv2d_forward`] through im2col whatever the shape: the
    /// route a 1 x 1 stride 1 unpadded convolution took before it skipped
    /// im2col, the reference arm of the pointwise tests and the conv bench.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn conv2d_via_im2col(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        self.conv2d_routed(input, weight, bias, params, false)
    }

    /// [`ojas_core::BackendModule::conv2d_forward`], taking the pointwise route where
    /// `allow_pointwise` and [`pointwise_conv`] agree.
    fn conv2d_routed(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
        allow_pointwise: bool,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "conv2d_forward";
        let dims = conv2d_forward_dims(input, weight, bias, params)?;
        refuse_unsupported_conv2d(OP, &dims)?;
        if dims.params.groups > 1 {
            self.refuse_non_exact(OP)?;
        }
        let geom = conv_geom(OP, &dims)?;
        let lane = self.lane_of(input, weight);
        // One read of the mode: the route and its charge must agree.
        // Fixed-order exact convolutions never take the TensorOps route.
        let mode = if lane == Lane::FixedOrder {
            Conv2dTensorOps::Off
        } else {
            self.conv2d_tensorops()
        };
        let tops_elems = if dims.params.groups > 1 {
            None
        } else {
            crate::device::conv2d_tops_scratch_elems(mode, &geom)?
        };
        // The route is fixed by the shapes and by where the input window
        // starts: a `Bf16` input is widened into a new buffer at offset 0, any
        // other keeps its own offset. So the GEMM's i32 extents are bounded
        // for the route the call will take, before anything is widened,
        // reserved or dispatched; the check after widening only confirms it.
        let x_off = if input.dtype() == DType::Bf16 {
            0
        } else {
            input.byte_offset()
        };
        let pointwise = allow_pointwise && pointwise_conv(&dims, x_off);
        let tops_scratch = if pointwise { None } else { tops_elems };
        if dims.params.groups == 1 {
            let route = if pointwise {
                ConvGemm::Pointwise
            } else if tops_scratch.is_some() {
                ConvGemm::Tops
            } else {
                ConvGemm::Im2col
            };
            conv2d_fits(OP, &dims, route)?;
        }
        let (input, weight) = (self.widened(input)?, self.widened(weight)?);
        let bias = bias.map(|b| self.widened(b)).transpose()?;
        let (x, w) = (self.f32(OP, &input)?, self.f32(OP, &weight)?);
        let bias_arg = bias.as_ref().map(|b| self.f32(OP, b)).transpose()?;
        if dims.params.groups > 1 {
            // Depthwise: one direct kernel (not fixed-order), no im2col matrix and no scratch.
            self.refuse_non_exact(OP)?;
            u32_dim(OP, product(OP, &dims.out_shape())?)?;
            let cmd = Cmd::DepthwiseConv2d {
                op: OP,
                x,
                w,
                bias: bias_arg,
                geom,
            };
            return self.one(OP, &dims.out_shape(), 0, cmd);
        }
        if (allow_pointwise && pointwise_conv(&dims, x.off)) != pointwise {
            return Err(metal_err(format!(
                "{OP}: the operand's window moved after the route was bounded"
            )));
        }
        let scratch = if let Some(elems) = tops_scratch {
            // tessl's padded NHWC input copy and HWIO weights, in f16 or f32:
            // no im2col matrix and no product.
            elems
        } else if pointwise {
            // No im2col matrix and no product: the GEMM writes the output.
            // tessl's bf16 lane narrows the input of each image and the
            // weight on every call, and the copies live until the command
            // ends.
            plus(
                OP,
                copied_elems(OP, ReadAs::Matrix, &[w])?,
                lane_copies(OP, lane, x.n, product(OP, &[w.n, dims.batch])?)?,
            )?
        } else {
            let rows = product(OP, &[dims.batch, dims.out_height, dims.out_width])?;
            let width = product(OP, &[dims.in_channels, dims.kernel[0], dims.kernel[1]])?;
            let cols = product(OP, &[rows, width])?;
            let prod = product(OP, &[rows, dims.out_channels])?;
            u32_dim(OP, cols)?;
            plus(
                OP,
                plus(
                    OP,
                    plus(OP, cols, prod)?,
                    copied_elems(OP, ReadAs::Matrix, &[w])?,
                )?,
                lane_copies(OP, lane, cols, w.n)?,
            )?
        };
        let cmd = Cmd::Conv2d {
            op: OP,
            x,
            w,
            bias: bias_arg,
            geom,
            lane,
            pointwise,
            tops: if tops_scratch.is_some() {
                mode
            } else {
                Conv2dTensorOps::Off
            },
        };
        self.one(OP, &dims.out_shape(), scratch, cmd)
    }

    /// [`ojas_core::BackendModule::attention_forward_saving`] on the split-K tiled kernels
    /// (the scalar kernel where they cannot run, and `CapacityExceeded` where
    /// the budget cannot hold their partials) whatever the dispatcher
    /// would pick: the split-K reference arm of the flash tests and bench.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn attention_forward_saving_splitk(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.saving_with(q, k, v, opts, AttnKernel::SplitK)
    }

    /// [`ojas_core::BackendModule::attention_forward_saving`] on the TensorOps flash kernel
    /// wherever it covers the call, below the threadgroup floor the
    /// dispatcher keeps (`FLASH_MIN_GROUPS`) as well: how the bench measures
    /// short-Q calls against split-K. A call the kernel does not cover runs
    /// as the dispatcher would run it. Not a stable API.
    #[doc(hidden)]
    pub fn attention_forward_saving_flash(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.saving_with(q, k, v, opts, AttnKernel::Flash)
    }

    /// [`ojas_core::BackendModule::attention_forward_saving`] on the scalar `ojas_attn_gen_fwd`
    /// whatever the dispatcher would pick: the oracle arm of the flash tests.
    /// Not a stable API.
    #[doc(hidden)]
    pub fn attention_forward_saving_scalar(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.saving_with(q, k, v, opts, AttnKernel::Scalar)
    }

    fn saving_with(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
        kernel: AttnKernel,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "attention_forward_saving";
        let dims = attention_forward_saving_dims(q, k, v, &opts)?;
        let bias = opts.bias.map(|b| self.widened(b)).transpose()?;
        self.attn_forward_with(
            OP,
            &dims,
            [q, k, v],
            bias.as_ref(),
            opts.mask,
            (opts.key_lens, opts.scale),
            kernel,
            false,
        )
    }

    /// The kernel `attention_forward_saving` plans for these operands:
    /// `"flash"` (unified TensorOps single-pass), `"splitk"` (unified
    /// TensorOps split-K partials + combine) or `"scalar"` (`ojas_attn_gen_fwd`
    /// fallback on non-TensorOps devices or under `bf16_accumulation`).
    /// Not a stable API.
    #[doc(hidden)]
    pub fn attention_saving_kernel(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<&'static str, OjasError> {
        let dims = attention_forward_saving_dims(q, k, v, &opts)?;
        let geom = attn_launch("attention_forward_saving", &dims, false)?;
        let _extra = attn_extra("attention_forward_saving", &dims, opts.scale)?;
        if !self.link.has_tensorops() || self.bf16_accumulation() || !tensorops_attn_covers(&geom) {
            return Ok("scalar");
        }
        Ok(if splitk_plan(&geom, false).is_some() {
            "splitk"
        } else {
            "flash"
        })
    }

    /// The kernel [`ojas_core::BackendFloat::permute`] of `input` by `dims` runs on:
    /// `"runs"`, `"transpose"` or `"generic"` (`src/permute.rs`). Validates
    /// as `permute` does and records nothing. Not a stable API.
    #[doc(hidden)]
    pub fn permute_pattern(
        &self,
        input: &Tensor,
        dims: &[usize],
    ) -> Result<&'static str, OjasError> {
        match self.permute_cmd(input, dims, false)?.1 {
            Cmd::Permute {
                x,
                rank,
                oshape,
                istride,
                ..
            } => Ok(permute::plan(rank as usize, &oshape, &istride, x.off, 0).name()),
            _ => Err(metal_err("permute_pattern: not a permute command")),
        }
    }

    /// [`Self::waits`] by trigger: every waited commit counted once, under
    /// what made it wait (an upload while work was recorded, a read, a
    /// sync, `clip_grad_norm`, the memory cap, the working set, a full
    /// status slab, a recycle after a failed allocation). Telemetry for
    /// tests and benches, not a stable API.
    #[doc(hidden)]
    pub fn wait_counts(&self) -> WaitCounts {
        self.link.wait_counts()
    }

    /// Host-to-device uploads this backend's device thread has accepted
    /// since it opened, shared by every clone, by the route each took:
    /// which bytes were copied into a device buffer and which were adopted
    /// without a copy. The readback side is
    /// [`ojas_core::Budget::device_readbacks`]. Telemetry for tests and
    /// benches, not a stable API.
    #[doc(hidden)]
    pub fn upload_counts(&self) -> UploadCounts {
        self.link.upload_counts()
    }

    /// Carry uploads of at most 64 KiB inline, and `U32` uploads of any size
    /// through a host-written fresh buffer, while work is recorded (the
    /// default); or turn both off so every such upload waits as it did
    /// before either existed. For before/after wait measurements; not a
    /// stable API.
    #[doc(hidden)]
    pub fn set_inline_uploads(&self, on: bool) -> Result<(), OjasError> {
        match self.link.call(Cmd::InlineUploads { on })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!(
                "set_inline_uploads: device returned {other:?}"
            ))),
        }
    }

    /// The memory cap in force: the byte count past which the device thread
    /// waits for a commit. Bytes allocated since the last waited commit
    /// (counted as [`WaitCounts::mem_cap`]) and bytes freed since it
    /// ([`WaitCounts::freed`]) are compared with it. A backend opens with the
    /// smaller of 1 GiB and a quarter of its budget, and
    /// [`Self::set_mem_cap`] moves it for every handle on the device.
    ///
    /// This is [`crate::MetalMemory::mem_cap`], the same reading the
    /// resource plan sets aside twice (see the module docs). It is not a
    /// device command: it neither waits nor commits, does not count toward
    /// the commit triggers, and is answered on a poisoned backend too. Like
    /// [`Self::memory`] it is queued behind work already submitted, so it
    /// returns once the device thread reaches it, and it sees every
    /// [`Self::set_mem_cap`] that has returned.
    pub fn mem_cap(&self) -> Result<u64, OjasError> {
        self.read_memory(false).map(|m| m.mem_cap)
    }

    /// Move the memory cap, for every handle that shares the device thread
    /// (`with_budget` handles included), until the next call. The new cap
    /// takes effect for the next trigger check; [`Self::mem_cap`] and
    /// [`Self::memory`] report it from then on, so a plan made after this
    /// call sets aside two of the new caps. A plan made before it keeps the
    /// figure it was given: probe again to re-plan.
    ///
    /// A cap is refused as [`OjasError::OutOfRange`], on the host and before
    /// anything reaches the device, when it is zero (a cap of 1 already waits
    /// after every allocating command, so zero prevents nothing it would
    /// stall) or above the budget the backend opened with (a larger cap would
    /// void the residency bound in the module docs). A refused cap runs no
    /// device command: it recycles nothing, waits for nothing, and leaves the
    /// cap as it was, on a poisoned backend as on a healthy one.
    ///
    /// A cap in range is a device command: the device runs its freed-bytes
    /// check at the old cap, installs the new one, then runs its commit
    /// triggers at the new one. Lowering the cap below the bytes allocated
    /// since the last waited commit, with work recorded, therefore makes this
    /// call wait for a commit once (counted as [`WaitCounts::mem_cap`]); it
    /// returns after that commit. On a poisoned backend it is
    /// [`OjasError::Poisoned`].
    ///
    /// A lower cap trades resident memory for more waited commits; a higher
    /// one the reverse, and the device may then hold up to twice the
    /// increase more outside the budget. The default does not change with
    /// this call.
    pub fn set_mem_cap(&self, bytes: u64) -> Result<(), OjasError> {
        check_mem_cap(bytes, self.link.budget_cap())?;
        match self.link.call(Cmd::SetMemCap { bytes })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("set_mem_cap: device returned {other:?}"))),
        }
    }

    /// Set how many dispatches the device thread records before it commits
    /// them to the GPU without waiting (256 when a backend opens). An
    /// unwaited commit lets the GPU run what was recorded while the host
    /// records the next ops or does work of its own; a smaller count starts
    /// the GPU sooner, at the cost of one more commit each time. It moves
    /// when work reaches the GPU, not what it computes: the bits are those
    /// of a run that never commits early
    /// (`overlap_commits_from_many_threads_match_a_serial_run_bit_for_bit`).
    /// It applies to every handle on the device. Zero is
    /// [`OjasError::OutOfRange`]; on a poisoned backend it is
    /// [`OjasError::Poisoned`].
    pub fn set_overlap_dispatches(&self, dispatches: usize) -> Result<(), OjasError> {
        check_overlap_dispatches(dispatches)?;
        match self.link.call(Cmd::SetOverlap { dispatches })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!(
                "set_overlap_dispatches: device returned {other:?}"
            ))),
        }
    }

    /// Another handle on this backend's device that charges `budget`
    /// instead: it accepts this backend's tensors and shares its device
    /// thread, faults and `sync`, as wgpu's `WgpuBackend::with_context`
    /// shares a context. The device's memory cap and pool cache cap stay
    /// the ones set from the opening backend's budget.
    ///
    /// ojas-capi's load uses it on the production path: a session whose
    /// budget the device plan cuts below the caller's is rebound to the
    /// smaller budget (`model::open`). Tests use it to hold operands on one
    /// budget and run an op under another (`tests/shape_first.rs`).
    /// The numerics mode stays the caller's.
    ///
    /// Pressure on `budget` trims this backend's pool: a handler for this
    /// link is registered on it unless it already has one, directly or from
    /// an ancestor. The trim runs on the thread that reserves; reserved from
    /// a `with_runtime` closure (any Metal device thread) it is refused and
    /// the reservation is `CapacityExceeded`.
    pub fn with_budget(&self, budget: Budget) -> Self {
        let key = Some(Arc::as_ptr(&self.link) as usize);
        if !budget.trim_handlers().iter().any(|h| h.pool_key() == key) {
            let handler = Arc::new(MetalTrimHandler {
                link: Arc::downgrade(&self.link),
            });
            budget.add_trim_handler(handler);
        }
        Self {
            link: Arc::clone(&self.link),
            budget,
            policy: self.policy,
        }
    }

    /// `t`'s window as a lend argument when this device can lend it in place:
    /// a contiguous, non-empty view of a buffer this link made. `None` for
    /// anything else, which the lend then downloads. The decision is by what
    /// `t` is, never by trying and catching an error.
    fn lend_arg(&self, t: &Tensor) -> Res<Option<crate::link::LendArg>> {
        let Some(buf) = t.device_buffer() else {
            return Ok(None);
        };
        let Some(mb) = buf.as_any().downcast_ref::<MetalBuffer>() else {
            return Ok(None);
        };
        if !Arc::ptr_eq(&mb.link, &self.link) || !t.is_contiguous()? {
            return Ok(None);
        }
        let n = t.num_elements()?;
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(crate::link::LendArg {
            id: mb.id,
            off: t.byte_offset(),
            n,
            dtype: t.dtype(),
        }))
    }

    fn arg(&self, op: &'static str, t: &Tensor, dtype: DType) -> Res<Arg> {
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Metal),
            found: None,
        })?;
        if buf.backend() != BackendId::Metal {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Metal),
                found: Some(buf.backend()),
            });
        }
        let mb = buf
            .as_any()
            .downcast_ref::<MetalBuffer>()
            .ok_or_else(|| metal_err(format!("{op}: Metal tensor is not an ojas-metal buffer")))?;
        if !Arc::ptr_eq(&mb.link, &self.link) {
            return Err(metal_err(format!(
                "{op}: tensor belongs to a different MetalBackend device"
            )));
        }
        if t.dtype() != dtype {
            return Err(OjasError::Dtype {
                op,
                expected: dtype,
                got: t.dtype(),
            });
        }
        if !t.is_contiguous()? {
            return Err(shape(op, "non-contiguous view is not supported"));
        }
        let n = t.num_elements()?;
        if n == 0 || t.shape().contains(&0) {
            return Err(shape(op, "empty tensor"));
        }
        if n > u32::MAX as usize {
            return Err(OjasError::Unsupported {
                op,
                detail: format!("{n} elements exceed the kernels' 32-bit indexing"),
            });
        }
        Ok(Arg {
            id: mb.id,
            off: t.byte_offset(),
            n,
        })
    }

    /// Placement check for zero-copy strided F32/F16 elementwise ops (no contiguity requirement).
    fn arg_strided(&self, op: &'static str, t: &Tensor) -> Res<Arg> {
        let buf = t.device_buffer().ok_or(OjasError::Placement {
            op,
            expected: Some(BackendId::Metal),
            found: None,
        })?;
        if buf.backend() != BackendId::Metal {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Metal),
                found: Some(buf.backend()),
            });
        }
        let mb = buf
            .as_any()
            .downcast_ref::<MetalBuffer>()
            .ok_or_else(|| metal_err(format!("{op}: Metal tensor is not an ojas-metal buffer")))?;
        if !Arc::ptr_eq(&mb.link, &self.link) {
            return Err(metal_err(format!(
                "{op}: tensor belongs to a different MetalBackend device"
            )));
        }
        if !matches!(t.dtype(), DType::F32 | DType::F16) {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: t.dtype(),
            });
        }
        let n = t.num_elements()?;
        if n == 0 || t.shape().contains(&0) {
            return Err(shape(op, "empty tensor"));
        }
        Ok(Arg {
            id: mb.id,
            off: t.byte_offset(),
            n,
        })
    }

    /// Dispatches a strided/broadcasted binary forward op.
    ///
    /// Under [`Numerics::Exact`], `residual_add_forward` (`mode == 0`) and
    /// `mul_forward` (`mode == 1`) route to `exact_strided_binary` with
    /// safe-math f32 arithmetic and non-finite fault reporting; unsupported
    /// modes fail closed via [`Self::refuse_non_exact`]. As with other Metal
    /// `Numerics::Exact` kernels, Apple GPU flushes f32 subnormals to zero, so
    /// bit-identity with CPU `Exact` holds on normal values.
    fn strided_binary_op(
        &self,
        op: &'static str,
        dims: &ojas_core::shapes::StridedBroadcastDims,
        a: &Tensor,
        b: &Tensor,
        mode: u32,
    ) -> Res<Tensor> {
        let exact = self.policy.numerics() == Numerics::Exact;
        if exact && !matches!(mode, 0 | 1) {
            self.refuse_non_exact(op)?;
        }
        let aa = self.arg_strided(op, a)?;
        let ba = self.arg_strided(op, b)?;
        let rank = u32_dim(op, dims.out_shape.len())?;
        u32_dim(op, dims.out_elems)?;
        let flags = u32::from(a.dtype() == DType::F16) | (u32::from(b.dtype() == DType::F16) << 1);
        let mut geom = Vec::with_capacity(3 * dims.out_shape.len().max(1));
        for &e in &dims.out_shape {
            geom.push(u32_dim(op, e)?);
        }
        for &s in &dims.a_strides {
            geom.push(u32_dim(op, s)?);
        }
        for &s in &dims.b_strides {
            geom.push(u32_dim(op, s)?);
        }
        if geom.is_empty() {
            geom.push(0);
        }
        let cmd = if exact {
            Cmd::ExactStridedBinary {
                a: aa,
                b: ba,
                geom,
                out_elems: dims.out_elems,
                rank,
                mode,
                flags,
            }
        } else {
            Cmd::StridedBinary {
                a: aa,
                b: ba,
                geom,
                out_elems: dims.out_elems,
                rank,
                mode,
                flags,
            }
        };
        self.one(op, &dims.out_shape, 0, cmd)
    }

    /// Dispatches a strided unary forward op.
    ///
    /// Under [`Numerics::Exact`], `relu_forward` (`mode == 0`), `silu_forward`
    /// (`mode == 1`), `sigmoid_forward` (`mode == 2`), and `scale_forward`
    /// (`mode == 6`) route to `exact_strided_unary` using `exact_sigmoid` for
    /// sigmoid/SiLU and non-finite fault reporting; unsupported modes fail
    /// closed via [`Self::refuse_non_exact`]. As with other Metal
    /// `Numerics::Exact` kernels, Apple GPU flushes f32 subnormals to zero, so
    /// bit-identity with CPU `Exact` holds on normal values.
    fn strided_unary_op(
        &self,
        op: &'static str,
        dims: &ojas_core::shapes::StridedUnaryDims,
        input: &Tensor,
        mode: u32,
        scalar: f32,
    ) -> Res<Tensor> {
        let exact = self.policy.numerics() == Numerics::Exact;
        if exact && !matches!(mode, 0 | 1 | 2 | 6) {
            self.refuse_non_exact(op)?;
        }
        let xa = self.arg_strided(op, input)?;
        let rank = u32_dim(op, dims.shape.len())?;
        u32_dim(op, dims.elems)?;
        let is_f16 = u32::from(input.dtype() == DType::F16);
        let mut geom = Vec::with_capacity(2 * dims.shape.len().max(1));
        for &e in &dims.shape {
            geom.push(u32_dim(op, e)?);
        }
        for &s in &dims.strides {
            geom.push(u32_dim(op, s)?);
        }
        if geom.is_empty() {
            geom.push(0);
        }
        let cmd = if exact {
            Cmd::ExactStridedUnary {
                x: xa,
                geom,
                out_elems: dims.elems,
                rank,
                mode,
                is_f16,
                scalar,
            }
        } else {
            Cmd::StridedUnary {
                x: xa,
                geom,
                out_elems: dims.elems,
                rank,
                mode,
                is_f16,
                scalar,
            }
        };
        self.one(op, &dims.shape, 0, cmd)
    }

    /// The host copy of `t`'s ids window `a` (an upload's values), or
    /// [`OjasError::Unsupported`] for ids produced on the device, whose
    /// values the host does not hold.
    fn host_ids<'t>(&self, op: &'static str, t: &'t Tensor, a: Arg) -> Res<&'t [u32]> {
        let known = t
            .device_buffer()
            .and_then(|b| b.as_any().downcast_ref::<MetalBuffer>())
            .and_then(|mb| mb.ids.as_ref());
        match known {
            Some(Ids::Host(host)) => host
                .get(a.off / 4..a.off / 4 + a.n)
                .ok_or_else(|| metal_err(format!("{op}: id window is outside its buffer"))),
            _ => Err(OjasError::Unsupported {
                op,
                detail: "the gradient's rows are grouped from the ids on the host; these were \
                         produced on the device"
                    .to_string(),
            }),
        }
    }

    fn f32(&self, op: &'static str, t: &Tensor) -> Res<Arg> {
        self.arg(op, t, DType::F32)
    }

    /// An operand of a matmul-class op ([`ojas_core::BackendCore::bf16_operands`]): a
    /// `Bf16` tensor widened exactly into a new `F32` one charged to the
    /// budget, which lives for the call; any other tensor as it is, for the
    /// op's own checks. The op then runs on `f32` values only, so a `Bf16`
    /// operand gives the bits its widened `F32` copy gives.
    fn widened(&self, t: &Tensor) -> Res<Tensor> {
        match t.dtype() {
            DType::Bf16 | DType::F16 => self.widen_half_to_f32(t),
            _ => Ok(t.clone()),
        }
    }

    fn widen_half_to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        match tensor.dtype() {
            DType::F32 => Ok(tensor.clone()),
            DType::Bf16 => {
                let x = self.arg(OP, tensor, DType::Bf16)?;
                self.one(OP, tensor.shape(), 0, Cmd::ToF32 { x })
            }
            DType::F16 => {
                let x = self.arg(OP, tensor, DType::F16)?;
                self.one(OP, tensor.shape(), 0, Cmd::ToF32F16 { x })
            }
            got => Err(OjasError::Dtype {
                op: OP,
                expected: DType::Bf16,
                got,
            }),
        }
    }

    /// A U32 tensor, with its ids range-checked against `limit` on the host
    /// (`ignore` is skipped). Returns the count of ids neither ignored nor
    /// out of range. The first out-of-range position is
    /// [`OjasError::OutOfRange`], as the device check reported it.
    fn ids(
        &self,
        op: &'static str,
        t: &Tensor,
        limit: u32,
        ignore: Option<u32>,
    ) -> Res<(Arg, u32)> {
        let a = self.arg(op, t, DType::U32)?;
        let known = t
            .device_buffer()
            .and_then(|b| b.as_any().downcast_ref::<MetalBuffer>())
            .and_then(|mb| mb.ids.as_ref())
            .ok_or_else(|| metal_err(format!("{op}: U32 tensor has no host copy of its ids")))?;
        let host = match known {
            Ids::Host(host) => host,
            Ids::Below(bound) => {
                if *bound > limit {
                    return Err(OjasError::OutOfRange {
                        op,
                        detail: format!(
                            "device-produced ids are only known to be below {bound}, past {limit}"
                        ),
                    });
                }
                if ignore.is_some_and(|i| i < *bound) {
                    return Err(OjasError::Unsupported {
                        op,
                        detail: "counting rows equal to the ignore index needs the ids on the \
                                 host; these were produced on the device"
                            .to_string(),
                    });
                }
                return Ok((a, u32_dim(op, a.n)?));
            }
        };
        let start = a.off / 4;
        let window = host
            .get(start..start + a.n)
            .ok_or_else(|| metal_err(format!("{op}: id window is outside its buffer")))?;
        let mut valid = 0u32;
        for (i, &id) in window.iter().enumerate() {
            if ignore == Some(id) {
                continue;
            }
            if id >= limit {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("index at position {i} is out of range"),
                });
            }
            valid += 1;
        }
        Ok((a, valid))
    }

    fn reserve(&self, op: &'static str, elems: usize) -> Res<Reservation> {
        let bytes = elems.checked_mul(4).ok_or_else(|| overflow(op))?;
        self.budget.try_reserve(bytes as u64)
    }

    /// Reserve every output, hold `scratch` elements for the call, run `cmd`,
    /// and wrap the outputs in the order given.
    fn outputs(
        &self,
        op: &'static str,
        shapes: &[&[usize]],
        scratch: usize,
        cmd: Cmd,
    ) -> Res<Vec<Tensor>> {
        self.outputs_with(op, shapes, scratch, cmd, self.bf16_accumulation())
    }

    /// [`Self::outputs`] with the command's `bf16_accum` flag given, not read
    /// from the shared one: a caller that checked the flag once passes what it
    /// checked.
    fn outputs_with(
        &self,
        op: &'static str,
        shapes: &[&[usize]],
        scratch: usize,
        cmd: Cmd,
        bf16_accum: bool,
    ) -> Res<Vec<Tensor>> {
        let mut reservations = Vec::with_capacity(shapes.len());
        for s in shapes {
            reservations.push(self.reserve(op, product(op, s)?)?);
        }
        let _scratch = self.reserve(op, scratch)?;
        self.call_wrap_with(op, shapes, reservations, cmd, bf16_accum)
    }

    /// Run `cmd` and wrap the buffers it returns, in order, as tensors of
    /// `shapes` holding `reservations`.
    fn call_wrap(
        &self,
        op: &'static str,
        shapes: &[&[usize]],
        reservations: Vec<Reservation>,
        cmd: Cmd,
    ) -> Res<Vec<Tensor>> {
        self.call_wrap_with(op, shapes, reservations, cmd, self.bf16_accumulation())
    }

    /// [`Self::call_wrap`] with the command's `bf16_accum` flag given.
    fn call_wrap_with(
        &self,
        op: &'static str,
        shapes: &[&[usize]],
        reservations: Vec<Reservation>,
        cmd: Cmd,
        bf16_accum: bool,
    ) -> Res<Vec<Tensor>> {
        let bufs = match self.link.call_with(cmd, bf16_accum)? {
            Reply::Bufs(bufs) => bufs,
            other => return Err(metal_err(format!("{op}: device returned {other:?}"))),
        };
        let owned: Vec<Arc<MetalBuffer>> = bufs
            .into_iter()
            .map(|b| {
                Arc::new(MetalBuffer {
                    id: b.id,
                    len: b.bytes,
                    link: Arc::clone(&self.link),
                    ids: None,
                })
            })
            .collect();
        if owned.len() != shapes.len() {
            return Err(metal_err(format!(
                "{op}: device returned {} outputs, expected {}",
                owned.len(),
                shapes.len()
            )));
        }
        let mut out = Vec::with_capacity(owned.len());
        for ((buf, s), r) in owned.into_iter().zip(shapes).zip(reservations) {
            let dynbuf: Arc<dyn DeviceBuffer> = buf;
            out.push(Tensor::from_device_reserved(dynbuf, s, DType::F32, r)?);
        }
        Ok(out)
    }

    fn one(&self, op: &'static str, s: &[usize], scratch: usize, cmd: Cmd) -> Res<Tensor> {
        let mut v = self.outputs(op, &[s], scratch, cmd)?;
        v.pop().ok_or_else(|| metal_err(format!("{op}: no output")))
    }

    /// The output shape and the [`Cmd::Permute`] of `input` by `dims`, after
    /// `permute_dims` has validated them.
    fn permute_cmd(
        &self,
        input: &Tensor,
        dims: &[usize],
        generic: bool,
    ) -> Result<(Vec<usize>, Cmd), OjasError> {
        const OP: &str = "permute";
        let out = permute_dims(input, dims)?;
        refuse_bf16_pointwise(OP, &[input])?;
        let x = self.f32(OP, input)?;
        let in_strides = row_major_strides(input.shape());
        let mut oshape = [1u32; MAX_PERMUTE_RANK];
        let mut istride = [0u32; MAX_PERMUTE_RANK];
        for (a, &axis) in dims.iter().enumerate() {
            oshape[a] = u32_dim(OP, out[a])?;
            istride[a] = u32_dim(OP, in_strides[axis])?;
        }
        let cmd = Cmd::Permute {
            x,
            rank: u32_dim(OP, dims.len())?,
            oshape,
            istride,
            generic,
        };
        Ok((out, cmd))
    }

    /// `a + b` or `a * b` over a broadcast whose dims the caller validated.
    fn broadcast(
        &self,
        op: &'static str,
        mul: bool,
        a: &Tensor,
        b: &Tensor,
        dims: &BroadcastDims,
    ) -> Res<Tensor> {
        let (x, y) = (self.f32(op, a)?, self.f32(op, b)?);
        let mut oshape = [1u32; MAX_PERMUTE_RANK];
        let mut xstride = [0u32; MAX_PERMUTE_RANK];
        let mut ystride = [0u32; MAX_PERMUTE_RANK];
        for axis in 0..dims.out_shape.len() {
            oshape[axis] = u32_dim(op, dims.out_shape[axis])?;
            xstride[axis] = u32_dim(op, dims.a_strides[axis])?;
            ystride[axis] = u32_dim(op, dims.b_strides[axis])?;
        }
        u32_dim(op, product(op, &dims.out_shape)?)?;
        let cmd = Cmd::Bcast {
            x,
            y,
            mul,
            rank: u32_dim(op, dims.out_shape.len())?,
            oshape,
            xstride,
            ystride,
        };
        self.one(op, &dims.out_shape, 0, cmd)
    }

    fn two(&self, op: &'static str, a: &[usize], b: &[usize], cmd: Cmd) -> Res<(Tensor, Tensor)> {
        let mut v = self.outputs(op, &[a, b], 0, cmd)?.into_iter();
        match (v.next(), v.next()) {
            (Some(x), Some(y)) => Ok((x, y)),
            _ => Err(metal_err(format!("{op}: missing outputs"))),
        }
    }

    /// Causal SDPA forward after its validator: the output and the
    /// `[B, H, T]` row log-sum-exp. Grouped-query heads read their KV head
    /// in place, so nothing beyond the two outputs is charged.
    fn sdpa_forward(
        &self,
        op: &'static str,
        dims: &SdpaDims,
        window: Option<usize>,
        [q, k, v]: [&Tensor; 3],
        bf16_accum: bool,
    ) -> Res<(Tensor, Tensor)> {
        let bf16_native = !bf16_accum && self.attn_bf16_native();
        let (qt, qa) = self.attn_operand(op, q, bf16_native)?;
        let (_kt, ka) = self.attn_operand(op, k, bf16_native)?;
        let (_vt, va) = self.attn_operand(op, v, bf16_native)?;
        let mut geom = sdpa_launch(op, dims, window, false)?;
        geom.bf16_native = bf16_native;
        let shapes = [qt.shape(), lse_shape(qt.shape())];
        let mut out = self
            .outputs_with(
                op,
                &shapes,
                0,
                Cmd::Sdpa {
                    q: qa,
                    k: ka,
                    v: va,
                    geom,
                },
                bf16_accum,
            )?
            .into_iter();
        match (out.next(), out.next()) {
            (Some(y), Some(lse)) => Ok((y, lse)),
            _ => Err(metal_err(format!("{op}: missing outputs"))),
        }
    }

    /// General attention forward after its validator: the output and the
    /// `[B, H, Tq]` row log-sum-exp. On TensorOps devices (and when not in
    /// sequential `bf16_accumulation` mode), every valid shape runs on the
    /// unified TensorOps kernel `ojas_attn_fwd_d{width}` specialized via
    /// compile-time function constants, with split-K partitioning for short
    /// queries over long keys. Split-K scratch (`splits * bh * q_len * (d + 2)`)
    /// is reserved upfront through the [`Budget`]; overflow returns
    /// `CapacityExceeded` with no silent fallback to scalar. Non-TensorOps
    /// devices and `bf16_accumulation` use `ojas_attn_gen_fwd`.
    #[allow(clippy::too_many_arguments)]
    fn attn_forward(
        &self,
        op: &'static str,
        dims: &AttentionDims,
        qkv: [&Tensor; 3],
        bias: Option<&Tensor>,
        mask: Option<&Tensor>,
        masks: (Option<&Tensor>, Option<f32>),
        allow_512: bool,
    ) -> Res<(Tensor, Tensor)> {
        self.attn_forward_with(
            op,
            dims,
            qkv,
            bias,
            mask,
            masks,
            AttnKernel::Auto,
            allow_512,
        )
    }

    /// [`Self::attn_forward`] with the kernel family chosen: what the
    /// dispatcher picks (`Auto`), or an explicit arm for tests/benches.
    #[allow(clippy::too_many_arguments)]
    fn attn_forward_with(
        &self,
        op: &'static str,
        dims: &AttentionDims,
        [q, k, v]: [&Tensor; 3],
        bias: Option<&Tensor>,
        mask: Option<&Tensor>,
        (key_lens, scale): (Option<&Tensor>, Option<f32>),
        kernel: AttnKernel,
        allow_512: bool,
    ) -> Res<(Tensor, Tensor)> {
        let bf16_accum = self.bf16_accumulation();
        let can_tensorops =
            self.link.has_tensorops() && !bf16_accum && kernel != AttnKernel::Scalar;
        let geom = attn_launch(op, dims, allow_512 && can_tensorops)?;
        let extra = attn_extra(op, dims, scale)?;
        let use_tensorops = can_tensorops && tensorops_attn_covers(&geom);
        let bf16_native = use_tensorops && self.attn_bf16_native();
        let (qt, qa) = self.attn_operand(op, q, bf16_native)?;
        let (_kt, ka) = self.attn_operand(op, k, bf16_native)?;
        let (_vt, va) = self.attn_operand(op, v, bf16_native)?;
        let bias_arg = bias.map(|b| self.f32(op, b)).transpose()?;
        let lens_arg = key_lens.map(|l| self.arg(op, l, DType::U32)).transpose()?;
        let mask_arg = mask.map(|m| self.arg(op, m, DType::Bool)).transpose()?;
        let shapes = [qt.shape(), lse_shape(qt.shape())];
        let command = |geom: AttnGeom| Cmd::Attn {
            op,
            q: qa,
            k: ka,
            v: va,
            bias: bias_arg,
            lens: lens_arg,
            mask: mask_arg,
            geom,
            extra,
        };
        if use_tensorops {
            let splits = match kernel {
                AttnKernel::Flash => None,
                AttnKernel::SplitK => splitk_plan(&geom, true),
                AttnKernel::Auto => splitk_plan(&geom, false),
                AttnKernel::Scalar => None,
            };
            let (final_geom, scratch) = if let Some((splits, per_split)) = splits {
                let words = product(
                    op,
                    &[
                        splits as usize,
                        geom.bh as usize,
                        geom.q_len as usize,
                        geom.d as usize + 2,
                    ],
                )?;
                (
                    AttnGeom {
                        splits,
                        per_split,
                        tensorops: true,
                        bf16_native,
                        ..geom
                    },
                    words,
                )
            } else {
                (
                    AttnGeom {
                        tensorops: true,
                        bf16_native,
                        ..geom
                    },
                    0,
                )
            };
            let mut out = self
                .outputs_with(op, &shapes, scratch, command(final_geom), false)?
                .into_iter();
            return match (out.next(), out.next()) {
                (Some(y), Some(lse)) => Ok((y, lse)),
                _ => Err(metal_err(format!("{op}: missing outputs"))),
            };
        }
        // Scalar fallback (non-TensorOps device, bf16_accumulation, or explicit
        // test oracle): enforces the 256 head-dim limit of `ojas_attn_gen_fwd`.
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, geom.d)?;
        let mut out = self
            .outputs_with(op, &shapes, 0, command(geom), bf16_accum)?
            .into_iter();
        match (out.next(), out.next()) {
            (Some(y), Some(lse)) => Ok((y, lse)),
            _ => Err(metal_err(format!("{op}: missing outputs"))),
        }
    }

    /// Causal SDPA backward after its validator, from the forward's output
    /// and log-sum-exp: `[q, k, v, output, lse, grad_output]`. The only
    /// scratch is the per-row `Dr = dO · O`, `B * H * T` floats; grouped-query
    /// gradients are summed in place onto their KV head.
    fn sdpa_backward(
        &self,
        op: &'static str,
        dims: &SdpaDims,
        window: Option<usize>,
        operands: [&Tensor; 6],
        bf16_accum: bool,
    ) -> Res<(Tensor, Tensor, Tensor)> {
        let [q, k, v, output, lse, grad_output] = operands;
        let bf16_native = !bf16_accum && self.attn_bf16_native();
        let (qt, qa) = self.attn_operand(op, q, bf16_native)?;
        let (kt, ka) = self.attn_operand(op, k, bf16_native)?;
        let (vt, va) = self.attn_operand(op, v, bf16_native)?;
        let out_w = self.widened(output)?;
        let oa = self.f32(op, &out_w)?;
        let la = self.f32(op, lse)?;
        let (_gt, ga) = self.attn_operand(op, grad_output, bf16_native)?;
        let args = [qa, ka, va, oa, la, ga];
        let mut geom = sdpa_launch(op, dims, window, true)?;
        geom.bf16_native = bf16_native;
        let scratch = product(op, lse_shape(qt.shape()))?;
        let mut out = self
            .outputs_with(
                op,
                &[qt.shape(), kt.shape(), vt.shape()],
                scratch,
                Cmd::SdpaBwd { args, geom },
                bf16_accum,
            )?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(a), Some(b), Some(c)) => Ok((a, b, c)),
            _ => Err(metal_err(format!("{op}: missing outputs"))),
        }
    }

    /// One RMSNorm operand set whose shapes `dims` already validated: x, w
    /// and the gradient placed in that order, then the 32-bit caps.
    fn rms_side(
        &self,
        op: &'static str,
        dims: RmsDims,
        x: &Tensor,
        w: &Tensor,
        gy: Option<&Tensor>,
    ) -> Res<RmsSide> {
        let xa = self.f32(op, x)?;
        let wa = self.f32(op, w)?;
        let ga = gy.map(|g| self.f32(op, g)).transpose()?;
        Ok(RmsSide {
            x: xa,
            w: wa,
            gy: ga,
            rows: u32_dim(op, dims.rows)?,
            dim: u32_dim(op, dims.dim)?,
        })
    }

    /// QK-norm as one command (one dispatch sequence instead of two).
    ///
    /// Both pairs are validated (`rms_qk_norm_*_dims`), then q's operands
    /// and then k's are placed, before anything is reserved or recorded, so
    /// a refused call, q's side or k's, records nothing. q is then reserved
    /// as its own call would be. If k's outputs and scratch do not fit the
    /// budget beside q's, this returns `None` and the caller runs the
    /// composition, `rms_norm_*` on q and then on k, which holds only one
    /// side's scratch at a time and records q before k's capacity refusal.
    /// On the device each side has its own status slot, q's recorded first.
    /// Outputs are q's (y, or gx and gw) then k's.
    fn rms_pair(
        &self,
        op: &'static str,
        q: [&Tensor; 2],
        k: [&Tensor; 2],
        grads: Option<[&Tensor; 2]>,
        eps: f32,
    ) -> Res<Option<Vec<Tensor>>> {
        let (qd, kd) = match grads {
            None => rms_qk_norm_forward_dims(q[0], k[0], q[1], k[1], eps)?,
            Some(g) => rms_qk_norm_backward_dims(q[0], k[0], q[1], k[1], g[0], g[1], eps)?,
        };
        let q_side = self.rms_side(op, qd, q[0], q[1], grads.map(|g| g[0]))?;
        let k_side = self.rms_side(op, kd, k[0], k[1], grads.map(|g| g[1]))?;
        let shapes_of = |side: [&Tensor; 2]| -> Vec<Vec<usize>> {
            if grads.is_some() {
                vec![side[0].shape().to_vec(), side[1].shape().to_vec()]
            } else {
                vec![side[0].shape().to_vec()]
            }
        };
        let scratch_of = |s: &RmsSide| {
            if grads.is_some() {
                rms_bwd_scratch(s)
            } else {
                0
            }
        };
        let (q_shapes, k_shapes) = (shapes_of(q), shapes_of(k));
        let mut reservations = Vec::with_capacity(q_shapes.len() + k_shapes.len());
        for s in &q_shapes {
            reservations.push(self.reserve(op, product(op, s)?)?);
        }
        let _q_scratch = self.reserve(op, scratch_of(&q_side))?;
        for s in &k_shapes {
            match product(op, s).and_then(|n| self.reserve(op, n)) {
                Ok(r) => reservations.push(r),
                Err(_) => return Ok(None),
            }
        }
        let Ok(_k_scratch) = self.reserve(op, scratch_of(&k_side)) else {
            return Ok(None);
        };
        let shapes: Vec<&[usize]> = q_shapes
            .iter()
            .chain(&k_shapes)
            .map(Vec::as_slice)
            .collect();
        let cmd = Cmd::Rms {
            sides: vec![q_side, k_side],
            eps,
        };
        self.call_wrap(op, &shapes, reservations, cmd).map(Some)
    }

    /// The device id of a tensor this call may write in place. The tensor
    /// must solely own its buffer, as [`Tensor::write_f32`] requires on the
    /// host; a shared one is [`OjasError::Shape`].
    fn unique(&self, op: &'static str, t: &mut Tensor) -> Res<()> {
        let buf = t.device_buffer_mut()?;
        if buf.as_any().downcast_ref::<MetalBuffer>().is_none() {
            return Err(metal_err(format!("{op}: not an ojas-metal buffer")));
        }
        Ok(())
    }
}

/// rstd and the weight gradient's partial sums of one backward side.
fn rms_bwd_scratch(side: &RmsSide) -> usize {
    side.rows as usize + rms_w_chunks(side.rows) as usize * side.dim as usize
}

fn shape(op: &'static str, detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op,
        detail: detail.into(),
    }
}

fn overflow(op: &'static str) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: "size overflows".to_string(),
    }
}

/// f32 values of scratch `muon_ns5_step` reserves for a `[rows, cols]`
/// matrix: `6 n + 3 r² + 2048` with `n = rows * cols`, `r = min(rows, cols)`.
fn muon_scratch_elems(op: &'static str, rows: usize, cols: usize) -> Res<usize> {
    let n = rows.checked_mul(cols).ok_or_else(|| overflow(op))?;
    let r = rows.min(cols);
    n.checked_mul(6)
        .and_then(|a| r.checked_mul(r)?.checked_mul(3)?.checked_add(a))
        .and_then(|s| s.checked_add(2048))
        .ok_or_else(|| overflow(op))
}

/// Largest `k` `ojas_topk_rows` takes. The kernel walks the whole row once
/// per leader, so its cost grows as `k * cols`; sampling's top-k sits far
/// below this, and a larger `k` belongs to a sort, not `k` selection rounds.
pub const METAL_TOPK_MAX_K: usize = 1024;

/// The conv kernels' geometry of validated `d`: a width tessl is compiled
/// for, and `batch * seq` within 32-bit indexing.
fn conv1d_geom(op: &'static str, d: &Conv1dDims) -> Res<Conv1dGeom> {
    if !CONV1D_WIDTHS.contains(&d.width) {
        return Err(OjasError::Unsupported {
            op,
            detail: format!(
                "Metal's conv1d kernels take widths {CONV1D_WIDTHS:?}, got {}",
                d.width
            ),
        });
    }
    u32_dim(op, product(op, &[d.batch, d.time, d.channels])?)?;
    Ok(Conv1dGeom {
        batch: u32_dim(op, d.batch)?,
        seq: u32_dim(op, d.time)?,
        channels: u32_dim(op, d.channels)?,
        width: u32_dim(op, d.width)?,
    })
}

/// f32 values of weight-gradient scratch the conv backward needs; the device
/// checks this against tessl's `conv1d_silu_bwd_part_len`, which
/// `layout::tests` pins it to.
pub(crate) fn conv1d_part_elems(op: &'static str, d: &Conv1dDims) -> Res<usize> {
    let blocks = product(op, &[d.batch, d.time])?.div_ceil(CONV1D_BWD_ROWS);
    product(op, &[blocks, d.channels, d.width])
}

/// f32 values of weight-gradient scratch the gated-norm backward needs: one
/// row of `dim` per block of rows, as tessl's `gated_rms_norm_bwd_part_len`
/// with one head per row, which `layout::tests` pins it to.
pub(crate) fn gated_rms_part_elems(op: &'static str, d: &RmsDims) -> Res<usize> {
    product(op, &[d.rows.div_ceil(GATED_RMS_BWD_ROWS), d.dim])
}

/// `(rows, dim)` of validated `d` within 32-bit indexing, every element too.
fn gated_rms_geom(op: &'static str, d: &RmsDims) -> Res<(u32, u32)> {
    u32_dim(op, product(op, &[d.rows, d.dim])?)?;
    Ok((u32_dim(op, d.rows)?, u32_dim(op, d.dim)?))
}

/// The partial rope kernel's `(rows, dim, rotary, mode)` of validated `d`.
fn rope_partial_geom(op: &'static str, d: &PartialRopeDims) -> Res<([u32; 3], RopeMode)> {
    u32_dim(op, product(op, &[d.rows, d.dim])?)?;
    Ok((
        [
            u32_dim(op, d.rows)?,
            u32_dim(op, d.dim)?,
            u32_dim(op, d.rotary)?,
        ],
        RopeMode::TimeDim {
            time: u32_dim(op, d.time)?,
            heads: u32_dim(op, d.heads)?,
        },
    ))
}

/// f32 values the device copies for `args` read `how` ([`Arg::copied`]).
/// The copies live for the call, so the op charges them with its scratch.
fn copied_elems(op: &'static str, how: ReadAs, args: &[Arg]) -> Res<usize> {
    args.iter()
        .filter(|a| a.copied(how))
        .try_fold(0usize, |acc, a| acc.checked_add(a.n))
        .ok_or_else(|| overflow(op))
}

/// Scratch values of the bf16 copies a linear GEMM on `lane` makes of
/// operands of `a` and `b` elements ([`Lane::copies`]).
fn lane_copies(op: &'static str, lane: Lane, a: usize, b: usize) -> Res<usize> {
    lane.copies(a, b).ok_or_else(|| overflow(op))
}

/// `a + b` scratch values, or the op's overflow error.
fn plus(op: &'static str, a: usize, b: usize) -> Res<usize> {
    a.checked_add(b).ok_or_else(|| overflow(op))
}

/// The checked shape product, `ojas_core`'s, so an overflow reads the same
/// here as on the CPU and wgpu backends.
fn product(op: &'static str, dims: &[usize]) -> Res<usize> {
    ojas_core::checked_product(op, dims)
}

/// Row-major element strides of `shape`. The input has already passed
/// [`MetalBackend::arg`], so the product fits u32 and cannot overflow.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// tessl refuses a GEMM operand or output of more than `i32::MAX` elements
/// (`require_i32_extent`, `../tessl/src/gemm.rs`), but only on the device
/// thread, after the output was reserved and allocated. This is the same
/// bound on the host: `what` holding `elems` elements past it is
/// [`OjasError::Unsupported`], raised before any reservation, allocation or
/// dispatch. `elems` is wide so a product of two `usize` dims cannot wrap.
///
/// The bound is the same for every numerics mode, though the bf16-accumulation
/// kernel's own limit is wider (u32 indexing): a call must not succeed on one
/// lane and be refused on another, so that lane is held to tessl's.
pub(crate) fn require_i32_elems(op: &'static str, what: &str, elems: u128) -> Res<()> {
    if elems > i32::MAX as u128 {
        return Err(OjasError::Unsupported {
            op,
            detail: format!(
                "{what} holds {elems} elements, past the i32 indexing limit {}",
                i32::MAX
            ),
        });
    }
    Ok(())
}

/// [`require_i32_elems`] for the three matrices of an `[rows, k] x [n, k]^T`
/// GEMM family (linear forward and backward, the per-head gate): the
/// `[rows, k]` input, the `[n, k]` weight and the `[rows, n]` output or
/// output gradient. Each is bounded on its own element count, as tessl
/// does, so a leading dimension wider than `k` is not counted twice.
fn gemm_operands_fit(op: &'static str, rows: usize, k: usize, n: usize) -> Res<()> {
    let elems = |a: usize, b: usize| a as u128 * b as u128;
    require_i32_elems(op, "the input", elems(rows, k))?;
    require_i32_elems(op, "the weight", elems(n, k))?;
    require_i32_elems(op, "the output", elems(rows, n))
}

/// The matrices a convolution's GEMMs, or tessl's TensorOps convolution,
/// index with i32 extents, by the route the call takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ConvGemm {
    /// `W [o, c] @ X_n [c, pixels]` once per image: per-image matrices.
    Pointwise,
    /// tessl's `conv2d_nchw`, which refuses (`int_scratch`,
    /// `../tessl/src/conv.rs`) a convolution whose input, output or weights
    /// hold more than `i32::MAX` elements. Its padded NHWC copy is also
    /// bounded there, but that size is private to tessl, so it is the one
    /// size the host cannot see; it is no smaller than the input, which is
    /// bounded.
    Tops,
    /// `im2col [rows, c kh kw] @ W^T [c kh kw, o]`.
    Im2col,
}

/// Whether `d`'s shape alone allows the pointwise route: a 1 x 1, stride 1,
/// unpadded, ungrouped convolution.
fn pointwise_shape(d: &Conv2dDims) -> bool {
    let p = d.params;
    d.kernel == [1, 1] && p.stride == [1, 1] && p.padding == [0, 0] && p.groups == 1
}

/// The product of `dims`, saturating, wide enough that no `usize` product
/// wraps.
fn wide(dims: &[usize]) -> u128 {
    dims.iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(d as u128))
}

/// [`require_i32_elems`] for every matrix a one-group convolution of `d`
/// hands to a GEMM on `route`.
fn conv2d_fits(op: &'static str, d: &Conv2dDims, route: ConvGemm) -> Res<()> {
    let [kh, kw] = d.kernel;
    match route {
        ConvGemm::Pointwise => {
            let px = wide(&[d.out_height, d.out_width]);
            require_i32_elems(op, "the weight", wide(&[d.out_channels, d.in_channels]))?;
            require_i32_elems(op, "an image", wide(&[d.in_channels]) * px)?;
            require_i32_elems(op, "an output image", wide(&[d.out_channels]) * px)
        }
        ConvGemm::Tops => {
            require_i32_elems(
                op,
                "the input",
                wide(&[d.batch, d.in_channels, d.height, d.width]),
            )?;
            require_i32_elems(
                op,
                "the output",
                wide(&[d.batch, d.out_channels, d.out_height, d.out_width]),
            )?;
            require_i32_elems(
                op,
                "the weight",
                wide(&[d.out_channels, d.in_channels, kh, kw]),
            )
        }
        ConvGemm::Im2col => {
            let rows = wide(&[d.batch, d.out_height, d.out_width]);
            let width = wide(&[d.in_channels, kh, kw]);
            require_i32_elems(op, "the im2col matrix", rows * width)?;
            require_i32_elems(op, "the weight", wide(&[d.out_channels]) * width)?;
            require_i32_elems(op, "the product", rows * wide(&[d.out_channels]))
        }
    }
}

/// [`require_i32_elems`] for the three matrices of a transposed
/// convolution's GEMM (forward and backward alike): the `[rows, c]` input
/// pixels, the `[c, o kh kw]` weight and the `[rows, o kh kw]` columns.
pub(crate) fn conv_transpose2d_fits(op: &'static str, d: &ConvTranspose2dDims) -> Res<()> {
    let rows = wide(&[d.batch, d.height, d.width]);
    let okk = wide(&[d.out_channels, d.kernel[0], d.kernel[1]]);
    let c = wide(&[d.in_channels]);
    require_i32_elems(op, "the input pixels", rows * c)?;
    require_i32_elems(op, "the weight", c * okk)?;
    require_i32_elems(op, "the column matrix", rows * okk)
}

fn u32_dim(op: &'static str, n: usize) -> Res<u32> {
    u32::try_from(n).map_err(|_| OjasError::Unsupported {
        op,
        detail: format!("dimension {n} exceeds the kernels' 32-bit indexing"),
    })
}

/// The rope kernel's `(rows, dim, mode)` of validated `dims`.
fn rope_mode(op: &'static str, dims: &RopeDims) -> Res<(u32, u32, RopeMode)> {
    let mode = match dims.layout {
        RopeLayout::Same => RopeMode::Same,
        RopeLayout::TimeDim { time, heads } => RopeMode::TimeDim {
            time: u32_dim(op, time)?,
            heads: u32_dim(op, heads)?,
        },
        RopeLayout::BatchTimeDim { time, heads, .. } => RopeMode::BatchTimeDim {
            time: u32_dim(op, time)?,
            heads: u32_dim(op, heads)?,
        },
    };
    Ok((u32_dim(op, dims.rows)?, u32_dim(op, dims.dim)?, mode))
}

/// Refuse a convolution Metal does not run: dilation above 1, and a grouped
/// convolution that is not depthwise (`groups == in == out`, one filter per
/// channel). Any stride and padding runs: `ojas_im2col` forms the window of
/// every output pixel, and the depthwise kernel does the same inline. The
/// validator has run, so every refusal here is a device limit, never a
/// malformed call.
fn refuse_unsupported_conv2d(op: &'static str, d: &Conv2dDims) -> Res<()> {
    let p = d.params;
    let depthwise = p.groups == d.in_channels && d.in_channels == d.out_channels;
    if p.dilation == [1, 1] && (p.groups == 1 || depthwise) {
        return Ok(());
    }
    Err(OjasError::Unsupported {
        op,
        detail: format!(
            "Metal runs dilation 1 with one group or one filter per channel (depthwise), at any \
             stride and padding; got kernel {:?}, stride {:?}, padding {:?}, dilation {:?}, \
             groups {} of {} in and {} out channels",
            d.kernel, p.stride, p.padding, p.dilation, p.groups, d.in_channels, d.out_channels
        ),
    })
}

/// Whether a one-group convolution of `dims` on input window `x` runs as one
/// GEMM per image with no im2col: a 1 x 1 kernel at stride 1 without padding,
/// so output image `n` is `W [o, c] @ X_n [c, pixels]`, already in NCHW. The
/// GEMM reads each image in place, which tessl requires to start on 16
/// bytes: the input window must (a misaligned one is copied for a linear, but
/// not here) and, past one image, so must every image after the first (`c`
/// times the pixels, and `o` times them for the output, a multiple of 4).
/// Anything else takes im2col, which reads any window.
fn pointwise_conv(d: &Conv2dDims, x_off: usize) -> bool {
    if !pointwise_shape(d) {
        return false;
    }
    if copied_at(x_off, ReadAs::Matrix) {
        return false;
    }
    let pixels = d.out_height.checked_mul(d.out_width);
    let aligned = |channels: usize| {
        pixels
            .and_then(|px| px.checked_mul(channels))
            .is_some_and(|n| n.is_multiple_of(4))
    };
    d.batch == 1 || (aligned(d.in_channels) && aligned(d.out_channels))
}

/// One bilinear axis's source-index scale, in f32 with the CPU's own
/// expressions (`ojas-cpu/src/spatial.rs` `bilinear_axis`).
fn bilinear_scale(size: usize, out: usize, align_corners: bool) -> f32 {
    if align_corners {
        if out > 1 {
            (size - 1) as f32 / (out - 1) as f32
        } else {
            0.0
        }
    } else {
        size as f32 / out as f32
    }
}

/// Refuse a transposed convolution the GEMM reformulation does not cover:
/// only a kernel equal to its stride, without padding or output padding.
fn refuse_unsupported_conv_transpose2d(op: &'static str, d: &ConvTranspose2dDims) -> Res<()> {
    let p = d.params;
    if p.stride == d.kernel && p.padding == [0, 0] && p.output_padding == [0, 0] {
        return Ok(());
    }
    Err(OjasError::Unsupported {
        op,
        detail: format!(
            "Metal runs kernel == stride without padding or output padding; got kernel {:?}, \
             stride {:?}, padding {:?}, output_padding {:?}",
            d.kernel, p.stride, p.padding, p.output_padding
        ),
    })
}

/// Threadgroups the GroupNorm passes aim to launch, so a few large rows
/// (SAM's 8 rows of 0.66 to 2.65 million values) fill the GPU, and the fewest
/// values a threadgroup is given.
const GROUP_NORM_TARGET_GROUPS: usize = 512;
const GROUP_NORM_MIN_CHUNK: usize = 1024;
/// Threads of a GroupNorm threadgroup (`GN_THREADS`).
pub(crate) const GROUP_NORM_THREADS: usize = 256;

/// `(chunks, chunk_len)` of a GroupNorm row of `width` values among `rows`
/// rows: enough chunks to reach the target, but no more than one per
/// `GROUP_NORM_MIN_CHUNK` values of the row (rounded up, so a chunk can be
/// shorter than the minimum: a row of 1025 gives two of 513), and the ranges
/// cover the row.
fn group_norm_chunks(rows: usize, width: usize) -> (usize, usize) {
    let wanted = GROUP_NORM_TARGET_GROUPS.div_ceil(rows.max(1));
    let chunks = wanted.clamp(1, width.div_ceil(GROUP_NORM_MIN_CHUNK).max(1));
    let chunk_len = width.div_ceil(chunks);
    (width.div_ceil(chunk_len).max(1), chunk_len)
}

/// The convolution kernels' geometry of validated `dims`.
fn conv_geom(op: &'static str, d: &Conv2dDims) -> Res<ConvGeom> {
    let pair = |v: [usize; 2]| -> Res<[u32; 2]> { Ok([u32_dim(op, v[0])?, u32_dim(op, v[1])?]) };
    Ok(ConvGeom {
        batch: u32_dim(op, d.batch)?,
        c: u32_dim(op, d.in_channels)?,
        h: u32_dim(op, d.height)?,
        w: u32_dim(op, d.width)?,
        o: u32_dim(op, d.out_channels)?,
        kernel: pair(d.kernel)?,
        stride: pair(d.params.stride)?,
        padding: pair(d.params.padding)?,
        oh: u32_dim(op, d.out_height)?,
        ow: u32_dim(op, d.out_width)?,
    })
}

/// What `AttentionOpts` adds to a launch of validated `dims`: the score
/// scale ([`attention_scale`]: `1/sqrt(D)` when unset), the radius band and
/// the dead-row rule (key lengths with `Tq == Tk`: the query rows past a
/// batch row's length see no key).
fn attn_extra(op: &'static str, dims: &AttentionDims, scale: Option<f32>) -> Res<AttnExtra> {
    Ok(AttnExtra {
        scale: attention_scale(u32_dim(op, dims.head_dim)?, scale)?,
        radius: dims.radius.map_or(Ok(0), |r| u32_dim(op, r))?,
        dead_rows: dims.key_lens && dims.q_len == dims.kv_len,
        has_mask: dims.mask.is_some(),
        allow_neg_inf_bias: dims.allow_neg_inf_bias,
    })
}

/// The attention kernels' geometry of validated `dims`, with Metal's
/// head-dim cap: a device limit, so after the validator (D9). `rep` is 1
/// when the head counts match, including both zero, so this never divides
/// by zero. `bh` counts query heads. A window of at least `T` sees every
/// earlier key and is sent as `0`.
fn sdpa_launch(
    op: &'static str,
    dims: &SdpaDims,
    window: Option<usize>,
    backward: bool,
) -> Res<SdpaGeom> {
    let d = u32_dim(op, dims.head_dim)?;
    if backward {
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, d)?;
    } else {
        refuse_unsupported_metal_head_dim(BackendId::Metal, d)?;
    }
    let bh = product(op, &[dims.batch, dims.heads])?;
    let rep = if dims.kv_heads == dims.heads {
        1
    } else {
        dims.heads / dims.kv_heads
    };
    let window = match window {
        Some(0) => return Err(metal_err(format!("{op}: sdpa window must be at least 1"))),
        Some(w) if w < dims.seq => u32_dim(op, w)?,
        _ => 0,
    };
    Ok(SdpaGeom {
        bh: u32_dim(op, bh)?,
        t: u32_dim(op, dims.seq)?,
        d,
        rep: u32_dim(op, rep)?,
        window,
        bf16_native: false,
    })
}

/// The general attention kernel's geometry of validated `dims`, with
/// Metal's head-dim cap: a device limit, so after the validator (D9). The
/// kernel forms positions in `i32`, so both lengths stay below it. A window
/// of at least `Tk` arrives as `None` and is sent as `0`.
fn attn_launch(op: &'static str, dims: &AttentionDims, allow_512: bool) -> Res<AttnGeom> {
    let d = u32_dim(op, dims.head_dim)?;
    if allow_512 {
        refuse_unsupported_metal_head_dim(BackendId::Metal, d)?;
    } else {
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, d)?;
    }
    let bh = product(op, &[dims.batch, dims.heads])?;
    let positions = |n: usize| {
        i32::try_from(n)
            .ok()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| OjasError::Unsupported {
                op,
                detail: format!("sequence length {n} exceeds the kernel's 31-bit positions"),
            })
    };
    Ok(AttnGeom {
        bh: u32_dim(op, bh)?,
        heads: u32_dim(op, dims.heads)?,
        rep: u32_dim(op, dims.heads / dims.kv_heads)?,
        q_len: positions(dims.q_len)?,
        kv_len: positions(dims.kv_len)?,
        d,
        causal: dims.causal,
        window: dims.window.map_or(Ok(0), |w| u32_dim(op, w))?,
        bias: dims
            .bias
            .map(|b| {
                Ok::<_, OjasError>([
                    u32_dim(op, b.batch)?,
                    u32_dim(op, b.heads)?,
                    u32_dim(op, b.queries)?,
                ])
            })
            .transpose()?,
        mask: dims
            .mask
            .map(|m| {
                Ok::<_, OjasError>([
                    u32_dim(op, m.batch)?,
                    u32_dim(op, m.heads)?,
                    u32_dim(op, m.queries)?,
                ])
            })
            .transpose()?,
        has_lens: dims.key_lens,
        splits: 0,
        per_split: 0,
        tensorops: false,
        bf16_native: false,
    })
}

/// Keys per key-block tile of the unified TensorOps forward (`ATT_FWD_BK`).
const XATTN_TILE: u32 = 64;
/// Threadgroups the unified split-K path aims to launch, so a short Q over a
/// long K still fills the GPU.
const XATTN_TARGET_GROUPS: u64 = 384;
/// Most key ranges one row is cut into.
const XATTN_MAX_SPLITS: u32 = 64;

/// The kernel family `attn_forward` runs: what the dispatcher picks, or one
/// of the reference kernels the tests and the bench hold it against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttnKernel {
    /// The dispatcher's choice: unified TensorOps (`ojas_attn_fwd_d{width}`),
    /// with split-K for short Q over long K; scalar fallback only on
    /// non-TensorOps devices or under `bf16_accumulation`.
    Auto,
    /// Unified TensorOps single-pass (no split-K).
    Flash,
    /// Unified TensorOps split-K (for tests/benches).
    SplitK,
    /// The scalar `ojas_attn_gen_fwd`, the oracle of the others.
    Scalar,
}

/// Query rows of one TensorOps forward threadgroup (`ATT_BQ` in Metal).
const FLASH_ROWS_PER_GROUP: u32 = 32;

/// The fewest threadgroups a call must launch before single-pass TensorOps
/// skips split-K partitioning. Calibrated to 56 from the short-Q sweep in
/// `bench/results/2026-10-27-attention-mpp/a-at3g/attempt-{3,4}.txt`.
const FLASH_MIN_GROUPS: u64 = 56;

/// Threadgroups the unified TensorOps forward launches for `g`: 32 query rows
/// of each of the `bh` planes per group.
fn flash_groups(g: &AttnGeom) -> u64 {
    u64::from(g.q_len.div_ceil(FLASH_ROWS_PER_GROUP)) * u64::from(g.bh)
}

/// Whether the unified TensorOps forward covers `g`: head dim at most
/// `METAL_MAX_HEAD_DIM` (512), non-empty queries and keys, and `[T, D]` planes
/// addressable in `i32` as the MPP matrix-unit views require.
fn tensorops_attn_covers(g: &AttnGeom) -> bool {
    let plane = |t: u32| u64::from(t) * u64::from(g.d) <= i32::MAX as u64;
    g.d <= ojas_core::backend_contract::METAL_MAX_HEAD_DIM
        && g.q_len > 0
        && g.kv_len > 0
        && plane(g.q_len)
        && plane(g.kv_len)
}

/// `(splits, per_split)` for the unified TensorOps split-K path, or `None`
/// when single-pass direct output should run instead. Each range is a whole
/// number of `ATT_FWD_BK` (64) tiles, none is empty, and together they cover
/// `kv_len`.
fn splitk_plan(g: &AttnGeom, forced: bool) -> Option<(u32, u32)> {
    if g.q_len == 0 || g.kv_len == 0 {
        return None;
    }
    // Partial buffer stores `[Tq, D + 2]` per `(split, plane)` via MPP `i32` extents.
    if u64::from(g.q_len) * u64::from(g.d + 2) > i32::MAX as u64 {
        return None;
    }
    let groups = flash_groups(g).max(1);
    if !forced && (groups >= FLASH_MIN_GROUPS || g.kv_len <= XATTN_TILE) {
        return None;
    }
    let wanted = XATTN_TARGET_GROUPS.div_ceil(groups).max(1);
    let by_keys = g.kv_len.div_ceil(XATTN_TILE);
    let splits = u32::try_from(wanted)
        .unwrap_or(XATTN_MAX_SPLITS)
        .clamp(1, XATTN_MAX_SPLITS)
        .min(by_keys);
    let per_split = g.kv_len.div_ceil(splits).div_ceil(XATTN_TILE) * XATTN_TILE;
    let actual_splits = g.kv_len.div_ceil(per_split);
    if !forced && actual_splits <= 1 {
        return None;
    }
    Some((actual_splits, per_split))
}

/// `[B, H, T]`: one log-sum-exp per query row of a `[B, H, T, D]` query.
fn lse_shape(q: &[usize]) -> &[usize] {
    &q[..q.len().saturating_sub(1)]
}

/// The gate kernels' `(rows, din, heads, dh)` of validated `dims`.
fn gate_params(op: &'static str, g: &GateDims) -> Res<(u32, u32, u32, u32)> {
    Ok((
        u32_dim(op, g.rows)?,
        u32_dim(op, g.d_model)?,
        u32_dim(op, g.heads)?,
        u32_dim(op, g.head_dim)?,
    ))
}

impl MetalBackend {
    /// The gate forward, with the per-head sigmoid when `save`.
    fn gate_forward(
        &self,
        [input, weight, bias, attn_out]: [&Tensor; 4],
        save: bool,
    ) -> Res<(Tensor, Option<Tensor>)> {
        const OP: &str = "per_head_sigmoid_gate_forward";
        let dims = per_head_sigmoid_gate_forward_dims(input, weight, bias, attn_out)?;
        gemm_operands_fit(OP, dims.rows, dims.d_model, dims.heads)?;
        let (x, w, b, a) = (
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
            self.f32(OP, attn_out)?,
        );
        let (rows, din, heads, dh) = gate_params(OP, &dims)?;
        let units = rows as usize * heads as usize;
        let scale_shape = [dims.rows, dims.heads];
        let shapes: &[&[usize]] = if save {
            &[attn_out.shape(), &scale_shape]
        } else {
            &[attn_out.shape()]
        };
        let cmd = Cmd::Gate {
            x,
            w,
            b,
            attn: a,
            rows,
            din,
            heads,
            dh,
            save,
        };
        let scratch = plus(OP, units, copied_elems(OP, ReadAs::Matrix, &[x, w])?)?;
        let mut out = self.outputs(OP, shapes, scratch, cmd)?.into_iter();
        let y = out
            .next()
            .ok_or_else(|| metal_err(format!("{OP}: no output")))?;
        Ok((y, out.next()))
    }

    /// The gate backward, from the saving forward's sigmoid when `scales`.
    fn gate_backward(
        &self,
        [input, weight, bias, attn_out, grad_output]: [&Tensor; 5],
        scales: Option<&Tensor>,
    ) -> Res<PerHeadGateGrad> {
        const OP: &str = "per_head_sigmoid_gate_backward";
        let dims = per_head_sigmoid_gate_backward_dims(input, weight, bias, attn_out, grad_output)?;
        gemm_operands_fit(OP, dims.rows, dims.d_model, dims.heads)?;
        if let Some(s) = scales {
            if s.shape() != [dims.rows, dims.heads] {
                return Err(shape(
                    OP,
                    format!(
                        "saved scales {:?}, expected [{}, {}]",
                        s.shape(),
                        dims.rows,
                        dims.heads
                    ),
                ));
            }
        }
        let (x, w, b, a) = (
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
            self.f32(OP, attn_out)?,
        );
        let gy = self.f32(OP, grad_output)?;
        let scales = scales.map(|s| self.f32(OP, s)).transpose()?;
        let (rows, din, heads, dh) = gate_params(OP, &dims)?;
        let units = rows as usize * heads as usize;
        // d_pre, plus the logits when they are recomputed, plus the GEMM
        // operands' copies.
        let pre = if scales.is_some() { units } else { 2 * units };
        let scratch = plus(OP, pre, copied_elems(OP, ReadAs::Matrix, &[x, w])?)?;
        let mut out = self
            .outputs(
                OP,
                &[
                    input.shape(),
                    weight.shape(),
                    bias.shape(),
                    attn_out.shape(),
                ],
                scratch,
                Cmd::GateBwd {
                    x,
                    w,
                    b,
                    attn: a,
                    gy,
                    scales,
                    rows,
                    din,
                    heads,
                    dh,
                },
            )?
            .into_iter();
        match (out.next(), out.next(), out.next(), out.next()) {
            (Some(input), Some(weight), Some(bias), Some(attn_out)) => Ok(PerHeadGateGrad {
                input,
                weight,
                bias,
                attn_out,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }
}

impl MetalBackend {
    /// The gated delta rule's operands placed in argument order, then
    /// tessl's compiled dims ([`refuse_unsupported_metal_gdn`]) and the
    /// 32-bit dims its kernels index with.
    fn gdn_args(&self, op: &'static str, inputs: GdnInputs<'_>, d: &GdnDims) -> Res<GdnArgs> {
        let q = self.f32(op, inputs.q)?;
        let k = self.f32(op, inputs.k)?;
        let v = self.f32(op, inputs.v)?;
        let g = self.f32(op, inputs.g)?;
        let beta = self.f32(op, inputs.beta)?;
        let s0 = inputs.initial_state.map(|t| self.f32(op, t)).transpose()?;
        refuse_unsupported_metal_gdn(BackendId::Metal, d.key_dim, d.value_dim)?;
        u32_dim(op, d.rows())?;
        let (batch, seq, heads, v_dim) = (
            u32_dim(op, d.batch)?,
            u32_dim(op, d.seq)?,
            u32_dim(op, d.heads)?,
            u32_dim(op, d.value_dim)?,
        );
        Ok(GdnArgs {
            q,
            k,
            v,
            g,
            beta,
            s0,
            batch,
            seq,
            heads,
            v_dim,
            ws_elems: crate::device::gdn_backward_workspace_elems(batch, seq, heads, v_dim)?,
        })
    }
}

impl BackendCore for MetalBackend {
    fn id(&self) -> BackendId {
        BackendId::Metal
    }

    fn budget(&self) -> &Budget {
        &self.budget
    }

    fn numerics(&self) -> Numerics {
        self.policy.numerics()
    }

    fn capabilities(&self) -> BackendCapabilities {
        Self::capabilities_for_mode(self.policy.numerics, self.policy.conv2d_tensorops)
    }

    /// Wait for every op recorded on this backend (by any clone, on any
    /// thread), then report the first non-finite value found since the last
    /// report as [`OjasError::NonFinite`] naming its op, once.
    fn sync(&self) -> Result<(), OjasError> {
        match self.link.call(Cmd::Sync)? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("sync: device returned {other:?}"))),
        }
    }

    /// A sync point: the read is charged to this backend's budget, then a
    /// pending fault is reported and the host copy dropped. The read's wait
    /// leaves nothing for the report to wait for.
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        // A mapped tensor is read through its host lease, which waits only on
        // submitted work: commit what this device recorded first.
        if tensor.mapped_buffer().is_some() {
            self.flush()?;
        }
        let host = tensor.to_host(self.budget())?;
        self.sync()?;
        Ok(host)
    }

    /// In place, on the device thread, when every tensor is a contiguous,
    /// non-empty window of a buffer this device made: one command waits once,
    /// reports the pending fault as [`BackendCore::sync`] does, then maps
    /// each buffer and lends its window ([`ojas_core::LendRoute::InPlace`]).
    /// Nothing is copied and no readback is made.
    ///
    /// Otherwise (a host or mapped tensor, a strided view, an empty tensor,
    /// another device's buffer) the whole call is
    /// [`ojas_core::lend_by_download`], through this backend's own checked
    /// `download`, so the fold sees one route. The fold runs on the device
    /// thread: see `ojas_core::lend` for what it must not do. Its panic is
    /// resumed on this thread and does not poison the backend.
    fn lend_host(
        &self,
        tensors: &[&Tensor],
        fold: Box<dyn ojas_core::HostFold>,
    ) -> Result<ojas_core::Lent, OjasError> {
        let mut args = Vec::new();
        args.try_reserve_exact(tensors.len())
            .map_err(|_| metal_err("lend_host: refused allocation for the window list"))?;
        for t in tensors {
            match self.lend_arg(t)? {
                Some(a) => args.push(a),
                None => return ojas_core::lend_by_download(self, tensors, fold),
            }
        }
        match self.link.call(Cmd::Lend {
            args,
            fold: crate::link::FoldBox::new(fold),
        })? {
            Reply::Lent(crate::link::LendOutcome::Done(mut fold)) => Ok(ojas_core::Lent {
                fold: fold
                    .take()
                    .ok_or_else(|| metal_err("lend: the device returned no fold"))?,
                route: ojas_core::LendRoute::InPlace,
            }),
            Reply::Lent(crate::link::LendOutcome::Failed(e)) => Err(e),
            Reply::Lent(crate::link::LendOutcome::Panicked(payload)) => {
                std::panic::resume_unwind(payload)
            }
            other => Err(metal_err(format!("lend: device returned {other:?}"))),
        }
    }

    /// In place, on the device thread: the new buffer comes from the
    /// device's own allocator, the tensor is charged to this backend's
    /// budget before the command is sent, and the source writes the buffer's
    /// mapping once ([`ojas_core::SourceRoute::Direct`]). No host tensor and
    /// no copy. It waits for recorded work as a mapped-write upload does
    /// (`Wait::Upload`), and a buffer the source did not fill is dropped, not
    /// adopted. The source runs on the device thread: see
    /// `ojas_core::upload_from` for what it must not do. Its panic is resumed
    /// on this thread and does not poison the backend.
    fn upload_from(
        &self,
        shape: &[usize],
        dtype: DType,
        source: Box<dyn ojas_core::HostSource>,
    ) -> Result<ojas_core::Sourced, OjasError> {
        const OP: &str = "MetalBackend::upload_from";
        let n = ojas_core::shapes::source_dims(shape, dtype)?;
        let len = n.checked_mul(dtype.size()).ok_or_else(|| overflow(OP))?;
        let reservation = self.budget.try_reserve(len as u64)?;
        let nb = match self.link.call(Cmd::UploadFrom {
            n,
            dtype,
            source: crate::link::SourceBox::new(source),
        })? {
            Reply::Sourced(crate::link::SourceOutcome::Done(nb)) => nb,
            Reply::Sourced(crate::link::SourceOutcome::Failed(e)) => return Err(e),
            Reply::Sourced(crate::link::SourceOutcome::Panicked(payload)) => {
                std::panic::resume_unwind(payload)
            }
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids: None,
        });
        let tensor = Tensor::from_device_reserved(buf, shape, dtype, reservation)?;
        Ok(ojas_core::Sourced {
            tensor,
            route: ojas_core::SourceRoute::Direct,
        })
    }

    /// Host bytes are copied to a new device buffer. A tensor already on this
    /// device is a shared clone; another device's tensor is
    /// [`OjasError::Placement`].
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "MetalBackend::upload";
        if let Some(buf) = tensor.device_buffer() {
            let ours = buf
                .as_any()
                .downcast_ref::<MetalBuffer>()
                .is_some_and(|mb| Arc::ptr_eq(&mb.link, &self.link));
            if ours {
                return Ok(tensor.clone());
            } else {
                return Err(OjasError::Placement {
                    op: OP,
                    expected: Some(BackendId::Metal),
                    found: Some(buf.backend()),
                });
            }
        }
        let len = tensor
            .num_elements()?
            .checked_mul(tensor.dtype().size())
            .ok_or_else(|| overflow(OP))?;
        if len == 0 {
            return Err(shape(OP, "empty tensor"));
        }
        let upload_tensor = if !tensor.is_contiguous()? {
            if tensor.mapped_buffer().is_some() {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: "a non-contiguous mapped view cannot be adopted in place; \
                             materialize to host first"
                        .to_string(),
                });
            }
            tensor.materialize_contiguous(&self.budget)?
        } else {
            tensor.clone()
        };
        let tensor = &upload_tensor;
        if let Some(mbuf) = tensor.mapped_buffer() {
            if mbuf.backend() != BackendId::Metal {
                return Err(OjasError::Placement {
                    op: OP,
                    expected: Some(BackendId::Metal),
                    found: Some(mbuf.backend()),
                });
            }
            // The device adopts the buffer as a whole and applies no view
            // offset, so a mapped view that is not the entire allocation
            // would upload the base's bytes instead of its own window.
            if tensor.byte_offset() != 0 || len != mbuf.byte_len() {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "a mapped view ({len} bytes at byte offset {}) of a {}-byte buffer \
                         cannot be uploaded: the device adopts the whole buffer and ignores \
                         the view's window; upload a host snapshot (Tensor::to_host) instead",
                        tensor.byte_offset(),
                        mbuf.byte_len()
                    ),
                });
            }
        }
        let reservation = self.budget.try_reserve(len as u64)?;
        let ids = match tensor.dtype() {
            DType::U32 => {
                if tensor.mapped_buffer().is_some() {
                    // An earlier upload may have adopted this buffer and
                    // recorded work on it; the lease waits only on submitted
                    // work, so commit it first.
                    self.flush()?;
                    let view = tensor.host_view_window()?;
                    Some(Ids::Host(Arc::from(view.as_u32()?)))
                } else {
                    Some(Ids::Host(Arc::from(tensor.u32_slice()?)))
                }
            }
            _ => None,
        };
        let nb = match self.link.call(Cmd::Upload {
            src: tensor.clone(),
        })? {
            Reply::Bufs(mut v) if v.len() == 1 => v.remove(0),
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        if ids.is_some() {
            self.link.note_id_snapshot(len);
        }
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids,
        });
        Tensor::from_device_reserved(buf, tensor.shape(), tensor.dtype(), reservation)
    }

    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_bf16";
        let x = self.f32(OP, tensor)?;
        self.one(OP, tensor.shape(), 0, Cmd::RoundBf16 { x })
    }

    /// The matmul-class ops widen each `Bf16` operand on the device into
    /// an `F32` copy charged for the call, then run their `f32` kernels: a
    /// resident `Bf16` weight costs 2 bytes per element, and its widened
    /// copy exists only while one op runs. The tied table is read in place:
    /// the gather widens each picked value, and the fused head one weight
    /// tile at a time into its staged tile.
    fn bf16_operands(&self) -> bool {
        true
    }

    /// Rounded on the device. A host tensor is [`OjasError::Placement`], as
    /// for every Metal op; nothing is downloaded.
    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_bf16";
        match tensor.dtype() {
            DType::Bf16 => return Ok(tensor.clone()),
            DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got,
                })
            }
        }
        let x = self.f32(OP, tensor)?;
        let bytes = x.n.checked_mul(2).ok_or_else(|| overflow(OP))?;
        let reservation = self.budget.try_reserve(bytes as u64)?;
        let nb = match self.link.call(Cmd::ToBf16 { x })? {
            Reply::Bufs(mut v) if v.len() == 1 => v.remove(0),
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids: None,
        });
        Tensor::from_device_reserved(buf, tensor.shape(), DType::Bf16, reservation)
    }

    /// Widened exactly on the device. A host tensor is
    /// [`OjasError::Placement`], as for every Metal op.
    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.widen_half_to_f32(tensor)
    }

    /// AdamW runs in place with no scratch; Muon reserves
    /// `muon_scratch_elems` f32 values, the figure its step charges.
    fn optimizer_scratch_bytes(
        &self,
        kind: OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        const OP: &str = "optimizer_scratch_bytes";
        match kind {
            OptimizerKind::AdamW
            | OptimizerKind::Adam
            | OptimizerKind::RMSprop
            | OptimizerKind::Adagrad => Ok(Some(0)),
            OptimizerKind::MuonNs5 => muon_scratch_elems(OP, rows, cols)?
                .checked_mul(4)
                .map(|b| Some(b as u64))
                .ok_or_else(|| overflow(OP)),
        }
    }
}

impl BackendFloat for MetalBackend {
    /// A bit-exact device copy. As on the CPU reference, a NaN or infinity
    /// in the input is [`OjasError::NonFinite`], at the next sync point as
    /// for every Metal op. Unlike the CPU, an input
    /// with a zero-length axis is [`OjasError::Shape`], as for every Metal
    /// op: a Metal tensor is never empty.
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("permute")?;
        let (out, cmd) = self.permute_cmd(input, dims, false)?;
        self.one("permute", &out, 0, cmd)
    }

    /// A bit copy of every input into place along `axis`, one dispatch per
    /// input; a non-finite input is a deferred fault under `concat`. The
    /// output is the only charge.
    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("concat")?;
        const OP: &str = "concat";
        let dims = concat_dims(inputs, axis)?;
        refuse_bf16_pointwise(OP, inputs)?;
        let xs = inputs
            .iter()
            .map(|t| self.f32(OP, t))
            .collect::<Res<Vec<Arg>>>()?;
        u32_dim(OP, product(OP, &dims.out_shape)?)?;
        let cmd = Cmd::Concat {
            xs,
            outer: u32_dim(OP, dims.outer)?,
            inner: u32_dim(OP, dims.inner)?,
            axis_lens: dims
                .axis_lens
                .iter()
                .map(|&l| u32_dim(OP, l))
                .collect::<Res<Vec<u32>>>()?,
        };
        self.one(OP, &dims.out_shape, 0, cmd)
    }

    /// A bit copy of rows `start..start + len` of `axis`; a non-finite element
    /// anywhere in the input is a deferred fault under `slice`, as the CPU
    /// refuses it. The output is the only charge.
    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("slice")?;
        const OP: &str = "slice";
        let dims = slice_dims(input, axis, start, len)?;
        refuse_bf16_pointwise(OP, &[input])?;
        let x = self.f32(OP, input)?;
        u32_dim(OP, product(OP, &dims.out_shape)?)?;
        let cmd = Cmd::Slice {
            x,
            outer: u32_dim(OP, dims.outer)?,
            inner: u32_dim(OP, dims.inner)?,
            axis_len: u32_dim(OP, dims.axis_len)?,
            start: u32_dim(OP, dims.start)?,
            len: u32_dim(OP, dims.len)?,
        };
        self.one(OP, &dims.out_shape, 0, cmd)
    }

    /// A buffer filled on the device (no host buffer is uploaded): `F32` and
    /// `U32` store the value, `Bf16` its pattern. The output is the only
    /// charge.
    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "fill";
        let n = fill_dims(shape, dtype, value)?;
        let bytes = n.checked_mul(dtype.size()).ok_or_else(|| overflow(OP))?;
        u32_dim(OP, bytes.div_ceil(4))?;
        let word = match dtype {
            DType::F32 => value.to_bits(),
            // The value is exactly a bf16: its high half is the pattern.
            DType::Bf16 => {
                let half = value.to_bits() >> 16;
                half | (half << 16)
            }
            DType::F16 => {
                let half = u32::from(ojas_core::f32_to_f16(value));
                half | (half << 16)
            }
            // An integer in 0..2^32 (fill_dims), so the cast is exact.
            DType::U32 => value as u32,
            other => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: other,
                })
            }
        };
        let reservation = self.budget.try_reserve(bytes as u64)?;
        let nb = match self.link.call(Cmd::Fill { bytes, word })? {
            Reply::Bufs(mut v) if v.len() == 1 => v.remove(0),
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        // A filled U32 tensor can feed an embedding or a cross-entropy as ids:
        // every value is `word`, so all are below `word + 1`. `fill_dims`
        // takes an integer a f32 holds in `0..2^32`, at most 4294967040, so
        // the bound cannot overflow.
        let ids = (dtype == DType::U32).then_some(Ids::Below(word + 1));
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids,
        });
        Tensor::from_device_reserved(buf, shape, dtype, reservation)
    }

    fn relu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "relu_forward";
        relu_forward_dims(input)?;
        refuse_bf16_pointwise(OP, &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            if self.policy.numerics() == Numerics::Exact {
                return self.one(
                    OP,
                    input.shape(),
                    0,
                    Cmd::ExactUnary {
                        kernel: "exact_relu_fwd_f32",
                        x,
                    },
                );
            }
            self.one(OP, input.shape(), 0, Cmd::Relu { x })
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 0, 0.0)
        }
    }

    /// `x > 0 ? dy : +0` on `ojas_relu_bwd` (`backend/vision_bwd_host.rs`): a
    /// select, bit for bit the CPU's.
    fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        if self.policy.numerics() == Numerics::Exact {
            const OP: &str = "relu_backward";
            ojas_core::shapes::relu_backward_dims(input, grad_output)?;
            let x = self.f32(OP, input)?;
            let gy = self.f32(OP, grad_output)?;
            return self.one(
                OP,
                input.shape(),
                0,
                Cmd::ExactBinary {
                    kernel: "exact_relu_bwd_f32",
                    a: x,
                    b: gy,
                },
            );
        }
        self.vision_relu_backward(input, grad_output)
    }

    /// The gradient placed in rows `start..start + len` of `axis` of a zero
    /// tensor, on `ojas_slice_bwd`: a gather, bit for bit the CPU's.
    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("slice_backward")?;
        self.vision_slice_backward(grad_output, in_shape, axis, start)
    }

    fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("tanh_forward")?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.vision_tanh_forward(input)
        } else {
            const OP: &str = "tanh_forward";
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 5, 0.0)
        }
    }

    fn tanh_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("tanh_backward")?;
        self.vision_tanh_backward(output, grad_output)
    }

    fn reduce_sum(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("reduce_sum")?;
        self.vision_reduce(input, axis, false)
    }

    fn reduce_sum_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("reduce_sum_backward")?;
        self.vision_reduce_backward(grad_output, in_shape, axis, false)
    }

    fn reduce_mean(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("reduce_mean")?;
        self.vision_reduce(input, axis, true)
    }

    fn reduce_mean_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("reduce_mean_backward")?;
        self.vision_reduce_backward(grad_output, in_shape, axis, true)
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_forward";
        sigmoid_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            if self.policy.numerics() == Numerics::Exact {
                return self.one(
                    OP,
                    input.shape(),
                    0,
                    Cmd::ExactUnary {
                        kernel: "exact_sigmoid_fwd_f32",
                        x,
                    },
                );
            }
            self.one(OP, input.shape(), 0, Cmd::Sigmoid { x })
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 2, 0.0)
        }
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "sigmoid_backward";
        sigmoid_backward_dims(input, grad_output)?;
        let x = self.f32(OP, input)?;
        let gy = self.f32(OP, grad_output)?;
        if self.policy.numerics() == Numerics::Exact {
            return self.one(
                OP,
                input.shape(),
                0,
                Cmd::ExactBinary {
                    kernel: "exact_sigmoid_bwd_f32",
                    a: x,
                    b: gy,
                },
            );
        }
        self.one(OP, input.shape(), 0, Cmd::SigmoidBwd { x, gy })
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_forward";
        silu_forward_dims(input)?;
        refuse_bf16_pointwise(OP, &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            if self.policy.numerics() == Numerics::Exact {
                return self.one(
                    OP,
                    input.shape(),
                    0,
                    Cmd::ExactUnary {
                        kernel: "exact_silu_fwd_f32",
                        x,
                    },
                );
            }
            self.one(OP, input.shape(), 0, Cmd::Silu { x })
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 1, 0.0)
        }
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        silu_backward_dims(input, grad_output)?;
        refuse_bf16_pointwise(OP, &[input, grad_output])?;
        let x = self.f32(OP, input)?;
        let gy = self.f32(OP, grad_output)?;
        if self.policy.numerics() == Numerics::Exact {
            return self.one(
                OP,
                input.shape(),
                0,
                Cmd::ExactBinary {
                    kernel: "exact_silu_bwd_f32",
                    a: x,
                    b: gy,
                },
            );
        }
        self.one(OP, input.shape(), 0, Cmd::SiluBwd { x, gy })
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let dims = mul_forward_dims(a, b)?;
        refuse_bf16_pointwise(OP, &[a, b])?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let (aa, ba) = (self.f32(OP, a)?, self.f32(OP, b)?);
            if self.policy.numerics() == Numerics::Exact {
                return self.one(
                    OP,
                    a.shape(),
                    0,
                    Cmd::ExactBinary {
                        kernel: "exact_mul_fwd_f32",
                        a: aa,
                        b: ba,
                    },
                );
            }
            self.one(OP, a.shape(), 0, Cmd::Mul { a: aa, b: ba })
        } else {
            self.strided_binary_op(OP, &dims, a, b, 1)
        }
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let dims = mul_backward_dims(a, b, grad_output)?;
        refuse_bf16_pointwise(OP, &[a, b, grad_output])?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let (aa, ba) = (self.f32(OP, a)?, self.f32(OP, b)?);
            let gy = self.f32(OP, grad_output)?;
            self.two(OP, a.shape(), b.shape(), Cmd::MulBwd { a: aa, b: ba, gy })
        } else {
            self.broadcast_mul_backward(a, b, grad_output)
        }
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let dims = residual_add_forward_dims(x, y)?;
        refuse_bf16_pointwise(OP, &[x, y])?;
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
        {
            let (xa, ya) = (self.f32(OP, x)?, self.f32(OP, y)?);
            if self.policy.numerics() == Numerics::Exact {
                return self.one(
                    OP,
                    x.shape(),
                    0,
                    Cmd::ExactBinary {
                        kernel: "exact_residual_add_fwd_f32",
                        a: xa,
                        b: ya,
                    },
                );
            }
            self.one(OP, x.shape(), 0, Cmd::Add { x: xa, y: ya })
        } else {
            self.strided_binary_op(OP, &dims, x, y, 0)
        }
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let dims = residual_add_backward_dims(x, y, grad_output)?;
        refuse_bf16_pointwise(OP, &[x, y, grad_output])?;
        if x.dtype() == DType::F32
            && y.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(x, y)?
            && grad_output.is_contiguous()?
        {
            let (xa, ya) = (self.f32(OP, x)?, self.f32(OP, y)?);
            let gy = self.f32(OP, grad_output)?;
            self.two(OP, x.shape(), y.shape(), Cmd::AddBwd { x: xa, y: ya, gy })
        } else {
            self.broadcast_add_backward(x, y, grad_output)
        }
    }

    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("sub_forward")?;
        const OP: &str = "sub_forward";
        let dims = ojas_core::shapes::sub_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let (aa, ba) = (self.f32(OP, a)?, self.f32(OP, b)?);
            self.one(
                OP,
                a.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_sub_fwd",
                    inputs: vec![aa, ba],
                    n_outputs: 1,
                    scalars: vec![],
                },
            )
        } else {
            self.strided_binary_op(OP, &dims, a, b, 2)
        }
    }

    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("sub_backward")?;
        const OP: &str = "sub_backward";
        let dims = ojas_core::shapes::sub_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let (aa, ba, gy) = (
                self.f32(OP, a)?,
                self.f32(OP, b)?,
                self.f32(OP, grad_output)?,
            );
            self.two(
                OP,
                a.shape(),
                b.shape(),
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_sub_bwd",
                    inputs: vec![aa, ba, gy],
                    n_outputs: 2,
                    scalars: vec![],
                },
            )
        } else {
            let (ga, gb_pos) = self.broadcast_add_backward(a, b, grad_output)?;
            let gb = self.scale_forward(&gb_pos, -1.0)?;
            Ok((ga, gb))
        }
    }

    fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("div_forward")?;
        const OP: &str = "div_forward";
        let dims = ojas_core::shapes::div_forward_dims(a, b)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
        {
            let (aa, ba) = (self.f32(OP, a)?, self.f32(OP, b)?);
            self.one(
                OP,
                a.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_div_fwd",
                    inputs: vec![aa, ba],
                    n_outputs: 1,
                    scalars: vec![],
                },
            )
        } else {
            self.strided_binary_op(OP, &dims, a, b, 3)
        }
    }

    fn div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("div_backward")?;
        const OP: &str = "div_backward";
        let dims = ojas_core::shapes::div_backward_dims(a, b, grad_output)?;
        if a.dtype() == DType::F32
            && b.dtype() == DType::F32
            && grad_output.dtype() == DType::F32
            && dims.is_contiguous_same_shape(a, b)?
            && grad_output.is_contiguous()?
        {
            let (aa, ba, gy) = (
                self.f32(OP, a)?,
                self.f32(OP, b)?,
                self.f32(OP, grad_output)?,
            );
            self.two(
                OP,
                a.shape(),
                b.shape(),
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_div_bwd",
                    inputs: vec![aa, ba, gy],
                    n_outputs: 2,
                    scalars: vec![],
                },
            )
        } else {
            let da_full = self.div_forward(grad_output, b)?;
            let ratio = self.div_forward(a, b)?;
            let neg_ratio = self.scale_forward(&ratio, -1.0)?;
            let db_full = self.mul_forward(&da_full, &neg_ratio)?;
            let reduce_to = |src: &Tensor, target: &[usize]| -> Result<Tensor, OjasError> {
                if src.shape() == target {
                    return Ok(src.clone());
                }
                let mut cur = src.clone();
                let sr = cur.shape().len();
                let tr = target.len();
                for _ in 0..(sr - tr) {
                    cur = self.reduce_sum(&cur, 0)?;
                }
                for (ax, &d) in target.iter().enumerate().rev() {
                    if d == 1 && cur.shape()[ax] != 1 {
                        cur = self.reduce_sum(&cur, ax)?;
                    }
                }
                if cur.shape() != target {
                    cur = cur.reshape(target)?;
                }
                Ok(cur)
            };
            Ok((
                reduce_to(&da_full, a.shape())?,
                reduce_to(&db_full, b.shape())?,
            ))
        }
    }

    fn pow_forward(&self, input: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("pow_forward")?;
        const OP: &str = "pow_forward";
        ojas_core::shapes::pow_forward_dims(input, exponent)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            self.one(
                OP,
                input.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_pow_fwd",
                    inputs: vec![x],
                    n_outputs: 1,
                    scalars: vec![exponent.to_bits()],
                },
            )
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 7, exponent)
        }
    }

    fn pow_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("pow_backward")?;
        const OP: &str = "pow_backward";
        ojas_core::shapes::pow_backward_dims(input, grad_output, exponent)?;
        let (x, gy) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_pow_bwd",
                inputs: vec![x, gy],
                n_outputs: 1,
                scalars: vec![exponent.to_bits()],
            },
        )
    }

    fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("sqrt_forward")?;
        const OP: &str = "sqrt_forward";
        ojas_core::shapes::sqrt_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            self.one(
                OP,
                input.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_sqrt_fwd",
                    inputs: vec![x],
                    n_outputs: 1,
                    scalars: vec![],
                },
            )
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 8, 0.0)
        }
    }

    fn sqrt_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("sqrt_backward")?;
        const OP: &str = "sqrt_backward";
        ojas_core::shapes::sqrt_backward_dims(output, grad_output)?;
        let (y, gy) = (self.f32(OP, output)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            output.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_sqrt_bwd",
                inputs: vec![y, gy],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("exp_forward")?;
        const OP: &str = "exp_forward";
        ojas_core::shapes::exp_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            self.one(
                OP,
                input.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_exp_fwd",
                    inputs: vec![x],
                    n_outputs: 1,
                    scalars: vec![],
                },
            )
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 9, 0.0)
        }
    }

    fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("exp_backward")?;
        const OP: &str = "exp_backward";
        ojas_core::shapes::exp_backward_dims(output, grad_output)?;
        let (y, gy) = (self.f32(OP, output)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            output.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_exp_bwd",
                inputs: vec![y, gy],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_forward")?;
        const OP: &str = "log_forward";
        ojas_core::shapes::log_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            self.one(
                OP,
                input.shape(),
                0,
                Cmd::GenPointwise {
                    op: OP,
                    kernel: "ojas_gen_log_fwd",
                    inputs: vec![x],
                    n_outputs: 1,
                    scalars: vec![],
                },
            )
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 10, 0.0)
        }
    }

    fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_backward")?;
        const OP: &str = "log_backward";
        ojas_core::shapes::log_backward_dims(input, grad_output)?;
        let (x, gy) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_log_bwd",
                inputs: vec![x, gy],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("softplus_forward")?;
        const OP: &str = "softplus_forward";
        ojas_core::shapes::softplus_forward_dims(input)?;
        let x = self.f32(OP, input)?;
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_softplus_fwd",
                inputs: vec![x],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    fn softplus_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("softplus_backward")?;
        const OP: &str = "softplus_backward";
        ojas_core::shapes::softplus_backward_dims(input, grad_output)?;
        let (x, gy) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_softplus_bwd",
                inputs: vec![x, gy],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    fn sequence_log_probs_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("sequence_log_probs_forward")?;
        const OP: &str = "sequence_log_probs_forward";
        let dims = ojas_core::shapes::sequence_log_probs_forward_dims(logits, targets)?;
        let la = self.f32(OP, logits)?;
        self.arg(OP, targets, DType::U32)?;
        let (rows, vocab) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.vocab)?);
        let (ta, _valid) = self.ids(OP, targets, vocab, ignore_index)?;
        self.one(
            OP,
            targets.shape(),
            rows as usize,
            Cmd::SeqLogProbs {
                logits: la,
                targets: ta,
                grad_output: None,
                rows,
                vocab,
                ignore: ignore_index,
            },
        )
    }

    fn sequence_log_probs_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        grad_output: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("sequence_log_probs_backward")?;
        const OP: &str = "sequence_log_probs_backward";
        let dims =
            ojas_core::shapes::sequence_log_probs_backward_dims(logits, targets, grad_output)?;
        let la = self.f32(OP, logits)?;
        self.arg(OP, targets, DType::U32)?;
        let ga = self.f32(OP, grad_output)?;
        let (rows, vocab) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.vocab)?);
        let (ta, _valid) = self.ids(OP, targets, vocab, ignore_index)?;
        self.one(
            OP,
            logits.shape(),
            rows as usize,
            Cmd::SeqLogProbs {
                logits: la,
                targets: ta,
                grad_output: Some(ga),
                rows,
                vocab,
                ignore: ignore_index,
            },
        )
    }

    fn dropout_forward(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("dropout_forward")?;
        const OP: &str = "dropout_forward";
        ojas_core::shapes::dropout_forward_dims(input, p)?;
        let scale = if p == 0.0 {
            1.0f32
        } else {
            (1.0f64 / (1.0f64 - f64::from(p))) as f32
        };
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let base = ojas_core::mix_seed_stream(seed, stream);
        let x = self.f32(OP, input)?;
        self.two(
            OP,
            input.shape(),
            input.shape(),
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_dropout_fwd",
                inputs: vec![x],
                n_outputs: 2,
                scalars: vec![
                    p.to_bits(),
                    scale.to_bits(),
                    base as u32,
                    (base >> 32) as u32,
                ],
            },
        )
    }

    fn dropout_backward(&self, mask: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("dropout_backward")?;
        const OP: &str = "dropout_backward";
        ojas_core::shapes::dropout_backward_dims(mask, grad_output)?;
        let (m, gy) = (self.f32(OP, mask)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            mask.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_dropout_bwd",
                inputs: vec![m, gy],
                n_outputs: 1,
                scalars: vec![],
            },
        )
    }

    /// tessl's `bert::bias_gelu_erf` with a zero bias.
    fn gelu_erf_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gelu_erf_forward")?;
        const OP: &str = "gelu_erf_forward";
        gelu_erf_forward_dims(input)?;
        refuse_bf16_pointwise(OP, &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            u32_dim(OP, x.n)?;
            // The one-element zero bias.
            self.one(OP, input.shape(), 1, Cmd::GeluErf { x })
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 3, 0.0)
        }
    }

    /// The derivative of the forward's own erfc fit, one element per thread.
    fn gelu_erf_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gelu_erf_backward")?;
        self.enc_gelu_erf_backward(input, grad_output)
    }

    /// torch's `gelu(approximate="tanh")` as tessl's `tessl_gelu_pytorch_tanh`
    /// (`kernels/gemma_ops.metal`), one element a thread in `f32`: a few ulps
    /// from the CPU's `f64` evaluation, not bit-identical to it
    /// (`backend/gemma_host.rs`).
    fn gelu_tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gelu_tanh_forward")?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.gemma_gelu_tanh_forward(input)
        } else {
            const OP: &str = "gelu_tanh_forward";
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 4, 0.0)
        }
    }

    /// The derivative of the forward's own bounded evaluation, one element a
    /// thread.
    fn gelu_tanh_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gelu_tanh_backward")?;
        self.gemma_gelu_tanh_backward(input, grad_output)
    }

    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("broadcast_add_forward")?;
        const OP: &str = "broadcast_add_forward";
        let dims = broadcast_add_forward_dims(a, b)?;
        self.broadcast(OP, false, a, b, &dims)
    }

    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("broadcast_add_backward")?;
        self.enc_broadcast_add_backward(a, b, grad_output)
    }

    fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("broadcast_mul_forward")?;
        const OP: &str = "broadcast_mul_forward";
        let dims = broadcast_mul_forward_dims(a, b)?;
        self.broadcast(OP, true, a, b, &dims)
    }

    fn broadcast_mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("broadcast_mul_backward")?;
        self.enc_broadcast_mul_backward(a, b, grad_output)
    }

    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "scale_forward";
        scale_forward_dims(input, scale)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let x = self.f32(OP, input)?;
            u32_dim(OP, x.n)?;
            if self.policy.numerics() == Numerics::Exact {
                return self.one(OP, input.shape(), 0, Cmd::ExactScaleFwd { x, scale });
            }
            self.one(OP, input.shape(), 0, Cmd::ScaleFwd { x, scale })
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(OP, input)?;
            self.strided_unary_op(OP, &dims, input, 6, scale)
        }
    }

    fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "softmax_forward";
        let dims = softmax_forward_dims(input)?;
        let x = self.f32(OP, input)?;
        let (rows, dim) = gated_rms_geom(OP, &dims)?;
        if self.policy.numerics() == Numerics::Exact {
            return self.one(OP, input.shape(), 0, Cmd::ExactSoftmaxFwd { x, rows, dim });
        }
        self.one(OP, input.shape(), 0, Cmd::Softmax { x, rows, dim })
    }

    /// From the forward's output `y`, a double-single dot per row.
    fn softmax_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        if self.policy.numerics() == Numerics::Exact {
            const OP: &str = "softmax_backward";
            let dims = ojas_core::shapes::softmax_backward_dims(output, grad_output)?;
            let y = self.f32(OP, output)?;
            let gy = self.f32(OP, grad_output)?;
            let (rows, dim) = gated_rms_geom(OP, &dims)?;
            return self.one(
                OP,
                output.shape(),
                0,
                Cmd::ExactSoftmaxBwd { y, gy, rows, dim },
            );
        }
        self.enc_softmax_backward(output, grad_output)
    }

    fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_softmax_forward")?;
        const OP: &str = "log_softmax_forward";
        let dims = ojas_core::shapes::log_softmax_forward_dims(input)?;
        let x = self.f32(OP, input)?;
        let (rows, cols) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.dim)?);
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::GenLogSoftmax {
                op: OP,
                kernel: "ojas_gen_log_softmax_fwd",
                x,
                g: None,
                rows,
                cols,
            },
        )
    }

    fn log_softmax_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_softmax_backward")?;
        const OP: &str = "log_softmax_backward";
        let dims = ojas_core::shapes::log_softmax_backward_dims(output, grad_output)?;
        let (y, g) = (self.f32(OP, output)?, self.f32(OP, grad_output)?);
        let (rows, cols) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.dim)?);
        self.one(
            OP,
            output.shape(),
            0,
            Cmd::GenLogSoftmax {
                op: OP,
                kernel: "ojas_gen_log_softmax_bwd",
                x: y,
                g: Some(g),
                rows,
                cols,
            },
        )
    }

    /// The masked mean over time on tessl's `segment_mean_rows`, the row
    /// ranges built on the device from `key_lens` (no readback). An `f32`
    /// sequential sum: within its rounding of the CPU's `f64` result.
    fn seq_mean_forward(&self, x: &Tensor, key_lens: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("seq_mean_forward")?;
        self.gemma_seq_mean_forward(x, key_lens)
    }

    /// ojas's own `ojas_seq_mean_bwd`: tessl has no backward for
    /// `segment_mean_rows`.
    fn seq_mean_backward(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("seq_mean_backward")?;
        self.gemma_seq_mean_backward(x, key_lens, grad_output)
    }

    /// tessl's `l2_normalize_rows`, whose epsilon is `1e-12`: any other eps
    /// is `Unsupported`, not ignored.
    fn l2_normalize_forward(&self, x: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("l2_normalize_forward")?;
        self.gemma_l2_normalize_forward(x, eps)
    }

    /// ojas's own `ojas_l2_normalize_bwd`, for the forward's `1e-12` only:
    /// tessl has no backward for `l2_normalize_rows`.
    fn l2_normalize_backward(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("l2_normalize_backward")?;
        self.gemma_l2_normalize_backward(x, grad_output, eps)
    }
}

impl BackendInt for MetalBackend {
    /// `ojas_argmax_rows`: one threadgroup per row. A non-finite input is a
    /// deferred fault, reported at the next sync. The result stays on the
    /// device and carries `Ids::Below(cols)`, so it can feed
    /// `embedding_forward` with no readback and no host copy.
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("argmax_rows")?;
        const OP: &str = "argmax_rows";
        let (rows, cols) = argmax_rows_dims(x)?;
        let xa = self.f32(OP, x)?;
        let (r, c) = (u32_dim(OP, rows)?, u32_dim(OP, cols)?);
        let reservation = self.reserve(OP, rows)?;
        let bufs = match self.link.call(Cmd::Argmax {
            x: xa,
            rows: r,
            cols: c,
        })? {
            Reply::Bufs(bufs) => bufs,
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        // Wrapped before the count check, so a surplus buffer is freed.
        let mut owned: Vec<Arc<MetalBuffer>> = bufs
            .into_iter()
            .map(|b| {
                Arc::new(MetalBuffer {
                    id: b.id,
                    len: b.bytes,
                    link: Arc::clone(&self.link),
                    ids: Some(Ids::Below(c)),
                })
            })
            .collect();
        let (Some(buf), true) = (owned.pop(), owned.is_empty()) else {
            return Err(metal_err(format!("{OP}: device did not return one output")));
        };
        let buf: Arc<dyn DeviceBuffer> = buf;
        Tensor::from_device_reserved(buf, &[rows], DType::U32, reservation)
    }

    /// `ojas_topk_rows`: one threadgroup per row and `k` rounds over the
    /// row, so the kernel's cost is `k * cols / 256` reads per lane; `k` past
    /// [`METAL_TOPK_MAX_K`] is [`OjasError::Unsupported`]. A NaN or `+inf` input
    /// is a deferred fault, reported at the next sync. Both results stay on
    /// the device; the ids carry `Ids::Below(cols)`, so they can feed
    /// `embedding_forward` with no readback and no host copy.
    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("topk_rows")?;
        const OP: &str = "topk_rows";
        let (rows, cols) = topk_rows_dims(x, k)?;
        if k > METAL_TOPK_MAX_K {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("k = {k} is past the Metal kernel's {METAL_TOPK_MAX_K}"),
            });
        }
        let xa = self.f32(OP, x)?;
        let (r, c, kk) = (u32_dim(OP, rows)?, u32_dim(OP, cols)?, u32_dim(OP, k)?);
        let n = rows.checked_mul(k).ok_or_else(|| overflow(OP))?;
        let value_charge = self.reserve(OP, n)?;
        let id_charge = self.reserve(OP, n)?;
        let bufs = match self.link.call(Cmd::Topk {
            x: xa,
            rows: r,
            cols: c,
            k: kk,
        })? {
            Reply::Bufs(bufs) => bufs,
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        // Wrapped before the count check, so a surplus buffer is freed. The
        // first is the values (F32), the second the ids.
        let mut owned: Vec<Arc<MetalBuffer>> = bufs
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                Arc::new(MetalBuffer {
                    id: b.id,
                    len: b.bytes,
                    link: Arc::clone(&self.link),
                    ids: (i == 1).then_some(Ids::Below(c)),
                })
            })
            .collect();
        let (Some(id_buf), Some(value_buf), true) = (owned.pop(), owned.pop(), owned.is_empty())
        else {
            return Err(metal_err(format!(
                "{OP}: device did not return two outputs"
            )));
        };
        let value_buf: Arc<dyn DeviceBuffer> = value_buf;
        let id_buf: Arc<dyn DeviceBuffer> = id_buf;
        let values = Tensor::from_device_reserved(value_buf, &[rows, k], DType::F32, value_charge)?;
        let ids = Tensor::from_device_reserved(id_buf, &[rows, k], DType::U32, id_charge)?;
        Ok((values, ids))
    }
}

impl BackendModule for MetalBackend {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("embedding_forward")?;
        const OP: &str = "embedding_forward";
        let dims = embedding_forward_dims(table, token_ids)?;
        let half = table.dtype() == DType::Bf16;
        let t = self.arg(OP, table, table.dtype())?;
        self.arg(OP, token_ids, DType::U32)?;
        let (vocab, dim) = (u32_dim(OP, dims.vocab)?, u32_dim(OP, dims.dim)?);
        u32_dim(OP, product(OP, &dims.out_shape)?)?;
        let (ids, _) = self.ids(OP, token_ids, vocab, None)?;
        self.one(
            OP,
            &dims.out_shape,
            0,
            Cmd::Embed {
                table: t,
                half,
                ids,
                vocab,
                dim,
            },
        )
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("embedding_backward")?;
        const OP: &str = "embedding_backward";
        let dims = embedding_backward_dims(table, token_ids, grad_output)?;
        let half = table.dtype() == DType::Bf16;
        let t = self.arg(OP, table, table.dtype())?;
        self.arg(OP, token_ids, DType::U32)?;
        let g = self.f32(OP, grad_output)?;
        let (vocab, dim) = (u32_dim(OP, dims.vocab)?, u32_dim(OP, dims.dim)?);
        let (ids, _) = self.ids(OP, token_ids, vocab, None)?;
        // The rows are grouped on the host from the ids it holds, as wgpu
        // does; ids produced on the device have no host copy and are
        // refused, as on wgpu.
        let host = self.host_ids(OP, token_ids, ids)?;
        let rows = EmbedRows::new(host, dims.vocab);
        let scratch = 2 * vocab as usize + ids.n;
        self.one(
            OP,
            table.shape(),
            scratch,
            Cmd::EmbedBwd {
                table: t,
                half,
                grad: g,
                rows,
                dim,
            },
        )
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let dims = linear_forward_dims(input, weight)?;
        gemm_operands_fit(OP, dims.rows, dims.in_features, dims.out_features)?;
        let lane = self.lane_of(input, weight);
        let (input, weight) = (self.widened(input)?, self.widened(weight)?);
        let x = self.f32(OP, &input)?;
        let w = self.f32(OP, &weight)?;
        u32_dim(OP, product(OP, &dims.out_shape)?)?;
        let scratch = plus(
            OP,
            copied_elems(OP, ReadAs::Matrix, &[x, w])?,
            lane_copies(OP, lane, x.n, w.n)?,
        )?;
        self.one(
            OP,
            &dims.out_shape,
            scratch,
            Cmd::Linear {
                x,
                w,
                rows: dims.rows,
                kin: dims.in_features,
                nout: dims.out_features,
                lane,
            },
        )
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let dims = linear_backward_dims(input, weight, grad_output)?;
        gemm_operands_fit(OP, dims.rows, dims.in_features, dims.out_features)?;
        let gx_lane = self.lane_of(grad_output, weight);
        let gw_lane = self.lane_of(grad_output, input);
        let input = self.widened(input)?;
        let weight = self.widened(weight)?;
        let grad_output = self.widened(grad_output)?;
        let x = self.f32(OP, &input)?;
        let w = self.f32(OP, &weight)?;
        let gy = self.f32(OP, &grad_output)?;
        let cmd = Cmd::LinearBwd {
            x,
            w,
            gy,
            rows: dims.rows,
            kin: dims.in_features,
            nout: dims.out_features,
            gx_lane,
            gw_lane,
        };
        // Each GEMM's bf16 copies live until the command's commit, so both
        // are charged.
        let copies = plus(
            OP,
            copied_elems(OP, ReadAs::Matrix, &[x, w, gy])?,
            plus(
                OP,
                lane_copies(OP, gx_lane, gy.n, w.n)?,
                lane_copies(OP, gw_lane, gy.n, x.n)?,
            )?,
        )?;
        let mut out = self
            .outputs(OP, &[input.shape(), weight.shape()], copies, cmd)?
            .into_iter();
        match (out.next(), out.next()) {
            (Some(gx), Some(gw)) => Ok((gx, gw)),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_input";
        let dims = linear_backward_dims(input, weight, grad_output)?;
        gemm_operands_fit(OP, dims.rows, dims.in_features, dims.out_features)?;
        let lane = self.lane_of(grad_output, weight);
        let input = self.widened(input)?;
        let weight = self.widened(weight)?;
        let grad_output = self.widened(grad_output)?;
        let x = self.f32(OP, &input)?;
        let w = self.f32(OP, &weight)?;
        let gy = self.f32(OP, &grad_output)?;
        let scratch = plus(
            OP,
            copied_elems(OP, ReadAs::Matrix, &[x, w, gy])?,
            lane_copies(OP, lane, gy.n, w.n)?,
        )?;
        self.one(
            OP,
            input.shape(),
            scratch,
            Cmd::LinearBwdInput {
                x,
                w,
                gy,
                rows: dims.rows,
                kin: dims.in_features,
                nout: dims.out_features,
                lane,
            },
        )
    }

    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_backward_weight";
        let dims = linear_backward_weight_dims(input, weight, grad_output)?;
        gemm_operands_fit(OP, dims.rows, dims.in_features, dims.out_features)?;
        let lane = self.lane_of(grad_output, input);
        // `weight` is scanned in place without widening Bf16 to F32 scratch.
        let w_half = weight.dtype() == DType::Bf16;
        let w = self.arg(OP, weight, weight.dtype())?;
        let input = self.widened(input)?;
        let grad_output = self.widened(grad_output)?;
        let x = self.f32(OP, &input)?;
        let gy = self.f32(OP, &grad_output)?;
        let scratch = plus(
            OP,
            copied_elems(OP, ReadAs::Matrix, &[x, gy])?,
            lane_copies(OP, lane, gy.n, x.n)?,
        )?;
        self.one(
            OP,
            weight.shape(),
            scratch,
            Cmd::LinearBwdWeight {
                x,
                w,
                w_half,
                gy,
                rows: dims.rows,
                kin: dims.in_features,
                nout: dims.out_features,
                lane,
            },
        )
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let dims = rms_norm_forward_dims(input, weight, eps)?;
        if self.policy.numerics() == Numerics::Exact {
            let x = self.f32(OP, input)?;
            let w = self.f32(OP, weight)?;
            let (rows, dim) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.dim)?);
            return self.one(
                OP,
                input.shape(),
                0,
                Cmd::ExactRmsNormFwd {
                    x,
                    w,
                    rows,
                    dim,
                    eps,
                },
            );
        }
        let side = self.rms_side(OP, dims, input, weight, None)?;
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::Rms {
                sides: vec![side],
                eps,
            },
        )
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let dims = rms_norm_backward_dims(input, weight, grad_output, eps)?;
        if self.policy.numerics() == Numerics::Exact {
            let x = self.f32(OP, input)?;
            let w = self.f32(OP, weight)?;
            let gy = self.f32(OP, grad_output)?;
            let (rows, dim) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.dim)?);
            let mut v = self
                .outputs(
                    OP,
                    &[input.shape(), weight.shape()],
                    dims.rows,
                    Cmd::ExactRmsNormBwd {
                        x,
                        w,
                        gy,
                        rows,
                        dim,
                        eps,
                    },
                )?
                .into_iter();
            return match (v.next(), v.next()) {
                (Some(a), Some(b)) => Ok((a, b)),
                _ => Err(metal_err(format!("{OP}: missing outputs"))),
            };
        }
        let side = self.rms_side(OP, dims, input, weight, Some(grad_output))?;
        let mut v = self
            .outputs(
                OP,
                &[input.shape(), weight.shape()],
                rms_bwd_scratch(&side),
                Cmd::Rms {
                    sides: vec![side],
                    eps,
                },
            )?
            .into_iter();
        match (v.next(), v.next()) {
            (Some(a), Some(b)) => Ok((a, b)),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_half_split_forward")?;
        const OP: &str = "rope_half_split_forward";
        let dims = rope_half_split_forward_dims(x, cos, sin)?;
        refuse_bf16_pointwise(OP, &[x])?;
        rope(self, OP, &dims, x, cos, sin, false)
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_half_split_backward")?;
        const OP: &str = "rope_half_split_backward";
        let dims = rope_half_split_backward_dims(grad_output, cos, sin)?;
        refuse_bf16_pointwise(OP, &[grad_output])?;
        rope(self, OP, &dims, grad_output, cos, sin, true)
    }

    fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("swiglu_forward")?;
        const OP: &str = "swiglu_forward";
        swiglu_forward_dims(gate, up)?;
        refuse_bf16_pointwise(OP, &[gate, up])?;
        let ga = self.f32(OP, gate)?;
        let ua = self.f32(OP, up)?;
        self.one(OP, gate.shape(), 0, Cmd::Swiglu { gate: ga, up: ua })
    }

    fn swiglu_backward(
        &self,
        gate: &Tensor,
        up: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("swiglu_backward")?;
        const OP: &str = "swiglu_backward";
        swiglu_backward_dims(gate, up, grad_output)?;
        refuse_bf16_pointwise(OP, &[gate, up, grad_output])?;
        let ga = self.f32(OP, gate)?;
        let ua = self.f32(OP, up)?;
        let goa = self.f32(OP, grad_output)?;
        let mut v = self
            .outputs(
                OP,
                &[gate.shape(), up.shape()],
                0,
                Cmd::SwigluBwd {
                    gate: ga,
                    up: ua,
                    gy: goa,
                },
            )?
            .into_iter();
        match (v.next(), v.next()) {
            (Some(a), Some(b)) => Ok((a, b)),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("rms_qk_norm_forward")?;
        const OP: &str = "rms_norm_forward";
        if let Some(out) = self.rms_pair(OP, [q, q_weight], [k, k_weight], None, eps)? {
            let mut out = out.into_iter();
            if let (Some(qn), Some(kn)) = (out.next(), out.next()) {
                return Ok((qn, kn));
            }
            return Err(metal_err(format!("{OP}: missing outputs")));
        }
        let qn = self.rms_norm_forward(q, q_weight, eps)?;
        let kn = self.rms_norm_forward(k, k_weight, eps)?;
        Ok((qn, kn))
    }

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
        self.refuse_non_exact("rms_qk_norm_backward")?;
        const OP: &str = "rms_norm_backward";
        let grads = Some([grad_q, grad_k]);
        if let Some(out) = self.rms_pair(OP, [q, q_weight], [k, k_weight], grads, eps)? {
            let mut out = out.into_iter();
            if let (Some(gq), Some(gqw), Some(gk), Some(gkw)) =
                (out.next(), out.next(), out.next(), out.next())
            {
                return Ok((gq, gk, gqw, gkw));
            }
            return Err(metal_err(format!("{OP}: missing outputs")));
        }
        let (gq, gqw) = self.rms_norm_backward(q, q_weight, grad_q, eps)?;
        let (gk, gkw) = self.rms_norm_backward(k, k_weight, grad_k, eps)?;
        Ok((gq, gk, gqw, gkw))
    }

    fn rms_qkv_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: Option<&Tensor>,
        k_weight: Option<&Tensor>,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.refuse_non_exact("rms_qkv_norm_forward")?;
        let (qd, kd, vd) = rms_qkv_norm_forward_dims(q, k, v, q_weight, k_weight, eps)?;
        let qn = match q_weight {
            Some(w) => self.rms_norm_forward(q, w, eps)?,
            None => {
                let host_ones = Tensor::from_f32(&vec![1.0; qd.dim], &[qd.dim], self.budget())?;
                let ones = self.upload(&host_ones)?;
                self.rms_norm_forward(q, &ones, eps)?
            }
        };
        let kn = match k_weight {
            Some(w) => self.rms_norm_forward(k, w, eps)?,
            None => {
                let host_ones = Tensor::from_f32(&vec![1.0; kd.dim], &[kd.dim], self.budget())?;
                let ones = self.upload(&host_ones)?;
                self.rms_norm_forward(k, &ones, eps)?
            }
        };
        let host_ones = Tensor::from_f32(&vec![1.0; vd.dim], &[vd.dim], self.budget())?;
        let v_ones = self.upload(&host_ones)?;
        let vn = self.rms_norm_forward(v, &v_ones, eps)?;
        Ok((qn, kn, vn))
    }

    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "causal_sdpa_forward";
        let dims = causal_sdpa_forward_dims(q, k, v, window)?;
        if self.policy.numerics() == Numerics::Exact {
            let (q, k, v) = (self.widened(q)?, self.widened(k)?, self.widened(v)?);
            let qa = self.f32(OP, &q)?;
            let ka = self.f32(OP, &k)?;
            let va = self.f32(OP, &v)?;
            let total_heads = u32_dim(OP, product(OP, &[dims.batch, dims.heads])?)?;
            let time = u32_dim(OP, dims.seq)?;
            let dim = u32_dim(OP, dims.head_dim)?;
            let kv_heads = u32_dim(OP, dims.kv_heads)?;
            let heads = u32_dim(OP, dims.heads)?;
            let win = u32_dim(OP, window.unwrap_or(0))?;
            let scale = 1.0f32 / (dims.head_dim as f32).sqrt();
            let lse_shape = [dims.batch, dims.heads, dims.seq];
            let mut out_v = self
                .outputs(
                    OP,
                    &[q.shape(), &lse_shape],
                    0,
                    Cmd::ExactCausalSdpaFwd {
                        q: qa,
                        k: ka,
                        v: va,
                        total_heads,
                        time,
                        dim,
                        scale,
                        kv_heads,
                        heads,
                        window: win,
                    },
                )?
                .into_iter();
            return match (out_v.next(), out_v.next()) {
                (Some(o), Some(l)) => Ok((o, l)),
                _ => Err(metal_err(format!("{OP}: missing outputs"))),
            };
        }
        self.sdpa_forward(OP, &dims, window, [q, k, v], self.bf16_accumulation())
    }

    /// The trait default (forward, then backward) with the backward's limits
    /// applied before any forward is dispatched, in this order: the
    /// gradient-shape check ([`causal_sdpa_grad_shape`], the default's own),
    /// the forward's validation, the bf16-accumulation refusal (the default
    /// would run a full forward on the device and only then be refused by
    /// [`Self::causal_sdpa_backward`]), then the backward's head-dim limit
    /// (a head dim the forward runs, 257 to 512, and the backward refuses is
    /// [`OjasError::UnsupportedHeadDim`] naming 256). A malformed call gets the
    /// validator's error, not a refusal.
    fn causal_sdpa_backward_recompute(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.refuse_non_exact("causal_sdpa_backward_recompute")?;
        const OP: &str = "causal_sdpa_backward";
        causal_sdpa_grad_shape(q, grad_output)?;
        // The forward's own validation, before the refusal, as the default
        // runs it: a malformed call gets the validator's error.
        let dims = causal_sdpa_forward_dims(q, k, v, window)?;
        self.refuse_bf16_attention_backward(OP)?;
        sdpa_launch("causal_sdpa_backward_recompute", &dims, window, true)?;
        // The guard read the flag as off, so the forward runs with it off too.
        let (output, lse) =
            self.sdpa_forward("causal_sdpa_forward", &dims, window, [q, k, v], false)?;
        self.causal_sdpa_backward(q, k, v, &output, &lse, grad_output, window)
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
        const OP: &str = "causal_sdpa_backward";
        let dims = causal_sdpa_backward_dims(q, k, v, output, lse, grad_output, window)?;
        if self.policy.numerics() == Numerics::Exact {
            let [q, k, v, output, grad_output] =
                [q, k, v, output, grad_output].map(|t| self.widened(t));
            let (q, k, v, output, grad_output) = (q?, k?, v?, output?, grad_output?);
            let qa = self.f32(OP, &q)?;
            let ka = self.f32(OP, &k)?;
            let va = self.f32(OP, &v)?;
            let oa = self.f32(OP, &output)?;
            let la = self.f32(OP, lse)?;
            let gya = self.f32(OP, &grad_output)?;
            let total_heads = u32_dim(OP, product(OP, &[dims.batch, dims.heads])?)?;
            let time = u32_dim(OP, dims.seq)?;
            let dim = u32_dim(OP, dims.head_dim)?;
            let kv_heads = u32_dim(OP, dims.kv_heads)?;
            let heads = u32_dim(OP, dims.heads)?;
            let win = u32_dim(OP, window.unwrap_or(0))?;
            let scale = 1.0f32 / (dims.head_dim as f32).sqrt();
            let mut out_v = self
                .outputs(
                    OP,
                    &[q.shape(), k.shape(), v.shape()],
                    0,
                    Cmd::ExactCausalSdpaBwd {
                        q: qa,
                        k: ka,
                        v: va,
                        out: oa,
                        lse: la,
                        gy: gya,
                        total_heads,
                        time,
                        dim,
                        scale,
                        kv_heads,
                        heads,
                        window: win,
                    },
                )?
                .into_iter();
            return match (out_v.next(), out_v.next(), out_v.next()) {
                (Some(gq), Some(gk), Some(gv)) => Ok((gq, gk, gv)),
                _ => Err(metal_err(format!("{OP}: missing outputs"))),
            };
        }
        self.refuse_bf16_attention_backward(OP)?;
        // The guard read the flag as off; the command carries that, not a re-read.
        self.sdpa_backward(
            OP,
            &dims,
            window,
            [q, k, v, output, lse, grad_output],
            false,
        )
    }

    /// The inference form of [`Self::attention_forward_saving`]: runs the same
    /// unified TensorOps attention forward (`ojas_attn_fwd_d{width}` with
    /// function constants) up to `METAL_MAX_HEAD_DIM` (512) on TensorOps
    /// devices, and `ojas_attn_gen_fwd` (up to 256) on non-TensorOps devices
    /// or under `bf16_accumulation`.
    fn attention_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("attention_forward")?;
        const OP: &str = "attention_forward";
        let dims = attention_forward_dims(q, k, v, &opts)?;
        if let Some(cu) = opts.cu_seqlens {
            let seg_opts = AttentionOpts {
                cu_seqlens: None,
                ..opts
            };
            let mut outs = Vec::with_capacity(cu.len() - 1);
            for w in cu.windows(2) {
                let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
                let qs = self.slice(q, 2, s0, len)?;
                let ks = self.slice(k, 2, s0, len)?;
                let vs = self.slice(v, 2, s0, len)?;
                outs.push(self.attention_forward(&qs, &ks, &vs, seg_opts)?);
            }
            let refs: Vec<&Tensor> = outs.iter().collect();
            return self.concat(&refs, 2);
        }
        let bias = opts.bias.map(|b| self.widened(b)).transpose()?;
        self.attn_forward(
            OP,
            &dims,
            [q, k, v],
            bias.as_ref(),
            opts.mask,
            (opts.key_lens, opts.scale),
            true,
        )
        .map(|(output, _)| output)
    }

    /// Bidirectional, causal, cross, windowed, banded, biased, and key-length
    /// attention returning `(output, lse)`. Runs the unified TensorOps forward
    /// (`ojas_attn_fwd_d{width}` with function constants) on TensorOps devices
    /// up to `METAL_MAX_GENERAL_HEAD_DIM` (256), with upfront `Budget`
    /// reservation for split-K partials (`CapacityExceeded` on overflow, no
    /// silent fallback). Its gradients are [`Self::attention_backward`]'s.
    fn attention_forward_saving(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("attention_forward_saving")?;
        const OP: &str = "attention_forward_saving";
        let dims = attention_forward_saving_dims(q, k, v, &opts)?;
        if let Some(cu) = opts.cu_seqlens {
            let seg_opts = AttentionOpts {
                cu_seqlens: None,
                ..opts
            };
            let mut outs = Vec::with_capacity(cu.len() - 1);
            let mut lses = Vec::with_capacity(cu.len() - 1);
            for w in cu.windows(2) {
                let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
                let qs = self.slice(q, 2, s0, len)?;
                let ks = self.slice(k, 2, s0, len)?;
                let vs = self.slice(v, 2, s0, len)?;
                let (o, l) = self.attention_forward_saving(&qs, &ks, &vs, seg_opts)?;
                outs.push(o);
                lses.push(l);
            }
            let o_refs: Vec<&Tensor> = outs.iter().collect();
            let l_refs: Vec<&Tensor> = lses.iter().collect();
            return Ok((self.concat(&o_refs, 2)?, self.concat(&l_refs, 2)?));
        }
        let bias = opts.bias.map(|b| self.widened(b)).transpose()?;
        self.attn_forward(
            OP,
            &dims,
            [q, k, v],
            bias.as_ref(),
            opts.mask,
            (opts.key_lens, opts.scale),
            false,
        )
    }

    /// The gradients of [`Self::attention_forward_saving`] from its output
    /// and log-sum-exp, on the general tiled backward (`attn_gen_bwd.metal`):
    /// bidirectional or causal with a window, `Tq != Tk`, a bias in every
    /// broadcast layout with its gradient, key lengths, grouped-query heads,
    /// head dims through 256. No atomics: every gradient element is written
    /// by one threadgroup in a fixed order, and a bias gradient summed over
    /// the batch or heads is summed in the CPU reference's order, so a result
    /// repeats bit for bit. Scratch is `B * H * Tq` values.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<ojas_core::AttentionGrad, OjasError> {
        self.refuse_non_exact("attention_backward")?;
        if let Some(cu) = opts.cu_seqlens {
            ojas_core::shapes::attention_backward_dims(
                q,
                k,
                v,
                output,
                lse,
                grad_output,
                &opts,
                bias_grad,
            )?;
            let seg_opts = AttentionOpts {
                cu_seqlens: None,
                ..opts
            };
            let mut gqs = Vec::with_capacity(cu.len() - 1);
            let mut gks = Vec::with_capacity(cu.len() - 1);
            let mut gvs = Vec::with_capacity(cu.len() - 1);
            for w in cu.windows(2) {
                let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
                let qs = self.slice(q, 2, s0, len)?;
                let ks = self.slice(k, 2, s0, len)?;
                let vs = self.slice(v, 2, s0, len)?;
                let os = self.slice(output, 2, s0, len)?;
                let ls = self.slice(lse, 2, s0, len)?;
                let gs = self.slice(grad_output, 2, s0, len)?;
                let g =
                    self.attention_backward(&qs, &ks, &vs, &os, &ls, &gs, seg_opts, bias_grad)?;
                gqs.push(g.q);
                gks.push(g.k);
                gvs.push(g.v);
            }
            let q_refs: Vec<&Tensor> = gqs.iter().collect();
            let k_refs: Vec<&Tensor> = gks.iter().collect();
            let v_refs: Vec<&Tensor> = gvs.iter().collect();
            return Ok(ojas_core::AttentionGrad {
                q: self.concat(&q_refs, 2)?,
                k: self.concat(&k_refs, 2)?,
                v: self.concat(&v_refs, 2)?,
                bias: None,
            });
        }
        self.attn_backward(q, k, v, output, lse, grad_output, opts, bias_grad)
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("per_head_sigmoid_gate_forward")?;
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
        self.refuse_non_exact("per_head_sigmoid_gate_forward_saving")?;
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
        self.refuse_non_exact("per_head_sigmoid_gate_backward")?;
        self.gate_backward([input, weight, bias, attn_out, grad_output], None)
    }

    /// The backward with the saving forward's sigmoid: no logits GEMM and
    /// no bias read. `scales` must be this backend's `[rows, heads]` F32.
    fn per_head_sigmoid_gate_backward_saved(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.refuse_non_exact("per_head_sigmoid_gate_backward_saved")?;
        self.gate_backward([input, weight, bias, attn_out, grad_output], Some(scales))
    }

    fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        self.refuse_non_exact("chunked_gdn_forward")?;
        const OP: &str = "chunked_gdn_forward";
        let dims = chunked_gdn_forward_dims(inputs)?;
        if let Some(cu) = inputs.cu_seqlens {
            let num_segs = cu.len() - 1;
            let mut outputs = Vec::with_capacity(num_segs);
            let mut finals = Vec::with_capacity(num_segs);
            let mut ckpts = Vec::with_capacity(num_segs);
            for (seg, w) in cu.windows(2).enumerate() {
                let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
                let qs = self.slice(inputs.q, 1, s0, len)?;
                let ks = self.slice(inputs.k, 1, s0, len)?;
                let vs = self.slice(inputs.v, 1, s0, len)?;
                let gs = self.slice(inputs.g, 1, s0, len)?;
                let bs = self.slice(inputs.beta, 1, s0, len)?;
                let init = inputs
                    .initial_state
                    .map(|st| self.slice(st, 0, seg, 1))
                    .transpose()?;
                let r = self.chunked_gdn_forward(GdnInputs {
                    q: &qs,
                    k: &ks,
                    v: &vs,
                    g: &gs,
                    beta: &bs,
                    initial_state: init.as_ref(),
                    cu_seqlens: None,
                })?;
                outputs.push(r.output);
                finals.push(r.final_state);
                ckpts.push(r.checkpoints);
            }
            let o_refs: Vec<&Tensor> = outputs.iter().collect();
            let f_refs: Vec<&Tensor> = finals.iter().collect();
            let c_refs: Vec<&Tensor> = ckpts.iter().collect();
            return Ok(GdnForward {
                output: self.concat(&o_refs, 1)?,
                final_state: self.concat(&f_refs, 0)?,
                checkpoints: self.concat(&c_refs, 2)?,
            });
        }
        let x = self.gdn_args(OP, inputs, &dims)?;
        let shapes: [&[usize]; 3] = [
            inputs.v.shape(),
            &dims.state_shape(),
            &dims.checkpoint_shape(),
        ];
        // tessl's chunked forward allocates its prep buffers inside the call.
        let scratch = crate::device::gdn_forward_transient_elems(x.batch, x.seq, x.heads, x.v_dim)?;
        let mut out = self
            .outputs(OP, &shapes, scratch, Cmd::Gdn { x })?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(output), Some(final_state), Some(checkpoints)) => Ok(GdnForward {
                output,
                final_state,
                checkpoints,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn chunked_gdn_backward(
        &self,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        self.refuse_non_exact("chunked_gdn_backward")?;
        const OP: &str = "chunked_gdn_backward";
        let dims = chunked_gdn_backward_dims(inputs, checkpoints, grad_output, grad_final_state)?;
        if let Some(cu) = inputs.cu_seqlens {
            let num_segs = cu.len() - 1;
            let mut gqs = Vec::with_capacity(num_segs);
            let mut gks = Vec::with_capacity(num_segs);
            let mut gvs = Vec::with_capacity(num_segs);
            let mut ggs = Vec::with_capacity(num_segs);
            let mut gbs = Vec::with_capacity(num_segs);
            let mut gs0s = Vec::with_capacity(if inputs.initial_state.is_some() {
                num_segs
            } else {
                0
            });
            let mut ck_off = 0usize;
            for (seg, w) in cu.windows(2).enumerate() {
                let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
                let seg_nc = len.div_ceil(GDN_CHECKPOINT_TOKENS);
                let qs = self.slice(inputs.q, 1, s0, len)?;
                let ks = self.slice(inputs.k, 1, s0, len)?;
                let vs = self.slice(inputs.v, 1, s0, len)?;
                let gs = self.slice(inputs.g, 1, s0, len)?;
                let bs = self.slice(inputs.beta, 1, s0, len)?;
                let init = inputs
                    .initial_state
                    .map(|st| self.slice(st, 0, seg, 1))
                    .transpose()?;
                let ck = self.slice(checkpoints, 2, ck_off, seg_nc)?;
                ck_off += seg_nc;
                let dos = self.slice(grad_output, 1, s0, len)?;
                let dfin = grad_final_state
                    .map(|df| self.slice(df, 0, seg, 1))
                    .transpose()?;
                let g = self.chunked_gdn_backward(
                    GdnInputs {
                        q: &qs,
                        k: &ks,
                        v: &vs,
                        g: &gs,
                        beta: &bs,
                        initial_state: init.as_ref(),
                        cu_seqlens: None,
                    },
                    &ck,
                    &dos,
                    dfin.as_ref(),
                )?;
                gqs.push(g.q);
                gks.push(g.k);
                gvs.push(g.v);
                ggs.push(g.g);
                gbs.push(g.beta);
                if let Some(ds0) = g.initial_state {
                    gs0s.push(ds0);
                }
            }
            let q_refs: Vec<&Tensor> = gqs.iter().collect();
            let k_refs: Vec<&Tensor> = gks.iter().collect();
            let v_refs: Vec<&Tensor> = gvs.iter().collect();
            let g_refs: Vec<&Tensor> = ggs.iter().collect();
            let b_refs: Vec<&Tensor> = gbs.iter().collect();
            let initial_state = if gs0s.is_empty() {
                None
            } else {
                let s_refs: Vec<&Tensor> = gs0s.iter().collect();
                Some(self.concat(&s_refs, 0)?)
            };
            return Ok(GdnGrad {
                q: self.concat(&q_refs, 1)?,
                k: self.concat(&k_refs, 1)?,
                v: self.concat(&v_refs, 1)?,
                g: self.concat(&g_refs, 1)?,
                beta: self.concat(&b_refs, 1)?,
                initial_state,
            });
        }
        let x = self.gdn_args(OP, inputs, &dims)?;
        let ckpt = self.f32(OP, checkpoints)?;
        let d_o = self.f32(OP, grad_output)?;
        let d_fin = grad_final_state.map(|t| self.f32(OP, t)).transpose()?;
        let (qs, vs, gs) = (inputs.q.shape(), inputs.v.shape(), inputs.g.shape());
        let state = dims.state_shape();
        let mut shapes: Vec<&[usize]> = vec![qs, qs, vs, gs, gs];
        if inputs.initial_state.is_some() {
            shapes.push(&state);
        }
        let scratch = x.ws_elems;
        let mut out = self
            .outputs(
                OP,
                &shapes,
                scratch,
                Cmd::GdnBwd {
                    x,
                    ckpt,
                    d_o,
                    d_fin,
                },
            )?
            .into_iter();
        match (out.next(), out.next(), out.next(), out.next(), out.next()) {
            (Some(q), Some(k), Some(v), Some(g), Some(beta)) => {
                let initial_state = out.next();
                if inputs.initial_state.is_some() != initial_state.is_some() {
                    return Err(metal_err(format!("{OP}: initial-state gradient mismatch")));
                }
                Ok(GdnGrad {
                    q,
                    k,
                    v,
                    g,
                    beta,
                    initial_state,
                })
            }
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("causal_conv1d_silu_forward")?;
        const OP: &str = "causal_conv1d_silu_forward";
        let dims = causal_conv1d_silu_forward_dims(input, weight)?;
        let (x, w) = (self.f32(OP, input)?, self.f32(OP, weight)?);
        let geom = conv1d_geom(OP, &dims)?;
        let copies = copied_elems(OP, ReadAs::Whole, &[x, w])?;
        self.one(OP, input.shape(), copies, Cmd::Conv1d { x, w, geom })
    }

    fn causal_conv1d_silu_packed_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("causal_conv1d_silu_packed_forward")?;
        causal_conv1d_silu_packed_forward_dims(input, weight, cu_seqlens)?;
        let mut outs = Vec::with_capacity(cu_seqlens.len() - 1);
        for w in cu_seqlens.windows(2) {
            let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
            let xs = self.slice(input, 1, s0, len)?;
            outs.push(self.causal_conv1d_silu_forward(&xs, weight)?);
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        self.concat(&refs, 1)
    }

    fn causal_conv1d_silu_packed_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("causal_conv1d_silu_packed_backward")?;
        causal_conv1d_silu_packed_backward_dims(input, weight, cu_seqlens, grad_output)?;
        let mut gxs = Vec::with_capacity(cu_seqlens.len() - 1);
        let mut gw_acc: Option<Tensor> = None;
        for w in cu_seqlens.windows(2) {
            let (s0, len) = (w[0] as usize, (w[1] - w[0]) as usize);
            let xs = self.slice(input, 1, s0, len)?;
            let gys = self.slice(grad_output, 1, s0, len)?;
            let (gx, gw) = self.causal_conv1d_silu_backward(&xs, weight, &gys)?;
            gxs.push(gx);
            gw_acc = Some(match gw_acc {
                None => gw,
                Some(acc) => self.residual_add_forward(&acc, &gw)?,
            });
        }
        let refs: Vec<&Tensor> = gxs.iter().collect();
        let gx = self.concat(&refs, 1)?;
        let gw = gw_acc.ok_or_else(|| metal_err("causal_conv1d_silu_packed_backward: empty"))?;
        Ok((gx, gw))
    }

    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.refuse_non_exact("causal_conv1d_silu_backward")?;
        const OP: &str = "causal_conv1d_silu_backward";
        let dims = causal_conv1d_silu_backward_dims(input, weight, grad_output)?;
        let (x, w) = (self.f32(OP, input)?, self.f32(OP, weight)?);
        let gy = self.f32(OP, grad_output)?;
        let geom = conv1d_geom(OP, &dims)?;
        let part = conv1d_part_elems(OP, &dims)?;
        let scratch = plus(OP, part, copied_elems(OP, ReadAs::Whole, &[x, w, gy])?)?;
        let shapes = [input.shape(), weight.shape()];
        let cmd = Cmd::Conv1dBwd {
            x,
            w,
            gy,
            geom,
            part,
        };
        let mut out = self.outputs(OP, &shapes, scratch, cmd)?.into_iter();
        match (out.next(), out.next()) {
            (Some(dx), Some(dw)) => Ok((dx, dw)),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gated_rms_norm_forward")?;
        const OP: &str = "gated_rms_norm_forward";
        let dims = gated_rms_norm_forward_dims(input, gate, weight, eps)?;
        let (x, z, w) = (
            self.f32(OP, input)?,
            self.f32(OP, gate)?,
            self.f32(OP, weight)?,
        );
        let (rows, dim) = gated_rms_geom(OP, &dims)?;
        let copies = copied_elems(OP, ReadAs::Whole, &[x, z, w])?;
        let cmd = Cmd::GatedRms {
            x,
            z,
            w,
            rows,
            dim,
            eps,
        };
        self.one(OP, input.shape(), copies, cmd)
    }

    fn gated_rms_norm_backward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        self.refuse_non_exact("gated_rms_norm_backward")?;
        const OP: &str = "gated_rms_norm_backward";
        let dims = gated_rms_norm_backward_dims(input, gate, weight, grad_output, eps)?;
        let (x, z, w) = (
            self.f32(OP, input)?,
            self.f32(OP, gate)?,
            self.f32(OP, weight)?,
        );
        let gy = self.f32(OP, grad_output)?;
        if dims.dim > GATED_RMS_BWD_MAX_DIM {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "Metal's gated-norm backward takes rows of at most \
                     {GATED_RMS_BWD_MAX_DIM}, got {}",
                    dims.dim
                ),
            });
        }
        let (rows, dim) = gated_rms_geom(OP, &dims)?;
        let part = gated_rms_part_elems(OP, &dims)?;
        let scratch = plus(OP, part, copied_elems(OP, ReadAs::Whole, &[x, z, w, gy])?)?;
        let shapes = [input.shape(), gate.shape(), weight.shape()];
        let cmd = Cmd::GatedRmsBwd {
            x,
            z,
            w,
            gy,
            rows,
            dim,
            eps,
            part,
        };
        let mut out = self.outputs(OP, &shapes, scratch, cmd)?.into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(input), Some(gate), Some(weight)) => Ok(GatedRmsGrad {
                input,
                gate,
                weight,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_partial_forward")?;
        const OP: &str = "rope_partial_forward";
        let dims = rope_partial_forward_dims(x, cos, sin)?;
        refuse_bf16_pointwise(OP, &[x])?;
        rope_partial(self, OP, &dims, [x, cos, sin], false)
    }

    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_partial_backward")?;
        const OP: &str = "rope_partial_backward";
        let dims = rope_partial_backward_dims(grad_output, cos, sin)?;
        refuse_bf16_pointwise(OP, &[grad_output])?;
        rope_partial(self, OP, &dims, [grad_output, cos, sin], true)
    }

    fn rope_interleaved_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_interleaved_forward")?;
        const OP: &str = "rope_interleaved_forward";
        let dims = rope_interleaved_forward_dims(x, cos, sin)?;
        refuse_bf16_pointwise(OP, &[x])?;
        rope_interleaved(self, OP, &dims, [x, cos, sin], false)
    }

    fn rope_interleaved_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("rope_interleaved_backward")?;
        const OP: &str = "rope_interleaved_backward";
        let dims = rope_interleaved_backward_dims(grad_output, cos, sin)?;
        refuse_bf16_pointwise(OP, &[grad_output])?;
        rope_interleaved(self, OP, &dims, [grad_output, cos, sin], true)
    }

    /// A convolution as im2col, a GEMM and a layout pass, at any stride and
    /// padding (the patch embedding, 1x1 and 3x3 convolutions, the strided
    /// downsampler); a depthwise one (`groups == in == out`) on its own
    /// direct kernel. The GEMM runs on the bf16 lane when both operands are
    /// bf16-exact, as a linear's does. A 1 x 1, stride 1, unpadded
    /// convolution whose views the GEMM reads in place (`pointwise_conv`)
    /// skips im2col and the layout pass. Dilation above 1 and other grouped
    /// convolutions are [`OjasError::Unsupported`].
    fn conv2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        self.conv2d_routed(input, weight, bias, params, true)
    }

    /// A transposed convolution whose kernel equals its stride (the SAM
    /// neck's 2 x 2 stride 2) as a permute, a GEMM and a layout pass. Any
    /// other stride, padding or output padding is [`OjasError::Unsupported`].
    fn conv_transpose2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("conv_transpose2d_forward")?;
        const OP: &str = "conv_transpose2d_forward";
        let dims = conv_transpose2d_forward_dims(input, weight, bias, params)?;
        refuse_unsupported_conv_transpose2d(OP, &dims)?;
        conv_transpose2d_fits(OP, &dims)?;
        let (input, weight) = (self.widened(input)?, self.widened(weight)?);
        let bias = bias.map(|b| self.widened(b)).transpose()?;
        let (x, w) = (self.f32(OP, &input)?, self.f32(OP, &weight)?);
        let bias_arg = bias.as_ref().map(|b| self.f32(OP, b)).transpose()?;
        let pair =
            |v: [usize; 2]| -> Res<[u32; 2]> { Ok([u32_dim(OP, v[0])?, u32_dim(OP, v[1])?]) };
        let geom = ConvGeom {
            batch: u32_dim(OP, dims.batch)?,
            c: u32_dim(OP, dims.in_channels)?,
            h: u32_dim(OP, dims.height)?,
            w: u32_dim(OP, dims.width)?,
            o: u32_dim(OP, dims.out_channels)?,
            kernel: pair(dims.kernel)?,
            stride: pair(dims.params.stride)?,
            padding: pair(dims.params.padding)?,
            oh: u32_dim(OP, dims.out_height)?,
            ow: u32_dim(OP, dims.out_width)?,
        };
        let rows = product(OP, &[dims.batch, dims.height, dims.width])?;
        let cols = product(OP, &[dims.out_channels, dims.kernel[0], dims.kernel[1]])?;
        let permuted = product(OP, &[rows, dims.in_channels])?;
        let prod = product(OP, &[rows, cols])?;
        u32_dim(OP, prod)?;
        let scratch = plus(
            OP,
            plus(OP, permuted, prod)?,
            copied_elems(OP, ReadAs::Matrix, &[w])?,
        )?;
        let cmd = Cmd::ConvTranspose2d {
            op: OP,
            x,
            w,
            bias: bias_arg,
            geom,
        };
        self.one(OP, &dims.out_shape(), scratch, cmd)
    }

    /// A gather per input pixel over the forward's taps on `ojas_bilinear_bwd`,
    /// no atomics; an `f32` sum where the CPU's is `f64`, so a sum the CPU holds finite can
    /// overflow to a deferred `NonFinite` here.
    fn interpolate_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("interpolate_bilinear_backward")?;
        self.vision_bilinear_backward(input, grad_output, align_corners)
    }

    /// Torch's bilinear rule on `ojas_bilinear`: each thread forms its own
    /// taps from the host's f32 axis scales, so there are no axis tables to
    /// charge (the CPU charges its two tables to the budget) and no scratch.
    fn interpolate_bilinear_forward(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("interpolate_bilinear_forward")?;
        const OP: &str = "interpolate_bilinear_forward";
        let dims = interpolate_bilinear_forward_dims(input, out_size)?;
        let x = self.f32(OP, input)?;
        let geom = BilinearGeom {
            planes: u32_dim(OP, product(OP, &[dims.batch, dims.channels])?)?,
            h: u32_dim(OP, dims.height)?,
            w: u32_dim(OP, dims.width)?,
            oh: u32_dim(OP, dims.out_height)?,
            ow: u32_dim(OP, dims.out_width)?,
            scale_y: bilinear_scale(dims.height, dims.out_height, align_corners),
            scale_x: bilinear_scale(dims.width, dims.out_width, align_corners),
            align_corners,
        };
        u32_dim(OP, product(OP, &dims.out_shape())?)?;
        self.one(OP, &dims.out_shape(), 0, Cmd::Bilinear { x, geom })
    }

    /// GroupNorm as three passes over many threadgroups per `(image, group)`
    /// row (see `ojas_gn_sum`): f32 two-pass statistics, so values agree with
    /// the CPU's `f64` ones to f32 summation error, not bit for bit (the mean
    /// is corrected by its residual, so a row far from zero keeps its
    /// accuracy). The per-chunk partial sums (three arrays of `rows * chunks`)
    /// are charged as scratch. A mean or variance that overflows f32 is a
    /// deferred fault (a row sum, a square or the variance overflowing f32,
    /// checked before the variance is clamped) where the CPU's `f64` ones
    /// finish.
    fn group_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("group_norm_forward")?;
        const OP: &str = "group_norm_forward";
        let dims = group_norm_forward_dims(input, weight, bias, groups, eps)?;
        let (x, w, b) = (
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
        );
        let rows = product(OP, &[dims.batch, dims.groups])?;
        let per_group = dims.channels / dims.groups;
        let width = product(OP, &[per_group, dims.spatial])?;
        u32_dim(OP, product(OP, &[rows, width])?)?;
        // The kernels step a row's index by the threadgroup size in 32 bits.
        u32_dim(
            OP,
            width
                .checked_add(GROUP_NORM_THREADS)
                .ok_or_else(|| overflow(OP))?,
        )?;
        let (chunks, chunk_len) = group_norm_chunks(rows, width);
        let geom = GroupNormGeom {
            rows: u32_dim(OP, rows)?,
            width: u32_dim(OP, width)?,
            chunks: u32_dim(OP, chunks)?,
            chunk_len: u32_dim(OP, chunk_len)?,
            spatial: u32_dim(OP, dims.spatial)?,
            per_group: u32_dim(OP, per_group)?,
            groups: u32_dim(OP, dims.groups)?,
        };
        let scratch = product(OP, &[3, rows, chunks])?;
        self.one(
            OP,
            input.shape(),
            scratch,
            Cmd::GroupNorm { x, w, b, geom, eps },
        )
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
        self.refuse_non_exact("group_norm_backward")?;
        const OP: &str = "group_norm_backward";
        let dims = group_norm_backward_dims(input, weight, bias, grad_output, groups, eps)?;
        let (x, w, b, gy) = (
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
            self.f32(OP, grad_output)?,
        );
        let rows = product(OP, &[dims.batch, dims.groups])?;
        let per_group = dims.channels / dims.groups;
        let width = product(OP, &[per_group, dims.spatial])?;
        u32_dim(OP, product(OP, &[rows, width])?)?;
        u32_dim(
            OP,
            width
                .checked_add(GROUP_NORM_THREADS)
                .ok_or_else(|| overflow(OP))?,
        )?;
        let (chunks, chunk_len) = group_norm_chunks(rows, width);
        let geom = GroupNormGeom {
            rows: u32_dim(OP, rows)?,
            width: u32_dim(OP, width)?,
            chunks: u32_dim(OP, chunks)?,
            chunk_len: u32_dim(OP, chunk_len)?,
            spatial: u32_dim(OP, dims.spatial)?,
            per_group: u32_dim(OP, per_group)?,
            groups: u32_dim(OP, dims.groups)?,
        };
        let batch = u32_dim(OP, dims.batch)?;
        // Five partial arrays of `rows * chunks`: sum, dev, sq, gw, gwx.
        let scratch = product(OP, &[5, rows, chunks])?;
        let mut out = self
            .outputs(
                OP,
                &[input.shape(), weight.shape(), bias.shape()],
                scratch,
                Cmd::GroupNormBwd {
                    x,
                    w,
                    b,
                    gy,
                    geom,
                    batch,
                    eps,
                },
            )?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(input), Some(weight), Some(bias)) => Ok(AffineGrad {
                input,
                weight,
                bias,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("mse_loss_forward")?;
        const OP: &str = "mse_loss_forward";
        mse_loss_forward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let chunks = pred.num_elements()?.div_ceil(4096);
        let scratch = chunks
            .checked_add(1)
            .ok_or_else(|| metal_err(format!("{OP}: scratch size overflows")))?;
        self.one(
            OP,
            &[1],
            scratch,
            Cmd::GenMaxScaledLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_mse_loss_fwd_partial",
                loss_kind: 0,
                pred: p,
                target: t,
                extra: None,
            },
        )
    }

    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("mse_loss_backward")?;
        const OP: &str = "mse_loss_backward";
        mse_loss_backward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let scale = (2.0f64 / pred.num_elements()? as f64) as f32;
        self.one(
            OP,
            pred.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_mse_loss_bwd",
                inputs: vec![p, t],
                n_outputs: 1,
                scalars: vec![scale.to_bits()],
            },
        )
    }

    fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("l1_loss_forward")?;
        const OP: &str = "l1_loss_forward";
        l1_loss_forward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let chunks = pred.num_elements()?.div_ceil(4096);
        let scratch = chunks
            .checked_add(1)
            .ok_or_else(|| metal_err(format!("{OP}: scratch size overflows")))?;
        self.one(
            OP,
            &[1],
            scratch,
            Cmd::GenMaxScaledLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_l1_loss_fwd_partial",
                loss_kind: 1,
                pred: p,
                target: t,
                extra: None,
            },
        )
    }

    fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("l1_loss_backward")?;
        const OP: &str = "l1_loss_backward";
        l1_loss_backward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let inv_n = (1.0f64 / pred.num_elements()? as f64) as f32;
        self.one(
            OP,
            pred.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_l1_loss_bwd",
                inputs: vec![p, t],
                n_outputs: 1,
                scalars: vec![inv_n.to_bits()],
            },
        )
    }

    fn huber_loss_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("huber_loss_forward")?;
        const OP: &str = "huber_loss_forward";
        huber_loss_forward_dims(pred, target, delta)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let chunks = pred.num_elements()?.div_ceil(4096);
        let scratch = chunks
            .checked_add(1)
            .ok_or_else(|| metal_err(format!("{OP}: scratch size overflows")))?;
        self.one(
            OP,
            &[1],
            scratch,
            Cmd::GenMaxScaledLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_huber_loss_fwd_partial",
                loss_kind: 2,
                pred: p,
                target: t,
                extra: Some(delta),
            },
        )
    }

    fn huber_loss_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("huber_loss_backward")?;
        const OP: &str = "huber_loss_backward";
        huber_loss_backward_dims(pred, target, delta)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let inv_n = (1.0f64 / pred.num_elements()? as f64) as f32;
        self.one(
            OP,
            pred.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_huber_loss_bwd",
                inputs: vec![p, t],
                n_outputs: 1,
                scalars: vec![delta.to_bits(), inv_n.to_bits()],
            },
        )
    }

    fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_sigmoid_forward")?;
        const OP: &str = "log_sigmoid_forward";
        log_sigmoid_forward_dims(input)?;
        let x = self.f32(OP, input)?;
        self.one(OP, input.shape(), 0, Cmd::LogSigmoidFwd { input: x })
    }

    fn log_sigmoid_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("log_sigmoid_backward")?;
        const OP: &str = "log_sigmoid_backward";
        log_sigmoid_backward_dims(input, grad_output)?;
        let (x, g) = (self.f32(OP, input)?, self.f32(OP, grad_output)?);
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::LogSigmoidBwd {
                input: x,
                grad_output: g,
            },
        )
    }

    fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_loss_forward")?;
        const OP: &str = "bce_loss_forward";
        ojas_core::shapes::bce_loss_forward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let chunks = pred.num_elements()?.div_ceil(4096);
        self.one(
            OP,
            &[1],
            chunks,
            Cmd::GenLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_bce_loss_fwd_partial",
                pred: p,
                target: t,
                extra: None,
            },
        )
    }

    fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_loss_backward")?;
        const OP: &str = "bce_loss_backward";
        ojas_core::shapes::bce_loss_backward_dims(pred, target)?;
        let (p, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let inv_n = (1.0f64 / pred.num_elements()? as f64) as f32;
        self.one(
            OP,
            pred.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_bce_loss_bwd",
                inputs: vec![p, t],
                n_outputs: 1,
                scalars: vec![inv_n.to_bits()],
            },
        )
    }

    fn bce_loss_with_opts_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_loss_with_opts_forward")?;
        const OP: &str = "bce_loss_with_opts_forward";
        ojas_core::shapes::bce_loss_with_opts_forward_dims(pred, target, opts)?;
        let (x, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let pw = opts.pos_weight.map(|v| self.f32(OP, v)).transpose()?;
        let w = opts.weight.map(|v| self.f32(OP, v)).transpose()?;
        let m = opts.mask.map(|v| self.f32(OP, v)).transpose()?;
        let (mode, out_shape, scratch): (u32, &[usize], usize) = match opts.reduction {
            ojas_core::LossReduction::Mean => (0, &[1], pred.num_elements()?.div_ceil(4096) * 2),
            ojas_core::LossReduction::Sum => (1, &[1], pred.num_elements()?.div_ceil(4096) * 2),
            ojas_core::LossReduction::None => (2, pred.shape(), 0),
        };
        self.one(
            OP,
            out_shape,
            scratch,
            Cmd::GenBceOptsFwd {
                op: OP,
                from_logits: false,
                x,
                target: t,
                pos_weight: pw,
                weight: w,
                mask: m,
                mode,
            },
        )
    }

    fn bce_loss_with_opts_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_loss_with_opts_backward")?;
        const OP: &str = "bce_loss_with_opts_backward";
        ojas_core::shapes::bce_loss_with_opts_backward_dims(pred, target, grad_output, opts)?;
        let (x, t) = (self.f32(OP, pred)?, self.f32(OP, target)?);
        let pw = opts.pos_weight.map(|v| self.f32(OP, v)).transpose()?;
        let w = opts.weight.map(|v| self.f32(OP, v)).transpose()?;
        let m = opts.mask.map(|v| self.f32(OP, v)).transpose()?;
        let g = grad_output.map(|v| self.f32(OP, v)).transpose()?;
        let mode = match opts.reduction {
            ojas_core::LossReduction::Mean => 0u32,
            ojas_core::LossReduction::Sum => 1u32,
            ojas_core::LossReduction::None => 2u32,
        };
        let scratch = if mode == 0 && m.is_some() {
            pred.num_elements()?.div_ceil(4096) + 1
        } else {
            0
        };
        self.one(
            OP,
            pred.shape(),
            scratch,
            Cmd::GenBceOptsBwd {
                op: OP,
                from_logits: false,
                x,
                target: t,
                pos_weight: pw,
                weight: w,
                mask: m,
                grad_output: g,
                mode,
            },
        )
    }

    fn bce_with_logits_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_with_logits_forward")?;
        const OP: &str = "bce_with_logits_forward";
        ojas_core::shapes::bce_with_logits_forward_dims(logits, target)?;
        let (l, t) = (self.f32(OP, logits)?, self.f32(OP, target)?);
        let chunks = logits.num_elements()?.div_ceil(4096);
        self.one(
            OP,
            &[1],
            chunks,
            Cmd::GenLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_bce_with_logits_fwd_partial",
                pred: l,
                target: t,
                extra: None,
            },
        )
    }

    fn bce_with_logits_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_with_logits_backward")?;
        const OP: &str = "bce_with_logits_backward";
        ojas_core::shapes::bce_with_logits_backward_dims(logits, target)?;
        let (l, t) = (self.f32(OP, logits)?, self.f32(OP, target)?);
        let inv_n = (1.0f64 / logits.num_elements()? as f64) as f32;
        self.one(
            OP,
            logits.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_bce_with_logits_bwd",
                inputs: vec![l, t],
                n_outputs: 1,
                scalars: vec![inv_n.to_bits()],
            },
        )
    }

    fn bce_with_logits_with_opts_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_with_logits_with_opts_forward")?;
        const OP: &str = "bce_with_logits_with_opts_forward";
        ojas_core::shapes::bce_with_logits_with_opts_forward_dims(logits, target, opts)?;
        let (x, t) = (self.f32(OP, logits)?, self.f32(OP, target)?);
        let pw = opts.pos_weight.map(|v| self.f32(OP, v)).transpose()?;
        let w = opts.weight.map(|v| self.f32(OP, v)).transpose()?;
        let m = opts.mask.map(|v| self.f32(OP, v)).transpose()?;
        let (mode, out_shape, scratch): (u32, &[usize], usize) = match opts.reduction {
            ojas_core::LossReduction::Mean => (0, &[1], logits.num_elements()?.div_ceil(4096) * 2),
            ojas_core::LossReduction::Sum => (1, &[1], logits.num_elements()?.div_ceil(4096) * 2),
            ojas_core::LossReduction::None => (2, logits.shape(), 0),
        };
        self.one(
            OP,
            out_shape,
            scratch,
            Cmd::GenBceOptsFwd {
                op: OP,
                from_logits: true,
                x,
                target: t,
                pos_weight: pw,
                weight: w,
                mask: m,
                mode,
            },
        )
    }

    fn bce_with_logits_with_opts_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: ojas_core::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("bce_with_logits_with_opts_backward")?;
        const OP: &str = "bce_with_logits_with_opts_backward";
        ojas_core::shapes::bce_with_logits_with_opts_backward_dims(
            logits,
            target,
            grad_output,
            opts,
        )?;
        let (x, t) = (self.f32(OP, logits)?, self.f32(OP, target)?);
        let pw = opts.pos_weight.map(|v| self.f32(OP, v)).transpose()?;
        let w = opts.weight.map(|v| self.f32(OP, v)).transpose()?;
        let m = opts.mask.map(|v| self.f32(OP, v)).transpose()?;
        let g = grad_output.map(|v| self.f32(OP, v)).transpose()?;
        let mode = match opts.reduction {
            ojas_core::LossReduction::Mean => 0u32,
            ojas_core::LossReduction::Sum => 1u32,
            ojas_core::LossReduction::None => 2u32,
        };
        let scratch = if mode == 0 && m.is_some() {
            logits.num_elements()?.div_ceil(4096) + 1
        } else {
            0
        };
        self.one(
            OP,
            logits.shape(),
            scratch,
            Cmd::GenBceOptsBwd {
                op: OP,
                from_logits: true,
                x,
                target: t,
                pos_weight: pw,
                weight: w,
                mask: m,
                grad_output: g,
                mode,
            },
        )
    }

    fn kl_div_forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("kl_div_forward")?;
        const OP: &str = "kl_div_forward";
        ojas_core::shapes::kl_div_forward_dims(log_probs, targets)?;
        let (lp, t) = (self.f32(OP, log_probs)?, self.f32(OP, targets)?);
        let chunks = log_probs.num_elements()?.div_ceil(4096);
        self.one(
            OP,
            &[1],
            chunks,
            Cmd::GenLossReduce {
                op: OP,
                partial_kernel: "ojas_gen_kl_div_fwd_partial",
                pred: lp,
                target: t,
                extra: None,
            },
        )
    }

    fn kl_div_backward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("kl_div_backward")?;
        const OP: &str = "kl_div_backward";
        ojas_core::shapes::kl_div_backward_dims(log_probs, targets)?;
        let (lp, t) = (self.f32(OP, log_probs)?, self.f32(OP, targets)?);
        let inv_n = (1.0f64 / log_probs.num_elements()? as f64) as f32;
        self.one(
            OP,
            log_probs.shape(),
            0,
            Cmd::GenPointwise {
                op: OP,
                kernel: "ojas_gen_kl_div_bwd",
                inputs: vec![lp, t],
                n_outputs: 1,
                scalars: vec![inv_n.to_bits()],
            },
        )
    }

    fn nll_loss_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("nll_loss_forward")?;
        const OP: &str = "nll_loss_forward";
        let dims = ojas_core::shapes::nll_loss_forward_dims(log_probs, targets)?;
        let lp = self.f32(OP, log_probs)?;
        self.arg(OP, targets, DType::U32)?;
        let (rows, vocab) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.vocab)?);
        let (ta, valid) = self.ids(OP, targets, vocab, ignore_index)?;
        if valid == 0 {
            return Err(OjasError::NonFinite { op: OP });
        }
        let chunks = (rows as usize).div_ceil(4096);
        self.one(
            OP,
            &[1],
            chunks,
            Cmd::GenNllFwd {
                op: OP,
                log_probs: lp,
                targets: ta,
                rows,
                cols: vocab,
                ignore: ignore_index,
                valid,
            },
        )
    }

    fn nll_loss_backward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("nll_loss_backward")?;
        const OP: &str = "nll_loss_backward";
        let dims = ojas_core::shapes::nll_loss_backward_dims(log_probs, targets)?;
        let lp = self.f32(OP, log_probs)?;
        self.arg(OP, targets, DType::U32)?;
        let (rows, vocab) = (u32_dim(OP, dims.rows)?, u32_dim(OP, dims.vocab)?);
        let (ta, valid) = self.ids(OP, targets, vocab, ignore_index)?;
        if valid == 0 {
            return Err(OjasError::NonFinite { op: OP });
        }
        let scale = (-1.0f64 / f64::from(valid)) as f32;
        self.one(
            OP,
            log_probs.shape(),
            0,
            Cmd::GenNllBwd {
                op: OP,
                log_probs: lp,
                targets: ta,
                rows,
                cols: vocab,
                ignore: ignore_index,
                scale,
            },
        )
    }

    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("gdn_log_decay_forward")?;
        const OP: &str = "gdn_log_decay_forward";
        let dims = gdn_log_decay_forward_dims(a, a_log, dt_bias)?;
        let heads = u32_dim(OP, dims.heads)?;
        let cmd = Cmd::GdnDecay {
            a: self.f32(OP, a)?,
            a_log: self.f32(OP, a_log)?,
            dt_bias: self.f32(OP, dt_bias)?,
            heads,
        };
        self.one(OP, a.shape(), 0, cmd)
    }

    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        self.refuse_non_exact("gdn_log_decay_backward")?;
        const OP: &str = "gdn_log_decay_backward";
        let dims = gdn_log_decay_backward_dims(a, a_log, dt_bias, grad_output)?;
        let heads = u32_dim(OP, dims.heads)?;
        let cmd = Cmd::GdnDecayBwd {
            a: self.f32(OP, a)?,
            a_log: self.f32(OP, a_log)?,
            dt_bias: self.f32(OP, dt_bias)?,
            gy: self.f32(OP, grad_output)?,
            heads,
        };
        let shapes = [a.shape(), a_log.shape(), dt_bias.shape()];
        let mut out = self.outputs(OP, &shapes, 0, cmd)?.into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(input), Some(a_log), Some(dt_bias)) => Ok(GdnDecayGrad {
                input,
                a_log,
                dt_bias,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("value_residual_blend_forward")?;
        const OP: &str = "value_residual_blend_forward";
        value_residual_blend_forward_dims(value, value0, lambda)?;
        let (v, v0, lam) = (
            self.f32(OP, value)?,
            self.f32(OP, value0)?,
            self.f32(OP, lambda)?,
        );
        self.one(OP, value.shape(), 0, Cmd::Vres { v, v0, lam })
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        self.refuse_non_exact("value_residual_blend_backward")?;
        const OP: &str = "value_residual_blend_backward";
        value_residual_blend_backward_dims(value, value0, lambda, grad_output)?;
        let (v, v0, lam) = (
            self.f32(OP, value)?,
            self.f32(OP, value0)?,
            self.f32(OP, lambda)?,
        );
        let gy = self.f32(OP, grad_output)?;
        let mut out = self
            .outputs(
                OP,
                &[value.shape(), value0.shape(), lambda.shape()],
                v.n + 2048,
                Cmd::VresBwd { v, v0, lam, gy },
            )?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(value), Some(value0), Some(lambda)) => Ok(ValueResidualGrad {
                value,
                value0,
                lambda,
            }),
            _ => Err(metal_err(format!("{OP}: missing outputs"))),
        }
    }

    /// tessl's `bert::layer_norm`, which needs `eps > 0` (the CPU also takes
    /// 0 for a row with variance).
    fn layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("layer_norm_forward")?;
        const OP: &str = "layer_norm_forward";
        let dims = layer_norm_forward_dims(input, weight, bias, eps)?;
        if eps <= 0.0 {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("tessl's LayerNorm needs eps > 0, got {eps}"),
            });
        }
        let (x, w, b) = (
            self.f32(OP, input)?,
            self.f32(OP, weight)?,
            self.f32(OP, bias)?,
        );
        let (rows, dim) = gated_rms_geom(OP, &dims)?;
        let copies = copied_elems(OP, ReadAs::Whole, &[x, w, b])?;
        let cmd = Cmd::LayerNorm {
            x,
            w,
            b,
            rows,
            dim,
            eps,
        };
        self.one(OP, input.shape(), copies, cmd)
    }

    /// Permute to channels-last, [`Self::layer_norm_forward`], and back; a
    /// rank-2 `[N, C]` input is already channels-last.
    fn channel_layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("channel_layer_norm_forward")?;
        let dims = channel_layer_norm_forward_dims(input, weight, bias, eps)?;
        let rank = input.shape().len();
        if dims.spatial == 1 {
            let flat = input.reshape(&[dims.batch, dims.channels])?;
            let out = self.layer_norm_forward(&flat, weight, bias, eps)?;
            return out.reshape(input.shape());
        }
        let mut to_last = vec![0usize];
        to_last.extend(2..rank);
        to_last.push(1);
        let mut back = vec![0usize; rank];
        for (out_axis, &in_axis) in to_last.iter().enumerate() {
            back[in_axis] = out_axis;
        }
        let moved = self.permute(input, &to_last)?;
        let normed = self.layer_norm_forward(&moved, weight, bias, eps)?;
        self.permute(&normed, &back)
    }

    /// Double-single sums in a fixed order (`kernels/encoder_bwd.metal`,
    /// `backend/enc_bwd_host.rs` for the bound against the CPU's `f64` ones).
    fn layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<ojas_core::AffineGrad, OjasError> {
        self.refuse_non_exact("layer_norm_backward")?;
        self.enc_layer_norm_backward(input, weight, bias, grad_output, eps)
    }

    /// One thread per position over its strided channels, or the row path
    /// for a `[N, C]` input.
    fn channel_layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<ojas_core::AffineGrad, OjasError> {
        self.refuse_non_exact("channel_layer_norm_backward")?;
        self.enc_channel_layer_norm_backward(input, weight, bias, grad_output, eps)
    }

    /// Fused `x @ W^T + bias` for a `[out]` bias: on
    /// `matmul2d_tensorops_nt_bf16_f32_bias` when running on TensorOps under
    /// Bf16 lane, on `ojas_gemm_bf16_accum` when running with bf16
    /// accumulation, and on the exact-f32 GEMM plus an in-place bias pass
    /// (`ojas_bias_rows`, bit for bit the composed ops) under the f32 lane.
    /// Any other bias shape runs `linear_forward` then
    /// `broadcast_add_forward`.
    fn linear_bias_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_bias_forward";
        let dims = linear_bias_forward_dims(input, weight, bias)?;
        gemm_operands_fit(OP, dims.rows, dims.in_features, dims.out_features)?;
        let lane = self.lane_of(input, weight);
        if (lane != Lane::Bf16 || self.link.has_tensorops()) && bias.shape() == [dims.out_features]
        {
            let (input, weight) = (self.widened(input)?, self.widened(weight)?);
            let x = self.f32(OP, &input)?;
            let w = self.f32(OP, &weight)?;
            let b = self.f32(OP, bias)?;
            u32_dim(OP, product(OP, &dims.out_shape)?)?;
            let scratch = plus(
                OP,
                copied_elems(OP, ReadAs::Matrix, &[x, w, b])?,
                lane_copies(OP, lane, x.n, w.n)?,
            )?;
            return self.one(
                OP,
                &dims.out_shape,
                scratch,
                Cmd::LinearBias {
                    x,
                    w,
                    bias: b,
                    rows: dims.rows,
                    kin: dims.in_features,
                    nout: dims.out_features,
                    lane,
                },
            );
        }
        let product = self.linear_forward(input, weight)?;
        self.broadcast_add_forward(&product, bias)
    }

    /// [`Self::linear_backward`]'s two gradients and the output gradient's
    /// column sums for the bias.
    fn linear_bias_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ojas_core::AffineGrad, OjasError> {
        self.refuse_non_exact("linear_bias_backward")?;
        self.enc_linear_bias_backward(input, weight, bias, grad_output)
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        ce(self, OP, logits, targets, ignore_index, false)
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_backward";
        ce(self, OP, logits, targets, ignore_index, true)
    }

    /// One command: tessl GEMMs make each `[rows, cols]` logits tile, and
    /// this crate's kernels turn tiles into the loss and gradients (see
    /// `Worker::linear_ce`). The budget is charged for the outputs and for
    /// `LceGeom::scratch`, whose only logits buffer is one tile, so a call
    /// runs under a budget far below `N * V * 4` bytes. A `Bf16` weight stays
    /// at 2 bytes: each `[cols, d]` tile is widened on the device into the
    /// one staged tile that scratch charges, never the whole table.
    ///
    /// An out-of-range target is [`OjasError::OutOfRange`] and an
    /// all-ignored batch [`OjasError::NonFinite`] at the call, from the
    /// host's copy of the targets. A non-finite input, logit, gradient or
    /// loss is found on the device and reported at the next sync point.
    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        self.refuse_non_exact("linear_cross_entropy_mean")?;
        const OP: &str = "linear_cross_entropy_mean";
        let dims = linear_ce_dims(input, weight, targets, chunk)?;
        let (rt, ct) = LceGeom::tiles(OP, dims.rows, dims.model_dim, dims.vocab, chunk)?;
        let x = self.f32(OP, input)?;
        let w_half = weight.dtype() == DType::Bf16;
        let w = self.arg(OP, weight, weight.dtype())?;
        let (t, valid) = self.ids(OP, targets, u32_dim(OP, dims.vocab)?, ignore_index)?;
        if valid == 0 {
            return Err(OjasError::NonFinite { op: OP });
        }
        let geom = LceGeom::new(
            dims.rows,
            dims.model_dim,
            dims.vocab,
            rt,
            ct,
            x.off,
            w.off,
            grads,
            w_half,
        );
        let scratch = geom.scratch().ok_or_else(|| overflow(OP))?;
        let cmd = Cmd::LinearCe {
            x,
            w,
            t,
            geom,
            ignore: ignore_index,
            valid,
        };
        // The device returns the loss, then the input's gradient and the
        // weight's, each only when asked for (`Worker::linear_ce`).
        let mut shapes: Vec<&[usize]> = vec![&[]];
        if grads.input {
            shapes.push(input.shape());
        }
        if grads.weight {
            shapes.push(weight.shape());
        }
        let mut out = self.outputs(OP, &shapes, scratch, cmd)?.into_iter();
        let missing = || metal_err(format!("{OP}: missing outputs"));
        let loss = out.next().ok_or_else(missing)?;
        let grad_input = grads
            .input
            .then(|| out.next().ok_or_else(missing))
            .transpose()?;
        let grad_weight = grads
            .weight
            .then(|| out.next().ok_or_else(missing))
            .transpose()?;
        Ok(LinearCe {
            loss,
            grad_input,
            grad_weight,
        })
    }

    /// Validated by [`cached_attention_dims`] and the Metal head-dim limit
    /// before anything reaches the device. A NaN or infinity in `q`, or in
    /// either cache at a position some query reads (below `kv_len`, inside
    /// its window), is [`OjasError::NonFinite`] at the next sync point;
    /// other slots are not read.
    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("cached_attention_forward")?;
        const OP: &str = "cached_attention_forward";
        let dims = cached_attention_dims(q, k_cache, v_cache, kv_len, window)?;
        let kv_dtype = KvDtype::from_dtype(OP, k_cache.dtype())?;
        let d = u32_dim(OP, dims.head_dim)?;
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, d)?;
        let (qa, ka, va) = (
            self.f32(OP, q)?,
            self.arg(OP, k_cache, k_cache.dtype())?,
            self.arg(OP, v_cache, v_cache.dtype())?,
        );
        u32_dim(OP, product(OP, &[dims.new, dims.heads])?)?;
        let (tq, kv_len) = (u32_dim(OP, dims.new)?, u32_dim(OP, kv_len)?);
        let window = match dims.window {
            Some(w) => u32_dim(OP, w)?,
            None => 0,
        };
        // A decode the device splits writes per-split partials for the merge.
        let span = kv_len - cached_attn_origin(tq, kv_len, window);
        let rows = product(OP, &[dims.batch, dims.new, dims.heads])?;
        let part =
            cached_attn_part(rows, span as usize, dims.head_dim).ok_or_else(|| overflow(OP))?;
        self.one(
            OP,
            q.shape(),
            part,
            Cmd::CachedAttn {
                q: qa,
                k: ka,
                v: va,
                kv_dtype,
                batch: u32_dim(OP, dims.batch)?,
                tq,
                heads: u32_dim(OP, dims.heads)?,
                kv_heads: u32_dim(OP, dims.kv_heads)?,
                d,
                cap: u32_dim(OP, dims.capacity)?,
                kv_len,
                window,
            },
        )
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
        self.refuse_non_exact("cached_attention_masked_forward")?;
        const OP: &str = "cached_attention_masked_forward";
        let (dims, _mask_dims) =
            cached_attention_masked_dims(q, k_cache, v_cache, kv_len, window, mask)?;
        let Some(mask) = mask else {
            return self.cached_attention_forward(q, k_cache, v_cache, kv_len, window);
        };
        if k_cache.dtype() != DType::F32 {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "Metal cached_attention_masked_forward requires F32 KV cache, got {:?}",
                    k_cache.dtype()
                ),
            });
        }
        if kv_len > dims.capacity {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "Metal cached_attention_masked_forward requires kv_len ({kv_len}) <= capacity ({})",
                    dims.capacity
                ),
            });
        }
        let k_slice = self.slice(k_cache, 1, 0, kv_len)?;
        let v_slice = self.slice(v_cache, 1, 0, kv_len)?;
        let qp = self.permute(q, &[0, 2, 1, 3])?;
        let kp = self.permute(&k_slice, &[0, 2, 1, 3])?;
        let vp = self.permute(&v_slice, &[0, 2, 1, 3])?;
        let out_p = self.attention_forward(
            &qp,
            &kp,
            &vp,
            AttentionOpts {
                causal: true,
                window,
                mask: Some(mask),
                ..AttentionOpts::default()
            },
        )?;
        self.permute(&out_p, &[0, 2, 1, 3])
    }

    /// Validated by [`kv_cache_write_dims`] (so `Tn > Tcap` is refused
    /// before any dispatch), then written in place, position `at + t` in
    /// slot `(at + t) % Tcap`. A shared `cache` is
    /// [`OjasError::Shape`]; a non-finite `src` writes nothing and is
    /// [`OjasError::NonFinite`] at the next sync point.
    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        self.refuse_non_exact("kv_cache_write")?;
        const OP: &str = "kv_cache_write";
        let dims = kv_cache_write_dims(cache, src, at)?;
        let cache_dtype = KvDtype::from_dtype(OP, cache.dtype())?;
        let src_dtype = KvDtype::from_dtype(OP, src.dtype())?;
        let (c, s) = (
            self.arg(OP, cache, cache.dtype())?,
            self.arg(OP, src, src.dtype())?,
        );
        self.unique(OP, cache)?;
        match self.link.call(Cmd::KvWrite {
            cache: c,
            src: s,
            cache_dtype,
            src_dtype,
            batch: u32_dim(OP, dims.batch)?,
            tn: u32_dim(OP, dims.new)?,
            cap: u32_dim(OP, dims.capacity)?,
            row: u32_dim(OP, product(OP, &[dims.kv_heads, dims.head_dim])?)?,
            at: u32_dim(OP, at % dims.capacity)?,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    /// Dequantised on the device by tessl's `dequant_affine_{q4,q8}_bf16`, into a new `Bf16`
    /// `[rows, cols]` tensor. Order: [`ojas_core::shapes::dequant_affine_bf16_dims`] (shape first), then each
    /// operand's placement, device, dtype and contiguity, then the offset refusal below, then the
    /// output is charged, then one device command. A non-finite result is not seen here: the
    /// kernel raises a fault word that the next sync point reports as
    /// [`OjasError::NonFinite`] named `dequant_affine_bf16` (`docs/metal-deferred-faults.md`).
    ///
    /// An operand window at a non-zero byte offset (a `narrow`ed view) is
    /// [`OjasError::Unsupported`]: tessl binds the three operands at offset 0, and the only
    /// device copy here (`gpu_copy`) is a float kernel, which would carry `U32` code words
    /// through an f32 path that a flushing GPU can zero. An uploaded tensor has offset 0, so the
    /// loader's parts, uploaded once each, qualify.
    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("dequant_affine_bf16")?;
        const OP: &str = "dequant_affine_bf16";
        let dims = ojas_core::shapes::dequant_affine_bf16_dims(packed, scales, biases, spec)?;
        let operands = [
            ("packed", self.arg(OP, packed, DType::U32)?),
            ("scales", self.arg(OP, scales, DType::Bf16)?),
            ("biases", self.arg(OP, biases, DType::Bf16)?),
        ];
        for (name, a) in operands {
            if a.off != 0 {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "tessl binds dequant operands at offset 0; {name} window at byte {}",
                        a.off
                    ),
                });
            }
        }
        let [(_, packed), (_, scales), (_, biases)] = operands;
        let elems = product(OP, &[dims.rows, dims.cols])?;
        if elems > u32::MAX as usize {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("{elems} output elements exceed the kernels' 32-bit indexing"),
            });
        }
        let rows = u32_dim(OP, dims.rows)?;
        let cols = u32_dim(OP, dims.cols)?;
        let group_size = u32_dim(OP, spec.group_size())?;
        let bytes = elems.checked_mul(2).ok_or_else(|| overflow(OP))?;
        let reservation = self.budget.try_reserve(bytes as u64)?;
        let nb = match self.link.call(Cmd::DequantAffine {
            packed,
            scales,
            biases,
            bits: spec.bits(),
            group_size,
            rows,
            cols,
        })? {
            Reply::Bufs(mut v) if v.len() == 1 => v.remove(0),
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids: None,
        });
        Tensor::from_device_reserved(buf, &[dims.rows, dims.cols], DType::Bf16, reservation)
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
        self.refuse_non_exact("linear_quant_forward")?;
        const OP: &str = "linear_quant_forward";
        let dims = ojas_core::shapes::linear_quant_forward_dims(
            input, packed, scales, biases, scheme, rows, cols,
        )?;
        match scheme {
            ojas_core::QuantScheme::Affine(spec)
                if spec.group_size() == ojas_core::AFFINE_GROUP_SIZE =>
            {
                let s = scales.ok_or_else(|| OjasError::Shape {
                    op: OP,
                    detail: "Affine scheme requires scales".to_string(),
                })?;
                let b = biases.ok_or_else(|| OjasError::Shape {
                    op: OP,
                    detail: "Affine scheme requires biases".to_string(),
                })?;
                self.linear_q_forward(input, packed, s, b, spec)
            }
            _ => {
                let (scheme_tag, bits, group_size, sa, ba) = match scheme {
                    ojas_core::QuantScheme::Affine(spec) => {
                        let s = scales.ok_or_else(|| OjasError::Shape {
                            op: OP,
                            detail: "Affine scheme requires scales".to_string(),
                        })?;
                        let b = biases.ok_or_else(|| OjasError::Shape {
                            op: OP,
                            detail: "Affine scheme requires biases".to_string(),
                        })?;
                        let sa = self.arg(OP, s, DType::Bf16)?;
                        let ba = self.arg(OP, b, DType::Bf16)?;
                        (
                            0u32,
                            spec.bits().bits(),
                            u32_dim(OP, spec.group_size())?,
                            Some(sa),
                            Some(ba),
                        )
                    }
                    ojas_core::QuantScheme::GgufQ4K => (1u32, 4u32, 256u32, None, None),
                    ojas_core::QuantScheme::GgufQ6K => (2u32, 6u32, 256u32, None, None),
                    ojas_core::QuantScheme::Int8PerChannel => {
                        let s = scales.ok_or_else(|| OjasError::Shape {
                            op: OP,
                            detail: "Int8PerChannel scheme requires scales".to_string(),
                        })?;
                        let sa = self.arg(OP, s, DType::F32)?;
                        (3u32, 8u32, 0u32, Some(sa), None)
                    }
                };
                let pa = self.arg(OP, packed, DType::U32)?;
                for (name, arg) in [("packed", Some(pa)), ("scales", sa), ("biases", ba)] {
                    if let Some(a) = arg {
                        if a.off != 0 {
                            return Err(OjasError::Unsupported {
                                op: OP,
                                detail: format!(
                                    "{OP} binds quantised operands at offset 0; {name} window at byte {}",
                                    a.off
                                ),
                            });
                        }
                    }
                }
                let input = self.widened(input)?;
                let x = self.f32(OP, &input)?;
                let rows_u32 = u32_dim(OP, dims.linear.rows)?;
                let kin_u32 = u32_dim(OP, dims.cols)?;
                let nout_u32 = u32_dim(OP, dims.rows)?;
                u32_dim(OP, product(OP, &dims.linear.out_shape)?)?;
                self.one(
                    OP,
                    &dims.linear.out_shape,
                    0,
                    Cmd::LinearQuantForward {
                        x,
                        packed: pa,
                        scales: sa,
                        biases: ba,
                        scheme: scheme_tag,
                        bits,
                        group_size,
                        rows: rows_u32,
                        kin: kin_u32,
                        nout: nout_u32,
                    },
                )
            }
        }
    }

    fn paged_kv_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
        block_size: usize,
        page_dtype: ojas_core::KvPageDType,
    ) -> Result<(), OjasError> {
        self.refuse_non_exact("paged_kv_write")?;
        const OP: &str = "paged_kv_write";
        let dims = ojas_core::shapes::paged_kv_write_dims(
            cache_pool,
            src,
            slot_mapping,
            block_size,
            page_dtype,
        )?;
        match page_dtype {
            ojas_core::KvPageDType::F32 | ojas_core::KvPageDType::Bf16 => {
                self.paged_kv_cache_write(cache_pool, src, slot_mapping)
            }
            ojas_core::KvPageDType::Q8 => {
                let pa = self.arg(OP, cache_pool, DType::U32)?;
                let sa = self.arg(OP, src, DType::F32)?;
                let sma = self.arg(OP, slot_mapping, DType::U32)?;
                self.unique(OP, cache_pool)?;
                let total_slots = product(OP, &[dims.num_blocks, dims.block_size])?;
                let mut _masked_slot_tensor: Option<Tensor> = None;
                let mut effective_sma = sma;
                let mut check_slots = true;
                if let Ok(slots) = self.host_ids(OP, slot_mapping, sma) {
                    if let Some(masked) = ojas_core::resolve_paged_kv_slots(OP, slots, total_slots)?
                    {
                        let host_masked = Tensor::from_u32(&masked, &[masked.len()], &self.budget)?;
                        let uploaded = self.upload(&host_masked)?;
                        effective_sma = self.arg(OP, &uploaded, DType::U32)?;
                        _masked_slot_tensor = Some(uploaded);
                        check_slots = false;
                    }
                }
                let pool_last = u32_dim(OP, page_dtype.last_dim(dims.head_dim))?;
                match self.link.call(Cmd::PagedKvWriteQ8 {
                    pool: pa,
                    src: sa,
                    slot_mapping: effective_sma,
                    num_tokens: u32_dim(OP, dims.num_tokens)?,
                    kv_heads: u32_dim(OP, dims.kv_heads)?,
                    head_dim: u32_dim(OP, dims.head_dim)?,
                    pool_last,
                    total_slots: u32_dim(OP, total_slots)?,
                    check_slots,
                })? {
                    Reply::Done => Ok(()),
                    other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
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
        self.refuse_non_exact("paged_kv_attention_forward")?;
        const OP: &str = "paged_kv_attention_forward";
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
        let d = u32_dim(OP, dims.head_dim)?;
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, d)?;
        let qa = self.f32(OP, q)?;
        let bta = self.arg(OP, block_tables, DType::U32)?;
        let sla = self.arg(OP, seq_lens, DType::U32)?;
        let max_ctx = product(OP, &[dims.max_blocks_per_seq, dims.block_size])?;

        let mut max_span = match dims.window {
            Some(w) => max_ctx.min(w),
            None => max_ctx,
        };
        if let (Ok(bt), Ok(sl)) = (
            self.host_ids(OP, block_tables, bta),
            self.host_ids(OP, seq_lens, sla),
        ) {
            let mut observed_span = 1usize;
            for b in 0..dims.batch {
                let ctx_len = sl[b] as usize;
                if ctx_len < dims.tq || ctx_len > max_ctx {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("invalid seq_len {ctx_len} for batch {b}"),
                    });
                }
                let span_b = match dims.window {
                    Some(w) => ctx_len.min(w),
                    None => ctx_len,
                };
                observed_span = observed_span.max(span_b);
                let first_q_pos = ctx_len - dims.tq;
                let lo = match dims.window {
                    Some(w) if first_q_pos + 1 > w => first_q_pos + 1 - w,
                    _ => 0,
                };
                let first_blk = lo / dims.block_size;
                let last_blk = (ctx_len - 1) / dims.block_size;
                for lb in first_blk..=last_blk {
                    let blk = bt[b * dims.max_blocks_per_seq + lb] as usize;
                    if blk >= dims.num_blocks {
                        return Err(OjasError::OutOfRange {
                            op: OP,
                            detail: format!("block {blk} >= {}", dims.num_blocks),
                        });
                    }
                }
            }
            max_span = observed_span;
        }

        let window_u32 = match dims.window {
            Some(w) => u32_dim(OP, w)?,
            None => 0,
        };

        match page_dtype {
            ojas_core::KvPageDType::F32 | ojas_core::KvPageDType::Bf16 => {
                let kv_dtype = KvDtype::from_dtype(OP, k_pool.dtype())?;
                let ka = self.arg(OP, k_pool, k_pool.dtype())?;
                let va = self.arg(OP, v_pool, v_pool.dtype())?;
                let total_q = product(OP, &[dims.batch, dims.tq])?;
                let mut qo_vec = Vec::with_capacity(dims.batch + 1);
                for b in 0..=dims.batch {
                    qo_vec.push(u32_dim(OP, b * dims.tq)?);
                }
                let host_qo = Tensor::from_u32(&qo_vec, &[qo_vec.len()], &self.budget)?;
                let dev_qo = self.upload(&host_qo)?;
                let qoa = self.arg(OP, &dev_qo, DType::U32)?;
                let rows = product(OP, &[total_q, dims.heads])?;
                u32_dim(OP, rows)?;
                let splits = cached_attn_splits(rows, max_span);
                let part = if splits > 1 {
                    cached_attention_partial_elems(rows, splits, dims.head_dim)
                        .ok_or_else(|| overflow(OP))?
                } else {
                    0
                };
                self.one(
                    OP,
                    q.shape(),
                    part,
                    Cmd::PagedAttn {
                        q: qa,
                        k_pool: ka,
                        v_pool: va,
                        block_tables: bta,
                        context_lens: sla,
                        query_offsets: qoa,
                        kv_dtype,
                        total_q: u32_dim(OP, total_q)?,
                        num_seqs: u32_dim(OP, dims.batch)?,
                        max_blocks_per_seq: u32_dim(OP, dims.max_blocks_per_seq)?,
                        num_blocks: u32_dim(OP, dims.num_blocks)?,
                        block_size: u32_dim(OP, dims.block_size)?,
                        heads: u32_dim(OP, dims.heads)?,
                        kv_heads: u32_dim(OP, dims.kv_heads)?,
                        d,
                        window: window_u32,
                        splits: u32_dim(OP, splits)?,
                    },
                )
            }
            ojas_core::KvPageDType::Q8 => {
                let ka = self.arg(OP, k_pool, DType::U32)?;
                let va = self.arg(OP, v_pool, DType::U32)?;
                let pool_last = u32_dim(OP, page_dtype.last_dim(dims.head_dim))?;
                let total_rows = product(OP, &[dims.batch, dims.tq, dims.heads])?;
                u32_dim(OP, total_rows)?;
                self.one(
                    OP,
                    q.shape(),
                    0,
                    Cmd::PagedKvAttnQ8 {
                        q: qa,
                        k_pool: ka,
                        v_pool: va,
                        block_tables: bta,
                        seq_lens: sla,
                        batch: u32_dim(OP, dims.batch)?,
                        tq: u32_dim(OP, dims.tq)?,
                        heads: u32_dim(OP, dims.heads)?,
                        kv_heads: u32_dim(OP, dims.kv_heads)?,
                        head_dim: d,
                        block_size: u32_dim(OP, dims.block_size)?,
                        max_blocks: u32_dim(OP, dims.max_blocks_per_seq)?,
                        num_blocks: u32_dim(OP, dims.num_blocks)?,
                        pool_last,
                        window: window_u32,
                    },
                )
            }
        }
    }

    fn paged_kv_copy_blocks(
        &self,
        cache_pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.refuse_non_exact("paged_kv_copy_blocks")?;
        const OP: &str = "paged_kv_copy_blocks";
        let dims = ojas_core::shapes::paged_kv_copy_blocks_dims(cache_pool, block_mapping)?;
        let pool_dtype = KvDtype::from_dtype(OP, cache_pool.dtype())?;
        let pa = self.arg(OP, cache_pool, cache_pool.dtype())?;
        let bma = self.arg(OP, block_mapping, DType::U32)?;
        self.unique(OP, cache_pool)?;
        let mut check_blocks = true;
        if let Ok(bm) = self.host_ids(OP, block_mapping, bma) {
            for p in 0..dims.num_pairs {
                let src_blk = bm[p * 2] as usize;
                let dst_blk = bm[p * 2 + 1] as usize;
                if src_blk >= dims.num_blocks || dst_blk >= dims.num_blocks {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "block_mapping pair {p}: ({src_blk}, {dst_blk}) >= num_blocks {}",
                            dims.num_blocks
                        ),
                    });
                }
            }
            check_blocks = false;
        }
        let block_elems = product(OP, &[dims.block_size, dims.kv_heads, dims.head_dim])?;
        let total = product(OP, &[dims.num_pairs, block_elems])?;
        u32_dim(OP, total)?;
        match self.link.call(Cmd::PagedKvCopyBlocks {
            pool: pa,
            block_mapping: bma,
            pool_dtype,
            num_pairs: u32_dim(OP, dims.num_pairs)?,
            block_elems: u32_dim(OP, block_elems)?,
            num_blocks: u32_dim(OP, dims.num_blocks)?,
            check_blocks,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    fn dequant_fp8_bf16(
        &self,
        data: &Tensor,
        scales: &Tensor,
        spec: ojas_core::Fp8Spec,
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("dequant_fp8_bf16")?;
        const OP: &str = "dequant_fp8_bf16";
        let dims = ojas_core::shapes::dequant_fp8_bf16_dims(data, scales, spec)?;
        let data = self.arg(OP, data, DType::Fp8E4M3)?;
        let scales = self.arg(OP, scales, DType::Bf16)?;
        let elems = product(OP, &[dims.rows, dims.cols])?;
        if elems > u32::MAX as usize {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!("{elems} output elements exceed the kernels' 32-bit indexing"),
            });
        }
        let rows = u32_dim(OP, dims.rows)?;
        let cols = u32_dim(OP, dims.cols)?;
        let group_size = u32_dim(OP, spec.group_size())?;
        let bytes = elems.checked_mul(2).ok_or_else(|| overflow(OP))?;
        let reservation = self.budget.try_reserve(bytes as u64)?;
        let nb = match self.link.call(Cmd::DequantFp8 {
            data,
            scales,
            group_size,
            rows,
            cols,
        })? {
            Reply::Bufs(mut v) if v.len() == 1 => v.remove(0),
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id: nb.id,
            len: nb.bytes,
            link: Arc::clone(&self.link),
            ids: None,
        });
        Tensor::from_device_reserved(buf, &[dims.rows, dims.cols], DType::Bf16, reservation)
    }

    fn paged_kv_cache_write(
        &self,
        pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.refuse_non_exact("paged_kv_cache_write")?;
        const OP: &str = "paged_kv_cache_write";
        let dims = ojas_core::shapes::paged_kv_cache_write_dims(pool, src, slot_mapping)?;
        let pool_dtype = KvDtype::from_dtype(OP, pool.dtype())?;
        let src_dtype = KvDtype::from_dtype(OP, src.dtype())?;
        let pa = self.arg(OP, pool, pool.dtype())?;
        let sa = self.arg(OP, src, src.dtype())?;
        let sma = self.arg(OP, slot_mapping, DType::U32)?;
        self.unique(OP, pool)?;
        let total_slots = product(OP, &[dims.num_blocks, dims.block_size])?;
        let mut _masked_slot_tensor: Option<Tensor> = None;
        let mut effective_sma = sma;
        let mut check_slots = true;
        if let Ok(slots) = self.host_ids(OP, slot_mapping, sma) {
            if let Some(masked) = ojas_core::resolve_paged_kv_slots(OP, slots, total_slots)? {
                let host_masked = Tensor::from_u32(&masked, &[masked.len()], &self.budget)?;
                let uploaded = self.upload(&host_masked)?;
                effective_sma = self.arg(OP, &uploaded, DType::U32)?;
                _masked_slot_tensor = Some(uploaded);
                check_slots = false;
            }
        }
        let row = u32_dim(OP, product(OP, &[dims.kv_heads, dims.head_dim])?)?;
        let num_tokens = u32_dim(OP, dims.num_tokens)?;
        let total_slots_u32 = u32_dim(OP, total_slots)?;
        match self.link.call(Cmd::PagedKvWrite {
            pool: pa,
            src: sa,
            slot_mapping: effective_sma,
            pool_dtype,
            src_dtype,
            num_tokens,
            row,
            total_slots: total_slots_u32,
            check_slots,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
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
        self.refuse_non_exact("paged_attention_forward")?;
        const OP: &str = "paged_attention_forward";
        let dims = ojas_core::shapes::paged_attention_dims(
            q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        )?;
        let kv_dtype = KvDtype::from_dtype(OP, k_pool.dtype())?;
        let d = u32_dim(OP, dims.head_dim)?;
        refuse_unsupported_metal_general_head_dim(BackendId::Metal, d)?;
        let qa = self.f32(OP, q)?;
        let ka = self.arg(OP, k_pool, k_pool.dtype())?;
        let va = self.arg(OP, v_pool, v_pool.dtype())?;
        let bta = self.arg(OP, block_tables, DType::U32)?;
        let cla = self.arg(OP, context_lens, DType::U32)?;
        let qoa = self.arg(OP, query_offsets, DType::U32)?;
        let max_ctx = product(OP, &[dims.max_blocks_per_seq, dims.block_size])?;

        // Eagerly validate uploaded host shadow copies (zero GPU readback);
        // device-produced U32 indices are validated on device via ST_IN.
        let mut max_span = match dims.window {
            Some(w) => max_ctx.min(w),
            None => max_ctx,
        };
        if let (Ok(bt), Ok(cl), Ok(qo)) = (
            self.host_ids(OP, block_tables, bta),
            self.host_ids(OP, context_lens, cla),
            self.host_ids(OP, query_offsets, qoa),
        ) {
            if qo[0] != 0 || qo[dims.num_seqs] as usize != dims.total_q {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!(
                        "query_offsets must start at 0 and end at total_q {}",
                        dims.total_q
                    ),
                });
            }
            let mut observed_span = 1usize;
            for s in 0..dims.num_seqs {
                let q_start = qo[s] as usize;
                let q_end = qo[s + 1] as usize;
                let tq = q_end
                    .checked_sub(q_start)
                    .ok_or_else(|| OjasError::OutOfRange {
                        op: OP,
                        detail: format!("query_offsets not monotonic at seq {s}"),
                    })?;
                let ctx_len = cl[s] as usize;
                if ctx_len < tq || ctx_len > max_ctx {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("invalid context_len {ctx_len} for seq {s}"),
                    });
                }
                if tq > 0 {
                    let span_s = match dims.window {
                        Some(w) => ctx_len.min(w),
                        None => ctx_len,
                    };
                    observed_span = observed_span.max(span_s);
                    let first_q_pos = ctx_len - tq;
                    let lo = match dims.window {
                        Some(w) if first_q_pos + 1 > w => first_q_pos + 1 - w,
                        _ => 0,
                    };
                    let first_blk = lo / dims.block_size;
                    let last_blk = (ctx_len - 1) / dims.block_size;
                    for lb in first_blk..=last_blk {
                        let blk = bt[s * dims.max_blocks_per_seq + lb] as usize;
                        if blk >= dims.num_blocks {
                            return Err(OjasError::OutOfRange {
                                op: OP,
                                detail: format!("block {blk} >= {}", dims.num_blocks),
                            });
                        }
                    }
                }
            }
            max_span = observed_span;
        }

        let rows = product(OP, &[dims.total_q, dims.heads])?;
        u32_dim(OP, rows)?;
        let splits = cached_attn_splits(rows, max_span);
        let part = if splits > 1 {
            cached_attention_partial_elems(rows, splits, dims.head_dim)
                .ok_or_else(|| overflow(OP))?
        } else {
            0
        };
        let window_u32 = match dims.window {
            Some(w) => u32_dim(OP, w)?,
            None => 0,
        };
        self.one(
            OP,
            q.shape(),
            part,
            Cmd::PagedAttn {
                q: qa,
                k_pool: ka,
                v_pool: va,
                block_tables: bta,
                context_lens: cla,
                query_offsets: qoa,
                kv_dtype,
                total_q: u32_dim(OP, dims.total_q)?,
                num_seqs: u32_dim(OP, dims.num_seqs)?,
                max_blocks_per_seq: u32_dim(OP, dims.max_blocks_per_seq)?,
                num_blocks: u32_dim(OP, dims.num_blocks)?,
                block_size: u32_dim(OP, dims.block_size)?,
                heads: u32_dim(OP, dims.heads)?,
                kv_heads: u32_dim(OP, dims.kv_heads)?,
                d,
                window: window_u32,
                splits: u32_dim(OP, splits)?,
            },
        )
    }

    fn linear_q_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_q_forward";
        let dims = ojas_core::shapes::linear_q_forward_dims(input, packed, scales, biases, spec)?;
        let operands = [
            ("packed", self.arg(OP, packed, DType::U32)?),
            ("scales", self.arg(OP, scales, DType::Bf16)?),
            ("biases", self.arg(OP, biases, DType::Bf16)?),
        ];
        for (name, a) in operands {
            if a.off != 0 {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "{OP} binds quantised operands at offset 0; {name} window at byte {}",
                        a.off
                    ),
                });
            }
        }
        let [(_, packed), (_, scales), (_, biases)] = operands;
        let input = self.widened(input)?;
        let x = self.f32(OP, &input)?;
        let rows = u32_dim(OP, dims.linear.rows)?;
        let kin = u32_dim(OP, dims.linear.in_features)?;
        let nout = u32_dim(OP, dims.linear.out_features)?;
        u32_dim(OP, product(OP, &dims.linear.out_shape)?)?;
        let exact = self.policy.numerics.uses_fixed_order_gemm();
        self.one(
            OP,
            &dims.linear.out_shape,
            0,
            Cmd::LinearQForward {
                x,
                packed,
                scales,
                biases,
                bits: spec.bits(),
                rows,
                kin,
                nout,
                exact,
            },
        )
    }

    fn linear_q_backward_input(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: ojas_core::AffineSpec,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_q_backward_input";
        let dims = ojas_core::shapes::linear_q_backward_input_dims(
            input,
            packed,
            scales,
            biases,
            spec,
            grad_output,
        )?;
        let operands = [
            ("packed", self.arg(OP, packed, DType::U32)?),
            ("scales", self.arg(OP, scales, DType::Bf16)?),
            ("biases", self.arg(OP, biases, DType::Bf16)?),
        ];
        for (name, a) in operands {
            if a.off != 0 {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: format!(
                        "{OP} binds quantised operands at offset 0; {name} window at byte {}",
                        a.off
                    ),
                });
            }
        }
        let [(_, packed), (_, scales), (_, biases)] = operands;
        let input = self.widened(input)?;
        let grad_output = self.widened(grad_output)?;
        let x = self.f32(OP, &input)?;
        let gy = self.f32(OP, &grad_output)?;
        let rows = u32_dim(OP, dims.linear.rows)?;
        let kin = u32_dim(OP, dims.linear.in_features)?;
        let nout = u32_dim(OP, dims.linear.out_features)?;
        u32_dim(OP, product(OP, input.shape())?)?;
        let exact = self.policy.numerics.uses_fixed_order_gemm();
        self.one(
            OP,
            input.shape(),
            0,
            Cmd::LinearQBackwardInput {
                x,
                packed,
                scales,
                biases,
                gy,
                bits: spec.bits(),
                rows,
                kin,
                nout,
                exact,
            },
        )
    }

    /// Max pooling on `ojas_max_pool2d_fwd` (`backend/pool.rs`): values
    /// only, the first maximum of a window wins a tie, bit-identical to the
    /// CPU.
    fn max_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("max_pool2d_forward")?;
        self.pool_forward(input, kernel, stride)
    }

    /// The gather form of the max-pool gradient on `ojas_max_pool2d_bwd`:
    /// each input sums, in ascending window order, the `grad_output` of the
    /// windows it wins. No atomics; bit-identical to the CPU.
    fn max_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("max_pool2d_backward")?;
        self.pool_backward(input, grad_output, kernel, stride)
    }

    /// Average pooling on `ojas_avg_pool2d_fwd` (`backend/cnn_host.rs`): an
    /// `f32` window sum where the CPU's is `f64`, so the two agree to the
    /// `f32` rounding of the sum, not bit for bit.
    fn avg_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("avg_pool2d_forward")?;
        self.cnn_avg_pool_forward(input, kernel, stride)
    }

    /// The gather form of the average-pool gradient on `ojas_avg_pool2d_bwd`:
    /// each input sums the `grad_output` of the windows that cover it, in
    /// ascending window order, and divides by the window area. No atomics, so
    /// the result is deterministic.
    fn avg_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.refuse_non_exact("avg_pool2d_backward")?;
        self.cnn_avg_pool_backward(input, grad_output, kernel, stride)
    }

    /// BatchNorm2d on `ojas_bn_stats` and `ojas_bn_apply`
    /// (`backend/cnn_host.rs`): one threadgroup a channel on a fixed
    /// `f32` tree. The running statistics agree with the CPU's to the `f32`
    /// rounding of that tree, not bit for bit.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<ojas_core::BatchNormOut, OjasError> {
        self.refuse_non_exact("batch_norm_forward")?;
        self.cnn_batch_norm_forward(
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

    /// The gradients of [`Self::batch_norm_forward`]: per-channel sums on the
    /// same fixed tree (`ojas_bn_bwd_sums`), then one thread an element
    /// (`ojas_bn_bwd_dx`).
    fn batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<ojas_core::AffineGrad, OjasError> {
        self.refuse_non_exact("batch_norm_backward")?;
        self.cnn_batch_norm_backward(
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        )
    }

    /// The gradients of a convolution on the device: for one group im2col,
    /// two exact-f32 GEMMs and a col2im gather; for a depthwise convolution
    /// three direct kernels. Every sum is a gather in the CPU's order (no
    /// atomics), so a result repeats bit for bit; the GEMM-backed `dx` and
    /// `dw` differ from the CPU's by f32 summation order. The bias gradient
    /// and the depthwise gradients are the CPU's bits. Dilation above 1 and
    /// other grouped convolutions are [`OjasError::Unsupported`], as for the
    /// forward. See `src/backend/spatial_bwd.rs`.
    fn conv2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.refuse_non_exact("conv2d_backward")?;
        self.conv2d_backward_routed(input, weight, bias, grad_output, params)
    }

    /// The gradients of a transposed convolution whose kernel equals its
    /// stride, as [`Self::conv2d_backward`] gives them. Any other stride,
    /// padding or output padding is [`OjasError::Unsupported`].
    fn conv_transpose2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        self.refuse_non_exact("conv_transpose2d_backward")?;
        self.conv_transpose2d_backward_routed(input, weight, bias, grad_output, params)
    }
}

impl BackendOptim for MetalBackend {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        self.refuse_non_exact("clip_grad_norm")?;
        const OP: &str = "clip_grad_norm";
        clip_grad_norm_dims(grads)?;
        let args = grads
            .iter()
            .map(|g| self.f32(OP, g))
            .collect::<Res<Vec<_>>>()?;
        // tessl's sq_norm scratch, reserved before the worker builds the plan:
        // a 10-word slot per gradient, the parts buffer (two words, sum and
        // shift, per piece: `SqNormPlan::parts_words`, which the worker
        // allocates by), and the six result words.
        let pieces = args.iter().map(|a| norm_chunks(a.n)).sum::<usize>();
        let _stats = self.reserve(OP, 10 * args.len() + 2 * pieces + SQ_OUT_WORDS)?;
        let norm = match self.link.call(Cmd::ClipNorm {
            grads: args.clone(),
        })? {
            Reply::Norm(n) => n,
            other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
        };
        if !norm.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let scale = clip_scale(max_norm, norm)?;
        if scale < 1.0 {
            for g in grads.iter_mut() {
                self.unique(OP, g)?;
            }
            match self.link.call(Cmd::Scale {
                op: OP,
                grads: args,
                scale,
            })? {
                Reply::Done => {}
                other => return Err(metal_err(format!("{OP}: device returned {other:?}"))),
            }
        }
        Ok(norm)
    }

    /// In place, with no new memory, when `acc` solely owns its buffer;
    /// otherwise the sum goes to a new buffer that replaces `acc`, and the
    /// other handles keep the old values. Either way the device decides
    /// whether every input and sum is finite before it writes anything: a
    /// non-finite one leaves `acc`'s values unchanged (a shared `acc` still
    /// gets its new buffer, holding them) and is [`OjasError::NonFinite`] at
    /// the next sync point.
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        accumulate_grad_dims(acc, grad)?;
        let a = self.f32(OP, acc)?;
        let g = self.f32(OP, grad)?;
        if self.unique(OP, acc).is_ok() {
            return match self.call(Cmd::Accumulate {
                acc: a,
                g,
                in_place: true,
            })? {
                Reply::Done => Ok(()),
                other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
            };
        }
        let sum = self.one(
            OP,
            acc.shape(),
            0,
            Cmd::Accumulate {
                acc: a,
                g,
                in_place: false,
            },
        )?;
        *acc = sum;
        Ok(())
    }

    /// In place on the device when `grad` solely owns its buffer, so a
    /// frozen buffer is refused ([`Self::freeze_checked`]); a shared `grad`
    /// is replaced by the product, as the trait default does, and the buffer
    /// it shared is not written.
    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let g = self.f32(OP, grad)?;
        if self.unique(OP, grad).is_ok() {
            return match self.link.call(Cmd::Scale {
                op: OP,
                grads: vec![g],
                scale,
            })? {
                Reply::Done => Ok(()),
                other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
            };
        }
        let host = Tensor::from_f32(&[scale], &[1], self.budget())?;
        let scalar = self.upload(&host)?;
        let full = ojas_core::backend_contract::broadcast_scalar(self, &scalar, grad.shape())?;
        *grad = self.mul_forward(grad, &full)?;
        Ok(())
    }

    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step";
        adamw_step_dims(param, grad, moment1, moment2)?;
        let (p, g, m, v) = (
            self.f32(OP, param)?,
            self.f32(OP, grad)?,
            self.f32(OP, moment1)?,
            self.f32(OP, moment2)?,
        );
        // `ojas_adamw_*` reads the eight f32 words in `Qwen35AdamW` field order.
        let w = AdamWScalars::new(config, step)?.f32_words(OP)?;
        let scalars = [w[0], w[1], w[2], w[3], w[4], w[5], w[6], 1.0];
        self.unique(OP, param)?;
        self.unique(OP, moment1)?;
        self.unique(OP, moment2)?;
        if self.policy.numerics() == Numerics::Exact {
            let s = AdamWScalars::new(config, step)?;
            let flags = u32::from(s.decays) | (u32::from(s.one_minus_b1 < 0.5) << 1);
            let f64_scalars = [
                s.step_size,
                s.bc2_sqrt,
                s.eps,
                1.0 - s.one_minus_b1,
                s.one_minus_b1,
                s.beta2,
                s.one_minus_b2,
                s.decay,
            ];
            return match self.link.call(Cmd::ExactAdamW {
                p,
                g,
                m,
                v,
                flags,
                f64_scalars,
            })? {
                Reply::Done => Ok(()),
                other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
            };
        }
        // In place with no scratch: the device checks the whole step, then
        // writes only if it is finite (see `ojas_adamw_check`).
        match self.link.call(Cmd::AdamW {
            p,
            g,
            m,
            v,
            scalars,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    fn adamw_step_batch(
        &self,
        entries: &mut [ojas_core::AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.refuse_non_exact("adamw_step_batch")?;
        const OP: &str = "adamw_step_batch";
        adamw_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        let mut args = Vec::with_capacity(entries.len());
        for e in entries.iter_mut() {
            let (p, g, m, v) = (
                self.f32(OP, e.param)?,
                self.f32(OP, e.grad)?,
                self.f32(OP, e.moment1)?,
                self.f32(OP, e.moment2)?,
            );
            let w = AdamWScalars::new(e.config, step)?.f32_words(OP)?;
            let scalars = [w[0], w[1], w[2], w[3], w[4], w[5], w[6], grad_scale];
            self.unique(OP, e.param)?;
            self.unique(OP, e.moment1)?;
            self.unique(OP, e.moment2)?;
            args.push(crate::link::AdamWBatchArgs {
                p,
                g,
                m,
                v,
                scalars,
            });
        }
        match self.link.call(Cmd::AdamWBatch { entries: args })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.refuse_non_exact("check_grads_finite")?;
        const OP: &str = "check_grads_finite";
        check_grads_finite_dims(grads, max_abs)?;
        if grads.is_empty() {
            return Ok(());
        }
        let args = grads
            .iter()
            .map(|g| self.f32(OP, g))
            .collect::<Res<Vec<_>>>()?;
        match self.link.call(Cmd::CheckGradsFinite {
            grads: args,
            max_abs,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.refuse_non_exact("muon_ns5_step")?;
        const OP: &str = "muon_ns5_step";
        let dims = muon_ns5_step_dims(param, grad, momentum)?;
        require_i32_elems(OP, "the parameter", dims.rows as u128 * dims.cols as u128)?;
        let (p, g, m) = (
            self.f32(OP, param)?,
            self.f32(OP, grad)?,
            self.f32(OP, momentum)?,
        );
        ojas_core::backend_contract::require_ns5(5)?;
        if !config.lr.is_finite()
            || !config.momentum.is_finite()
            || !config.weight_decay.is_finite()
        {
            return Err(OjasError::NonFinite { op: OP });
        }
        if config.lr < 0.0 || config.momentum < 0.0 || config.weight_decay < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "muon lr, momentum and weight_decay must be >= 0".to_string(),
            });
        }
        let (rows, cols) = (dims.rows, dims.cols);
        let scale = (rows as f64 / cols as f64).max(1.0).sqrt();
        let alpha = (-config.lr * scale) as f32;
        let decay = if config.weight_decay == 0.0 {
            1.0
        } else {
            (1.0 - config.lr * config.weight_decay) as f32
        };
        self.unique(OP, param)?;
        self.unique(OP, momentum)?;
        let _scratch = self.reserve(OP, muon_scratch_elems(OP, rows, cols)?)?;
        match self.call(Cmd::Muon {
            p,
            g,
            m,
            rows,
            cols,
            momentum: config.momentum as f32,
            nesterov: config.nesterov,
            decay,
            alpha,
            bf16: config.ns5 == Ns5Precision::Bf16,
        })? {
            Reply::Done => Ok(()),
            other => Err(metal_err(format!("{OP}: device returned {other:?}"))),
        }
    }
}

/// Rope of validated `dims`: the operands placed, then the 32-bit caps.
fn rope(
    be: &MetalBackend,
    op: &'static str,
    dims: &RopeDims,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    backward: bool,
) -> Res<Tensor> {
    let (xa, ca, sa) = (be.f32(op, x)?, be.f32(op, cos)?, be.f32(op, sin)?);
    let (rows, dim, mode) = rope_mode(op, dims)?;
    be.one(
        op,
        x.shape(),
        0,
        Cmd::Rope {
            op,
            x: xa,
            cos: ca,
            sin: sa,
            rows,
            dim,
            rotary: dim,
            mode,
            backward,
        },
    )
}

/// Partial rope of validated `dims`: the leading `rotary` of each head
/// rotate on `ojas_rope`, the rest are copied.
fn rope_partial(
    be: &MetalBackend,
    op: &'static str,
    dims: &PartialRopeDims,
    [x, cos, sin]: [&Tensor; 3],
    backward: bool,
) -> Res<Tensor> {
    let (xa, ca, sa) = (be.f32(op, x)?, be.f32(op, cos)?, be.f32(op, sin)?);
    let ([rows, dim, rotary], mode) = rope_partial_geom(op, dims)?;
    be.one(
        op,
        x.shape(),
        0,
        Cmd::Rope {
            op,
            x: xa,
            cos: ca,
            sin: sa,
            rows,
            dim,
            rotary,
            mode,
            backward,
        },
    )
}

/// Interleaved rope of validated `dims` on `ojas_rope` (mode 2): every pair
/// of adjacent columns rotates, nothing is copied.
fn rope_interleaved(
    be: &MetalBackend,
    op: &'static str,
    dims: &InterleavedRopeDims,
    [x, cos, sin]: [&Tensor; 3],
    backward: bool,
) -> Res<Tensor> {
    let (xa, ca, sa) = (be.f32(op, x)?, be.f32(op, cos)?, be.f32(op, sin)?);
    u32_dim(op, product(op, &[dims.rows, dims.dim])?)?;
    let mode = RopeMode::Interleaved {
        time: u32_dim(op, dims.time)?,
        heads: u32_dim(op, dims.heads)?,
    };
    let dim = u32_dim(op, dims.dim)?;
    be.one(
        op,
        x.shape(),
        0,
        Cmd::Rope {
            op,
            x: xa,
            cos: ca,
            sin: sa,
            rows: u32_dim(op, dims.rows)?,
            dim,
            rotary: dim,
            mode,
            backward,
        },
    )
}

fn ce(
    be: &MetalBackend,
    op: &'static str,
    logits: &Tensor,
    targets: &Tensor,
    ignore: Option<u32>,
    grad: bool,
) -> Res<Tensor> {
    let dims = if grad {
        cross_entropy_mean_backward_dims(logits, targets)?
    } else {
        cross_entropy_mean_forward_dims(logits, targets)?
    };
    let la = be.f32(op, logits)?;
    be.arg(op, targets, DType::U32)?;
    let (rows, vocab) = (u32_dim(op, dims.rows)?, u32_dim(op, dims.vocab)?);
    let (ta, valid) = be.ids(op, targets, vocab, ignore)?;
    if valid == 0 {
        return Err(OjasError::NonFinite { op });
    }
    let out: &[usize] = if grad { logits.shape() } else { &[] };
    if be.policy.numerics() == Numerics::Exact {
        let denom = valid as f32;
        let cmd = if grad {
            Cmd::ExactCeBwd {
                logits: la,
                targets: ta,
                rows,
                vocab,
                has_ignore: ignore.is_some(),
                ignore_index: ignore.unwrap_or(0),
                denom,
            }
        } else {
            Cmd::ExactCeFwd {
                logits: la,
                targets: ta,
                rows,
                vocab,
                has_ignore: ignore.is_some(),
                ignore_index: ignore.unwrap_or(0),
                denom,
            }
        };
        return be.one(op, out, rows as usize, cmd);
    }
    be.one(
        op,
        out,
        rows as usize + 2048,
        Cmd::Ce {
            logits: la,
            targets: ta,
            rows,
            vocab,
            ignore,
            valid,
            grad,
        },
    )
}

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use ojas_core::backend_contract::METAL_GDN_KEY_DIM;

    use super::*;

    /// `source` with its `//` comments (doc comments included) removed.
    fn without_comments(source: &str) -> String {
        source
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn is_ident(c: char) -> bool {
        c.is_alphanumeric() || c == '_'
    }

    /// The name of the last `fn` item in `head`: the one a position just past
    /// `head` sits in, whatever qualifiers (`pub`, `pub(crate)`) precede it.
    fn enclosing_fn(head: &str) -> String {
        let mut end = head.len();
        while let Some(at) = head[..end].rfind("fn ") {
            if head[..at].chars().next_back().is_none_or(|c| !is_ident(c)) {
                return head[at + 3..]
                    .chars()
                    .take_while(|&c| is_ident(c))
                    .collect();
            }
            end = at;
        }
        String::new()
    }

    /// The enclosing fn of each mention of the identifier `word` in `source`,
    /// in order. A comment, a longer identifier and the definition
    /// `fn word` are not mentions; `self.word(`, `Self::word(`, a call split
    /// over lines and a bare path all are.
    fn sites(source: &str, word: &str) -> Vec<String> {
        let src = without_comments(source);
        src.match_indices(word)
            .filter(|&(at, _)| {
                let before = src[..at].chars().next_back();
                let after = src[at + word.len()..].chars().next();
                !before.is_some_and(is_ident)
                    && !after.is_some_and(is_ident)
                    && !src[..at].trim_end().ends_with("fn")
            })
            .map(|(at, _)| enclosing_fn(&src[..at]))
            .collect()
    }

    /// Every `.rs` file under this crate's `src`, as `(path under src,
    /// source before its test module)`.
    fn crate_sources() -> Vec<(String, String)> {
        fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<(String, String)>) {
            let mut paths: Vec<_> = std::fs::read_dir(dir)
                .expect("read src")
                .map(|entry| entry.expect("dir entry").path())
                .collect();
            paths.sort();
            for path in paths {
                if path.is_dir() {
                    walk(&path, root, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).expect("read source");
                    let cut = text.find("\nmod tests {").unwrap_or(text.len());
                    let rel = path.strip_prefix(root).expect("under src");
                    out.push((rel.to_string_lossy().into_owned(), text[..cut].to_string()));
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut out = Vec::new();
        walk(&root, &root, &mut out);
        out
    }

    /// The scanner behind the source pin finds a call in every form the
    /// first version of the pin missed (a `pub fn` or `pub(crate) fn` caller
    /// taken for the fn before it, `Self::lane_of(self, ..)`, a call split
    /// over lines) and ignores a definition, a comment and a longer name.
    #[test]
    fn the_lane_scanner_sees_every_call_form() {
        let wrap = |body: &str, qualifier: &str| {
            format!("impl X {{\n    fn first(&self) {{}}\n    {qualifier}fn a(&self) {{\n        {body}\n    }}\n}}")
        };
        for qualifier in ["", "pub ", "pub(crate) "] {
            for body in [
                "self.lane_of(x, y);",
                "Self::lane_of(self, x, y);",
                "self\n            .lane_of(x, y);",
                "let f = MetalBackend::lane_of;",
            ] {
                let src = wrap(body, qualifier);
                assert_eq!(sites(&src, "lane_of"), ["a"], "{src}");
            }
        }
        let none = "impl X {\n    fn lane_of(&self) {}\n    fn b(&self) {\n        // self.lane_of(x, y)\n        self.lane_of_x(y);\n    }\n}";
        assert!(sites(none, "lane_of").is_empty(), "{none}");
    }

    /// `Numerics::Exact` reaches `Lane::FixedOrder` through one seam,
    /// `MetalBackend::lane_of`. This pins, over every source file of the
    /// crate, which fns call it and how many places name `FixedOrder`, so a
    /// new route (a `pub fn`, a helper, `Self::lane_of`, a literal in another
    /// file) fails here and is the cue to update the `with_numerics` and
    /// module docs. It is the backstop for the ops the dispatch-count test
    /// does not drive; that test is the one that cannot be fooled by syntax.
    #[test]
    fn exact_numerics_lane_sites_are_the_documented_ones() {
        let mut callers: Vec<String> = Vec::new();
        let mut named: Vec<(String, usize)> = Vec::new();
        for (path, source) in crate_sources() {
            callers.extend(
                sites(&source, "lane_of")
                    .into_iter()
                    .map(|name| format!("{path}::{name}")),
            );
            let n = sites(&source, "FixedOrder").len();
            if n > 0 {
                named.push((path, n));
            }
        }
        callers.sort_unstable();
        callers.dedup();
        assert_eq!(
            callers,
            [
                "backend.rs::conv2d_routed",
                "backend.rs::linear_backward",
                "backend.rs::linear_backward_input",
                "backend.rs::linear_backward_weight",
                "backend.rs::linear_bias_forward",
                "backend.rs::linear_forward",
            ],
            "the fns that take a GEMM lane changed: update the with_numerics and module docs"
        );
        named.sort();
        assert_eq!(
            named,
            [
                ("backend.rs".to_string(), 2),
                ("device.rs".to_string(), 9),
                ("link.rs".to_string(), 2),
            ],
            "FixedOrder is named in new places: is it a new route? update the docs"
        );
    }

    #[test]
    fn execution_policy_enforces_exact_invariants_and_isolates_handles() {
        let fast = ExecutionPolicy::new(
            Numerics::Fast,
            true,
            Conv2dTensorOps::F16,
            AttentionPrecision::Bf16Native,
        );
        assert_eq!(fast.numerics(), Numerics::Fast);
        assert!(fast.bf16_accumulation());
        assert_eq!(fast.conv2d_tensorops(), Conv2dTensorOps::F16);
        assert_eq!(fast.attention_precision(), AttentionPrecision::Bf16Native);

        let exact = ExecutionPolicy::new(
            Numerics::Exact,
            true,
            Conv2dTensorOps::F32,
            AttentionPrecision::Bf16Native,
        );
        assert_eq!(exact.numerics(), Numerics::Exact);
        assert!(!exact.bf16_accumulation());
        assert_eq!(exact.conv2d_tensorops(), Conv2dTensorOps::Off);
        assert_eq!(exact.attention_precision(), AttentionPrecision::F32);

        let exact_f16 = ExecutionPolicy::new(
            Numerics::Exact,
            false,
            Conv2dTensorOps::F16,
            AttentionPrecision::F32,
        );
        assert_eq!(exact_f16.numerics(), Numerics::Exact);
        assert!(!exact_f16.bf16_accumulation());
        assert_eq!(exact_f16.conv2d_tensorops(), Conv2dTensorOps::Off);
        assert_eq!(exact_f16.attention_precision(), AttentionPrecision::F32);
    }

    /// Under `Numerics::Exact`, a fixed-order GEMM kernel is dispatched by
    /// exactly the documented ops. Each op is driven and the three
    /// `matmul_fixed_order_*_f32` counters are read after `sync`, so the
    /// answer does not depend on how the source is written. The uncovered
    /// ops driven here are a sample (their dispatch must not move); the
    /// source pin covers the rest.
    /// The attention backward carries the flag its guard read, not the shared
    /// one: with the shared flag flipped on after the guard, a command given
    /// `bf16_accum = false` gives the f32 bits, and one given `true` does not.
    /// (The threaded stress test in `tests/atk_bf16_refusal.rs` covers the
    /// real race; this pins the mechanism without a thread.)
    #[test]
    fn sdpa_backward_uses_the_given_flag_not_the_shared_one() {
        let host = Budget::new(1 << 24);
        let m = MetalBackend::new(Budget::new(1 << 28)).expect("Metal device");
        let t = |shape: &[usize], seed: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect();
            m.upload(&Tensor::from_f32(&vals, shape, &host).expect("host"))
                .expect("upload")
        };
        let (q, k, v) = (
            t(&[1, 2, 4, 32], 1.0),
            t(&[1, 1, 4, 32], 2.0),
            t(&[1, 1, 4, 32], 3.0),
        );
        let gy = t(&[1, 2, 4, 32], 4.0);
        let m_f32 = m.with_bf16_accumulation(false);
        let (y, lse) = m_f32
            .causal_sdpa_forward(&q, &k, &v, None)
            .expect("forward");
        let dims = causal_sdpa_backward_dims(&q, &k, &v, &y, &lse, &gy, None).expect("dims");
        let run = |handle: &MetalBackend, flag: bool| -> Vec<u32> {
            let (a, b, c) = handle
                .sdpa_backward(
                    "causal_sdpa_backward",
                    &dims,
                    None,
                    [&q, &k, &v, &y, &lse, &gy],
                    flag,
                )
                .expect("backward");
            [a, b, c]
                .iter()
                .flat_map(|g| {
                    let h = g.to_host(&host).expect("download");
                    h.to_f32_vec().expect("f32").into_iter().map(f32::to_bits)
                })
                .collect()
        };
        let f32_bits = run(&m_f32, false);
        let m_bf16 = m.with_bf16_accumulation(true);
        assert!(!m_f32.bf16_accumulation(), "sibling handle stayed f32");
        assert!(m_bf16.bf16_accumulation(), "new handle enabled bf16");
        assert_eq!(
            run(&m_bf16, false),
            f32_bits,
            "the handle flag leaked into the explicit command"
        );
        assert_ne!(run(&m_bf16, true), f32_bits, "the given flag was ignored");
    }

    #[test]
    fn exact_numerics_dispatches_fixed_order_only_for_the_documented_ops() {
        let host = Budget::new(1 << 24);
        let base = MetalBackend::new(Budget::new(1 << 26)).expect("Metal device");
        let strict = base.clone().with_numerics(Numerics::Exact);
        let partial = base.with_fixed_order_gemm();
        assert_eq!(strict.numerics(), Numerics::Exact);
        assert_eq!(strict.metal_numerics(), MetalNumerics::StrictExact);
        assert_eq!(partial.numerics(), Numerics::Fast);
        assert_eq!(partial.metal_numerics(), MetalNumerics::FixedOrderGemm);

        let t = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            strict
                .upload(&Tensor::from_f32(&vec![0.25; n], shape, &host).expect("host"))
                .expect("upload")
        };
        let fixed = |m: &MetalBackend| -> u64 {
            ["nt", "nn", "tn"]
                .iter()
                .map(|k| m.kernel_dispatches(&format!("matmul_fixed_order_{k}_f32")))
                .sum()
        };
        let (x, w, bias, gy) = (t(&[4, 8]), t(&[6, 8]), t(&[6]), t(&[4, 6]));
        let (norm_w, norm_b) = (t(&[8]), t(&[8]));
        let (img, kern) = (t(&[1, 3, 8, 8]), t(&[4, 3, 3, 3]));
        let (pw_img, pw_kern) = (t(&[1, 3, 4, 4]), t(&[4, 3, 1, 1]));
        let (dw_img, dw_kern) = (t(&[1, 3, 6, 6]), t(&[3, 1, 3, 3]));
        let conv = Conv2dParams::new();
        let depthwise = Conv2dParams {
            groups: 3,
            ..Conv2dParams::new()
        };
        // 1. Strict Numerics::Exact: fixed-order ops dispatch fixed-order kernels;
        //    non-exact ops and depthwise conv2d fail closed with OjasError::Unsupported.
        let mut dispatched: Vec<&str> = Vec::new();
        let mut refused: Vec<&str> = Vec::new();
        let mut probe_covered = |name: &'static str, run: &dyn Fn() -> Result<(), OjasError>| {
            let before = fixed(&strict);
            run().unwrap_or_else(|e| panic!("strict Exact {name}: {e:?}"));
            strict.sync().expect("sync");
            assert!(
                fixed(&strict) > before,
                "strict Exact op {name} succeeded without dispatching a fixed-order GEMM"
            );
            dispatched.push(name);
        };
        let mut probe_uncovered =
            |name: &'static str,
             expected_op: &'static str,
             run: &dyn Fn() -> Result<(), OjasError>| {
                let before = fixed(&strict);
                let err = run().expect_err(&format!("strict Exact {name} must refuse"));
                match err {
                    OjasError::Unsupported { op, detail } => {
                        assert_eq!(op, expected_op, "{name}: unexpected op name");
                        assert!(
                            detail.contains("Numerics::Fast") && detail.contains("subnormals"),
                            "{name}: detail missing guidance or subnormal caveat: {detail}"
                        );
                    }
                    other => panic!("{name}: expected Unsupported, got {other:?}"),
                }
                assert_eq!(
                    fixed(&strict),
                    before,
                    "strict Exact refused op {name} dispatched a fixed-order GEMM"
                );
                refused.push(name);
            };
        probe_covered("linear_forward", &|| {
            strict.linear_forward(&x, &w).map(drop)
        });
        probe_covered("linear_backward", &|| {
            strict.linear_backward(&x, &w, &gy).map(drop)
        });
        probe_covered("linear_backward_input", &|| {
            strict.linear_backward_input(&x, &w, &gy).map(drop)
        });
        probe_covered("linear_backward_weight", &|| {
            strict.linear_backward_weight(&x, &w, &gy).map(drop)
        });
        probe_covered("linear_bias_forward", &|| {
            strict.linear_bias_forward(&x, &w, &bias).map(drop)
        });
        probe_covered("conv2d_forward_im2col", &|| {
            strict.conv2d_forward(&img, &kern, None, conv).map(drop)
        });
        probe_covered("conv2d_forward_pointwise", &|| {
            strict
                .conv2d_forward(&pw_img, &pw_kern, None, conv)
                .map(drop)
        });
        probe_covered("conv2d_via_im2col", &|| {
            strict
                .conv2d_via_im2col(&pw_img, &pw_kern, None, conv)
                .map(drop)
        });
        probe_uncovered("conv2d_forward_depthwise", "conv2d_forward", &|| {
            strict
                .conv2d_forward(&dw_img, &dw_kern, None, depthwise)
                .map(drop)
        });
        probe_uncovered("softmax_forward", "softmax_forward", &|| {
            strict.softmax_forward(&x).map(drop)
        });
        probe_uncovered("mul_forward", "mul_forward", &|| {
            strict.mul_forward(&x, &x).map(drop)
        });
        probe_uncovered("silu_forward", "silu_forward", &|| {
            strict.silu_forward(&x).map(drop)
        });
        probe_uncovered("rms_norm_forward", "rms_norm_forward", &|| {
            strict.rms_norm_forward(&x, &norm_w, 1e-6).map(drop)
        });
        probe_uncovered("layer_norm_forward", "layer_norm_forward", &|| {
            strict
                .layer_norm_forward(&x, &norm_w, &norm_b, 1e-5)
                .map(drop)
        });
        dispatched.sort_unstable();
        refused.sort_unstable();
        assert_eq!(
            dispatched,
            [
                "conv2d_forward_im2col",
                "conv2d_forward_pointwise",
                "conv2d_via_im2col",
                "linear_backward",
                "linear_backward_input",
                "linear_backward_weight",
                "linear_bias_forward",
                "linear_forward",
            ],
            "the ops that dispatch a fixed-order GEMM changed: update the with_numerics and module docs"
        );
        assert_eq!(
            refused,
            [
                "conv2d_forward_depthwise",
                "layer_norm_forward",
                "mul_forward",
                "rms_norm_forward",
                "silu_forward",
                "softmax_forward",
            ]
        );

        // 2. Explicit partial fixed-order GEMM mode: fixed-order ops dispatch
        //    fixed-order kernels while non-exact ops run fast kernels.
        let mut seen: Vec<(&str, bool)> = Vec::new();
        let mut probe = |name: &'static str, run: &dyn Fn() -> Result<(), OjasError>| {
            let before = fixed(&partial);
            run().unwrap_or_else(|e| panic!("partial {name}: {e:?}"));
            partial.sync().expect("sync");
            seen.push((name, fixed(&partial) > before));
        };
        probe("linear_forward", &|| {
            partial.linear_forward(&x, &w).map(drop)
        });
        probe("linear_backward", &|| {
            partial.linear_backward(&x, &w, &gy).map(drop)
        });
        probe("linear_backward_input", &|| {
            partial.linear_backward_input(&x, &w, &gy).map(drop)
        });
        probe("linear_backward_weight", &|| {
            partial.linear_backward_weight(&x, &w, &gy).map(drop)
        });
        probe("linear_bias_forward", &|| {
            partial.linear_bias_forward(&x, &w, &bias).map(drop)
        });
        probe("conv2d_forward_im2col", &|| {
            partial.conv2d_forward(&img, &kern, None, conv).map(drop)
        });
        probe("conv2d_forward_pointwise", &|| {
            partial
                .conv2d_forward(&pw_img, &pw_kern, None, conv)
                .map(drop)
        });
        probe("conv2d_via_im2col", &|| {
            partial
                .conv2d_via_im2col(&pw_img, &pw_kern, None, conv)
                .map(drop)
        });
        probe("conv2d_forward_depthwise", &|| {
            partial
                .conv2d_forward(&dw_img, &dw_kern, None, depthwise)
                .map(drop)
        });
        probe("softmax_forward", &|| partial.softmax_forward(&x).map(drop));
        probe("mul_forward", &|| partial.mul_forward(&x, &x).map(drop));
        probe("silu_forward", &|| partial.silu_forward(&x).map(drop));
        probe("rms_norm_forward", &|| {
            partial.rms_norm_forward(&x, &norm_w, 1e-6).map(drop)
        });
        probe("layer_norm_forward", &|| {
            partial
                .layer_norm_forward(&x, &norm_w, &norm_b, 1e-5)
                .map(drop)
        });
        let mut partial_fixed: Vec<&str> = seen
            .iter()
            .filter_map(|&(name, used)| used.then_some(name))
            .collect();
        partial_fixed.sort_unstable();
        assert_eq!(
            partial_fixed,
            [
                "conv2d_forward_im2col",
                "conv2d_forward_pointwise",
                "conv2d_via_im2col",
                "linear_backward",
                "linear_backward_input",
                "linear_backward_weight",
                "linear_bias_forward",
                "linear_forward",
            ],
            "partial fixed-order GEMM dispatch set changed"
        );
    }

    /// Run `f` on its own thread; panic if it neither returns nor panics in
    /// time, so a hang is a failure rather than a stuck test run.
    fn watchdog<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = mpsc::channel();
        let h = thread::spawn(move || {
            let out = f();
            let _ = tx.send(());
            out
        });
        match rx.recv_timeout(Duration::from_secs(secs)) {
            Ok(()) => h.join().expect("worker panicked"),
            Err(mpsc::RecvTimeoutError::Disconnected) => match h.join() {
                Ok(_) => unreachable!("sender dropped without sending"),
                Err(p) => std::panic::resume_unwind(p),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                panic!("watchdog: no result after {secs} s; a call hung")
            }
        }
    }

    /// The memory query sees an upload, survives a poisoned backend, and
    /// gives `ResourcePlan` a Metal room that, on Apple silicon, is never
    /// past the shared budget.
    #[test]
    fn memory_probe_tracks_residency_and_plans_one_shared_budget() {
        use ojas_device::{
            probe_system, Device, MemoryArchitecture, MemoryProbe, MemoryReport, ResourcePlan,
            ResourcePolicy,
        };
        // The peak is this runtime's, the live figure the device's. Taken
        // here, not in the closure: the wait for a quiet device is not part
        // of the watchdog's budget. The closure's thread works for this test.
        let _measuring = crate::gauge::measuring();
        let acting = crate::gauge::inherit();
        watchdog(120, || {
            acting.enter();
            let host = Budget::new(1 << 30);
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let before = m.memory().expect("memory");
            assert!(before.recommended_working_set >= 1 << 30, "{before:?}");
            let vals = vec![1.0f32; 4 << 20];
            let x = m
                .upload(&Tensor::from_f32(&vals, &[4 << 20], &host).expect("host"))
                .expect("upload");
            let after = m.memory().expect("memory");
            assert_eq!(
                after.recommended_working_set,
                before.recommended_working_set
            );
            // `allocated` is the device's process-wide figure. The guard
            // above keeps other tests' runtimes out, so only this test's
            // buffers move it; a lower bound is all it needs: while `x`
            // lives, its 16 MiB are part of the figure.
            assert!(
                after.allocated >= 16 << 20,
                "a live 16 MiB upload is not counted: {after:?}"
            );
            // The peak covers the live upload, survives its free, and
            // restarts from what is allocated at a reset.
            assert!(after.peak_allocated >= after.allocated, "{after:?}");
            let y = m
                .upload(&Tensor::from_f32(&vals, &[4 << 20], &host).expect("host"))
                .expect("second upload");
            m.sync().expect("sync");
            drop(y);
            m.trim_pool().expect("trim");
            let held = m.memory_and_reset_peak().expect("memory and reset");
            assert!(held.peak_allocated >= 32 << 20, "{held:?}");
            let reset = m.memory().expect("memory after reset");
            assert!(reset.peak_allocated >= reset.allocated, "{reset:?}");
            // Concurrent queries from several threads all answer.
            thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| assert!(m.memory().is_ok()));
                }
            });

            let profile = probe_system();
            let mut policy = ResourcePolicy::new(8 << 30);
            policy.devices = vec![Device::Metal, Device::Cpu];
            let plan = ResourcePlan::derive(&policy, &profile, &[after]);
            assert_eq!(plan.device_memory[0], after.memory_bytes());
            // tessl runs on Apple silicon only, where the device reports
            // unified memory and the host profile never contradicts it. The
            // device's answer alone puts Metal inside the shared budget.
            assert!(after.has_unified_memory, "{after:?}");
            assert_eq!(after.architecture(), MemoryArchitecture::Unified);
            assert_ne!(profile.architecture, MemoryArchitecture::Discrete);
            assert!(plan.shared_budget);
            assert!(plan.device_shares_host[0]);
            match plan.device_room[0] {
                MemoryReport::Known(room) => assert!(room <= plan.budget_bytes),
                MemoryReport::Unknown => panic!("a shared device has a room"),
            }

            let injected = m.link.call(Cmd::InjectPanic);
            assert!(injected.is_err());
            assert!(matches!(m.silu_forward(&x), Err(OjasError::Poisoned)));
            let poisoned = m.memory().expect("memory after poison");
            assert_eq!(
                poisoned.recommended_working_set,
                before.recommended_working_set
            );
            drop(x);
            drop(m);
        });
    }

    /// A panic on the device thread in the middle of a stream of ops from
    /// several threads poisons the backend: the panicking call and every
    /// later call fail promptly with an error (none hangs, none returns a
    /// result), and dropping the tensors and the backend completes.
    #[test]
    fn a_device_thread_panic_mid_stream_fails_later_calls_cleanly() {
        watchdog(120, || {
            let host = Budget::new(1 << 30);
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let vals: Vec<f32> = (0..64 * 64).map(|i| (i % 17) as f32 / 17.0).collect();
            let x = m
                .upload(&Tensor::from_f32(&vals, &[64, 64], &host).expect("host"))
                .expect("upload");
            let done = Arc::new(AtomicUsize::new(0));
            let workers: Vec<_> = (0..6)
                .map(|i| {
                    let (m, x, done) = (m.clone(), x.clone(), Arc::clone(&done));
                    thread::spawn(move || {
                        let mut ok_before = 0usize;
                        loop {
                            let r = if i % 2 == 0 {
                                m.linear_forward(&x, &x).map(drop)
                            } else {
                                m.rms_norm_forward(&x, &x.view(&[64], &[1], 0).expect("w"), 1e-6)
                                    .map(drop)
                            };
                            match r {
                                Ok(()) => {
                                    ok_before += 1;
                                    done.fetch_add(1, Ordering::AcqRel);
                                }
                                Err(e) => return (ok_before, e),
                            }
                        }
                    })
                })
                .collect();
            while done.load(Ordering::Acquire) < 60 {
                thread::yield_now();
            }
            let injected = m.link.call(Cmd::InjectPanic);
            assert!(
                matches!(&injected, Err(OjasError::Backend { detail, .. }) if detail.contains("panicked")),
                "{injected:?}"
            );
            for (i, w) in workers.into_iter().enumerate() {
                let (ok_before, err) = w.join().expect("worker thread");
                assert!(ok_before > 0, "worker {i} never ran before the panic");
                assert!(matches!(err, OjasError::Poisoned), "worker {i}: {err:?}");
            }
            assert!(matches!(m.silu_forward(&x), Err(OjasError::Poisoned)));
            assert!(matches!(m.download(&x), Err(OjasError::Poisoned)));
            let fresh = Tensor::from_f32(&[1.0], &[1], &host).expect("host");
            assert!(matches!(m.upload(&fresh), Err(OjasError::Poisoned)));
            drop(x);
            drop(m);
        });
    }

    /// QK-norm takes the one-command path when both sides validate and fit,
    /// refuses a k that does not validate (the validator runs on both pairs
    /// first, so nothing is recorded), and declines (so the composition
    /// runs) only when the two sides' outputs and scratch do not fit beside
    /// each other.
    #[test]
    fn qk_norm_fuses_only_when_the_composition_could_not_differ() {
        let host = Budget::new(1 << 24);
        let t = |m: &MetalBackend, n: usize, shape: &[usize]| {
            m.upload(&Tensor::from_f32(&vec![0.25; n], shape, &host).expect("host"))
                .expect("upload")
        };
        let m = MetalBackend::new(Budget::new(1 << 24)).expect("Metal device");
        let (q, k, w) = (
            t(&m, 64 * 16, &[64, 16]),
            t(&m, 64 * 16, &[64, 16]),
            t(&m, 16, &[16]),
        );
        let fused = m.rms_pair("rms_norm_forward", [&q, &w], [&k, &w], None, 1e-6);
        assert_eq!(fused.expect("fwd").map(|v| v.len()), Some(2));
        let fused = m.rms_pair(
            "rms_norm_backward",
            [&q, &w],
            [&k, &w],
            Some([&q, &k]),
            1e-6,
        );
        assert_eq!(fused.expect("bwd").map(|v| v.len()), Some(4));
        let bad_w = t(&m, 17, &[17]);
        let refused = m.rms_pair("rms_norm_forward", [&q, &w], [&k, &bad_w], None, 1e-6);
        assert!(
            matches!(
                &refused,
                Err(OjasError::Shape {
                    op: "rms_norm_forward",
                    ..
                })
            ),
            "{refused:?}"
        );
        let host_k = Tensor::from_f32(&vec![0.25; 64 * 16], &[64, 16], &host).expect("host");
        let refused = m.rms_pair("rms_norm_forward", [&q, &w], [&host_k, &w], None, 1e-6);
        assert!(
            matches!(&refused, Err(OjasError::Placement { .. })),
            "{refused:?}"
        );
        assert_eq!(pending(&m), None);
        // Inputs, then room for q's output and k's but not both sides' scratch.
        let inputs = 4 * (3 * 64 * 16 + 16) as u64;
        let outs = 2 * 4 * (64 * 16 + 16) as u64;
        let scratch = 4 * (64 + 16) as u64;
        let tight = MetalBackend::new(Budget::new(inputs + outs + scratch)).expect("Metal");
        let (q, k, w) = (
            t(&tight, 64 * 16, &[64, 16]),
            t(&tight, 64 * 16, &[64, 16]),
            t(&tight, 16, &[16]),
        );
        let g = t(&tight, 64 * 16, &[64, 16]);
        let declined = tight.rms_pair(
            "rms_norm_backward",
            [&q, &w],
            [&k, &w],
            Some([&g, &g]),
            1e-6,
        );
        assert!(matches!(declined, Ok(None)), "{declined:?}");
        assert!(tight
            .rms_qk_norm_backward(&q, &k, &w, &w, &g, &g, 1e-6)
            .is_ok());
    }

    /// The fused QK-norm pair and the composition it declines to
    /// (`rms_norm_*` on q, then on k) give the same bits at the trainer's
    /// head dims, so the budget that picks between them cannot change a
    /// result a checkpoint replay assumes. Both run the one `Cmd::Rms` whose
    /// per-side kernels (`rms_encode`, `rms_bwd_encode`) do not depend on
    /// how many sides the command holds. Rows are a Qwen3.5 attention layer's
    /// (`B * T * heads`, q with more heads than k; head dim 256, the tiny
    /// fixture's 2 q and 1 kv heads at T = 32 and the 2B's 8 and 2 at T = 64),
    /// and an odd count at head dim 64, so the weight gradient's chunks do not align.
    ///
    /// The forward pair charges what the composition charges (no scratch), so
    /// it declines only when k's output does not fit, and then the
    /// composition refuses `CapacityExceeded` too: there is no second result.
    /// The backward pair also holds both sides' scratch at once, so a budget
    /// that fits one side's declines it and the composition runs.
    #[test]
    fn qk_norm_bits_do_not_depend_on_the_budget() {
        const EPS: f32 = 1e-6;
        let host = Budget::new(1 << 28);
        let fill = |n: usize, seed: u64| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as u64 * 2_654_435_761 + seed * 40_503) % 1999) as f32 / 1000.0 - 1.0)
                .collect()
        };
        let bits_of = |t: &Tensor| -> Vec<u32> {
            t.to_host(&host)
                .expect("read")
                .to_f32_vec()
                .expect("f32")
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        for (qr, kr, d) in [(64usize, 32usize, 256usize), (512, 128, 256), (97, 33, 64)] {
            let tag = format!("q {qr} rows, k {kr} rows, dim {d}");
            let (qn, kn) = (qr * d, kr * d);
            let data = [
                fill(qn, 1),
                fill(kn, 2),
                fill(d, 3),
                fill(d, 4),
                fill(qn, 5),
                fill(kn, 6),
            ];
            let operands = |m: &MetalBackend| {
                [
                    put(m, &data[0], &[qr, d]),
                    put(m, &data[1], &[kr, d]),
                    put(m, &data[2], &[d]),
                    put(m, &data[3], &[d]),
                ]
            };
            let grads = |m: &MetalBackend| [put(m, &data[4], &[qr, d]), put(m, &data[5], &[kr, d])];
            let fwd_bits = |r: (Tensor, Tensor)| [bits_of(&r.0), bits_of(&r.1)];
            let bwd_bits = |r: (Tensor, Tensor, Tensor, Tensor)| {
                [bits_of(&r.0), bits_of(&r.1), bits_of(&r.2), bits_of(&r.3)]
            };

            // A roomy budget fuses; its results are the reference.
            let roomy = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let [q, k, wq, wk] = operands(&roomy);
            let [gq, gk] = grads(&roomy);
            // The pair itself returns Some here (the fused path ran), and its
            // outputs are the reference: q's then k's.
            let fused = roomy
                .rms_pair("rms_norm_forward", [&q, &wq], [&k, &wk], None, EPS)
                .expect("fwd")
                .expect("a roomy budget fuses the forward");
            assert_eq!(fused.len(), 2, "{tag}");
            let want_fwd = [bits_of(&fused[0]), bits_of(&fused[1])];
            let fused = roomy
                .rms_pair(
                    "rms_norm_backward",
                    [&q, &wq],
                    [&k, &wk],
                    Some([&gq, &gk]),
                    EPS,
                )
                .expect("bwd")
                .expect("a roomy budget fuses the backward");
            assert_eq!(fused.len(), 4, "{tag}");
            // The pair returns (gq, gqw, gk, gkw); the trait method (gq, gk, gqw, gkw).
            let want_bwd = [
                bits_of(&fused[0]),
                bits_of(&fused[2]),
                bits_of(&fused[1]),
                bits_of(&fused[3]),
            ];
            // The public methods at this budget are the pair, and the
            // composition (one `rms_norm_*` per side) gives the same bits.
            let public_fwd = fwd_bits(
                roomy
                    .rms_qk_norm_forward(&q, &k, &wq, &wk, EPS)
                    .expect("roomy fwd"),
            );
            assert_eq!(public_fwd, want_fwd, "{tag}: roomy forward");
            let composed_fwd = fwd_bits((
                roomy.rms_norm_forward(&q, &wq, EPS).expect("q fwd"),
                roomy.rms_norm_forward(&k, &wk, EPS).expect("k fwd"),
            ));
            assert_eq!(composed_fwd, want_fwd, "{tag}: composed forward");
            let public_bwd = bwd_bits(
                roomy
                    .rms_qk_norm_backward(&q, &k, &wq, &wk, &gq, &gk, EPS)
                    .expect("roomy bwd"),
            );
            assert_eq!(public_bwd, want_bwd, "{tag}: roomy backward");
            let (cgq, cgqw) = roomy.rms_norm_backward(&q, &wq, &gq, EPS).expect("q bwd");
            let (cgk, cgkw) = roomy.rms_norm_backward(&k, &wk, &gk, EPS).expect("k bwd");
            assert_eq!(
                bwd_bits((cgq, cgk, cgqw, cgkw)),
                want_bwd,
                "{tag}: composed backward"
            );

            // Backward: inputs and outputs, and room for one side's scratch
            // (the rstd vector and the weight gradient's partial sums) but not
            // both. The pair declines, the composition runs.
            let f = 4u64;
            let inputs = f * (2 * qn + 2 * kn + 2 * d) as u64;
            let outs = f * (qn + kn + 2 * d) as u64;
            let scratch = |rows: usize| f * (rows + rms_w_chunks(rows as u32) as usize * d) as u64;
            let tight =
                MetalBackend::new(Budget::new(inputs + outs + scratch(qr).max(scratch(kr))))
                    .expect("Metal device");
            let [q, k, wq, wk] = operands(&tight);
            let [gq, gk] = grads(&tight);
            let declined = tight.rms_pair(
                "rms_norm_backward",
                [&q, &wq],
                [&k, &wk],
                Some([&gq, &gk]),
                EPS,
            );
            assert!(matches!(declined, Ok(None)), "{tag}: {declined:?}");
            let got = tight
                .rms_qk_norm_backward(&q, &k, &wq, &wk, &gq, &gk, EPS)
                .expect("the composition fits where the pair does not");
            assert_eq!(bwd_bits(got), want_bwd, "{tag}: backward");

            // Forward: exactly its inputs and outputs gives the roomy bits;
            // short of k's output the pair declines and the composition
            // refuses as well.
            let fwd_in = f * (qn + kn + 2 * d) as u64;
            let fwd_out = f * (qn + kn) as u64;
            let exact = MetalBackend::new(Budget::new(fwd_in + fwd_out)).expect("Metal device");
            let [q, k, wq, wk] = operands(&exact);
            let got = exact
                .rms_qk_norm_forward(&q, &k, &wq, &wk, EPS)
                .expect("forward at its exact budget");
            assert_eq!(fwd_bits(got), want_fwd, "{tag}: forward");
            let short = MetalBackend::new(Budget::new(fwd_in + fwd_out - f * d as u64))
                .expect("Metal device");
            let [q, k, wq, wk] = operands(&short);
            let declined = short.rms_pair("rms_norm_forward", [&q, &wq], [&k, &wk], None, EPS);
            assert!(matches!(declined, Ok(None)), "{tag}: {declined:?}");
            let refused = short.rms_qk_norm_forward(&q, &k, &wq, &wk, EPS);
            assert!(
                matches!(refused, Err(OjasError::CapacityExceeded { .. })),
                "{tag}: {refused:?}"
            );
        }
    }

    fn put(m: &MetalBackend, vals: &[f32], shape: &[usize]) -> Tensor {
        let host = Tensor::from_f32(vals, shape, &Budget::new(1 << 30)).expect("host");
        m.upload(&host).expect("upload")
    }

    fn tune(
        m: &MetalBackend,
        overlap: Option<usize>,
        ws_limit: Option<u64>,
        fail_allocs: (u32, u32),
    ) {
        let r = m.link.call(Cmd::Tune {
            overlap,
            ws_limit,
            fail_allocs,
        });
        assert!(matches!(r, Ok(Reply::Done)), "{r:?}");
    }

    /// What `sync` reports: `None` for `Ok`, the op for `NonFinite`.
    fn pending(m: &MetalBackend) -> Option<&'static str> {
        match m.sync() {
            Ok(()) => None,
            Err(OjasError::NonFinite { op }) => Some(op),
            Err(e) => panic!("sync: {e:?}"),
        }
    }

    fn adam_fault(m: &MetalBackend) -> (Tensor, Tensor, Tensor) {
        let mut g: Vec<f32> = (0..24).map(|i| i as f32 / 24.0).collect();
        g[23] = f32::NAN;
        let g = put(m, &g, &[4, 6]);
        let mut p = put(m, &[0.5; 24], &[4, 6]);
        let mut m1 = put(m, &[0.0; 24], &[4, 6]);
        let mut m2 = put(m, &[0.0; 24], &[4, 6]);
        m.adamw_step(
            &mut p,
            &g,
            &mut m1,
            &mut m2,
            1,
            AdamWConfig::nanolab(1e-3, 0.1),
        )
        .expect("adamw records");
        (p, m1, m2)
    }

    /// A tessl runtime poisoned (a command buffer that faulted, or the third
    /// consecutive event-wait timeout) is
    /// the device's loss: every later op, sync, upload and read is the
    /// typed [`OjasError::DeviceLost`], not a `Backend` string.
    #[test]
    fn a_poisoned_runtime_surfaces_as_the_typed_device_lost_error() {
        let host = Budget::new(1 << 20);
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let x = m
            .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &host).expect("host"))
            .expect("upload");
        let _pending = m.silu_forward(&x).expect("records");
        assert!(matches!(m.link.call(Cmd::PoisonRuntime), Ok(Reply::Done)));
        let fresh = Tensor::from_f32(&[3.0], &[1], &host).expect("host");
        let results = [
            ("silu_forward", m.silu_forward(&x).map(drop)),
            ("sync", m.sync()),
            ("upload", m.upload(&fresh).map(drop)),
            ("download", m.download(&x).map(drop)),
        ];
        for (name, result) in results {
            assert!(
                matches!(
                    &result,
                    Err(OjasError::DeviceLost {
                        backend: BackendId::Metal,
                        ..
                    })
                ),
                "{name} on a poisoned runtime: {result:?}"
            );
        }
    }

    /// §7.4, F12: a read that fails after its wait keeps the fault for the
    /// next sync point.
    #[test]
    fn a_fault_survives_a_failed_read() {
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let (p, _m1, _m2) = adam_fault(&m);
        assert!(matches!(m.link.call(Cmd::FailNextRead), Ok(Reply::Done)));
        let r = p.to_host(&Budget::new(1 << 20));
        assert!(
            matches!(&r, Err(OjasError::Backend { detail, .. }) if detail.contains("injected read failure")),
            "{r:?}"
        );
        assert_eq!(pending(&m), Some("adamw_step"));
        assert_eq!(pending(&m), None);
        assert!(p
            .to_host(&Budget::new(1 << 20))
            .expect("read")
            .to_f32_vec()
            .expect("f32")
            .iter()
            .all(|&v| v == 0.5));
    }

    /// §7.5: memory-cap commits wait and scan but hold the fault; no call
    /// between the fault and the sync returns an error.
    #[test]
    fn a_fault_survives_memory_cap_commits() {
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let nan = put(&m, &[f32::NAN, 1.0], &[2]);
        let one = put(&m, &[0.5, 0.25], &[2]);
        tune(&m, None, None, (0, 0));
        m.set_mem_cap(1).expect("1-byte memory cap");
        let w0 = m.waits();
        let _y = m.silu_forward(&nan).expect("silu records");
        for _ in 0..10 {
            m.silu_forward(&one).expect("clean op past a cap commit");
        }
        assert!(
            m.waits() - w0 >= 11,
            "every op should have hit the 1-byte cap: {}",
            m.waits() - w0
        );
        assert_eq!(pending(&m), Some("silu_forward"));
        assert_eq!(pending(&m), None);
    }

    /// The working-set trigger: with the device above its threshold, a
    /// backend waits once per 64 MiB it allocates, not on every op.
    #[test]
    fn the_working_set_trigger_waits_on_growth_not_on_every_op() {
        let m = MetalBackend::new(Budget::new(4 << 30)).expect("Metal device");
        let one = put(&m, &[0.5], &[1]);
        m.sync().expect("settle");
        // The memory cap out of the way: the budget itself, far above the 192 MiB below.
        m.set_mem_cap(4 << 30).expect("memory cap at the budget");
        tune(&m, None, Some(1), (0, 0));
        let w0 = m.waits();
        for _ in 0..200 {
            drop(m.silu_forward(&one).expect("tiny op"));
        }
        let tiny = m.waits() - w0;
        assert_eq!(tiny, 0, "tiny ops above the threshold waited {tiny} times");
        let big = put(&m, &vec![0.5; 8 << 20], &[8 << 20]);
        let w1 = m.waits();
        let kept: Vec<Tensor> = (0..6)
            .map(|_| m.silu_forward(&big).expect("big op"))
            .collect();
        let grew = m.waits() - w1;
        assert!(
            (1..=3).contains(&grew),
            "192 MiB allocated above the threshold waited {grew} times (one per 64 MiB expected)"
        );
        assert_eq!(pending(&m), None);
        drop(kept);
    }

    #[test]
    fn gemm_bound_is_tessls_i32_element_count_per_matrix() {
        const OP: &str = "linear_forward";
        let max = i32::MAX as usize;
        // Exactly i32::MAX elements in any one matrix is accepted.
        assert!(gemm_operands_fit(OP, 1, max, 1).is_ok());
        assert!(gemm_operands_fit(OP, max, 1, 1).is_ok());
        assert!(gemm_operands_fit(OP, 1, 1, max).is_ok());
        // One past it, in each of the input, weight and output, is refused.
        for (rows, k, n, which) in [
            (1usize, max + 1, 1usize, "input"),
            (max + 1, 1, 1, "input"),
            (1, 1, max + 1, "weight"),
            (2, 1, max / 2 + 1, "output"),
            (65537, 1, 32768, "output"),
        ] {
            match gemm_operands_fit(OP, rows, k, n) {
                Err(OjasError::Unsupported { op: OP, detail }) => {
                    assert!(detail.contains("i32"), "{detail}");
                    assert!(detail.contains(which), "{which}: {detail}");
                }
                other => panic!("{rows} {k} {n}: {other:?}"),
            }
        }
        // Products that wrap u32 and usize are refused, not wrapped.
        assert!(gemm_operands_fit(OP, 1 << 17, 1 << 17, 1).is_err());
        assert!(gemm_operands_fit(OP, usize::MAX, usize::MAX, usize::MAX).is_err());
        // Zero-sized dims stay in bound (the empty-shape refusal is elsewhere).
        assert!(gemm_operands_fit(OP, 0, usize::MAX, 0).is_ok());
        require_i32_elems("muon_ns5_step", "the parameter", i32::MAX as u128).expect("max");
        assert!(matches!(
            require_i32_elems("muon_ns5_step", "the parameter", i32::MAX as u128 + 1),
            Err(OjasError::Unsupported { .. })
        ));
    }

    #[test]
    fn conv_bounds_follow_the_route_and_tessls_per_matrix_count() {
        use ojas_core::Conv2dParams;
        let dims = |batch, c, h, w, o, k: usize| Conv2dDims {
            batch,
            in_channels: c,
            height: h,
            width: w,
            out_channels: o,
            kernel: [k, k],
            params: Conv2dParams::new(),
            out_height: h + 1 - k,
            out_width: w + 1 - k,
        };
        const OP: &str = "conv2d_forward";
        // Pointwise is per image: a batch of 4 whose whole output is past i32
        // still runs, one image of it does not.
        let big_batch = dims(4, 1, 256, 256, 8192, 1);
        assert!(conv2d_fits(OP, &big_batch, ConvGemm::Pointwise).is_ok());
        assert!(conv2d_fits(OP, &big_batch, ConvGemm::Im2col).is_err());
        assert!(conv2d_fits(OP, &big_batch, ConvGemm::Tops).is_err());
        let image = dims(1, 1, 256, 256, 32768, 1);
        for route in [ConvGemm::Pointwise, ConvGemm::Im2col, ConvGemm::Tops] {
            assert!(
                matches!(
                    conv2d_fits(OP, &image, route),
                    Err(OjasError::Unsupported { .. })
                ),
                "{route:?}"
            );
        }
        // Exactly i32::MAX elements in the im2col matrix is accepted.
        let edge = dims(1, 1, 2, 2, 1, 1);
        assert!(conv2d_fits(OP, &edge, ConvGemm::Im2col).is_ok());
    }

    #[test]
    fn linear_ce_tiles_keep_every_matrix_within_i32() {
        const OP: &str = "linear_cross_entropy_mean";
        let limit = i32::MAX as usize;
        let chunk = |rows, cols| CeChunk { rows, cols };
        // A small call is tiled as asked.
        assert_eq!(
            LceGeom::tiles(OP, 100, 64, 1000, chunk(8, 16)).expect("tiles"),
            (8, 16)
        );
        // A wide model dim shrinks both tiles: [rt, d] and [ct, d] fit.
        for (n, d, v) in [(1 << 20, 1 << 20, 1 << 20), (1 << 22, 1 << 14, 1 << 22)] {
            let (rt, ct) = LceGeom::tiles(OP, n, d, v, chunk(1 << 20, 1 << 20)).expect("tiles");
            assert!(rt >= 1 && ct >= 1);
            for (what, a, b) in [("x", rt, d), ("w", ct, d), ("logits", rt, ct)] {
                assert!(a as u128 * b as u128 <= limit as u128, "{what} {rt} {ct}");
            }
        }
        // One row exactly at the limit still tiles; one past does not.
        assert_eq!(
            LceGeom::tiles(OP, 8, limit, 8, chunk(8, 8)).expect("tiles"),
            (1, 1)
        );
        assert!(matches!(
            LceGeom::tiles(OP, 8, limit + 1, 8, chunk(8, 8)),
            Err(OjasError::Unsupported { .. })
        ));
    }

    /// A backend whose device reports no working set (tessl's `0`) has no
    /// threshold to be over: growing past `WS_GROWTH` must never settle for
    /// the working set.
    #[test]
    fn an_unreported_working_set_never_triggers_a_working_set_wait() {
        let m = MetalBackend::new(Budget::new(4 << 30)).expect("Metal device");
        let one = put(&m, &[0.5], &[1]);
        m.sync().expect("settle");
        m.set_mem_cap(4 << 30).expect("memory cap at the budget");
        tune(&m, None, Some(0), (0, 0));
        let before = m.wait_counts().working_set;
        let big = put(&m, &vec![0.5; 8 << 20], &[8 << 20]);
        let kept: Vec<Tensor> = (0..12)
            .map(|_| m.silu_forward(&big).expect("big op"))
            .collect();
        for _ in 0..200 {
            drop(m.silu_forward(&one).expect("tiny op"));
        }
        assert_eq!(
            m.wait_counts().working_set - before,
            0,
            "a working-set wait with no reported working set"
        );
        assert_eq!(pending(&m), None);
        drop(kept);
    }

    /// An allocation that fails while work is recorded is retried after a
    /// waited commit, and that commit keeps the status of the op being
    /// recorded: its fault still reaches the next sync.
    #[test]
    fn an_allocation_retry_keeps_the_current_ops_status() {
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let x = put(&m, &[1.0, f32::NAN, 2.0, 3.0], &[2, 2]);
        let w = put(&m, &[1.0, 1.0], &[2]);
        let one = put(&m, &[0.5], &[1]);
        for _ in 0..5 {
            m.silu_forward(&one).expect("clean");
        }
        tune(&m, None, None, (0, 1));
        let w0 = m.waits();
        let y = m.rms_norm_forward(&x, &w, 1e-6);
        assert!(y.is_ok(), "the retried allocation should succeed: {y:?}");
        assert!(
            m.waits() - w0 >= 1,
            "the retry should follow a waited commit"
        );
        assert_eq!(pending(&m), Some("rms_norm_forward"));
        assert_eq!(pending(&m), None);
    }

    /// A call that fails after its kernels were recorded returns its own
    /// error and leaves nothing pending: its status slot is dropped with
    /// its outputs, as the synchronous path discarded both.
    #[test]
    fn a_call_that_fails_after_recording_leaves_no_fault() {
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let mut gv = vec![0.5f32; 24];
        gv[23] = f32::NAN;
        let g = put(&m, &gv, &[4, 6]);
        let mut p = put(&m, &[0.5; 24], &[4, 6]);
        let mut mo = put(&m, &[0.0; 24], &[4, 6]);
        // Muon checks p, g and m, then allocates: fail that allocation and
        // both its retries (after the recycle, after the trim), after the
        // checks have run.
        tune(&m, None, None, (0, 3));
        let r = m.muon_ns5_step(&mut p, &g, &mut mo, MuonNs5Config::nanolab_default());
        assert!(
            matches!(r, Err(OjasError::CapacityExceeded { .. })),
            "{r:?}"
        );
        assert_eq!(pending(&m), None);
    }

    /// QK-norm as one command: when k's side fails to encode after q's was
    /// recorded, the call returns k's error and q's fault still reaches the
    /// next sync, as in the composition, where q is an op of its own.
    #[test]
    fn a_fused_qk_norm_keeps_qs_fault_when_ks_side_fails() {
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let mut qv = vec![0.5f32; 64 * 16];
        qv[5] = f32::NAN;
        let q = put(&m, &qv, &[64, 16]);
        let k = put(&m, &[0.25; 64 * 16], &[64, 16]);
        let w = put(&m, &[1.0; 16], &[16]);
        // q's side allocates one output; fail k's output and both its
        // retries.
        tune(&m, None, None, (1, 3));
        let r = m.rms_qk_norm_forward(&q, &k, &w, &w, 1e-6);
        assert!(
            matches!(r, Err(OjasError::CapacityExceeded { .. })),
            "{r:?}"
        );
        assert_eq!(pending(&m), Some("rms_norm_forward"));
        assert_eq!(pending(&m), None);
    }

    /// §7.9: a pending fault, then a device panic: every later call,
    /// `sync` included, is `Poisoned` promptly, and drop completes.
    #[test]
    fn a_pending_fault_then_a_device_panic_is_poisoned_without_hanging() {
        watchdog(60, || {
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let nan = put(&m, &[f32::NAN], &[1]);
            let y = m.silu_forward(&nan).expect("silu records");
            let injected = m.link.call(Cmd::InjectPanic);
            assert!(injected.is_err(), "{injected:?}");
            assert!(matches!(m.sync(), Err(OjasError::Poisoned)));
            assert!(matches!(m.silu_forward(&nan), Err(OjasError::Poisoned)));
            assert!(matches!(m.download(&y), Err(OjasError::Poisoned)));
            assert!(matches!(m.sync(), Err(OjasError::Poisoned)));
            drop((nan, y));
            drop(m);
        });
    }

    /// One thread's chain of tiny ops; returns every 50th output's bits and
    /// the last.
    fn chain(m: &MetalBackend, seed: u32, len: usize, start: &std::sync::Barrier) -> Vec<Vec<u32>> {
        let vals: Vec<f32> = (0..64)
            .map(|i| ((i * 7 + seed as usize * 13) % 29) as f32 / 29.0 - 0.5)
            .collect();
        let x = put(m, &vals, &[64]);
        let c = put(m, &vec![0.75 + seed as f32 / 64.0; 64], &[64]);
        start.wait();
        let mut keep = Vec::new();
        let mut y = x.clone();
        for i in 0..len {
            y = match i % 3 {
                0 => m.silu_forward(&y),
                1 => m.mul_forward(&y, &c),
                _ => m.residual_add_forward(&y, &x),
            }
            .expect("chain op");
            if i % 50 == 49 {
                keep.push(y.clone());
            }
        }
        keep.push(y);
        keep.iter()
            .map(|t| {
                let h = t.to_host(&Budget::new(1 << 20)).expect("read");
                h.to_f32_vec()
                    .expect("f32")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect()
    }

    /// Overlap commits with both command allocators in flight: six threads
    /// record long chains of tiny ops on one backend with no wait between
    /// them, and every thread's bits equal a serial run with overlap off.
    #[test]
    fn overlap_commits_from_many_threads_match_a_serial_run_bit_for_bit() {
        const THREADS: u32 = 6;
        const LEN: usize = 1000;
        watchdog(300, || {
            let serial = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            tune(&serial, Some(usize::MAX), None, (0, 0));
            let one = std::sync::Barrier::new(1);
            let want: Vec<_> = (0..THREADS).map(|i| chain(&serial, i, LEN, &one)).collect();
            assert_eq!(pending(&serial), None);
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let start = Arc::new(std::sync::Barrier::new(THREADS as usize));
            let handles: Vec<_> = (0..THREADS)
                .map(|i| {
                    let (m, start) = (m.clone(), Arc::clone(&start));
                    thread::spawn(move || chain(&m, i, LEN, &start))
                })
                .collect();
            for (i, h) in handles.into_iter().enumerate() {
                let got = h.join().expect("chain thread");
                assert!(
                    got == want[i],
                    "thread {i}: bits differ from the serial run"
                );
            }
            assert_eq!(pending(&m), None);
        });
    }

    /// The GDN forward charges tessl's per-call prep buffers and the backward
    /// tessl's workspace, both by tessl's own figures, so a tessl layout
    /// change cannot leave the budget short. Each op runs under a fresh
    /// budget whose peak is its outputs plus that scratch: T off the 64-token
    /// chunk, and more than one batch row and head.
    #[test]
    fn gdn_charges_follow_tessls_own_scratch_figures() {
        use tessl::gdn_train::{
            gdn_train_forward_transient_bytes, GdnTrainDims, GdnTrainWorkspace,
        };
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let bytes = |ts: &[&Tensor]| -> u64 {
            ts.iter()
                .map(|t| 4 * t.shape().iter().product::<usize>() as u64)
                .sum()
        };
        for (b, t, h, dv) in [(1usize, 130usize, 2usize, 32usize), (2, 70, 1, 16)] {
            let dk = METAL_GDN_KEY_DIM;
            let rows = b * t * h;
            let q = put(&m, &vec![0.1; rows * dk], &[b, t, h, dk]);
            let k = put(&m, &vec![0.2; rows * dk], &[b, t, h, dk]);
            let v = put(&m, &vec![0.3; rows * dv], &[b, t, h, dv]);
            let g = put(&m, &vec![-0.1; rows], &[b, t, h]);
            let beta = put(&m, &vec![0.5; rows], &[b, t, h]);
            let d_o = put(&m, &vec![0.1; rows * dv], &[b, t, h, dv]);
            let x = GdnInputs {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                initial_state: None,
                cu_seqlens: None,
            };
            let dims = GdnTrainDims {
                batch: b as u32,
                seq: t as u32,
                heads: h as u32,
                v_dim: dv as u32,
            };

            let fb = Budget::new(1 << 30);
            let f = m
                .with_budget(fb.clone())
                .chunked_gdn_forward(x)
                .expect("forward");
            let prep = gdn_train_forward_transient_bytes(dims, h as u32).div_ceil(4) * 4;
            assert!(prep > 0, "tessl's chunked forward allocates prep buffers");
            assert_eq!(
                fb.peak_bytes(),
                bytes(&[&f.output, &f.final_state, &f.checkpoints]) + prep,
                "forward {b}x{t}x{h}x{dv}: outputs plus tessl's transient bytes"
            );

            let bb = Budget::new(1 << 30);
            let gr = m
                .with_budget(bb.clone())
                .chunked_gdn_backward(x, &f.checkpoints, &d_o, None)
                .expect("backward");
            let ws = GdnTrainWorkspace::bytes_for(dims) as u64;
            assert_eq!(
                bb.peak_bytes(),
                bytes(&[&gr.q, &gr.k, &gr.v, &gr.g, &gr.beta]) + ws,
                "backward {b}x{t}x{h}x{dv}: outputs plus tessl's workspace"
            );
        }
    }

    /// One GDN forward and backward (key dim 128, two value slices, T 130,
    /// an initial state and a final-state gradient), downloaded as bits.
    fn gdn_round(m: &MetalBackend, seed: u32) -> Vec<Vec<u32>> {
        let (b, t, h, dk, dv) = (1usize, 130usize, 2usize, METAL_GDN_KEY_DIM, 32usize);
        let vals = |n: usize, k: u32, lo: f32, hi: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = (i as u32)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(seed ^ k)
                        >> 8;
                    lo + (hi - lo) * (x as f32 / (1u32 << 24) as f32)
                })
                .collect()
        };
        let rows = b * t * h;
        let q = put(m, &vals(rows * dk, 1, -1.0, 1.0), &[b, t, h, dk]);
        let k = put(m, &vals(rows * dk, 2, -1.0, 1.0), &[b, t, h, dk]);
        let v = put(m, &vals(rows * dv, 3, -1.0, 1.0), &[b, t, h, dv]);
        let g = put(m, &vals(rows, 4, -1.0, -0.05), &[b, t, h]);
        let beta = put(m, &vals(rows, 5, 0.1, 0.9), &[b, t, h]);
        let s0 = put(m, &vals(b * h * dk * dv, 6, -0.5, 0.5), &[b, h, dk, dv]);
        let d_o = put(m, &vals(rows * dv, 7, -1.0, 1.0), &[b, t, h, dv]);
        let d_fin = put(m, &vals(b * h * dk * dv, 8, -1.0, 1.0), &[b, h, dk, dv]);
        let x = GdnInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: Some(&s0),
            cu_seqlens: None,
        };
        let f = m.chunked_gdn_forward(x).expect("gdn forward");
        let gr = m
            .chunked_gdn_backward(x, &f.checkpoints, &d_o, Some(&d_fin))
            .expect("gdn backward");
        let ds0 = gr.initial_state.expect("ds0");
        let bits = |t: &Tensor| -> Vec<u32> {
            let host = m.download(t).expect("download");
            host.to_f32_vec()
                .expect("f32")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        [
            &f.output,
            &f.final_state,
            &f.checkpoints,
            &gr.q,
            &gr.k,
            &gr.v,
            &gr.g,
            &gr.beta,
            &ds0,
        ]
        .into_iter()
        .map(bits)
        .collect()
    }

    /// The backward's tessl workspace is dropped when its command returns,
    /// before the GPU has run it. tessl recycles such a buffer only after a
    /// waited commit; this attacks that from the other side: an unwaited
    /// commit after every dispatch, a waited one whenever anything was
    /// allocated since the last, other ops allocating between rounds, and
    /// rounds on six threads at once. Every round must keep the bits of an
    /// unstressed run.
    #[test]
    fn gdn_bits_survive_forced_commits_recycling_and_threads() {
        watchdog(600, || {
            // One round: allocate and drop first, so a recycled workspace
            // buffer would be handed to someone else, then the GDN round.
            let body = |m: &MetalBackend| {
                let junk = put(m, &vec![0.25; 1 << 16], &[1 << 16]);
                drop(m.silu_forward(&junk).expect("silu"));
                gdn_round(m, 11)
            };
            let calm = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            tune(&calm, Some(usize::MAX), None, (0, 0));
            let before = calm.waits();
            let want = body(&calm);
            let calm_round = calm.waits() - before;
            assert_eq!(pending(&calm), None);

            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            tune(&m, Some(1), None, (0, 0));
            m.set_mem_cap(1).expect("1-byte memory cap");
            let before = m.waits();
            for round in 0..12 {
                assert!(body(&m) == want, "round {round}: bits changed");
            }
            // The same body waits a fixed number of times untuned (each
            // download waits). Only the tune's 1-byte cap can add waits, so
            // equality would mean the stress never happened.
            let forced = m.waits() - before;
            assert!(
                forced > 12 * calm_round,
                "{forced} waited commits over 12 tuned rounds; one untuned round makes {calm_round}"
            );
            assert_eq!(pending(&m), None);
            let start = Arc::new(std::sync::Barrier::new(6));
            let handles: Vec<_> = (0..6)
                .map(|_| {
                    let (m, start) = (m.clone(), Arc::clone(&start));
                    thread::spawn(move || {
                        start.wait();
                        (0..3).map(|_| gdn_round(&m, 11)).collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in handles {
                for got in h.join().expect("gdn thread") {
                    assert!(got == want, "a concurrent round changed bits");
                }
            }
            assert_eq!(pending(&m), None);
        });
    }

    /// An allocation that fails as an exhausted device is retried after a
    /// waited commit, at every allocation the GDN round makes; a failure
    /// that persists is `CapacityExceeded`, leaves no fault pending and
    /// returns every budget charge.
    #[test]
    fn gdn_survives_or_cleanly_refuses_failed_allocations() {
        watchdog(600, || {
            let calm = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let want = gdn_round(&calm, 12);
            for skip in 0..24u32 {
                let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
                tune(&m, None, None, (skip, 1));
                assert!(
                    gdn_round(&m, 12) == want,
                    "skip {skip}: a retried allocation changed bits"
                );
                assert_eq!(pending(&m), None);
            }
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let host = Budget::new(1 << 24);
            let up = |n: usize, shape: &[usize]| {
                m.upload(&Tensor::from_f32(&vec![0.5; n], shape, &host).expect("host"))
                    .expect("upload")
            };
            let (t, dk, dv) = (70usize, METAL_GDN_KEY_DIM, 16usize);
            let q = up(t * dk, &[1, t, 1, dk]);
            let v = up(t * dv, &[1, t, 1, dv]);
            let g = up(t, &[1, t, 1]);
            let base = m.budget().live_bytes().expect("live");
            tune(&m, None, None, (0, u32::MAX));
            let r = m.chunked_gdn_forward(GdnInputs {
                q: &q,
                k: &q,
                v: &v,
                g: &g,
                beta: &g,
                initial_state: None,
                cu_seqlens: None,
            });
            assert!(
                matches!(r, Err(OjasError::CapacityExceeded { .. })),
                "{r:?}"
            );
            tune(&m, None, None, (0, 0));
            assert_eq!(pending(&m), None);
            assert_eq!(m.budget().live_bytes().expect("live"), base);
        });
    }

    /// The pool cache is capped from the budget when the backend opens (a
    /// quarter, at most 1 GiB; tessl's default is 2 GiB whatever the
    /// budget), the probe reports that cap, and a trim recycles first,
    /// keeps the cap, and leaves the backend computing.
    #[test]
    fn the_pool_cache_is_capped_from_the_budget_and_trims() {
        use ojas_device::{MemoryProbe, MemoryReport};
        watchdog(120, || {
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let mem = m.memory().expect("memory");
            assert_eq!(mem.pool_cache_cap, 1 << 28, "{mem:?}");
            assert_eq!(mem.mem_cap, 1 << 28, "{mem:?}");
            assert_eq!(
                mem.pool_cache_bytes(),
                MemoryReport::Known(3 << 28),
                "the pool cap and two memory caps, each a quarter of the budget"
            );
            let x = put(&m, &vec![0.5; 1 << 20], &[1 << 20]);
            drop(m.silu_forward(&x).expect("silu"));
            let before = m.wait_counts().recycle;
            m.trim_pool().expect("trim");
            assert_eq!(m.wait_counts().recycle, before + 1, "a trim recycles first");
            assert_eq!(m.memory().expect("memory").pool_cache_cap, 1 << 28);
            // A session planned down (capi rebinds with `with_budget`) keeps
            // the cap its device enforces, which is the cap the plan set
            // aside when it chose the smaller budget.
            let planned = m.with_budget(Budget::new(1 << 20));
            assert_eq!(planned.memory().expect("memory").pool_cache_cap, 1 << 28);
            let y = m.silu_forward(&x).expect("silu after a trim");
            assert_eq!(y.shape(), x.shape());
            assert_eq!(pending(&m), None);
            let big = MetalBackend::new(Budget::new(16 << 30)).expect("Metal device");
            assert_eq!(big.memory().expect("memory").pool_cache_cap, 1 << 30);
        });
    }

    /// The cost of the pool cap a backend now opens with (a quarter of its
    /// budget, at most 1 GiB) against tessl's 2 GiB default, at the case it
    /// can matter: each step frees more temporaries than the cap holds, so
    /// the capped pool misses and allocates afresh where the default reuses.
    /// A 1 GiB budget (cap 256 MiB); each step makes eight 64 MiB outputs
    /// (512 MiB) and drops them before the next. Interleaved A/B rounds,
    /// min of the steps in each. A measurement, not a pass/fail: run with
    /// `--ignored --nocapture` under the machine lock.
    #[test]
    #[ignore = "timing benchmark, not a pass/fail; run with --ignored --nocapture under the machine lock"]
    fn bench_the_pool_cap_against_the_tessl_default() {
        use std::time::{Duration, Instant};
        const N: usize = 16 << 20;
        let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
        let opened = m.memory().expect("memory").pool_cache_cap as usize;
        let x = put(&m, &vec![0.5; N], &[N]);
        let tiny = put(&m, &[0.5; 64], &[64]);
        let step = |m: &MetalBackend| {
            let t = Instant::now();
            let outs: Vec<Tensor> = (0..8).map(|_| m.silu_forward(&x).expect("silu")).collect();
            m.sync().expect("sync");
            let took = t.elapsed();
            // Freed buffers reach tessl's pool only at a waited commit, so
            // one more (untimed) puts these back before the next step asks.
            drop(outs);
            drop(m.silu_forward(&tiny).expect("silu"));
            m.sync().expect("sync");
            took
        };
        let set = |bytes: usize| {
            let r = m.link.call(Cmd::SetPoolCap { bytes });
            assert!(matches!(r, Ok(Reply::Done)), "{r:?}");
        };
        let (mut capped, mut default) = (Duration::MAX, Duration::MAX);
        for round in 0..6 {
            for (cap, best) in [(opened, &mut capped), (2 << 30, &mut default)] {
                // Each side starts from an empty pool and warms it once.
                set(0);
                set(cap);
                step(&m);
                for _ in 0..5 {
                    *best = (*best).min(step(&m));
                }
            }
            eprintln!(
                "round {round}: cap {} MiB {:.2} ms, tessl default 2048 MiB {:.2} ms",
                opened >> 20,
                capped.as_secs_f64() * 1e3,
                default.as_secs_f64() * 1e3
            );
        }
        eprintln!(
            "pool cap {} MiB vs 2048 MiB, min step: {:.2} ms vs {:.2} ms ({:.2}x)",
            opened >> 20,
            capped.as_secs_f64() * 1e3,
            default.as_secs_f64() * 1e3,
            capped.as_secs_f64() / default.as_secs_f64()
        );
        assert_eq!(pending(&m), None);
    }

    /// An allocation still refused after the recycling commit is tried once
    /// more with the pool cache released. A refusal past that reports the
    /// device's working set as the cap and what the device holds as live:
    /// before, `live` was always 0.
    #[test]
    fn a_failed_allocation_retries_after_a_trim_and_reports_live_bytes() {
        watchdog(120, || {
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let x = put(&m, &vec![0.5; 1 << 16], &[1 << 16]);
            let before = m.wait_counts().recycle;
            tune(&m, None, None, (0, 2));
            let y = m.silu_forward(&x).expect("the third try allocates");
            assert_eq!(m.wait_counts().recycle, before + 1);
            drop(y);
            tune(&m, None, None, (0, u32::MAX));
            let ws = m.memory().expect("memory").recommended_working_set;
            let live_before = m.budget().live_bytes().expect("live");
            match m.silu_forward(&x) {
                Err(OjasError::CapacityExceeded {
                    requested,
                    cap,
                    live,
                    ..
                }) => {
                    assert_eq!(requested, 4 << 16);
                    assert_eq!(cap, ws);
                    assert!(live >= 4 << 16, "live {live}: x is held on the device");
                }
                other => panic!("{other:?}"),
            }
            tune(&m, None, None, (0, 0));
            assert_eq!(pending(&m), None);
            assert_eq!(m.budget().live_bytes().expect("live"), live_before);
        });
    }

    /// A `U32` upload behind recorded work allocates through the same
    /// retries: a refusal is retried after a recycling commit, never as an
    /// upload wait, and a refusal that persists is `CapacityExceeded` that
    /// returns the budget charge.
    #[test]
    fn an_id_upload_behind_recorded_work_retries_and_refuses_like_any_allocation() {
        watchdog(120, || {
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let x = put(&m, &[0.5; 1024], &[1024]);
            let want: Vec<u32> = (0..1u32 << 18)
                .map(|i| i.wrapping_mul(2_654_435_761))
                .collect();
            let ids = Tensor::from_u32(&want, &[want.len()], &Budget::new(1 << 30)).expect("host");
            let _recorded = m.silu_forward(&x).expect("recorded");
            let before = m.wait_counts();
            tune(&m, None, None, (0, 1));
            let d = m.upload(&ids).expect("the retry allocates");
            let after = m.wait_counts();
            assert_eq!(after.recycle, before.recycle + 1);
            assert_eq!(after.upload, before.upload);
            let got = m.download(&d).expect("download");
            assert_eq!(got.u32_slice().expect("u32"), want.as_slice());

            let _recorded = m.silu_forward(&x).expect("recorded");
            tune(&m, None, None, (0, u32::MAX));
            let live_before = m.budget().live_bytes().expect("live");
            let before = m.wait_counts();
            match m.upload(&ids) {
                Err(OjasError::CapacityExceeded { requested, .. }) => {
                    assert_eq!(requested, 4 << 18);
                }
                other => panic!("{other:?}"),
            }
            assert_eq!(m.wait_counts().upload, before.upload);
            tune(&m, None, None, (0, 0));
            assert_eq!(pending(&m), None);
            assert_eq!(m.budget().live_bytes().expect("live"), live_before);
        });
    }

    /// `kv_cache_write`'s range refusal happens on the host, before any
    /// command: on a poisoned backend, where every command that reaches the
    /// device answers `Poisoned`, it is still `OutOfRange`. A write in range
    /// reaches the device and is `Poisoned`, which shows the probe can tell.
    #[test]
    fn a_kv_write_past_capacity_is_refused_before_any_dispatch() {
        watchdog(60, || {
            let host = Budget::new(1 << 20);
            let m = MetalBackend::new(Budget::new(1 << 20)).expect("Metal device");
            let up = |n: usize, shape: &[usize]| {
                m.upload(&Tensor::from_f32(&vec![0.5; n], shape, &host).expect("host"))
                    .expect("upload")
            };
            let mut cache = up(2 * 4 * 3, &[1, 4, 2, 3]);
            let src = up(2 * 2 * 3, &[1, 2, 2, 3]);
            let too_long = up(5 * 2 * 3, &[1, 5, 2, 3]);
            let injected = m.link.call(Cmd::InjectPanic);
            assert!(injected.is_err(), "{injected:?}");
            // The cache is a ring: only more positions than slots, or an
            // `at + Tn` that overflows, is refused.
            for (what, src, at) in [
                ("Tn > Tcap", &too_long, 0usize),
                ("at + Tn overflows", &src, usize::MAX),
            ] {
                let r = m.kv_cache_write(&mut cache, src, at);
                assert!(
                    matches!(r, Err(OjasError::OutOfRange { .. })),
                    "{what}: {r:?}"
                );
            }
            // In range, wrapping or not, reaches the poisoned device.
            for at in [2usize, 3] {
                let r = m.kv_cache_write(&mut cache, &src, at);
                assert!(matches!(r, Err(OjasError::Poisoned)), "at {at}: {r:?}");
            }
        });
    }

    /// `set_mem_cap` validates its argument on the host, before any command
    /// (ft-580e6c40): on a poisoned backend, where every command that reaches
    /// the device answers `Poisoned`, a zero or over-budget cap is still
    /// `OutOfRange`. A cap in range reaches the device and is `Poisoned`,
    /// which shows the probe can tell. Reading the cap is no command either,
    /// so a poisoned backend still reports the one it had.
    #[test]
    fn a_refused_mem_cap_is_out_of_range_on_a_poisoned_backend_too() {
        watchdog(60, || {
            let m = MetalBackend::new(Budget::new(1 << 20)).expect("Metal device");
            let opened = 1u64 << 18;
            assert_eq!(m.mem_cap().expect("mem_cap"), opened);
            let injected = m.link.call(Cmd::InjectPanic);
            assert!(injected.is_err(), "{injected:?}");
            for bytes in [0u64, (1 << 20) + 1, u64::MAX] {
                let r = m.set_mem_cap(bytes);
                assert!(
                    matches!(
                        r,
                        Err(OjasError::OutOfRange {
                            op: "set_mem_cap",
                            ..
                        })
                    ),
                    "{bytes}: {r:?}"
                );
            }
            let r = m.set_mem_cap(1 << 19);
            assert!(matches!(r, Err(OjasError::Poisoned)), "{r:?}");
            assert_eq!(
                m.mem_cap().expect("a poisoned backend reports its cap"),
                opened
            );
        });
    }

    /// `set_overlap_dispatches` refuses zero before any command, and a count
    /// of 1 (an unwaited commit after every dispatch) keeps the bits of a run
    /// that never commits early, across several chains on one backend.
    #[test]
    fn set_overlap_dispatches_refuses_zero_and_keeps_the_bits() {
        const LEN: usize = 300;
        watchdog(300, || {
            let serial = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            tune(&serial, Some(usize::MAX), None, (0, 0));
            let one = std::sync::Barrier::new(1);
            let want: Vec<_> = (0..3).map(|i| chain(&serial, i, LEN, &one)).collect();
            let m = MetalBackend::new(Budget::new(1 << 30)).expect("Metal device");
            let r = m.set_overlap_dispatches(0);
            assert!(
                matches!(
                    r,
                    Err(OjasError::OutOfRange {
                        op: "set_overlap_dispatches",
                        ..
                    })
                ),
                "{r:?}"
            );
            m.set_overlap_dispatches(1).expect("overlap 1");
            for (i, w) in want.iter().enumerate() {
                let got = chain(&m, i as u32, LEN, &one);
                assert!(got == *w, "chain {i}: bits differ from the serial run");
            }
            assert_eq!(pending(&m), None);
        });
    }

    fn vision_dims() -> AttentionDims {
        AttentionDims {
            batch: 1,
            heads: 16,
            kv_heads: 16,
            q_len: 5184,
            kv_len: 5184,
            head_dim: 64,
            causal: false,
            window: None,
            radius: None,
            bias: None,
            mask: None,
            allow_neg_inf_bias: false,
            key_lens: false,
            cu_seqlens: false,
        }
    }

    #[test]
    fn unified_tensorops_covers_all_valid_attention_shapes() {
        let base = vision_dims();
        for d in [16usize, 32, 48, 64, 128, 256, 320, 512] {
            let dims = AttentionDims {
                head_dim: d,
                ..base
            };
            let g = attn_launch("test", &dims, true).expect("valid launch");
            assert!(
                tensorops_attn_covers(&g),
                "d={d} covered by unified TensorOps"
            );
        }
        // Empty queries/keys are not covered by TensorOps tile dispatch.
        let empty = AttentionDims {
            q_len: 0,
            kv_len: 0,
            ..base
        };
        let g = attn_launch("test", &empty, true).expect("empty");
        assert!(!tensorops_attn_covers(&g));
        // Head dim 513 is refused even with allow_512.
        assert!(matches!(
            attn_launch(
                "test",
                &AttentionDims {
                    head_dim: 513,
                    ..base
                },
                true,
            ),
            Err(OjasError::UnsupportedHeadDim {
                head_dim: 513,
                limit: 512,
            })
        ));
    }

    /// The options' scale, radius and dead-row rule reach the launch cleanly.
    #[test]
    fn the_launch_extras_follow_the_options() {
        let base = AttentionDims {
            q_len: 64,
            kv_len: 64,
            head_dim: 64,
            ..vision_dims()
        };
        let plain = attn_extra("test", &base, None).expect("default");
        assert_eq!(plain.scale.to_bits(), (1.0f32 / 64f32.sqrt()).to_bits());
        assert_eq!((plain.radius, plain.dead_rows), (0, false));

        let one = attn_extra("test", &base, Some(1.0)).expect("explicit scale");
        assert_eq!(one.scale, 1.0);

        let banded = attn_extra(
            "test",
            &AttentionDims {
                radius: Some(512),
                ..base
            },
            None,
        )
        .expect("radius");
        assert_eq!(banded.radius, 512);

        let lens = AttentionDims {
            key_lens: true,
            ..base
        };
        assert!(attn_extra("test", &lens, None).expect("lens").dead_rows);
        let cross = AttentionDims { q_len: 32, ..lens };
        let cross = attn_extra("test", &cross, None).expect("cross lens");
        assert!(!cross.dead_rows, "a cross-attention length has no dead row");

        let masked = attn_extra(
            "test",
            &AttentionDims {
                mask: Some(ojas_core::AttentionMask {
                    batch: 1,
                    heads: 1,
                    queries: 1,
                }),
                ..base
            },
            None,
        )
        .expect("mask");
        assert!(masked.has_mask);

        assert!(matches!(
            attn_extra("test", &base, Some(f32::NAN)),
            Err(OjasError::NonFinite { .. })
        ));
    }

    /// Every key range of the unified split-K planner is a whole number of
    /// `ATT_FWD_BK` (64) tiles, none is empty, and together they cover `Tk`
    /// across all head dimensions up to 512.
    #[test]
    fn the_split_ranges_cover_every_key_with_none_empty() {
        for d in [16u32, 32, 64, 128, 256, 512] {
            for bh in [1u32, 2, 16, 64, 1000] {
                for q_len in [1u32, 4, 32, 128, 5184] {
                    for kv_len in [1u32, 63, 64, 65, 128, 1000, 4096, 20000] {
                        let g = AttnGeom {
                            bh,
                            heads: 1,
                            rep: 1,
                            q_len,
                            kv_len,
                            d,
                            causal: false,
                            window: 0,
                            bias: None,
                            mask: None,
                            has_lens: false,
                            splits: 0,
                            per_split: 0,
                            tensorops: true,
                            bf16_native: false,
                        };
                        if let Some((splits, per_split)) = splitk_plan(&g, false) {
                            let at = format!("bh {bh} Tq {q_len} Tk {kv_len} d {d}");
                            assert!((2..=XATTN_MAX_SPLITS).contains(&splits), "{at}: {splits}");
                            assert_eq!(per_split % XATTN_TILE, 0, "{at}");
                            assert!(
                                u64::from(splits) * u64::from(per_split) >= u64::from(kv_len),
                                "{at}: the ranges drop keys"
                            );
                            assert!(
                                u64::from(splits - 1) * u64::from(per_split) < u64::from(kv_len),
                                "{at}: the last range is empty"
                            );
                        }
                    }
                }
            }
        }
    }

    /// adversarial 757madv: a tiny reported figure is a real (zero) limit.
    #[test]
    fn adv_ws_tiny_figure_waits_zero_figure_does_not_huge_figure_does_not() {
        let m = MetalBackend::new(Budget::new(4 << 30)).expect("Metal device");
        let one = put(&m, &[0.5], &[1]);
        m.sync().expect("settle");
        m.set_mem_cap(4 << 30).expect("cap");
        let big = put(&m, &vec![0.5; 8 << 20], &[8 << 20]);
        let mut seen = Vec::new();
        for (label, fig) in [
            ("1", Some(1u64)),
            ("0", Some(0)),
            ("max", Some(u64::MAX)),
            ("3", Some(3)),
            ("4", Some(4)),
        ] {
            tune(&m, None, fig, (0, 0));
            let before = m.wait_counts().working_set;
            let kept: Vec<Tensor> = (0..12)
                .map(|_| m.silu_forward(&big).expect("big"))
                .collect();
            for _ in 0..200 {
                drop(m.silu_forward(&one).expect("tiny"));
            }
            let d = m.wait_counts().working_set - before;
            eprintln!("ADV ws figure {label}: working_set waits {d}");
            seen.push((label, d));
            drop(kept);
            m.sync().expect("sync");
        }
        eprintln!("ADV ws summary {seen:?}");
    }
}

#[cfg(test)]
mod portable_tests {
    use std::sync::{mpsc, Arc};

    use ojas_core::{
        AdamWBatchEntry, AdamWConfig, AffineSpec, AttentionOpts, BackendCore, BackendFloat,
        BackendInt, BackendModule, BackendOptim, Budget, CeChunk, CeGrads, Conv2dParams,
        ConvTranspose2dParams, DType, GdnInputs, MuonNs5Config, Numerics, OjasError, Tensor,
    };

    use super::{
        ExecutionPolicy, MetalBackend, MetalNumerics, METAL_EXACT_OPS,
        METAL_STRICT_EXACT_SUPPORTED_OPS, METAL_SUPPORTED_OPS,
    };
    use crate::link::{AttentionPrecision, CancelState, Conv2dTensorOps, DeviceInfo, Link, Waits};

    fn dummy_backend() -> MetalBackend {
        let budget = Budget::new(1 << 20);
        let waits = Arc::new(Waits::default());
        let cancel = Arc::new(CancelState::default());
        let (tx, _rx) = mpsc::channel();
        let device = DeviceInfo {
            name: "stub-metal".to_string(),
            tensorops: true,
        };
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));
        MetalBackend {
            link,
            budget,
            policy: ExecutionPolicy::new(
                Numerics::Fast,
                false,
                Conv2dTensorOps::Off,
                AttentionPrecision::F32,
            ),
        }
    }

    #[test]
    fn metal_numerics_modes_and_capabilities() {
        let fast = dummy_backend();
        assert_eq!(fast.numerics(), Numerics::Fast);
        assert_eq!(fast.metal_numerics(), MetalNumerics::Fast);
        assert_eq!(fast.capabilities().supported_ops, METAL_SUPPORTED_OPS);
        assert!(fast.capabilities().exact_ops.is_empty());

        let partial = fast.clone().with_fixed_order_gemm();
        assert_eq!(partial.numerics(), Numerics::Fast);
        assert_eq!(partial.metal_numerics(), MetalNumerics::FixedOrderGemm);
        assert_eq!(partial.capabilities().supported_ops, METAL_SUPPORTED_OPS);
        assert!(partial.capabilities().exact_ops.is_empty());
        assert!(!partial.with_bf16_accumulation(true).bf16_accumulation());
        assert_eq!(
            partial
                .with_conv2d_tensorops(Conv2dTensorOps::F16)
                .conv2d_tensorops(),
            Conv2dTensorOps::Off
        );

        let strict = fast.with_numerics(Numerics::Exact);
        assert_eq!(strict.numerics(), Numerics::Exact);
        assert_eq!(strict.metal_numerics(), MetalNumerics::StrictExact);
        assert_eq!(
            strict.capabilities().supported_ops,
            METAL_STRICT_EXACT_SUPPORTED_OPS
        );
        assert_eq!(strict.capabilities().exact_ops, METAL_EXACT_OPS);
        assert!(!strict.with_bf16_accumulation(true).bf16_accumulation());
        assert_eq!(
            strict
                .with_conv2d_tensorops(Conv2dTensorOps::F16)
                .conv2d_tensorops(),
            Conv2dTensorOps::Off
        );
    }

    #[test]
    fn affine_and_fp8_dequant_are_native_metal_ops_with_placement_checks() {
        let b = dummy_backend();
        let budget = b.budget();

        // All AffineSpec group sizes (32, 64, 128, 256) are natively supported on Metal
        // and must validate device placement rather than failing with Unsupported or
        // downloading to host CPU.
        for &gs in &[32usize, 64, 128, 256] {
            for &bits in &[4u32, 8u32] {
                let spec = ojas_core::AffineSpec::new(bits, gs).unwrap();
                let words = spec.words_per_group();
                let packed = Tensor::from_u32(&vec![0u32; words], &[1, words], budget).unwrap();
                let scales = Tensor::from_bf16_bits(&[0x3f80u16], &[1, 1], budget).unwrap();
                let biases = Tensor::from_bf16_bits(&[0u16], &[1, 1], budget).unwrap();
                let err = b
                    .dequant_affine_bf16(&packed, &scales, &biases, spec)
                    .expect_err("host tensors must fail placement check");
                assert!(
                    matches!(
                        err,
                        OjasError::Placement {
                            op: "dequant_affine_bf16",
                            ..
                        }
                    ),
                    "expected OjasError::Placement for gs={gs} bits={bits}, got {err:?}"
                );
            }
        }

        // FP8 dequantization is natively supported on Metal and listed in METAL_SUPPORTED_OPS.
        assert!(
            METAL_SUPPORTED_OPS.contains(&"dequant_fp8_bf16"),
            "dequant_fp8_bf16 must be listed in METAL_SUPPORTED_OPS"
        );
        let fp8_spec = ojas_core::Fp8Spec::g64();
        let data = Tensor::from_fp8_e4m3_bits(&[0u8; 64], &[1, 64], budget).unwrap();
        let scales = Tensor::from_bf16_bits(&[0x3f80u16], &[1, 1], budget).unwrap();
        let err = b
            .dequant_fp8_bf16(&data, &scales, fp8_spec)
            .expect_err("host tensors must fail placement check");
        assert!(
            matches!(
                err,
                OjasError::Placement {
                    op: "dequant_fp8_bf16",
                    ..
                }
            ),
            "expected OjasError::Placement, got {err:?}"
        );
    }

    #[test]
    fn benchmark_numerics_metadata_records_subnormal_ftz_and_exact_scope() {
        let meta = MetalBackend::benchmark_numerics_metadata(Numerics::Exact, Conv2dTensorOps::Off);
        assert_eq!(meta.numerics, Numerics::Exact);
        assert_eq!(meta.subnormals, ojas_core::SubnormalMode::FlushToZero);
        assert!(meta.subnormals_flushed_to_zero);
        assert_eq!(meta.exact_ops, METAL_EXACT_OPS);
        assert_eq!(meta.supported_ops, METAL_STRICT_EXACT_SUPPORTED_OPS);
        assert!(meta.caveat.contains("subnormal"));
    }

    #[test]
    fn strict_exact_refuses_every_non_exact_op_fail_closed() {
        let b = dummy_backend().with_numerics(Numerics::Exact);
        let t = Tensor::from_f32(&[1.0], &[1], b.budget()).unwrap();
        let mut m = t.clone();
        let mut m2 = t.clone();
        let mut m3 = t.clone();
        let mut gs = [t.clone()];
        let gdn = GdnInputs {
            q: &t,
            k: &t,
            v: &t,
            g: &t,
            beta: &t,
            initial_state: None,
            cu_seqlens: None,
        };

        let check = |name: &str, res: Result<(), OjasError>| {
            assert!(
                matches!(res, Err(OjasError::Unsupported { .. })),
                "strict Exact {name} must return OjasError::Unsupported, got {res:?}"
            );
        };

        // Non-exact BackendFloat ops
        check("permute", b.permute(&t, &[0]).map(drop));
        check("concat", b.concat(&[&t, &t], 0).map(drop));
        check("slice", b.slice(&t, 0, 0, 1).map(drop));
        check("slice_backward", b.slice_backward(&t, &[1], 0, 0).map(drop));
        check("tanh_forward", b.tanh_forward(&t).map(drop));
        check("tanh_backward", b.tanh_backward(&t, &t).map(drop));
        check("reduce_sum", b.reduce_sum(&t, 0).map(drop));
        check(
            "reduce_sum_backward",
            b.reduce_sum_backward(&t, &[1], 0).map(drop),
        );
        check("reduce_mean", b.reduce_mean(&t, 0).map(drop));
        check(
            "reduce_mean_backward",
            b.reduce_mean_backward(&t, &[1], 0).map(drop),
        );
        check("swiglu_forward", b.swiglu_forward(&t, &t).map(drop));
        check("swiglu_backward", b.swiglu_backward(&t, &t, &t).map(drop));
        check("gelu_erf_forward", b.gelu_erf_forward(&t).map(drop));
        check("gelu_erf_backward", b.gelu_erf_backward(&t, &t).map(drop));
        check("gelu_tanh_forward", b.gelu_tanh_forward(&t).map(drop));
        check("gelu_tanh_backward", b.gelu_tanh_backward(&t, &t).map(drop));
        check(
            "broadcast_add_forward",
            b.broadcast_add_forward(&t, &t).map(drop),
        );
        check(
            "broadcast_add_backward",
            b.broadcast_add_backward(&t, &t, &t).map(drop),
        );
        check(
            "broadcast_mul_forward",
            b.broadcast_mul_forward(&t, &t).map(drop),
        );
        check(
            "broadcast_mul_backward",
            b.broadcast_mul_backward(&t, &t, &t).map(drop),
        );
        check("seq_mean_forward", b.seq_mean_forward(&t, &t).map(drop));
        check(
            "seq_mean_backward",
            b.seq_mean_backward(&t, &t, &t).map(drop),
        );
        check(
            "l2_normalize_forward",
            b.l2_normalize_forward(&t, 1e-12).map(drop),
        );
        check(
            "l2_normalize_backward",
            b.l2_normalize_backward(&t, &t, 1e-12).map(drop),
        );
        check("clip_grad_norm", b.clip_grad_norm(&mut gs, 1.0).map(drop));

        // BackendInt ops
        check("argmax_rows", b.argmax_rows(&t).map(drop));
        check("topk_rows", b.topk_rows(&t, 1).map(drop));

        // Non-exact BackendModule ops
        check("embedding_forward", b.embedding_forward(&t, &t).map(drop));
        check(
            "embedding_backward",
            b.embedding_backward(&t, &t, &t).map(drop),
        );
        check(
            "rope_half_split_forward",
            b.rope_half_split_forward(&t, &t, &t).map(drop),
        );
        check(
            "rope_half_split_backward",
            b.rope_half_split_backward(&t, &t, &t).map(drop),
        );
        check(
            "rms_qk_norm_forward",
            b.rms_qk_norm_forward(&t, &t, &t, &t, 1e-6).map(drop),
        );
        check(
            "rms_qk_norm_backward",
            b.rms_qk_norm_backward(&t, &t, &t, &t, &t, &t, 1e-6)
                .map(drop),
        );
        check(
            "rms_qkv_norm_forward",
            b.rms_qkv_norm_forward(&t, &t, &t, None, None, 1e-6)
                .map(drop),
        );
        check(
            "causal_sdpa_backward_recompute",
            b.causal_sdpa_backward_recompute(&t, &t, &t, &t, None)
                .map(drop),
        );
        check(
            "attention_forward",
            b.attention_forward(&t, &t, &t, AttentionOpts::default())
                .map(drop),
        );
        check(
            "attention_forward_saving",
            b.attention_forward_saving(&t, &t, &t, AttentionOpts::default())
                .map(drop),
        );
        check(
            "attention_backward",
            b.attention_backward(&t, &t, &t, &t, &t, &t, AttentionOpts::default(), false)
                .map(drop),
        );
        check(
            "per_head_sigmoid_gate_forward",
            b.per_head_sigmoid_gate_forward(&t, &t, &t, &t).map(drop),
        );
        check(
            "per_head_sigmoid_gate_forward_saving",
            b.per_head_sigmoid_gate_forward_saving(&t, &t, &t, &t)
                .map(drop),
        );
        check(
            "per_head_sigmoid_gate_backward",
            b.per_head_sigmoid_gate_backward(&t, &t, &t, &t, &t)
                .map(drop),
        );
        check(
            "per_head_sigmoid_gate_backward_saved",
            b.per_head_sigmoid_gate_backward_saved(&t, &t, &t, &t, &t, &t)
                .map(drop),
        );
        check("chunked_gdn_forward", b.chunked_gdn_forward(gdn).map(drop));
        check(
            "chunked_gdn_backward",
            b.chunked_gdn_backward(gdn, &t, &t, None).map(drop),
        );
        check(
            "causal_conv1d_silu_forward",
            b.causal_conv1d_silu_forward(&t, &t).map(drop),
        );
        check(
            "causal_conv1d_silu_backward",
            b.causal_conv1d_silu_backward(&t, &t, &t).map(drop),
        );
        check(
            "gated_rms_norm_forward",
            b.gated_rms_norm_forward(&t, &t, &t, 1e-6).map(drop),
        );
        check(
            "gated_rms_norm_backward",
            b.gated_rms_norm_backward(&t, &t, &t, &t, 1e-6).map(drop),
        );
        check(
            "rope_partial_forward",
            b.rope_partial_forward(&t, &t, &t).map(drop),
        );
        check(
            "rope_partial_backward",
            b.rope_partial_backward(&t, &t, &t).map(drop),
        );
        check(
            "rope_interleaved_forward",
            b.rope_interleaved_forward(&t, &t, &t).map(drop),
        );
        check(
            "rope_interleaved_backward",
            b.rope_interleaved_backward(&t, &t, &t).map(drop),
        );
        check(
            "conv_transpose2d_forward",
            b.conv_transpose2d_forward(&t, &t, None, ConvTranspose2dParams::new())
                .map(drop),
        );
        check(
            "interpolate_bilinear_forward",
            b.interpolate_bilinear_forward(&t, [2, 2], false).map(drop),
        );
        check(
            "interpolate_bilinear_backward",
            b.interpolate_bilinear_backward(&t, &t, false).map(drop),
        );
        check(
            "group_norm_forward",
            b.group_norm_forward(&t, &t, &t, 1, 1e-5).map(drop),
        );
        check(
            "gdn_log_decay_forward",
            b.gdn_log_decay_forward(&t, &t, &t).map(drop),
        );
        check(
            "gdn_log_decay_backward",
            b.gdn_log_decay_backward(&t, &t, &t, &t).map(drop),
        );
        check(
            "value_residual_blend_forward",
            b.value_residual_blend_forward(&t, &t, &t).map(drop),
        );
        check(
            "value_residual_blend_backward",
            b.value_residual_blend_backward(&t, &t, &t, &t).map(drop),
        );
        check(
            "layer_norm_forward",
            b.layer_norm_forward(&t, &t, &t, 1e-6).map(drop),
        );
        check(
            "channel_layer_norm_forward",
            b.channel_layer_norm_forward(&t, &t, &t, 1e-6).map(drop),
        );
        check(
            "layer_norm_backward",
            b.layer_norm_backward(&t, &t, &t, &t, 1e-6).map(drop),
        );
        check(
            "channel_layer_norm_backward",
            b.channel_layer_norm_backward(&t, &t, &t, &t, 1e-6)
                .map(drop),
        );
        check(
            "linear_bias_backward",
            b.linear_bias_backward(&t, &t, &t, &t).map(drop),
        );
        check(
            "linear_cross_entropy_mean",
            b.linear_cross_entropy_mean(
                &t,
                &t,
                &t,
                None,
                CeChunk { rows: 1, cols: 1 },
                CeGrads::BOTH,
            )
            .map(drop),
        );
        check(
            "cached_attention_forward",
            b.cached_attention_forward(&t, &t, &t, 1, None).map(drop),
        );
        check("kv_cache_write", b.kv_cache_write(&mut m, &t, 0));
        check(
            "paged_kv_cache_write",
            b.paged_kv_cache_write(&mut m, &t, &t),
        );
        check(
            "paged_attention_forward",
            b.paged_attention_forward(&t, &t, &t, &t, &t, &t, None)
                .map(drop),
        );
        check(
            "dequant_affine_bf16",
            b.dequant_affine_bf16(&t, &t, &t, AffineSpec::q8())
                .map(drop),
        );
        check(
            "dequant_fp8_bf16",
            b.dequant_fp8_bf16(&t, &t, ojas_core::Fp8Spec::g64())
                .map(drop),
        );
        let mut entries = [AdamWBatchEntry {
            param: &mut m,
            grad: &t,
            moment1: &mut m2,
            moment2: &mut m3,
            config: AdamWConfig::nanolab(1e-3, 0.0),
        }];
        check("adamw_step_batch", b.adamw_step_batch(&mut entries, 1, 0.5));
        check("check_grads_finite", b.check_grads_finite(&[&t], None));
        check(
            "muon_ns5_step",
            b.muon_ns5_step(&mut m, &t, &mut m2, MuonNs5Config::nanolab_default()),
        );
        check(
            "max_pool2d_forward",
            b.max_pool2d_forward(&t, [2, 2], [2, 2]).map(drop),
        );
        check(
            "max_pool2d_backward",
            b.max_pool2d_backward(&t, &t, [2, 2], [2, 2]).map(drop),
        );
        check(
            "avg_pool2d_forward",
            b.avg_pool2d_forward(&t, [2, 2], [2, 2]).map(drop),
        );
        check(
            "avg_pool2d_backward",
            b.avg_pool2d_backward(&t, &t, [2, 2], [2, 2]).map(drop),
        );
        check(
            "batch_norm_forward",
            b.batch_norm_forward(&t, &t, &t, &t, &t, true, 0.1, 1e-5)
                .map(drop),
        );
        check(
            "batch_norm_backward",
            b.batch_norm_backward(&t, &t, &t, &t, &t, true).map(drop),
        );
        check(
            "conv2d_backward",
            b.conv2d_backward(&t, &t, None, &t, Conv2dParams::new())
                .map(drop),
        );
        check(
            "conv_transpose2d_backward",
            b.conv_transpose2d_backward(&t, &t, None, &t, ConvTranspose2dParams::new())
                .map(drop),
        );
        check("sub_forward", b.sub_forward(&t, &t).map(drop));
        check("sub_backward", b.sub_backward(&t, &t, &t).map(drop));
        check("div_forward", b.div_forward(&t, &t).map(drop));
        check("div_backward", b.div_backward(&t, &t, &t).map(drop));
        check("pow_forward", b.pow_forward(&t, 2.0).map(drop));
        check("pow_backward", b.pow_backward(&t, &t, 2.0).map(drop));
        check("sqrt_forward", b.sqrt_forward(&t).map(drop));
        check("sqrt_backward", b.sqrt_backward(&t, &t).map(drop));
        check("exp_forward", b.exp_forward(&t).map(drop));
        check("exp_backward", b.exp_backward(&t, &t).map(drop));
        check("log_forward", b.log_forward(&t).map(drop));
        check("log_backward", b.log_backward(&t, &t).map(drop));
        check(
            "dropout_forward",
            b.dropout_forward(&t, 0.1, 1, 2).map(drop),
        );
        check("dropout_backward", b.dropout_backward(&t, &t).map(drop));
        check(
            "group_norm_backward",
            b.group_norm_backward(&t, &t, &t, &t, 1, 1e-5).map(drop),
        );
        check("mse_loss_forward", b.mse_loss_forward(&t, &t).map(drop));
        check("mse_loss_backward", b.mse_loss_backward(&t, &t).map(drop));
        check("l1_loss_forward", b.l1_loss_forward(&t, &t).map(drop));
        check("l1_loss_backward", b.l1_loss_backward(&t, &t).map(drop));
        check(
            "huber_loss_forward",
            b.huber_loss_forward(&t, &t, 1.0).map(drop),
        );
        check(
            "huber_loss_backward",
            b.huber_loss_backward(&t, &t, 1.0).map(drop),
        );
        check("log_sigmoid_forward", b.log_sigmoid_forward(&t).map(drop));
        check(
            "log_sigmoid_backward",
            b.log_sigmoid_backward(&t, &t).map(drop),
        );
        check("log_softmax_forward", b.log_softmax_forward(&t).map(drop));
        check(
            "log_softmax_backward",
            b.log_softmax_backward(&t, &t).map(drop),
        );
        check("bce_loss_forward", b.bce_loss_forward(&t, &t).map(drop));
        check("bce_loss_backward", b.bce_loss_backward(&t, &t).map(drop));
        check(
            "bce_loss_with_opts_forward",
            b.bce_loss_with_opts_forward(&t, &t, ojas_core::BceOpts::default())
                .map(drop),
        );
        check(
            "bce_loss_with_opts_backward",
            b.bce_loss_with_opts_backward(&t, &t, None, ojas_core::BceOpts::default())
                .map(drop),
        );
        check(
            "bce_with_logits_forward",
            b.bce_with_logits_forward(&t, &t).map(drop),
        );
        check(
            "bce_with_logits_backward",
            b.bce_with_logits_backward(&t, &t).map(drop),
        );
        check(
            "bce_with_logits_with_opts_forward",
            b.bce_with_logits_with_opts_forward(&t, &t, ojas_core::BceOpts::default())
                .map(drop),
        );
        check(
            "bce_with_logits_with_opts_backward",
            b.bce_with_logits_with_opts_backward(&t, &t, None, ojas_core::BceOpts::default())
                .map(drop),
        );
        check("kl_div_forward", b.kl_div_forward(&t, &t).map(drop));
        check("kl_div_backward", b.kl_div_backward(&t, &t).map(drop));
        check(
            "nll_loss_forward",
            b.nll_loss_forward(&t, &t, None).map(drop),
        );
        check(
            "nll_loss_backward",
            b.nll_loss_backward(&t, &t, None).map(drop),
        );

        // Depthwise conv2d_forward (groups > 1) must also fail closed in strict Exact.
        let dw_x = Tensor::zeros(&[1, 3, 4, 4], DType::F32, b.budget()).unwrap();
        let dw_w = Tensor::zeros(&[3, 1, 3, 3], DType::F32, b.budget()).unwrap();
        let dw_params = Conv2dParams {
            groups: 3,
            ..Conv2dParams::new()
        };
        check(
            "conv2d_forward(depthwise)",
            b.conv2d_forward(&dw_x, &dw_w, None, dw_params).map(drop),
        );
    }

    #[test]
    fn native_kv_and_paged_ops_refuse_host_operands_without_fallback() {
        let b = dummy_backend();
        let caps = b.capabilities();
        assert!(
            caps.supported_ops.contains(&"paged_kv_cache_write"),
            "paged_kv_cache_write runs natively (#278) and must be listed in MetalBackend::capabilities().supported_ops"
        );
        assert!(
            caps.supported_ops.contains(&"paged_attention_forward"),
            "paged_attention_forward runs natively (#278) and must be listed in MetalBackend::capabilities().supported_ops"
        );

        let budget = b.budget();
        let q = Tensor::zeros(&[1, 1, 2, 8], DType::F32, budget).unwrap();
        let src = Tensor::zeros(&[1, 1, 2, 8], DType::F32, budget).unwrap();
        for cache_dtype in [DType::Bf16, DType::Fp8E4M3] {
            let mut cache = Tensor::zeros(&[1, 4, 2, 8], cache_dtype, budget).unwrap();
            let write_res = b.kv_cache_write(&mut cache, &src, 0);
            assert!(
                matches!(
                    write_res,
                    Err(OjasError::Placement { op: "kv_cache_write", .. })
                ),
                "kv_cache_write({cache_dtype:?}) on host operands must be a Placement refusal (native op, no host fallback), got {write_res:?}"
            );

            let k_cache = Tensor::zeros(&[1, 4, 2, 8], cache_dtype, budget).unwrap();
            let v_cache = Tensor::zeros(&[1, 4, 2, 8], cache_dtype, budget).unwrap();
            let attn_res = b.cached_attention_forward(&q, &k_cache, &v_cache, 1, None);
            assert!(
                matches!(
                    attn_res,
                    Err(OjasError::Placement { op: "cached_attention_forward", .. })
                ),
                "cached_attention_forward({cache_dtype:?}) on host operands must be a Placement refusal (native op, no host fallback), got {attn_res:?}"
            );
        }

        let mut pool = Tensor::zeros(&[2, 4, 2, 8], DType::F32, budget).unwrap();
        let paged_src = Tensor::zeros(&[1, 2, 8], DType::F32, budget).unwrap();
        let slots = Tensor::from_u32(&[0], &[1], budget).unwrap();
        let paged_write_res = b.paged_kv_cache_write(&mut pool, &paged_src, &slots);
        assert!(
            matches!(
                paged_write_res,
                Err(OjasError::Placement { .. })
            ),
            "paged_kv_cache_write on host operands must be a Placement refusal (native op, no host fallback), got {paged_write_res:?}"
        );

        let paged_q = Tensor::zeros(&[1, 2, 8], DType::F32, budget).unwrap();
        let k_pool = Tensor::zeros(&[2, 4, 2, 8], DType::F32, budget).unwrap();
        let v_pool = Tensor::zeros(&[2, 4, 2, 8], DType::F32, budget).unwrap();
        let block_tables = Tensor::from_u32(&[0], &[1, 1], budget).unwrap();
        let context_lens = Tensor::from_u32(&[1], &[1], budget).unwrap();
        let query_offsets = Tensor::from_u32(&[0, 1], &[2], budget).unwrap();
        let paged_attn_res = b.paged_attention_forward(
            &paged_q,
            &k_pool,
            &v_pool,
            &block_tables,
            &context_lens,
            &query_offsets,
            None,
        );
        assert!(
            matches!(
                paged_attn_res,
                Err(OjasError::Placement { .. })
            ),
            "paged_attention_forward on host operands must be a Placement refusal (native op, no host fallback), got {paged_attn_res:?}"
        );
    }

    #[test]
    fn non_f32_kv_cache_and_paged_attention_are_listed_in_capabilities() {
        let b = dummy_backend();
        let caps = b.capabilities();
        for op in [
            "kv_cache_write",
            "cached_attention_forward",
            "paged_kv_cache_write",
            "paged_attention_forward",
        ] {
            assert!(
                caps.supported_ops.contains(&op),
                "{op} must be listed in MetalBackend::capabilities().supported_ops"
            );
        }
    }
}

#[cfg(test)]
mod exact_guard_tests {
    /// Pin that every uncovered `Backend*` method on `MetalBackend` invokes
    /// `refuse_non_exact` so no compute op can silently run a fast kernel under
    /// `Numerics::Exact`. Runs on all platforms (including Linux stub builds).
    #[test]
    fn exact_numerics_refuses_every_uncovered_backend_method() {
        const ALLOWED: &[&str] = &[
            // BackendCore queries / lifecycle / lossless transfers
            "id",
            "budget",
            "numerics",
            "capabilities",
            "bf16_operands",
            "optimizer_scratch_bytes",
            "sync",
            "download",
            "lend_host",
            "upload_from",
            "upload",
            "cast_bf16",
            "to_bf16",
            "to_f32",
            "fill",
            "accumulate_grad",
            "scale_grad",
            // Fixed-order GEMM / quantized linear / non-depthwise conv2d
            "linear_forward",
            "linear_backward",
            "linear_backward_input",
            "linear_backward_weight",
            "linear_bias_forward",
            "linear_q_forward",
            "linear_q_backward_input",
            "conv2d_forward",
            // Safe-math fixed-order non-GEMM exact ops (tessl::exact_ops)
            "rms_norm_forward",
            "rms_norm_backward",
            "softmax_forward",
            "softmax_backward",
            "causal_sdpa_forward",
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
            "causal_sdpa_backward",
            "adamw_step",
        ];
        let source = include_str!("backend.rs");
        let mut in_backend_impl = false;
        let mut missing: Vec<String> = Vec::new();
        let mut guarded_count = 0usize;
        let lines: Vec<&str> = source.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            let line = lines[i];
            if line.starts_with("impl BackendCore for MetalBackend")
                || line.starts_with("impl BackendFloat for MetalBackend")
                || line.starts_with("impl BackendInt for MetalBackend")
                || line.starts_with("impl BackendModule for MetalBackend")
                || line.starts_with("impl BackendOptim for MetalBackend")
            {
                in_backend_impl = true;
            } else if in_backend_impl && line.starts_with('}') {
                in_backend_impl = false;
            } else if in_backend_impl {
                if let Some(rest) = line.strip_prefix("    fn ") {
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !ALLOWED.contains(&name.as_str()) {
                        let mut j = i;
                        while j < lines.len() && !lines[j].contains('{') {
                            j += 1;
                        }
                        let guard_line = lines.get(j + 1).copied().unwrap_or("");
                        let expected = format!("self.refuse_non_exact(\"{name}\")?;");
                        if guard_line.trim() != expected {
                            missing.push(format!("{name} (found: {guard_line:?})"));
                        } else {
                            guarded_count += 1;
                        }
                    }
                }
            }
            i += 1;
        }
        assert!(
            guarded_count >= 80,
            "expected >= 80 guarded MetalBackend methods, found {guarded_count}"
        );
        assert!(
            missing.is_empty(),
            "uncovered MetalBackend methods missing refuse_non_exact guard: {missing:?}"
        );
        // Also pin that depthwise conv2d (groups > 1) inside conv2d_routed is guarded.
        assert!(
            source.contains("// Depthwise: one direct kernel (not fixed-order)"),
            "conv2d_routed depthwise branch comment missing"
        );
        assert!(
            source.contains("self.refuse_non_exact(OP)?;"),
            "conv2d_routed depthwise branch missing refuse_non_exact guard"
        );
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn execution_policy_enforces_exact_invariants() {
        let fast = ExecutionPolicy::new(
            Numerics::Fast,
            true,
            Conv2dTensorOps::F16,
            AttentionPrecision::Bf16Native,
        );
        assert_eq!(fast.numerics(), Numerics::Fast);
        assert_eq!(fast.metal_numerics(), MetalNumerics::Fast);
        assert!(fast.bf16_accumulation());
        assert_eq!(fast.conv2d_tensorops(), Conv2dTensorOps::F16);
        assert_eq!(fast.attention_precision(), AttentionPrecision::Bf16Native);

        let partial = ExecutionPolicy::with_metal_numerics(
            MetalNumerics::FixedOrderGemm,
            true,
            Conv2dTensorOps::F16,
            AttentionPrecision::Bf16Native,
        );
        assert_eq!(partial.numerics(), Numerics::Fast);
        assert_eq!(partial.metal_numerics(), MetalNumerics::FixedOrderGemm);
        assert!(!partial.bf16_accumulation());
        assert_eq!(partial.conv2d_tensorops(), Conv2dTensorOps::Off);
        assert_eq!(partial.attention_precision(), AttentionPrecision::F32);

        let exact = ExecutionPolicy::new(
            Numerics::Exact,
            true,
            Conv2dTensorOps::F32,
            AttentionPrecision::Bf16Native,
        );
        assert_eq!(exact.numerics(), Numerics::Exact);
        assert_eq!(exact.metal_numerics(), MetalNumerics::StrictExact);
        assert!(!exact.bf16_accumulation());
        assert_eq!(exact.conv2d_tensorops(), Conv2dTensorOps::Off);
        assert_eq!(exact.attention_precision(), AttentionPrecision::F32);

        let exact_f16 = ExecutionPolicy::new(
            Numerics::Exact,
            false,
            Conv2dTensorOps::F16,
            AttentionPrecision::F32,
        );
        assert_eq!(exact_f16.numerics(), Numerics::Exact);
        assert_eq!(exact_f16.metal_numerics(), MetalNumerics::StrictExact);
        assert!(!exact_f16.bf16_accumulation());
        assert_eq!(exact_f16.conv2d_tensorops(), Conv2dTensorOps::Off);
        assert_eq!(exact_f16.attention_precision(), AttentionPrecision::F32);
    }

    fn device_tensor(b: &MetalBackend, id: u64, shape: &[usize], dtype: DType) -> Tensor {
        let elems: usize = shape.iter().product();
        let elem_bytes = match dtype {
            DType::U32 | DType::F32 => 4,
            DType::Bf16 | DType::F16 => 2,
            DType::Fp8E4M3 | DType::Fp8E5M2 => 1,
            _ => 8,
        };
        let bytes = elems * elem_bytes;
        let res = b.budget.try_reserve(bytes as u64).unwrap();
        let buf: Arc<dyn DeviceBuffer> = Arc::new(MetalBuffer {
            id,
            len: bytes,
            link: Arc::clone(&b.link),
            ids: None,
        });
        Tensor::from_device_reserved(buf, shape, dtype, res).unwrap()
    }

    #[test]
    fn dequant_affine_all_group_sizes_and_fp8_dispatch_natively_without_host_download() {
        use crate::link::{CancelState, DeviceInfo};
        use std::sync::mpsc;

        let budget = Budget::new(1 << 20);
        let waits = Arc::new(Waits::default());
        let cancel = Arc::new(CancelState::default());
        let (tx, rx) = mpsc::channel();
        let device = DeviceInfo {
            name: "stub-metal".to_string(),
            tensorops: true,
        };
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));
        let b = MetalBackend {
            link,
            budget,
            policy: ExecutionPolicy::new(
                Numerics::Fast,
                false,
                Conv2dTensorOps::Off,
                AttentionPrecision::F32,
            ),
        };

        let responder = std::thread::spawn(move || {
            let mut affine_group_sizes = Vec::new();
            let mut fp8_group_sizes = Vec::new();
            let mut next_id = 100u64;
            while let Ok(msg) = rx.recv() {
                match msg.cmd {
                    Cmd::Read { .. } | Cmd::Upload { .. } | Cmd::UploadFrom { .. } => {
                        panic!("dequantization must never issue a host read or upload");
                    }
                    Cmd::DequantAffine {
                        group_size,
                        rows,
                        cols,
                        ..
                    } => {
                        affine_group_sizes.push(group_size);
                        let id = next_id;
                        next_id += 1;
                        let reply = msg.reply.expect("DequantAffine expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id,
                                bytes: (rows as usize) * (cols as usize) * 2,
                            }])))
                            .unwrap();
                    }
                    Cmd::DequantFp8 {
                        group_size,
                        rows,
                        cols,
                        ..
                    } => {
                        fp8_group_sizes.push(group_size);
                        let id = next_id;
                        next_id += 1;
                        let reply = msg.reply.expect("DequantFp8 expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id,
                                bytes: (rows as usize) * (cols as usize) * 2,
                            }])))
                            .unwrap();
                    }
                    _ => {
                        if let Some(reply) = msg.reply {
                            let _ = reply.send(Ok(Reply::Done));
                        }
                    }
                }
            }
            (affine_group_sizes, fp8_group_sizes)
        });

        // All AffineSpec group sizes (32, 64, 128, 256) dispatch Cmd::DequantAffine natively.
        for group_size in [32usize, 64, 128, 256] {
            let spec = ojas_core::AffineSpec::new(4, group_size).unwrap();
            let packed = device_tensor(&b, 1, &[2, spec.words_per_group()], DType::U32);
            let scales = device_tensor(&b, 2, &[2, 1], DType::Bf16);
            let biases = device_tensor(&b, 3, &[2, 1], DType::Bf16);
            let out = b
                .dequant_affine_bf16(&packed, &scales, &biases, spec)
                .unwrap();
            assert_eq!(out.shape(), &[2, group_size]);
            assert_eq!(out.dtype(), DType::Bf16);
        }

        // FP8 dequantization dispatches Cmd::DequantFp8 natively across group sizes.
        for group_size in [32usize, 64, 128, 256] {
            let fp8_spec = ojas_core::Fp8Spec::new(group_size).unwrap();
            let data = device_tensor(&b, 4, &[2, group_size], DType::Fp8E4M3);
            let scales = device_tensor(&b, 5, &[2, 1], DType::Bf16);
            let out = b.dequant_fp8_bf16(&data, &scales, fp8_spec).unwrap();
            assert_eq!(out.shape(), &[2, group_size]);
            assert_eq!(out.dtype(), DType::Bf16);
        }

        drop(b);
        let (affine_gs, fp8_gs) = responder.join().unwrap();
        assert_eq!(affine_gs, vec![32, 64, 128, 256]);
        assert_eq!(fp8_gs, vec![32, 64, 128, 256]);
    }

    #[test]
    fn dequant_affine_group_size_64_dispatches_on_metal_link() {
        use crate::link::{CancelState, DeviceInfo};
        use std::sync::mpsc;

        let budget = Budget::new(1 << 20);
        let waits = Arc::new(Waits::default());
        let cancel = Arc::new(CancelState::default());
        let (tx, rx) = mpsc::channel();
        let device = DeviceInfo {
            name: "stub-metal".to_string(),
            tensorops: true,
        };
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));
        let b = MetalBackend {
            link,
            budget,
            policy: ExecutionPolicy::new(
                Numerics::Fast,
                false,
                Conv2dTensorOps::Off,
                AttentionPrecision::F32,
            ),
        };

        let spec = ojas_core::AffineSpec::q4();
        assert_eq!(spec.group_size(), ojas_core::AFFINE_GROUP_SIZE);
        let packed = device_tensor(&b, 10, &[2, spec.words_per_group()], DType::U32);
        let scales = device_tensor(&b, 11, &[2, 1], DType::Bf16);
        let biases = device_tensor(&b, 12, &[2, 1], DType::Bf16);

        let responder = std::thread::spawn(move || {
            let mut saw_dequant = false;
            while let Ok(msg) = rx.recv() {
                if let Cmd::DequantAffine {
                    bits, rows, cols, ..
                } = msg.cmd
                {
                    assert_eq!(bits, ojas_core::AffineBits::Q4);
                    assert_eq!(rows, 2);
                    assert_eq!(cols, 64);
                    saw_dequant = true;
                    let reply = msg.reply.expect("DequantAffine expects a reply");
                    reply
                        .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                            id: 99,
                            bytes: 2 * 64 * 2,
                        }])))
                        .unwrap();
                } else if let Some(reply) = msg.reply {
                    let _ = reply.send(Ok(Reply::Done));
                }
            }
            saw_dequant
        });

        let out = b
            .dequant_affine_bf16(&packed, &scales, &biases, spec)
            .unwrap();
        assert_eq!(out.shape(), &[2, 64]);
        assert_eq!(out.dtype(), DType::Bf16);
        drop(out);
        drop(packed);
        drop(scales);
        drop(biases);
        drop(b);
        assert!(responder.join().unwrap(), "expected Cmd::DequantAffine");
    }

    #[test]
    fn non_f32_kv_cache_and_paged_attention_dispatch_on_metal_link() {
        use crate::link::{CancelState, DeviceInfo};
        use std::sync::mpsc;

        let budget = Budget::new(1 << 20);
        let waits = Arc::new(Waits::default());
        let cancel = Arc::new(CancelState::default());
        let (tx, rx) = mpsc::channel();
        let device = DeviceInfo {
            name: "stub-metal".to_string(),
            tensorops: true,
        };
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));
        let b = MetalBackend {
            link,
            budget,
            policy: ExecutionPolicy::new(
                Numerics::Fast,
                false,
                Conv2dTensorOps::Off,
                AttentionPrecision::F32,
            ),
        };

        let responder = std::thread::spawn(move || {
            let mut kv_write_dtypes = Vec::new();
            let mut cached_attn_dtypes = Vec::new();
            let mut saw_paged_write = false;
            let mut saw_paged_attn = false;
            let mut next_id = 200u64;
            while let Ok(msg) = rx.recv() {
                match msg.cmd {
                    Cmd::Read { .. } => {
                        panic!("KV/paged ops must not issue Cmd::Read host downloads");
                    }
                    Cmd::KvWrite { cache_dtype, .. } => {
                        kv_write_dtypes.push(cache_dtype);
                        if let Some(reply) = msg.reply {
                            reply.send(Ok(Reply::Done)).unwrap();
                        }
                    }
                    Cmd::CachedAttn { kv_dtype, .. } => {
                        cached_attn_dtypes.push(kv_dtype);
                        let reply = msg.reply.expect("CachedAttn expects a reply");
                        next_id += 1;
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 16 * 4,
                            }])))
                            .unwrap();
                    }
                    Cmd::PagedKvWrite { pool_dtype, .. } => {
                        assert_eq!(pool_dtype, KvDtype::Bf16);
                        saw_paged_write = true;
                        if let Some(reply) = msg.reply {
                            reply.send(Ok(Reply::Done)).unwrap();
                        }
                    }
                    Cmd::PagedAttn { kv_dtype, .. } => {
                        assert_eq!(kv_dtype, KvDtype::Fp8E4M3);
                        saw_paged_attn = true;
                        let reply = msg.reply.expect("PagedAttn expects a reply");
                        next_id += 1;
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 16 * 4,
                            }])))
                            .unwrap();
                    }
                    _ => {
                        if let Some(reply) = msg.reply {
                            let _ = reply.send(Ok(Reply::Done));
                        }
                    }
                }
            }
            (
                kv_write_dtypes,
                cached_attn_dtypes,
                saw_paged_write,
                saw_paged_attn,
            )
        });

        let q = device_tensor(&b, 1, &[1, 1, 2, 8], DType::F32);
        let src = device_tensor(&b, 2, &[1, 1, 2, 8], DType::F32);
        for (i, cache_dtype) in [DType::Bf16, DType::Fp8E4M3].into_iter().enumerate() {
            let base = 10 + (i as u64) * 10;
            let mut cache = device_tensor(&b, base, &[1, 4, 2, 8], cache_dtype);
            b.kv_cache_write(&mut cache, &src, 0).unwrap();

            let k_cache = device_tensor(&b, base + 1, &[1, 4, 2, 8], cache_dtype);
            let v_cache = device_tensor(&b, base + 2, &[1, 4, 2, 8], cache_dtype);
            let out = b
                .cached_attention_forward(&q, &k_cache, &v_cache, 1, None)
                .unwrap();
            assert_eq!(out.shape(), &[1, 1, 2, 8]);
        }

        let mut pool = device_tensor(&b, 40, &[2, 4, 2, 8], DType::Bf16);
        let paged_src = device_tensor(&b, 41, &[1, 2, 8], DType::F32);
        let slots = device_tensor(&b, 42, &[1], DType::U32);
        b.paged_kv_cache_write(&mut pool, &paged_src, &slots)
            .unwrap();

        let paged_q = device_tensor(&b, 50, &[1, 2, 8], DType::F32);
        let k_pool = device_tensor(&b, 51, &[2, 4, 2, 8], DType::Fp8E4M3);
        let v_pool = device_tensor(&b, 52, &[2, 4, 2, 8], DType::Fp8E4M3);
        let block_tables = device_tensor(&b, 53, &[1, 1], DType::U32);
        let context_lens = device_tensor(&b, 54, &[1], DType::U32);
        let query_offsets = device_tensor(&b, 55, &[2], DType::U32);
        let paged_out = b
            .paged_attention_forward(
                &paged_q,
                &k_pool,
                &v_pool,
                &block_tables,
                &context_lens,
                &query_offsets,
                None,
            )
            .unwrap();
        assert_eq!(paged_out.shape(), &[1, 2, 8]);

        drop(paged_out);
        drop(query_offsets);
        drop(context_lens);
        drop(block_tables);
        drop(v_pool);
        drop(k_pool);
        drop(paged_q);
        drop(slots);
        drop(paged_src);
        drop(pool);
        drop(src);
        drop(q);
        drop(b);

        let (kv_write_dtypes, cached_attn_dtypes, saw_paged_write, saw_paged_attn) =
            responder.join().unwrap();
        assert_eq!(kv_write_dtypes, vec![KvDtype::Bf16, KvDtype::Fp8E4M3]);
        assert_eq!(cached_attn_dtypes, vec![KvDtype::Bf16, KvDtype::Fp8E4M3]);
        assert!(saw_paged_write, "expected Cmd::PagedKvWrite");
        assert!(saw_paged_attn, "expected Cmd::PagedAttn");
    }

    fn mock_backend() -> (MetalBackend, std::sync::mpsc::Receiver<crate::link::Msg>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let budget = Budget::new(64 * 1024 * 1024);
        let waits = Arc::new(crate::link::Waits::default());
        let cancel = Arc::new(crate::link::CancelState::default());
        let device = crate::link::DeviceInfo {
            name: "stub-metal".to_string(),
            tensorops: true,
        };
        let link = Arc::new(Link::new(tx, device, waits, budget.cap_bytes(), cancel));
        let b = MetalBackend {
            link,
            budget,
            policy: ExecutionPolicy::new(
                Numerics::Fast,
                false,
                Conv2dTensorOps::Off,
                AttentionPrecision::F32,
            ),
        };
        (b, rx)
    }

    #[test]
    fn unified_paged_kv_ops_dispatch_natively_without_host_download() {
        let (b, rx) = mock_backend();
        let responder = std::thread::spawn(move || {
            let mut write_dtypes = Vec::new();
            let mut saw_write_q8 = false;
            let mut attn_dtypes = Vec::new();
            let mut saw_attn_q8 = false;
            let mut copy_dtypes = Vec::new();
            let mut next_id = 400u64;
            while let Ok(msg) = rx.recv() {
                match msg.cmd {
                    Cmd::Read { .. } => {
                        panic!("unified paged-KV ops must not fall back to host Cmd::Read")
                    }
                    Cmd::Upload { src } => {
                        next_id += 1;
                        let reply = msg.reply.expect("Upload expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: src.shape().iter().product::<usize>() * 4,
                            }])))
                            .unwrap();
                    }
                    Cmd::PagedKvWrite { pool_dtype, .. } => {
                        write_dtypes.push(pool_dtype);
                        if let Some(reply) = msg.reply {
                            reply.send(Ok(Reply::Done)).unwrap();
                        }
                    }
                    Cmd::PagedKvWriteQ8 { .. } => {
                        saw_write_q8 = true;
                        if let Some(reply) = msg.reply {
                            reply.send(Ok(Reply::Done)).unwrap();
                        }
                    }
                    Cmd::PagedAttn { kv_dtype, .. } => {
                        attn_dtypes.push(kv_dtype);
                        next_id += 1;
                        let reply = msg.reply.expect("PagedAttn expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 2 * 2 * 4 * 16 * 4,
                            }])))
                            .unwrap();
                    }
                    Cmd::PagedKvAttnQ8 { .. } => {
                        saw_attn_q8 = true;
                        next_id += 1;
                        let reply = msg.reply.expect("PagedKvAttnQ8 expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 2 * 2 * 4 * 16 * 4,
                            }])))
                            .unwrap();
                    }
                    Cmd::PagedKvCopyBlocks { pool_dtype, .. } => {
                        copy_dtypes.push(pool_dtype);
                        if let Some(reply) = msg.reply {
                            reply.send(Ok(Reply::Done)).unwrap();
                        }
                    }
                    _ => {
                        if let Some(reply) = msg.reply {
                            let _ = reply.send(Ok(Reply::Done));
                        }
                    }
                }
            }
            (
                write_dtypes,
                saw_write_q8,
                attn_dtypes,
                saw_attn_q8,
                copy_dtypes,
            )
        });

        let src = device_tensor(&b, 1, &[4, 2, 16], DType::F32);
        let slots = device_tensor(&b, 2, &[4], DType::U32);
        let q = device_tensor(&b, 3, &[2, 2, 4, 16], DType::F32);
        let bt = device_tensor(&b, 4, &[2, 2], DType::U32);
        let sl = device_tensor(&b, 5, &[2], DType::U32);
        let bm = device_tensor(&b, 6, &[2, 2], DType::U32);

        for (i, page_dtype) in [
            ojas_core::KvPageDType::F32,
            ojas_core::KvPageDType::Bf16,
            ojas_core::KvPageDType::Q8,
        ]
        .into_iter()
        .enumerate()
        {
            let base = 100 + (i as u64) * 10;
            let last = page_dtype.last_dim(16);
            let mut k_pool = device_tensor(&b, base, &[4, 4, 2, last], page_dtype.tensor_dtype());
            let v_pool = device_tensor(&b, base + 1, &[4, 4, 2, last], page_dtype.tensor_dtype());
            b.paged_kv_write(&mut k_pool, &src, &slots, 4, page_dtype)
                .unwrap();
            let out = b
                .paged_kv_attention_forward(&q, &k_pool, &v_pool, &bt, &sl, 4, page_dtype, Some(8))
                .unwrap();
            assert_eq!(out.shape(), &[2, 2, 4, 16]);
            drop(out);
            drop(v_pool);
            drop(k_pool);
        }

        for (i, dt) in [DType::F32, DType::Bf16, DType::Fp8E4M3]
            .into_iter()
            .enumerate()
        {
            let mut pool = device_tensor(&b, 200 + i as u64, &[4, 4, 2, 16], dt);
            b.paged_kv_copy_blocks(&mut pool, &bm).unwrap();
            drop(pool);
        }

        drop(bm);
        drop(sl);
        drop(bt);
        drop(q);
        drop(slots);
        drop(src);
        drop(b);

        let (write_dtypes, saw_write_q8, attn_dtypes, saw_attn_q8, copy_dtypes) =
            responder.join().unwrap();
        assert_eq!(write_dtypes, vec![KvDtype::F32, KvDtype::Bf16]);
        assert!(saw_write_q8, "expected Cmd::PagedKvWriteQ8");
        assert_eq!(attn_dtypes, vec![KvDtype::F32, KvDtype::Bf16]);
        assert!(saw_attn_q8, "expected Cmd::PagedKvAttnQ8");
        assert_eq!(
            copy_dtypes,
            vec![KvDtype::F32, KvDtype::Bf16, KvDtype::Fp8E4M3]
        );
    }

    #[test]
    fn unified_linear_quant_forward_dispatches_natively_for_all_schemes() {
        let (b, rx) = mock_backend();
        let responder = std::thread::spawn(move || {
            let mut saw_linear_q = false;
            let mut unified_schemes = Vec::new();
            let mut next_id = 600u64;
            while let Ok(msg) = rx.recv() {
                match msg.cmd {
                    Cmd::Read { .. } => {
                        panic!("linear_quant_forward must not fall back to host Cmd::Read")
                    }
                    Cmd::LinearQForward { .. } => {
                        saw_linear_q = true;
                        next_id += 1;
                        let reply = msg.reply.expect("LinearQForward expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 4 * 8 * 4,
                            }])))
                            .unwrap();
                    }
                    Cmd::LinearQuantForward {
                        scheme,
                        bits,
                        group_size,
                        ..
                    } => {
                        unified_schemes.push((scheme, bits, group_size));
                        next_id += 1;
                        let reply = msg.reply.expect("LinearQuantForward expects a reply");
                        reply
                            .send(Ok(Reply::Bufs(vec![crate::link::NewBuf {
                                id: next_id,
                                bytes: 4 * 8 * 4,
                            }])))
                            .unwrap();
                    }
                    _ => {
                        if let Some(reply) = msg.reply {
                            let _ = reply.send(Ok(Reply::Done));
                        }
                    }
                }
            }
            (saw_linear_q, unified_schemes)
        });

        let m = 4usize;
        let rows = 8usize;
        let cols = 256usize;
        let x = device_tensor(&b, 1, &[m, cols], DType::F32);

        // Affine(4, 64) -> LinearQForward
        let p64 = device_tensor(&b, 10, &[rows, cols / 8], DType::U32);
        let s64 = device_tensor(&b, 11, &[rows, cols / 64], DType::Bf16);
        let b64 = device_tensor(&b, 12, &[rows, cols / 64], DType::Bf16);
        let y64 = b
            .linear_quant_forward(
                &x,
                &p64,
                Some(&s64),
                Some(&b64),
                ojas_core::QuantScheme::Affine(ojas_core::AffineSpec::new(4, 64).unwrap()),
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(y64.shape(), &[m, rows]);

        // Affine(4, 32) -> LinearQuantForward (scheme 0, bits 4, gs 32)
        let s32 = device_tensor(&b, 21, &[rows, cols / 32], DType::Bf16);
        let b32 = device_tensor(&b, 22, &[rows, cols / 32], DType::Bf16);
        let y32 = b
            .linear_quant_forward(
                &x,
                &p64,
                Some(&s32),
                Some(&b32),
                ojas_core::QuantScheme::Affine(ojas_core::AffineSpec::new(4, 32).unwrap()),
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(y32.shape(), &[m, rows]);

        // Affine(8, 128) -> LinearQuantForward (scheme 0, bits 8, gs 128)
        let p8 = device_tensor(&b, 30, &[rows, cols / 4], DType::U32);
        let s128 = device_tensor(&b, 31, &[rows, cols / 128], DType::Bf16);
        let b128 = device_tensor(&b, 32, &[rows, cols / 128], DType::Bf16);
        let y128 = b
            .linear_quant_forward(
                &x,
                &p8,
                Some(&s128),
                Some(&b128),
                ojas_core::QuantScheme::Affine(ojas_core::AffineSpec::new(8, 128).unwrap()),
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(y128.shape(), &[m, rows]);

        // GgufQ4K -> LinearQuantForward (scheme 1)
        let pq4k = device_tensor(&b, 40, &[rows, 144 / 4], DType::U32);
        let yq4k = b
            .linear_quant_forward(
                &x,
                &pq4k,
                None,
                None,
                ojas_core::QuantScheme::GgufQ4K,
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(yq4k.shape(), &[m, rows]);

        // GgufQ6K -> LinearQuantForward (scheme 2)
        let pq6k = device_tensor(&b, 50, &[rows, 210usize.div_ceil(4)], DType::U32);
        let yq6k = b
            .linear_quant_forward(
                &x,
                &pq6k,
                None,
                None,
                ojas_core::QuantScheme::GgufQ6K,
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(yq6k.shape(), &[m, rows]);

        // Int8PerChannel -> LinearQuantForward (scheme 3)
        let pi8 = device_tensor(&b, 60, &[rows, cols / 4], DType::U32);
        let si8 = device_tensor(&b, 61, &[rows], DType::F32);
        let yi8 = b
            .linear_quant_forward(
                &x,
                &pi8,
                Some(&si8),
                None,
                ojas_core::QuantScheme::Int8PerChannel,
                rows,
                cols,
            )
            .unwrap();
        assert_eq!(yi8.shape(), &[m, rows]);

        drop(yi8);
        drop(si8);
        drop(pi8);
        drop(yq6k);
        drop(pq6k);
        drop(yq4k);
        drop(pq4k);
        drop(y128);
        drop(b128);
        drop(s128);
        drop(p8);
        drop(y32);
        drop(b32);
        drop(s32);
        drop(y64);
        drop(b64);
        drop(s64);
        drop(p64);
        drop(x);
        drop(b);

        let (saw_linear_q, unified_schemes) = responder.join().unwrap();
        assert!(
            saw_linear_q,
            "expected Affine(g=64) to route to Cmd::LinearQForward"
        );
        assert_eq!(
            unified_schemes,
            vec![(0, 4, 32), (0, 8, 128), (1, 4, 256), (2, 6, 256), (3, 8, 0),]
        );
    }
}
