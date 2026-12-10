//! Frozen ojas API.
//!
//! `Tensor`, [`OjasError`], [`Backend`], the dtype policy constants, and
//! the checkpoint v1 types live here. Numeric kernels do not. This crate
//! depends only on the standard library.
//!
//! [`Backend`]: backend::Backend

#![forbid(unsafe_code)]

mod autocast;
mod backend;
mod batch_norm;
mod budget;
mod checkpoint;
mod dtype;
mod erf_exact;
mod error;
mod exp_exact;
mod gelu_tanh;
mod hal;
mod lend;
mod limits;
mod quant;
mod rope;
pub mod shapes;
mod source;
pub mod spatial;
mod tanh_exact;
// The step-provider contract a training loop drives (one definition, below every backend).
// A public module rather than root re-exports: its names (`AdamWHyper`, `ParamSpec`,
// `StepError`, ...) are generic enough to be read as `ojas_core::step::...`.
// A plain comment, not `///`: an outer doc on the declaration is merged with step.rs's `//!`
// docs and rustdoc then resolves their intra-doc links from this scope, not the module's.
pub mod step;
mod tensor;

/// Commonly used traits, core types, and optimizer configs for writing
/// training and inference code against any [`Backend`].
///
/// ```
/// use ojas_core::prelude::*;
///
/// let budget = Budget::new(1 << 20);
/// let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
/// assert_eq!(t.dtype(), DType::F32);
/// let cfg = AdamWConfig::nanolab(3e-4, 0.01);
/// let muon = MuonNs5Config::nanolab_default();
/// assert!(cfg.lr > 0.0 && muon.lr > 0.0);
/// let _ = (Numerics::Exact, AutocastMode::Off, OptimizerKind::AdamW);
/// ```
pub mod prelude {
    pub use crate::autocast::{Autocast, AutocastMode};
    pub use crate::backend::{
        AdamWConfig, Backend, BackendCore, BackendFloat, BackendInt, BackendModule, MuonNs5Config,
        Numerics, OptimizerKind,
    };
    pub use crate::budget::Budget;
    pub use crate::dtype::DType;
    pub use crate::error::OjasError;
    pub use crate::tensor::Tensor;
}

/// Hardware limits, optimizer/kernel numeric constants, and backend-implementer
/// helpers shared across backend crates.
pub mod backend_contract {
    pub use crate::backend::{
        attention_scale, broadcast_scalar, check_adamw, clip_scale, next_step, pow_u64,
        rank_logits, refuse_bf16_operands, refuse_bf16_table, refuse_unsupported_metal_gdn,
        refuse_unsupported_metal_general_head_dim, refuse_unsupported_metal_head_dim, require_ns5,
        sdpa_scale, AdamWScalars, ADAMW_BETA1, ADAMW_BETA2, ADAMW_EPS, BACKEND_METHODS,
        CLIP_GRAD_NORM_EPS, GDN_CHECKPOINT_TOKENS, GDN_L2NORM_EPS, METAL_GDN_KEY_DIM,
        METAL_GDN_VALUE_BLOCK, METAL_MAX_GENERAL_HEAD_DIM, METAL_MAX_HEAD_DIM, MUON_NS5_A,
        MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS, RMS_NORM_EPS,
    };
}

pub use autocast::{
    bf16_to_f32, f32_to_bf16, round_f32_to_bf16, Autocast, AutocastGuard, AutocastMode,
};
#[doc(hidden)]
pub use autocast::{AutocastClass, SAM_AUTOCAST_POLICY};
#[deprecated(note = "use `ojas_core::backend_contract::...` instead")]
#[doc(hidden)]
pub use backend::{
    attention_scale, broadcast_scalar, check_adamw, clip_scale, next_step, pow_u64, rank_logits,
    refuse_bf16_operands, refuse_bf16_table, refuse_unsupported_metal_gdn,
    refuse_unsupported_metal_general_head_dim, refuse_unsupported_metal_head_dim, require_ns5,
    sdpa_scale, AdamWScalars, ADAMW_BETA1, ADAMW_BETA2, ADAMW_EPS, BACKEND_METHODS,
    CLIP_GRAD_NORM_EPS, GDN_CHECKPOINT_TOKENS, GDN_L2NORM_EPS, METAL_GDN_KEY_DIM,
    METAL_GDN_VALUE_BLOCK, METAL_MAX_GENERAL_HEAD_DIM, METAL_MAX_HEAD_DIM, MUON_NS5_A, MUON_NS5_B,
    MUON_NS5_C, MUON_NS_EPS, RMS_NORM_EPS,
};
pub use backend::{
    AdamWConfig, AffineGrad, AttentionGrad, AttentionOpts, Backend, BackendCore, BackendFloat,
    BackendId, BackendInt, BackendModule, CeChunk, CeGrads, GatedRmsGrad, GdnDecayGrad, GdnForward,
    GdnGrad, GdnInputs, GemmProvider, LinearCe, MuonNs5Config, Ns5Precision, Numerics,
    OptimizerKind, PerHeadGateGrad, ValueResidualGrad,
};
#[deprecated(note = "use `ojas_core::spatial::...` instead")]
#[doc(hidden)]
pub use batch_norm::{batch_norm_backward_dims, batch_norm_forward_dims, BatchNormDims};
pub use batch_norm::{BatchNormOut, RunningStats};
pub use budget::{Budget, BudgetTrimHandler, Reservation, Scratch};
pub use checkpoint::{
    prefix_bytes, read_prefix, CheckpointPrefix, CheckpointV1, DataCursor, NamedBlob,
    OptimizerCheckpoint, CHECKPOINT_MAGIC, CHECKPOINT_VERSION,
};
pub use dtype::DType;
pub use erf_exact::{erf_exact, erf_f64, gelu_erf_backward_exact, gelu_erf_exact};
pub use error::OjasError;
pub use exp_exact::{exp_exact, log1p_exact, log_sum_exp_exact};
pub use gelu_tanh::{gelu_tanh_backward_exact, gelu_tanh_exact};
pub use hal::{
    AllocError, FenceError, HostLease, HostLeaseMut, MappedBuffer, Provenance, Timeline,
};
pub use lend::{
    lend, lend_at, lend_by_download, lend_host_in_place, HostFold, HostSlice, LendRoute, Lent,
};
pub use limits::{
    checked_product, shape_product, CPU_THREAD_CEILING, GIBIBYTE, KIBIBYTE, MEBIBYTE,
};
pub use quant::{
    dequantize_affine_bf16, dequantize_affine_bf16_tensors, quantize_affine, AffineBits,
    AffineGeometry, AffineQuantized, AffineSpec, PlacedAffine, AFFINE_GROUP_SIZE,
};
pub use rope::{mrope_tables, mrope_text_tables, MropeSection};
#[deprecated(note = "use `ojas_core::shapes::...` instead")]
#[doc(hidden)]
pub use shapes::{
    accumulate_grad_dims, adamw_step_dims, argmax_rows_dims, attention_backward_dims,
    attention_forward_dims, attention_forward_saving_dims, broadcast_add_backward_dims,
    broadcast_add_forward_dims, broadcast_mul_backward_dims, broadcast_mul_forward_dims,
    broadcast_shapes, cached_attention_dims, cached_attention_partial_elems,
    causal_conv1d_silu_backward_dims, causal_conv1d_silu_forward_dims, causal_sdpa_backward_dims,
    causal_sdpa_forward_dims, causal_sdpa_grad_shape, channel_layer_norm_backward_dims,
    channel_layer_norm_forward_dims, chunked_gdn_backward_dims, chunked_gdn_forward_dims,
    clip_grad_norm_dims, concat_dims, cross_entropy_mean_backward_dims,
    cross_entropy_mean_forward_dims, dequant_affine_bf16_dims, embedding_backward_dims,
    embedding_forward_dims, fill_dims, gated_rms_norm_backward_dims, gated_rms_norm_forward_dims,
    gdn_log_decay_backward_dims, gdn_log_decay_forward_dims, gelu_erf_backward_dims,
    gelu_erf_forward_dims, gelu_tanh_backward_dims, gelu_tanh_forward_dims,
    group_norm_backward_dims, group_norm_forward_dims, inverse_permutation, kv_cache_write_dims,
    l2_normalize_backward_dims, l2_normalize_forward_dims, layer_norm_backward_dims,
    layer_norm_forward_dims, linear_backward_dims, linear_backward_weight_dims,
    linear_bias_backward_dims, linear_bias_forward_dims, linear_ce_dims, linear_forward_dims,
    mul_backward_dims, mul_forward_dims, muon_ns5_step_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, permute_output_shape,
    reduce_mean_backward_dims, reduce_mean_dims, reduce_sum_backward_dims, reduce_sum_dims,
    relu_backward_dims, relu_forward_dims, residual_add_backward_dims, residual_add_forward_dims,
    rms_norm_backward_dims, rms_norm_forward_dims, rms_qk_norm_backward_dims,
    rms_qk_norm_forward_dims, rms_qkv_norm_forward_dims, rope_half_split_backward_dims,
    rope_half_split_forward_dims, rope_partial_backward_dims, rope_partial_forward_dims,
    scale_forward_dims, scale_grad_dims, seq_mean_backward_dims, seq_mean_forward_dims,
    sigmoid_backward_dims, sigmoid_forward_dims, silu_backward_dims, silu_forward_dims,
    slice_backward_dims, slice_dims, softmax_backward_dims, softmax_forward_dims,
    tanh_backward_dims, tanh_forward_dims, topk_rows_dims, value_residual_blend_backward_dims,
    value_residual_blend_forward_dims, window_start, AffineDims, AttentionDims, BroadcastDims,
    CeDims, ChannelNormDims, ConcatDims, Conv1dDims, EmbeddingDims, GateDims, GdnDecayDims,
    GdnDims, GroupNormDims, KvDims, LinearCeDims, LinearDims, MuonDims, PartialRopeDims,
    ReduceDims, RmsDims, RopeDims, SdpaDims, SeqMeanDims, SliceDims, MAX_BROADCAST_RANK,
    MAX_PERMUTE_RANK,
};
pub use shapes::{AttentionBias, RopeLayout};
#[deprecated(note = "use `ojas_core::shapes::source_dims` instead")]
#[doc(hidden)]
pub use source::source_dims;
pub use source::{
    fill_f32, fill_half, upload_by_staging, upload_from, upload_from_in_place, HostSink,
    HostSource, Sink, SourceRoute, Sourced,
};
#[deprecated(note = "use `ojas_core::spatial::...` instead")]
#[doc(hidden)]
pub use spatial::{
    avg_pool2d_backward_dims, avg_pool2d_forward_dims, conv2d_backward_dims, conv2d_forward_dims,
    conv_transpose2d_backward_dims, conv_transpose2d_forward_dims,
    interpolate_bilinear_backward_dims, interpolate_bilinear_forward_dims,
    max_pool2d_backward_dims, max_pool2d_forward_dims, rope_interleaved_backward_dims,
    rope_interleaved_forward_dims, AvgPool2dDims, BilinearDims, Conv2dDims, ConvTranspose2dDims,
    InterleavedRopeDims, MaxPool2dDims,
};
pub use spatial::{
    axial_rope_2d_tables, pixel_shuffle, pixel_unshuffle, window_merge, window_partition,
    Conv2dParams, ConvGrad, ConvTranspose2dParams,
};
pub use tanh_exact::{tanh_backward_exact, tanh_exact};
pub use tensor::{
    f32_all_finite, DeviceBuffer, HostElement, Tensor, LE_READ_CHUNK_BYTES, READBACK_CHUNK_BYTES,
};
