//! Frozen ojas API.
//!
//! `Tensor`, [`OjasError`], [`Backend`], the dtype policy constants, and
//! the checkpoint v1 types live here. Numeric kernels do not. This crate
//! depends only on the standard library.
//!
//! [`Backend`]: backend::Backend
//!
//! # Example
//!
//! ```
//! use ojas_core::{Budget, Tensor};
//!
//! let budget = Budget::new(1 << 20);
//! let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget)?;
//! assert_eq!(t.shape(), &[2, 2]);
//! assert_eq!(t.to_f32_vec()?, vec![1.0, 2.0, 3.0, 4.0]);
//! assert!(budget.live_bytes()? >= 16);
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod autocast;
mod backend;
mod batch_norm;
mod budget;
mod checkpoint;
mod collective;
mod dtype;
mod erf_exact;
mod error;
mod exp_exact;
mod fp8;
mod gelu_tanh;
mod hal;
pub mod ir;
mod ir_cache;
mod lend;
mod limits;
mod op_registry;
mod paged_kv;
mod quant;
mod rng;
mod rope;
mod shapes;
mod source;
mod spatial;
mod tanh_exact;
// The step-provider contract a training loop drives (one definition, below every backend).
// A public module rather than root re-exports: its names (`AdamWHyper`, `ParamSpec`,
// `StepError`, ...) are generic enough to be read as `ojas_core::step::...`.
// A plain comment, not `///`: an outer doc on the declaration is merged with step.rs's `//!`
// docs and rustdoc then resolves their intra-doc links from this scope, not the module's.
pub mod step;
mod tensor;

pub use autocast::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_f32_to_bf16, round_f32_to_f16,
    Autocast, AutocastGuard, AutocastMode, Fp8DelayedScalingConfig, GradScaler, GradScalerConfig,
    MAX_FP8_HISTORY_LEN, MAX_FP8_TRACKED_TENSORS,
};
#[doc(hidden)]
pub use autocast::{AutocastClass, SAM_AUTOCAST_POLICY};
pub use backend::{
    adamw_step_batch_via_scale_grad, attention_scale, broadcast_scalar, check_adagrad, check_adam,
    check_adamw, check_rmsprop, check_sgd, clip_scale, next_step, pow_u64, rank_logits,
    refuse_bf16_operands, refuse_bf16_pointwise, refuse_bf16_table, refuse_unsupported_metal_gdn,
    refuse_unsupported_metal_general_head_dim, refuse_unsupported_metal_head_dim, require_ns5,
    sdpa_scale, AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, AdamWBatchEntry,
    AdamWConfig, AdamWScalars, AffineGrad, AttentionGrad, AttentionOpts, Backend,
    BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule, CeChunk,
    CeGrads, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad, GdnInputs, GemmProvider, LinearCe,
    MuonNs5Config, Ns5Precision, Numerics, OptimizerKind, PerHeadGateGrad, RMSpropBatchEntry,
    RMSpropConfig, RmspropConfig, SgdConfig, ValueResidualGrad, ADAMW_BETA1, ADAMW_BETA2,
    ADAMW_EPS, BACKEND_METHODS, BACKEND_OP_METHODS, CLIP_GRAD_NORM_EPS, GDN_CHECKPOINT_TOKENS,
    GDN_L2NORM_EPS, METAL_GDN_KEY_DIM, METAL_GDN_VALUE_BLOCK, METAL_MAX_GENERAL_HEAD_DIM,
    METAL_MAX_HEAD_DIM, MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS, RMS_NORM_EPS,
};
pub use batch_norm::{
    batch_norm_backward_dims, batch_norm_forward_dims, BatchNormDims, BatchNormOut, RunningStats,
};
pub use budget::{Budget, BudgetTrimHandler, Reservation, Scratch};
pub use checkpoint::{
    prefix_bytes, prefix_bytes_for_version, prefix_bytes_v2, read_prefix, read_prefix_versioned,
    CheckpointPrefix, CheckpointV1, DataCursor, NamedBlob, OptimizerCheckpoint, CHECKPOINT_MAGIC,
    CHECKPOINT_VERSION, CHECKPOINT_VERSION_V2,
};
pub use collective::{BackendCollective, ReduceOp};
pub use dtype::{
    bf16_is_finite, f16_is_finite, f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_is_finite,
    fp8_e4m3_to_f32, fp8_e5m2_is_finite, fp8_e5m2_to_f32, DType,
};
pub use erf_exact::{erf_exact, erf_f64, gelu_erf_backward_exact, gelu_erf_exact};
pub use error::OjasError;
pub use exp_exact::{
    cos_f64, exp_exact, exp_f64, ln_exact, ln_f64, log1p_exact, log1p_f64, log_sum_exp_exact,
    pow_exact, pow_f64, sin_cos_f64,
};
pub use fp8::{
    round_f32_to_fp8_e4m3, round_f32_to_fp8_e5m2, FP8_E4M3_MAX, FP8_E4M3_ONE, FP8_E5M2_MAX,
};
pub use gelu_tanh::{gelu_tanh_backward_exact, gelu_tanh_exact};
pub use hal::{
    AllocError, FenceError, HostLease, HostLeaseMut, MappedBuffer, Provenance, Timeline,
};
pub use ir::{
    broadcast_ir_shapes, IrBinaryOp, IrBuilder, IrCacheKey, IrCapabilities, IrGraph, IrLayout,
    IrNode, IrNodeId, IrOutput, IrReduceOp, IrUnaryOp, MAX_IR_INPUTS, MAX_IR_NODES, MAX_IR_OUTPUTS,
    MAX_IR_RANK,
};
pub use ir_cache::{
    IrCacheStats, IrPipelineCache, DEFAULT_IR_CACHE_MAX_BYTES, DEFAULT_IR_CACHE_MAX_ENTRIES,
    DEFAULT_IR_COMPILE_DEADLINE,
};
pub use lend::{
    lend, lend_at, lend_by_download, lend_host_in_place, scan_f32_grads_by_lend, GradScanSummary,
    HostFold, HostSlice, LendRoute, Lent,
};
pub use limits::{
    checked_product, shape_product, CPU_THREAD_CEILING, GIBIBYTE, KIBIBYTE, MEBIBYTE,
};
pub use op_registry::{
    validate_tensor_finite, BridgeContext, BridgeOutput, Conv3dParams, LossReduction, OpKind,
    OpRegistry, OpSpec, RnnNonlinearity, VendorBridge,
};
pub use paged_kv::{
    pack_q8_head, q8_words_per_head, unpack_q8_head, BlockTable, KvBlockPool, KvPageDType,
};
pub use quant::{
    dequantize_affine_bf16, dequantize_affine_bf16_tensors, dequantize_fp8_bf16,
    dequantize_fp8_bf16_tensors, dequantize_q4_k_block, dequantize_q6_k_block,
    dequantize_scheme_row_f32, f16_bits_to_f32, f32_to_f16_bits, q4_k_scale_min, quantize_affine,
    quantize_fp8_e4m3, quantize_q4_k_block, quantize_q6_k_block, AffineBits, AffineGeometry,
    AffineQuantized, AffineSpec, Fp8Geometry, Fp8Quantized, Fp8Spec, PlacedAffine, PlacedFp8,
    PlacedQuantizedWeight, QuantScheme, QuantizedWeight, AFFINE_GROUP_SIZE, AFFINE_GROUP_SIZES,
    AFFINE_ORACLE_MLX_VERSION, AFFINE_QUANTISER_ID, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
};
pub use rng::SplitMix64;
pub use rope::{mrope_tables, mrope_text_tables, MropeSection};
pub use shapes::{
    abs_backward_dims, abs_forward_dims, accumulate_grad_dims, adagrad_step_batch_dims,
    adagrad_step_dims, adam_step_batch_dims, adam_step_dims, adamw_step_batch_dims,
    adamw_step_dims, add_broadcast_metadata, argmax_rows_dims, attention_backward_dims,
    attention_forward_dims, attention_forward_saving_dims, bce_loss_backward_dims,
    bce_loss_forward_dims, bce_with_logits_backward_dims, bce_with_logits_forward_dims,
    broadcast_add_backward_dims, broadcast_add_forward_dims, broadcast_binary_metadata,
    broadcast_div_backward_dims, broadcast_div_forward_dims, broadcast_mul_backward_dims,
    broadcast_mul_forward_dims, broadcast_shapes, broadcast_sub_backward_dims,
    broadcast_sub_forward_dims, cached_attention_dims, causal_conv1d_silu_backward_dims,
    causal_conv1d_silu_forward_dims, causal_conv1d_silu_packed_backward_dims,
    causal_conv1d_silu_packed_forward_dims, causal_sdpa_backward_dims, causal_sdpa_forward_dims,
    causal_sdpa_grad_shape, channel_layer_norm_backward_dims, channel_layer_norm_forward_dims,
    check_grads_finite_dims, chunked_gdn_backward_dims, chunked_gdn_forward_dims,
    clamp_backward_dims, clamp_forward_dims, clip_grad_norm_dims, concat_dims,
    cross_entropy_mean_backward_dims, cross_entropy_mean_forward_dims, dequant_affine_bf16_dims,
    dequant_fp8_bf16_dims, div_backward_dims, div_forward_dims, dropout_backward_dims,
    dropout_forward_dims, embedding_backward_dims, embedding_forward_dims, exp_backward_dims,
    exp_forward_dims, fill_dims, gated_rms_norm_backward_dims, gated_rms_norm_forward_dims,
    gdn_log_decay_backward_dims, gdn_log_decay_forward_dims, gelu_erf_backward_dims,
    gelu_erf_forward_dims, gelu_tanh_backward_dims, gelu_tanh_forward_dims,
    grad_scaler_unscale_check_dims, group_norm_backward_dims, group_norm_forward_dims,
    huber_loss_backward_dims, huber_loss_forward_dims, inverse_permutation, kl_div_backward_dims,
    kl_div_forward_dims, kv_cache_write_dims, l1_loss_backward_dims, l1_loss_forward_dims,
    l2_normalize_backward_dims, l2_normalize_forward_dims, layer_norm_backward_dims,
    layer_norm_forward_dims, linear_accumulate_dims, linear_backward_dims,
    linear_backward_weight_dims, linear_bias_backward_dims, linear_bias_forward_dims,
    linear_ce_dims, linear_forward_dims, linear_q_backward_input_dims, linear_q_forward_dims,
    linear_quant_forward_dims, log_backward_dims, log_forward_dims, log_softmax_backward_dims,
    log_softmax_forward_dims, matmul_backward_dims, matmul_forward_dims, mse_loss_backward_dims,
    mse_loss_forward_dims, mul_backward_dims, mul_broadcast_metadata, mul_forward_dims,
    muon_ns5_step_dims, neg_backward_dims, neg_forward_dims, nll_loss_backward_dims,
    nll_loss_forward_dims, paged_attention_dims, paged_kv_attention_dims,
    paged_kv_cache_write_dims, paged_kv_write_dims, per_head_sigmoid_gate_backward_dims,
    per_head_sigmoid_gate_forward_dims, permute_dims, permute_output_shape, pow_backward_dims,
    pow_forward_dims, reduce_max_backward_dims, reduce_max_dims, reduce_mean_backward_dims,
    reduce_mean_dims, reduce_min_backward_dims, reduce_min_dims, reduce_sum_backward_dims,
    reduce_sum_dims, relu_backward_dims, relu_forward_dims, residual_add_backward_dims,
    residual_add_forward_dims, rms_norm_backward_dims, rms_norm_forward_dims,
    rms_qk_norm_backward_dims, rms_qk_norm_forward_dims, rms_qkv_norm_forward_dims,
    rmsprop_step_batch_dims, rmsprop_step_dims, rope_half_split_backward_dims,
    rope_half_split_forward_dims, rope_partial_backward_dims, rope_partial_forward_dims,
    scale_forward_dims, scale_grad_dims, seq_mean_backward_dims, seq_mean_forward_dims,
    sgd_step_dims, sigmoid_backward_dims, sigmoid_forward_dims, silu_backward_dims,
    silu_forward_dims, slice_backward_dims, slice_dims, softmax_backward_dims,
    softmax_forward_dims, sqrt_backward_dims, sqrt_forward_dims, sub_backward_dims,
    sub_forward_dims, tanh_backward_dims, tanh_forward_dims, topk_rows_dims, validate_cu_seqlens,
    value_residual_blend_backward_dims, value_residual_blend_forward_dims, AffineDims,
    AttentionBias, AttentionDims, BroadcastDims, BroadcastMetadata, CeDims, ChannelNormDims,
    ConcatDims, Conv1dDims, EmbeddingDims, Fp8Dims, GateDims, GdnDecayDims, GdnDims, GroupNormDims,
    KvDims, LinearCeDims, LinearDims, LinearQDims, LinearQuantDims, MatmulDims, MuonDims,
    PagedAttentionDims, PagedKvAttentionDims, PagedKvBlockWriteDims, PagedKvWriteDims,
    PartialRopeDims, ReduceDims, RmsDims, RopeDims, RopeLayout, SdpaDims, SeqMeanDims, SliceDims,
    MAX_BROADCAST_RANK, MAX_PERMUTE_RANK,
};
pub use source::{
    fill_f32, fill_half, source_dims, upload_by_staging, upload_from, upload_from_in_place,
    HostSink, HostSource, Sink, SourceRoute, Sourced,
};
pub use tanh_exact::{tanh_backward_exact, tanh_exact};
// Launch-geometry rules the GPU backends share: the cached-attention window
// origin and the split-decode scratch.
pub use shapes::{cached_attention_partial_elems, window_start};
pub use spatial::{
    avg_pool2d_backward_dims, avg_pool2d_forward_dims, axial_rope_2d_tables, conv2d_backward_dims,
    conv2d_forward_dims, conv_transpose2d_backward_dims, conv_transpose2d_forward_dims,
    interpolate_bilinear_backward_dims, interpolate_bilinear_forward_dims,
    max_pool2d_backward_dims, max_pool2d_forward_dims, pixel_shuffle, pixel_unshuffle,
    rope_interleaved_backward_dims, rope_interleaved_forward_dims, window_merge, window_partition,
    AvgPool2dDims, BilinearDims, Conv2dDims, Conv2dParams, ConvGrad, ConvTranspose2dDims,
    ConvTranspose2dParams, InterleavedRopeDims, MaxPool2dDims,
};
pub use tensor::{
    f32_all_finite, mix_seed_stream, splitmix64_counter, stream_key, DeviceBuffer, HostElement,
    StridedDescriptor, Tensor, LE_READ_CHUNK_BYTES, READBACK_CHUNK_BYTES,
};

/// Curated user-facing traits and types for `ojas-core`.
pub mod prelude {
    pub use crate::{
        AdamWConfig, Autocast, AutocastMode, Backend, BackendCore, BackendFloat, BackendInt,
        BackendModule, Budget, DType, MuonNs5Config, Numerics, OjasError, Tensor,
    };
}
