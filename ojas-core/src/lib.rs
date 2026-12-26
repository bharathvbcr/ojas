//! Frozen ojas API.
//!
//! `Tensor`, [`OjasError`], [`Backend`], the capability traits, schedules, and
//! the checkpoint v1 types live here. Numeric kernels do not. This crate
//! depends only on the standard library.
//!
//! Shape validators live under [`shapes`] and [`spatial`]; backend-contract
//! constants and helpers live under [`backend_contract`].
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
// The typed provider registry extension points are built on (`ojas_core::registry::...`).
pub mod registry;
mod rng;
mod rope;
pub mod schedule;
pub mod shapes;
mod source;
pub mod spatial;
// The step-provider contract a training loop drives (one definition, below every backend).
// A public module rather than root re-exports: its names (`ParamSpec`, `StepError`, ...)
// are generic enough to be read as `ojas_core::step::...`.
// A plain comment, not `///`: an outer doc on the declaration is merged with step.rs's `//!`
// docs and rustdoc then resolves their intra-doc links from this scope, not the module's.
pub mod step;
mod tanh_exact;
mod tensor;

/// Backend-contract constants and helper functions used by backend implementations.
pub mod backend_contract {
    pub use crate::backend::{
        adamw_step_batch_via_scale_grad, attention_scale, broadcast_scalar, check_adagrad,
        check_adam, check_adamw, check_rmsprop, check_sgd, clip_scale, next_step, pow_u64,
        rank_logits, refuse_bf16_operands, refuse_bf16_pointwise, refuse_bf16_table,
        refuse_f16_pointwise, refuse_half_pointwise, refuse_unsupported_metal_gdn,
        refuse_unsupported_metal_general_head_dim, refuse_unsupported_metal_head_dim, require_ns5,
        sdpa_scale, ADAMW_BETA1, ADAMW_BETA2, ADAMW_EPS, CLIP_GRAD_NORM_EPS, GDN_CHECKPOINT_TOKENS,
        GDN_L2NORM_EPS, METAL_GDN_KEY_DIM, METAL_GDN_VALUE_BLOCK, METAL_MAX_GENERAL_HEAD_DIM,
        METAL_MAX_HEAD_DIM, MUON_NS5_A, MUON_NS5_B, MUON_NS5_C, MUON_NS_EPS, RMS_NORM_EPS,
    };
    pub use crate::limits::CPU_THREAD_CEILING;
    pub use crate::shapes::{cached_attention_partial_elems, window_start};
}

/// Core types and capability traits commonly imported together.
pub mod prelude {
    pub use crate::{
        AdamWConfig, Autocast, AutocastGuard, AutocastMode, Backend, BackendCore, BackendFloat,
        BackendId, BackendInt, BackendModule, BackendOptim, Budget, DType, Decay, LrSchedule,
        MuonNs5Config, Ns5Precision, Numerics, OjasError, ScheduleError, Tensor,
    };
}

pub use autocast::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_f32_to_bf16, round_f32_to_f16,
    Autocast, AutocastGuard, AutocastMode, Fp8DelayedScalingConfig, GradScaler, GradScalerConfig,
    MAX_FP8_HISTORY_LEN, MAX_FP8_TRACKED_TENSORS,
};
#[doc(hidden)]
pub use autocast::{
    AutocastClass, AutocastDtypeBoundary, AUTOCAST_DTYPE_BOUNDARY_POLICY, SAM_AUTOCAST_POLICY,
};
pub use backend::{
    AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, AdamWBatchEntry, AdamWConfig,
    AdamWScalars, AffineGrad, AttentionGrad, AttentionOpts, Backend, BackendCapabilities,
    BackendCore, BackendFloat, BackendId, BackendInt, BackendModule, BackendOptim, BceOpts,
    CeChunk, CeGrads, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad, GdnInputs, GemmProvider,
    LinearCe, MuonNs5Config, Ns5Precision, Numerics, OptimizerKind, PerHeadGateGrad,
    RMSpropBatchEntry, RMSpropConfig, RmspropConfig, SgdConfig, SubnormalMode, ValueResidualGrad,
    BACKEND_METHODS, BACKEND_OP_METHODS, CORE_EXACT_OPS,
};
pub use batch_norm::{BatchNormOut, RunningStats};
pub use budget::{Budget, BudgetTrimHandler, Reservation, Scratch};
pub use checkpoint::{
    prefix_bytes, prefix_bytes_for_version, prefix_bytes_v2, prefix_bytes_v3, read_prefix,
    read_prefix_versioned, CheckpointPrefix, CheckpointV1, DataCursor, NamedBlob,
    OptimizerCheckpoint, CHECKPOINT_MAGIC, CHECKPOINT_VERSION, CHECKPOINT_VERSION_V2,
    CHECKPOINT_VERSION_V3,
};
pub use collective::{BackendCollective, ReduceOp};
pub use dtype::{
    bf16_is_finite, f16_is_finite, f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_is_finite,
    fp8_e4m3_to_f32, fp8_e5m2_is_finite, fp8_e5m2_to_f32, DType,
};
pub use erf_exact::{erf_exact, erf_f64, gelu_erf_backward_exact, gelu_erf_exact};
pub use error::{fmt_bytes, CapacityCause, CapacityDetail, OjasError};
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
pub use limits::{checked_product, shape_product, GIBIBYTE, KIBIBYTE, MEBIBYTE};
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
pub use rope::{
    mrope_tables, mrope_text_tables, rope_tables_1d, rope_tables_2d, MropeSection, RopeScaling,
};
pub use schedule::{
    scaled_lr, CosineSchedule, Decay, LrSchedule, ScheduleError, WsdSchedule, COSINE_FLOOR_FRAC,
    MAX_LOSS_POINTS, WSD_DECAY_FRAC,
};
pub use shapes::{
    broadcast_shapes, causal_sdpa_grad_shape, inverse_permutation, permute_output_shape,
    resolve_paged_kv_slots, validate_paged_kv_attention_indices, AttentionBias, AttentionMask,
    RopeLayout, MAX_BROADCAST_RANK, MAX_PERMUTE_RANK, PAGED_KV_SKIP_SLOT,
};
pub use source::{
    fill_f32, fill_half, upload_by_staging, upload_from, upload_from_in_place, HostSink,
    HostSource, Sink, SourceRoute, Sourced,
};
pub use spatial::{
    axial_rope_2d_tables, pixel_shuffle, pixel_unshuffle, window_merge, window_partition,
    Conv2dParams, ConvGrad, ConvTranspose2dParams,
};
pub use tanh_exact::{tanh_backward_exact, tanh_exact, tanh_f64};
pub use tensor::{
    f32_all_finite, mix_seed_stream, splitmix64_counter, stream_key, DeviceBuffer, HostElement,
    StridedDescriptor, Tensor, LE_READ_CHUNK_BYTES, READBACK_CHUNK_BYTES,
};
