//! Shared kernels for every GPU backend.
//!
//! This crate depends only on `ojas-core`. It does not name wgpu, Metal, CUDA,
//! or HIP types. A future out-of-process backend can use the same geometry,
//! source text, and parity harness.

#![forbid(unsafe_code)]

mod geometry;
mod harness;
pub mod ir;
mod rng;
mod source;

pub use geometry::{
    attention_tiles, cached_attention_splits, cover_1d, fold_grid, gemm_grid, gemm_tile, grid_1d,
    AttentionTiles, Grid, Limits, ATTENTION_MAX_HEAD_DIM, ATTENTION_PARTS, CACHED_ATTENTION_LANES,
    CACHED_ATTENTION_MAX_SPLIT, CACHED_ATTENTION_TARGET_GROUPS, GEMM_BIG_TILE, GEMM_TILE,
};
pub use harness::{
    bit_exact_eq, linear_close, max_abs, splitmix_f32, verify_exact_contract, ParityPolicy,
};
pub use ir::{
    all_ops, emit_ir, emit_kernel, emit_module, kernel_ir, CompiledKernel, CompiledModule,
    KernelIr, KernelNumerics, OpKind, Target,
};
pub use rng::SplitMix64;
pub use source::{
    affine_wgsl, clip_slots, wgsl_module, WgslModule, CLIP_MAX_SLOTS, CLIP_NORM_BASE,
    CLIP_SCALE_BASE,
};
