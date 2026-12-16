//! Shared kernels for every GPU backend.
//!
//! This crate depends only on `ojas-core`. It does not name wgpu, Metal, CUDA,
//! or HIP types. A future out-of-process backend can use the same geometry,
//! source text, and parity harness.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod geometry;
mod harness;
mod rng;
mod source;

pub use geometry::{
    attention_tiles, cached_attention_splits, cover_1d, fold_grid, gemm_coop_eligible,
    gemm_coop_grid, gemm_grid, gemm_tile, grid_1d, AttentionTiles, Grid, Limits,
    ATTENTION_MAX_HEAD_DIM, ATTENTION_PARTS, CACHED_ATTENTION_LANES, CACHED_ATTENTION_MAX_SPLIT,
    CACHED_ATTENTION_TARGET_GROUPS, GEMM_BIG_TILE, GEMM_COOP_MIN_K, GEMM_COOP_SHARED_BYTES,
    GEMM_COOP_THREADS, GEMM_COOP_TILE, GEMM_TILE,
};
pub use harness::{linear_close, max_abs, splitmix_f32};
pub use rng::SplitMix64;
pub use source::{
    affine_wgsl, clip_slots, common_wgsl, wgsl_module, WgslModule, CLIP_MAX_SLOTS, CLIP_NORM_BASE,
    CLIP_SCALE_BASE,
};
