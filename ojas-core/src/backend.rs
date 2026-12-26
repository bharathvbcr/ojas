//! Nanolab-default forward and backward operations.
//!
//! The trait is the frozen contract. This crate does not implement it.
//! Later crates own the CPU reference and the Metal kernels. There is no
//! silent fallback from [`BackendId::Metal`] to [`BackendId::Cpu`].

use crate::autocast::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_f32_to_bf16, round_f32_to_f16,
    AutocastGuard, AutocastMode,
};
use crate::batch_norm::BatchNormOut;
use crate::budget::Budget;
use crate::dtype::{fp8_e4m3_to_f32, fp8_e5m2_to_f32, DType};
use crate::ir::IrGraph;
use crate::lend::{HostFold, Lent};
use crate::source::{HostSource, Sourced};
use crate::spatial::{Conv2dParams, ConvGrad, ConvTranspose2dParams};
use crate::tensor::Tensor;
use crate::OjasError;

/// Explicit device selection. Callers choose one. Nothing here picks for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendId {
    /// `Cpu` variant (cpu).
    Cpu,
    /// `Metal` variant (metal).
    Metal,
    /// `Wgpu` variant (wgpu).
    Wgpu,
    /// `Cuda` variant (cuda).
    Cuda,
    /// `Hip` variant (hip).
    Hip,
}

/// Arithmetic contract a backend promises.
///
/// `Exact` is the reference: reductions run in ascending index order without
/// fused multiply-add, and the bits do not depend on the thread count.
///
/// **Precision (`f32` vs `f64` accumulation) on `ojas-cpu`**: GEMM,
/// attention, softmax, RMSNorm, and pointwise ops accumulate in `f32`, while
/// the following `ojas-cpu` reference ops accumulate in `f64` (still in fixed
/// ascending order, rounded once to `f32` at the store) to preserve accuracy
/// and avoid intermediate overflow:
/// - Optimizers (`ojas-cpu/src/optim.rs`): `adamw_step` (under `Exact`, every
///   element op is `f64` rounded once to `f32`; step scalars are always
///   `f64`), `clip_grad_norm` (`f64` sum of squares), `muon_ns5_step` (`f64`
///   Frobenius norm and step scalars).
/// - Encoder norms & broadcast reductions (`ojas-cpu/src/encoder_ops.rs`):
///   `layer_norm_forward`, `layer_norm_backward`,
///   `channel_layer_norm_forward`, `channel_layer_norm_backward`,
///   `group_norm_forward`, `group_norm_backward`, `linear_bias_backward`
///   (bias sum), `broadcast_add_backward`, `broadcast_mul_backward`.
/// - CNN ops (`ojas-cpu/src/cnn_ops.rs`): `avg_pool2d_forward`,
///   `avg_pool2d_backward`, `batch_norm_forward`, `batch_norm_backward`.
/// - GDN (`ojas-cpu/src/gdn.rs`): `chunked_gdn_forward`,
///   `chunked_gdn_backward` (`l2norm` sum of squares and scale in `f64`).
/// - Gemma / vision / spatial / pointwise (`ojas-cpu/src/gemma_ops.rs`,
///   `vision_ops.rs`, `spatial.rs`, `pointwise.rs`): `seq_mean_forward`,
///   `seq_mean_backward`, `l2_normalize_forward`, `l2_normalize_backward`,
///   `reduce_sum`, `reduce_mean`, `tanh_forward`, `tanh_backward`,
///   `interpolate_bilinear_forward`, `interpolate_bilinear_backward`,
///   `value_residual_blend_backward`, and `gelu_erf_forward` /
///   `gelu_erf_backward` (`f64` erf series).
///
/// On the CPU, every transcendental in `Exact` mode (`exp`, `ln`, unbounded
/// `log1p`, `cos`, `sin_cos`, `pow`, `erf`, `tanh`) uses pure-Rust, no-libm
/// `f64` helpers (`exp_exact`, `ln_exact`, `ln_f64`, `log1p_f64`, `cos_f64`,
/// `sin_cos_f64`, `pow_f64`, `erf_exact`, `tanh_exact`) rather than platform
/// `libm`, so CPU `Exact` outputs — including cross-entropy, fused
/// cross-entropy, GDN log-decay softplus, cosine schedules, and RoPE tables —
/// are bit-identical across platforms (macOS and Linux) as well as across
/// thread counts.
///
/// **GPU backends under `Numerics::Exact`**:
/// - Every GPU backend (`CudaBackend`, `MetalBackend`, `WgpuBackend`) exposes
///   the shared [`CORE_EXACT_OPS`] baseline in [`BackendCapabilities::exact_ops`]
///   using fixed-order, contraction-disabled kernels and fails closed with
///   [`OjasError::Unsupported`] on any op outside its `exact_ops`.
/// - `CudaBackend` compiles exact kernels with `--ftz=false` and reports
///   [`SubnormalMode::Preserve`], matching CPU `Exact` bit-for-bit across all
///   values.
/// - `MetalBackend` (Apple GPU hardware FTZ) and `WgpuBackend` (portable WGSL
///   FTZ) report [`SubnormalMode::FlushToZero`], matching CPU `Exact`
///   bit-for-bit on all normal values.
///
/// `Fast` may fuse multiply-adds, use SIMD intrinsics or a vendor BLAS, and
/// reorder within a reduction; the bits still must not depend on the thread
/// count, and results are compared to `Exact` at a stated tolerance rather
/// than bitwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Numerics {
    /// `Exact` variant (exact).
    Exact,
    #[default]
    /// `Fast` variant (fast).
    Fast,
}

/// How a backend handles IEEE-754 `f32` subnormal values under
/// [`Numerics::Exact`], and in the kernelgen-generated ops under
/// [`Numerics::Fast`] too.
///
/// A backend's declared mode covers its `ojas-kernelgen`-generated ops (the
/// `ojas_gen_*` / `gen_*` kernels) in both numerics modes, not only its
/// [`Numerics::Exact`] ops: a [`SubnormalMode::FlushToZero`] backend's
/// generated ops flush in [`Numerics::Fast`] as well.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SubnormalMode {
    /// IEEE-754 subnormals are preserved (no FTZ / DAZ).
    ///
    /// Examples: CPU (`CpuBackend`) and CUDA (`--ftz=false`).
    Preserve,
    /// Hardware or driver flushes subnormal operands, intermediates, and/or
    /// results to zero (FTZ).
    ///
    /// Example: Apple GPUs on Metal (`MetalBackend`), where FTZ is a hardware
    /// property that cannot be disabled by compiler flags, and portable WGSL
    /// (`WgpuBackend`), where the shading language permits FTZ.
    ///
    /// For their inputs and outputs, the kernelgen-generated MSL and WGSL ops
    /// do not rely on the hardware for this. In both numerics modes they
    /// flush every `f32` they load from or store to a device buffer to the
    /// zero of the same sign explicitly, so an adapter that would keep
    /// subnormals still sees flushed operands and results. Arithmetic
    /// between the load and the store is left to the hardware.
    #[default]
    FlushToZero,
}

/// Shared baseline of core transformer training ops that every backend
/// supporting [`Numerics::Exact`] (CPU, CUDA, Metal, and wgpu) must cover in
/// [`BackendCapabilities::exact_ops`].
///
/// Covers linear/GEMM, RMSNorm, softmax, elementwise activations/binary ops,
/// cross-entropy loss, causal scaled dot-product attention (forward and
/// backward), and AdamW optimizer steps. Any op outside a backend's
/// `exact_ops` must fail closed with [`OjasError::Unsupported`] under
/// [`Numerics::Exact`].
pub const CORE_EXACT_OPS: &[&str] = &[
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
    "relu_forward",
    "relu_backward",
    "silu_forward",
    "silu_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "mul_forward",
    "mul_backward",
    "residual_add_forward",
    "residual_add_backward",
    "scale_forward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "causal_sdpa_forward",
    "causal_sdpa_backward",
    "adamw_step",
    "adamw_step_scaled",
];

/// Machine-readable per-op support and [`Numerics::Exact`] coverage for a
/// backend.
///
/// Returned by [`BackendCore::capabilities`]. Every op name is an `op` method
/// name from [`BACKEND_OP_METHODS`].
///
/// Defaults fail-closed to empty slices (no ops supported, no ops exact) and
/// [`SubnormalMode::FlushToZero`], so a backend that omits
/// [`BackendCore::capabilities`] cannot falsely advertise op support,
/// [`Numerics::Exact`] semantics, or IEEE-754 subnormal preservation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Trait `op` methods supported by this backend (excluding ops that
    /// unconditionally return [`OjasError::Unsupported`]).
    pub supported_ops: &'static [&'static str],
    /// Subset of `supported_ops` that honor [`Numerics::Exact`] under this
    /// backend handle's active configuration. Always empty when
    /// [`BackendCore::numerics`] returns [`Numerics::Fast`].
    pub exact_ops: &'static [&'static str],
    /// Element dtypes supported for compute on this backend. Defaults empty
    /// (fail-closed) when omitted via [`Self::empty`] or [`Default::default`].
    pub supported_dtypes: &'static [DType],
    /// How this backend handles IEEE-754 `f32` subnormals under
    /// [`Numerics::Exact`]. Under [`SubnormalMode::FlushToZero`] the flush
    /// also applies to the backend's Fast-tier kernelgen-generated ops
    /// ([`Numerics::Fast`]); see [`SubnormalMode`].
    pub subnormals: SubnormalMode,
}

impl BackendCapabilities {
    /// An empty, fail-closed capability descriptor (no supported or exact ops,
    /// conservative [`SubnormalMode::FlushToZero`]).
    pub const fn empty() -> Self {
        Self {
            supported_ops: &[],
            exact_ops: &[],
            supported_dtypes: &[],
            subnormals: SubnormalMode::FlushToZero,
        }
    }

    /// `true` if `dtype` is listed in [`Self::supported_dtypes`].
    pub fn supports_dtype(&self, dtype: DType) -> bool {
        self.supported_dtypes.contains(&dtype)
    }

    /// `true` if `DType::F16` compute is advertised by this backend.
    pub fn supports_f16(&self) -> bool {
        self.supports_dtype(DType::F16)
    }

    /// `true` if this backend preserves IEEE-754 `f32` subnormals under
    /// [`Numerics::Exact`].
    pub const fn preserves_subnormals(&self) -> bool {
        matches!(self.subnormals, SubnormalMode::Preserve)
    }

    /// `true` if `op` is listed in [`Self::supported_ops`].
    pub fn supports(&self, op: &str) -> bool {
        self.supported_ops.contains(&op)
    }

    /// `true` if `op` is listed in [`Self::exact_ops`].
    pub fn supports_exact(&self, op: &str) -> bool {
        self.exact_ops.contains(&op)
    }

    /// Return the subset of `required` ops that are not in
    /// [`Self::supported_ops`], preserving input order.
    pub fn unsupported_ops<'a>(&self, required: &[&'a str]) -> Vec<&'a str> {
        required
            .iter()
            .copied()
            .filter(|op| !self.supports(op))
            .collect()
    }

    /// Return the subset of `required` ops that are not in
    /// [`Self::exact_ops`], preserving input order.
    pub fn non_exact_ops<'a>(&self, required: &[&'a str]) -> Vec<&'a str> {
        required
            .iter()
            .copied()
            .filter(|op| !self.supports_exact(op))
            .collect()
    }
}

/// Which GEMM implementation a backend may run.
///
/// [`Numerics::Exact`] selects only [`GemmProvider::CpuReference`] or
/// [`GemmProvider::TesslFixedOrder`]. MPS, MLX, and Accelerate do not promise
/// a summation order, so [`GemmProvider::select`] never returns them for
/// `Exact`. They are not wired as Ojas backends. CubeCL is not a provider; if
/// it were added it would be non-exact only, with a pinned strategy, never
/// `Strategy::Auto`, and never an atomic K-split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GemmProvider {
    /// Packed ascending-index `f32` product. The CPU exact kernel.
    CpuReference,
    /// Tessl's fixed-order f32 GEMM: one output per thread, ascending `k`,
    /// a precise multiply then a precise add. Not TensorOps. Exact on Metal,
    /// except that the Apple GPU path (hardware or driver, not a build
    /// setting) flushes every subnormal value to zero there: operands,
    /// products, partial sums and results. Bit-identity with CPU Exact holds
    /// only when none of those is subnormal (tessl card ft-02eec315).
    TesslFixedOrder,
    /// Tessl TensorOps. Its reduction order is not the exact contract.
    TesslTensorOps,
    /// Apple Accelerate `cblas_sgemm` / `cblas_ssyrk`. Non-exact. macOS fast path.
    Accelerate,
    /// Vendor CBLAS `cblas_sgemm` / `cblas_ssyrk` (OpenBLAS, BLIS, MKL). Non-exact.
    /// Non-macOS fast path when the `cblas` feature is enabled.
    Cblas,
    /// Portable fast GEMM (`sgemm_tile`, wgpu, HIP, out-of-tree GPU backends). Non-exact.
    PortableFast,
    /// Metal Performance Shaders. Not wired. Non-exact.
    Mps,
    /// MLX. Not wired. Non-exact.
    Mlx,
}

impl GemmProvider {
    /// Provider for an exact or fast GEMM on `backend`.
    ///
    /// MPS and MLX are never returned. Accelerate is returned only for a fast
    /// CPU GEMM on macOS; non-macOS fast CPU builds return
    /// [`GemmProvider::Cblas`] when the `cblas` feature is enabled and
    /// [`GemmProvider::PortableFast`] otherwise.
    pub const fn select(numerics: Numerics, backend: BackendId) -> Self {
        match (numerics, backend) {
            (Numerics::Exact, BackendId::Metal) => Self::TesslFixedOrder,
            (
                Numerics::Exact,
                BackendId::Cpu | BackendId::Wgpu | BackendId::Cuda | BackendId::Hip,
            ) => Self::CpuReference,
            (Numerics::Fast, BackendId::Metal) => Self::TesslTensorOps,
            (Numerics::Fast, BackendId::Cpu) => Self::cpu_fast(),
            (Numerics::Fast, BackendId::Wgpu | BackendId::Cuda | BackendId::Hip) => {
                Self::PortableFast
            }
        }
    }

    const fn cpu_fast() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Accelerate
        }
        #[cfg(all(not(target_os = "macos"), feature = "cblas"))]
        {
            Self::Cblas
        }
        #[cfg(all(not(target_os = "macos"), not(feature = "cblas")))]
        {
            Self::PortableFast
        }
    }

    /// `true` when this provider may run under [`Numerics::Exact`].
    pub const fn allows_exact(self) -> bool {
        matches!(self, Self::CpuReference | Self::TesslFixedOrder)
    }

    /// Executes or returns numerics.
    pub const fn numerics(self) -> Numerics {
        if self.allows_exact() {
            Numerics::Exact
        } else {
            Numerics::Fast
        }
    }
}

/// RMSNorm epsilon for the nanolab default (`mixers.py` `RMSNorm`, `eps=1e-6`).
/// Do not substitute [`f32::EPSILON`].
pub const RMS_NORM_EPS: f32 = 1e-6;

/// Added to the total gradient norm in the denominator of `clip_grad_norm_`.
///
/// The coefficient is `max_norm / (total_norm + CLIP_GRAD_NORM_EPS)`.
/// Gradients are multiplied by `min(1, coefficient)`. The constant stays in
/// the denominator even when the coefficient is clamped to 1.
pub const CLIP_GRAD_NORM_EPS: f32 = 1e-6;

/// `MetalBackend`'s causal attention *forward* refuses a head dimension above
/// this.
///
/// The tiled forward kernels are instantiated for widths 16, 32, 64, 128, 256
/// and 512, and a head dimension pads up to the next width (so 320 runs on the
/// 512 kernel). Nothing is clamped: a larger head dimension is
/// [`OjasError::UnsupportedHeadDim`]. The other attention kernels ojas builds
/// (the backward, the general attention kernels, cached attention) stop at
/// [`METAL_MAX_GENERAL_HEAD_DIM`]; a non-causal `attention_forward` that
/// routes to tessl's `encoder_attn` is that kernel's own limit (it runs 512). `WgpuBackend` is not covered by either: its
/// limit is `ojas_kernels::ATTENTION_MAX_HEAD_DIM` (256, one WebGPU workgroup
/// of 256 invocations). The separate tiny training step in
/// `ojas-metal/src/gpu.rs` accepts only 64 and refuses anything else as a
/// shape error.
pub const METAL_MAX_HEAD_DIM: u32 = 512;

/// The head dimension the other attention kernels ojas builds for Metal stop at: the tiled
/// backward (`ojas_attn_bwd_*`, `ojas_attn_gen_bwd_*`; two accumulators of
/// the head width a thread cannot hold at 512), the scalar general forward
/// (eight values per lane of a 32-lane simdgroup), the split-K kernels and
/// cached attention. A model whose attention runs the whole stack on Metal
/// preflights against this, not [`METAL_MAX_HEAD_DIM`].
pub const METAL_MAX_GENERAL_HEAD_DIM: u32 = 256;

const _: () = assert!(METAL_MAX_GENERAL_HEAD_DIM <= METAL_MAX_HEAD_DIM);

/// Newton-Schulz coefficients from nanolab `zeropower_via_newtonschulz5`.
pub const MUON_NS5_A: f64 = 3.4445;
/// Constant `MUON_NS5_B`.
pub const MUON_NS5_B: f64 = -4.7750;
/// Constant `MUON_NS5_C`.
pub const MUON_NS5_C: f64 = 2.0315;

/// Divisor epsilon inside that Newton-Schulz normalization (`eps: float = 1e-7`).
pub const MUON_NS_EPS: f64 = 1e-7;

/// nanolab `Config.beta1`.
pub const ADAMW_BETA1: f64 = 0.9;
/// nanolab `Config.beta2` (0.95, not 0.999).
pub const ADAMW_BETA2: f64 = 0.95;
/// nanolab `Config.eps` for AdamW. This is not [`CLIP_GRAD_NORM_EPS`].
pub const ADAMW_EPS: f64 = 1e-8;

/// `1 / sqrt(head_dim)` in f32. `head_dim == 0` is [`OjasError::OutOfRange`].
pub fn sdpa_scale(head_dim: u32) -> Result<f32, OjasError> {
    if head_dim == 0 {
        return Err(OjasError::OutOfRange {
            op: "sdpa_scale",
            detail: "head_dim is 0".to_string(),
        });
    }
    Ok(1.0 / (head_dim as f32).sqrt())
}

/// The score scale of a general-attention call: `scale` when
/// [`AttentionOpts::scale`] is set, [`sdpa_scale`]`(head_dim)` when it is
/// `None`. A non-finite explicit scale is [`OjasError::NonFinite`]; zero and
/// negative scales are legal (zero makes every visible key equal). Backends
/// call this for the value, so the default stays one rule.
pub fn attention_scale(head_dim: u32, scale: Option<f32>) -> Result<f32, OjasError> {
    match scale {
        None => sdpa_scale(head_dim),
        Some(s) if s.is_finite() => Ok(s),
        Some(_) => Err(OjasError::NonFinite {
            op: "attention_scale",
        }),
    }
}

/// The order logits are ranked in for decoding: column `a` of `row` against
/// column `b`, value descending, then column ascending. `+0.0` and `-0.0`
/// are one value, so a tie between them goes to the lower column, as
/// `torch.argmax` and [`crate::BackendInt::argmax_rows`] take ties; `-inf` ranks after
/// every finite value. Distinct columns never compare equal. NaN is not
/// ranked: callers refuse it first. [`crate::BackendInt::topk_rows`] and
/// `ojas_infer`'s sampler (`top_k`, and temperature 0) rank by it, so every
/// greedy pick in ojas is the lowest column of the largest value.
pub fn rank_logits(row: &[f32], a: usize, b: usize) -> std::cmp::Ordering {
    let key = |v: f32| if v == 0.0 { 0.0 } else { v };
    key(row[b]).total_cmp(&key(row[a])).then(a.cmp(&b))
}

/// Metal's causal attention forward refuses `head_dim > METAL_MAX_HEAD_DIM`.
/// CPU allows any non-zero head dimension.
/// Neither path accepts 0. This does not clamp. Callers that run anything
/// else on Metal use [`refuse_unsupported_metal_general_head_dim`].
pub fn refuse_unsupported_metal_head_dim(
    backend: BackendId,
    head_dim: u32,
) -> Result<(), OjasError> {
    refuse_metal_head_dim_above(
        "refuse_unsupported_metal_head_dim",
        backend,
        head_dim,
        METAL_MAX_HEAD_DIM,
    )
}

/// [`refuse_unsupported_metal_head_dim`] against
/// [`METAL_MAX_GENERAL_HEAD_DIM`]: the check for the backward, general
/// attention, cached attention and a whole-model preflight.
pub fn refuse_unsupported_metal_general_head_dim(
    backend: BackendId,
    head_dim: u32,
) -> Result<(), OjasError> {
    refuse_metal_head_dim_above(
        "refuse_unsupported_metal_general_head_dim",
        backend,
        head_dim,
        METAL_MAX_GENERAL_HEAD_DIM,
    )
}

fn refuse_metal_head_dim_above(
    op: &'static str,
    backend: BackendId,
    head_dim: u32,
    limit: u32,
) -> Result<(), OjasError> {
    if head_dim == 0 {
        return Err(OjasError::OutOfRange {
            op,
            detail: "head_dim is 0".to_string(),
        });
    }
    if backend == BackendId::Metal && head_dim > limit {
        return Err(OjasError::UnsupportedHeadDim { head_dim, limit });
    }
    Ok(())
}

/// Next optimizer step. `u64::MAX` is refused so the count cannot wrap to 0.
pub fn next_step(step: u64) -> Result<u64, OjasError> {
    step.checked_add(1).ok_or_else(|| OjasError::OutOfRange {
        op: "next_step",
        detail: "step counter is u64::MAX".to_string(),
    })
}

/// The NS5 step runs five iterations. Any other count is an error.
pub fn require_ns5(steps: u32) -> Result<(), OjasError> {
    if steps == 5 {
        Ok(())
    } else {
        Err(OjasError::OutOfRange {
            op: "require_ns5",
            detail: format!("Newton-Schulz steps {steps} != 5"),
        })
    }
}

/// f64 binary exponentiation. A huge exponent underflows to 0 for a base in
/// `[0, 1)` instead of overflowing, which is what bias correction needs.
///
/// Every backend forms AdamW bias correction with this, so the f64 bits of
/// `1 - beta^step` are the same on CPU, Metal and wgpu.
pub fn pow_u64(base: f64, mut exp: u64) -> f64 {
    let mut result = 1.0f64;
    let mut b = base;
    while exp > 0 {
        if exp & 1 == 1 {
            result *= b;
        }
        exp >>= 1;
        if exp > 0 {
            b *= b;
        }
    }
    result
}

/// Global-norm clip coefficient `min(1, max_norm / (total_norm + eps))`.
///
/// Torch's `clip_grad_norm_` forms `clip_coef = max_norm / (total_norm +
/// 1e-6)` and then `clamp(max=1.0)` (`torch/nn/utils/clip_grad.py:164-168`),
/// so a `max_norm` of `+inf`, which torch documents as "measure the norm
/// only", and a coefficient that overflows `f32` both give 1 (ft-9c13f472
/// D3b). Here a `+inf` `max_norm` needs a finite `total_norm`; every
/// backend skips its scale pass for a coefficient of 1.
///
/// A NaN or `-inf` `max_norm`, a non-finite `total_norm` and a NaN
/// coefficient are [`OjasError::NonFinite`]; a negative `max_norm` or
/// `total_norm` is [`OjasError::OutOfRange`]. The caller scales only on `Ok`.
///
/// A `max_norm` of 0 is accepted and gives 0, so the gradients are zeroed:
/// torch's `clip_grad_norm_(max_norm=0)` does the same, and the oracle
/// compares this op to torch. It is not "no clipping". ojas-model's
/// `TrainConfig::validate` refuses a `grad_clip` of 0 for that reason, and
/// also refuses `+inf` (its JSON form cannot carry it; use `f32::MAX`).
pub fn clip_scale(max_norm: f32, total_norm: f32) -> Result<f32, OjasError> {
    const OP: &str = "clip_grad_norm";
    if !total_norm.is_finite() || max_norm.is_nan() || max_norm == f32::NEG_INFINITY {
        return Err(OjasError::NonFinite { op: OP });
    }
    if max_norm < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("max_norm {max_norm} is negative"),
        });
    }
    // A norm is a square root: a negative one is a caller bug, and
    // `-1e-6 + eps == 0` would otherwise read as a coefficient overflow.
    if total_norm < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("total_norm {total_norm} is negative"),
        });
    }
    let coef = max_norm / (total_norm + CLIP_GRAD_NORM_EPS);
    if coef.is_nan() {
        return Err(OjasError::NonFinite { op: OP });
    }
    // `+inf` here is torch's `clamp(max=1.0)` of an overflow, or of
    // `max_norm = +inf`: no clipping.
    Ok(coef.min(1.0))
}

/// Validate an [`AdamWConfig`] and the step it will run, returning
/// `(next_step, 1 - beta1^next, 1 - beta2^next)`.
///
/// Refused, before any state is touched: a non-finite scalar
/// ([`OjasError::NonFinite`]); a beta outside `[0, 1)`, `eps <= 0`, a
/// negative `lr` or `weight_decay`, a step of `u64::MAX`, or a bias
/// correction that is not a positive finite value ([`OjasError::OutOfRange`]).
pub fn check_adamw(config: AdamWConfig, step: u64) -> Result<(u64, f64, f64), OjasError> {
    const OP: &str = "adamw_step";
    let scalars = [
        config.lr,
        config.beta1,
        config.beta2,
        config.eps,
        config.weight_decay,
        config.grad_scale,
    ];
    if scalars.iter().any(|value| !value.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    if !(config.beta1 >= 0.0 && config.beta1 < 1.0 && config.beta2 >= 0.0 && config.beta2 < 1.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adamw beta must be in [0, 1)".to_string(),
        });
    }
    if config.eps <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adamw eps must be > 0".to_string(),
        });
    }
    if config.grad_scale <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("grad_scale {} must be > 0", config.grad_scale),
        });
    }
    for (name, value) in [("lr", config.lr), ("weight_decay", config.weight_decay)] {
        if value < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("{name} {value} is negative"),
            });
        }
    }
    let next = next_step(step)?;
    let bc1 = 1.0 - pow_u64(config.beta1, next);
    let bc2 = 1.0 - pow_u64(config.beta2, next);
    if !(bc1.is_finite() && bc2.is_finite() && bc1 > 0.0 && bc2 > 0.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adamw bias correction is not a positive finite value".to_string(),
        });
    }
    Ok((next, bc1, bc2))
}

/// Validate [`AdagradConfig`] and compute the effective step learning rate
/// `lr / (1 + step * lr_decay)`.
pub fn check_adagrad(config: AdagradConfig, step: u64) -> Result<f64, OjasError> {
    const OP: &str = "adagrad_step";
    let scalars = [config.lr, config.lr_decay, config.weight_decay, config.eps];
    if scalars.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    if config.lr < 0.0 || config.lr_decay < 0.0 || config.weight_decay < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adagrad lr, lr_decay, and weight_decay must be >= 0".to_string(),
        });
    }
    if config.eps <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adagrad eps must be > 0".to_string(),
        });
    }
    let denom = 1.0 + (step as f64) * config.lr_decay;
    let clr = config.lr / denom;
    if !clr.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    Ok(clr)
}

/// The host-side scalars of one AdamW step, formed once in f64 from a
/// config and the bias corrections. This is the one owner of the formulas
/// every backend and the host trainer used to spell out: the decoupled-decay
/// factor `1 - lr * weight_decay`, `1 - beta1`, `1 - beta2`,
/// `step_size = lr / bc1` and `sqrt(bc2)`. A backend rounds the fields it
/// needs to f32 (one cast each, never an f32 recomputation), so the f32
/// bits agree on every backend that starts from the same bias corrections.
///
/// [`AdamWScalars::new`] is the checked path: it calls [`check_adamw`], so
/// the config is refused before anything is formed and the bias corrections
/// are [`pow_u64`]'s. [`AdamWScalars::from_bias_corrections`] forms the same
/// scalars from bias corrections the caller computed (torch's libm `pow`,
/// for the host AdamW that reproduces torch bit for bit) and validates
/// nothing: the caller's own checks must already have run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWScalars {
    /// The post-increment step the bias corrections were formed for.
    pub step: u64,
    /// `1 - beta1^step`.
    pub bc1: f64,
    /// `1 - beta2^step`.
    pub bc2: f64,
    /// Beta1 (`beta1`).
    pub beta1: f64,
    /// Beta2 (`beta2`).
    pub beta2: f64,
    /// Eps (`eps`).
    pub eps: f64,
    /// `1 - lr * weight_decay`.
    pub decay: f64,
    /// `1 - beta1`, torch's `lerp` weight.
    pub one_minus_b1: f64,
    /// `1 - beta2`.
    pub one_minus_b2: f64,
    /// `lr / bc1`.
    pub step_size: f64,
    /// `sqrt(bc2)`.
    pub bc2_sqrt: f64,
    /// `weight_decay != 0`: the decay multiply runs at all.
    pub decays: bool,
    /// `1 - beta1 < 0.5`: torch's `lerp` uses `m + w * (g - m)` rather than
    /// `g - (g - m) * (1 - w)`.
    pub lerp_low: bool,
}

impl AdamWScalars {
    /// Validate `config` for the step after `step_before` ([`check_adamw`])
    /// and form its scalars.
    pub fn new(config: AdamWConfig, step_before: u64) -> Result<Self, OjasError> {
        let (step, bc1, bc2) = check_adamw(config, step_before)?;
        Ok(Self::from_bias_corrections(config, step, bc1, bc2))
    }

    /// Validate an [`AdamConfig`] for the step after `step_before` ([`check_adam`])
    /// and form its scalars (with `decay = 1.0`, `decays = false`, since Adam
    /// applies coupled L2 weight decay to the gradient rather than decoupled decay).
    pub fn from_adam(config: AdamConfig, step_before: u64) -> Result<Self, OjasError> {
        let (step, bc1, bc2) = check_adam(config, step_before)?;
        let adamw = AdamWConfig {
            lr: config.lr,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            weight_decay: 0.0,
            grad_scale: 1.0,
        };
        Ok(Self::from_bias_corrections(adamw, step, bc1, bc2))
    }

    /// The scalars of `config` for post-increment `step` and the given bias
    /// corrections. Nothing is validated.
    pub fn from_bias_corrections(config: AdamWConfig, step: u64, bc1: f64, bc2: f64) -> Self {
        let one_minus_b1 = 1.0 - config.beta1;
        Self {
            step,
            bc1,
            bc2,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            decay: 1.0 - config.lr * config.weight_decay,
            one_minus_b1,
            one_minus_b2: 1.0 - config.beta2,
            step_size: config.lr / bc1,
            bc2_sqrt: bc2.sqrt(),
            decays: config.weight_decay != 0.0,
            lerp_low: one_minus_b1 < 0.5,
        }
    }

    /// The `lerp` weight `1 - beta1` as the f32 an f32 kernel holds: one
    /// rounding of [`Self::one_minus_b1`]. Torch keeps the weight in the
    /// opmath type (`Lerp.h:24-34`), f32 for an f32 tensor.
    pub fn lerp_weight_f32(&self) -> f32 {
        self.one_minus_b1 as f32
    }

    /// Whether an f32 kernel takes the low-weight form: torch's `lerp`
    /// tests `abs(weight) < 0.5` on that f32 weight (`Lerp.h:12-13`), not
    /// on the f64 [`Self::lerp_low`]. They differ only for a `beta1` within
    /// f32 rounding of 0.5.
    pub fn lerp_low_f32(&self) -> bool {
        self.lerp_weight_f32() < 0.5
    }

    /// The high-weight form's coefficient of `g - m` in f32: torch's
    /// `opmath_t(1) - weight` (`Lerp.h:24-34`), `1 - f32(1 - beta1)`. It is
    /// not `f32(beta1)`: for `beta1 < 0.5` the f32 weight has already lost
    /// the low bits of `1 - beta1`. Metal forms it this way
    /// (`1.0f - lerp_w` in tessl's `qwen35_adamw_math.h`).
    pub fn lerp_high_f32(&self) -> f32 {
        1.0f32 - self.lerp_weight_f32()
    }

    /// The same coefficient in f64, `1 - (1 - beta1)`, for
    /// [`Numerics::Exact`]. It is `beta1` exactly whenever
    /// `beta1 >= 0.5`, where `1 - beta1` is exact.
    pub fn lerp_high(&self) -> f64 {
        1.0 - self.one_minus_b1
    }

    /// The seven f32 scalars a device kernel reads, each rounded once from
    /// its f64 field: `[decay, 1 - beta1, beta2, 1 - beta2, step_size,
    /// sqrt(bc2), eps]`. One that does not survive the rounding is
    /// [`OjasError::NonFinite`] for `op`, before a device sees it.
    pub fn f32_words(&self, op: &'static str) -> Result<[f32; 7], OjasError> {
        let words = [
            self.decay as f32,
            self.one_minus_b1 as f32,
            self.beta2 as f32,
            self.one_minus_b2 as f32,
            self.step_size as f32,
            self.bc2_sqrt as f32,
            self.eps as f32,
        ];
        if words.iter().any(|word| !word.is_finite()) {
            return Err(OjasError::NonFinite { op });
        }
        Ok(words)
    }
}

/// Torch single-tensor AdamW scalars. The host forms them in f64.
///
/// Order, matching tessl `qwen35_adamw_f32`:
/// 1. Decoupled decay first: `w = p * (1 - lr * weight_decay)`.
/// 2. First moment by torch `lerp` (the form switches at weight 0.5), and
///    second moment `v = beta2 * v + (1 - beta2) * g * g`.
/// 3. Bias correction is outside the square root:
///    `denom = sqrt(v) / sqrt(1 - beta2^step) + eps`.
/// 4. `w += -step_size * m / denom` with `step_size = lr / (1 - beta1^step)`.
///
/// The step count is the post-increment value (`step + 1` before the update).
/// Use [`next_step`]. Do not wrap. `eps` is [`ADAMW_EPS`] unless the caller
/// passes another finite value. Weight decay on the nanolab Muon hybrid is 0
/// for both AdamW groups; Muon carries decay 0.1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    /// Lr (`lr`).
    pub lr: f64,
    /// Beta1 (`beta1`).
    pub beta1: f64,
    /// Beta2 (`beta2`).
    pub beta2: f64,
    /// Eps (`eps`).
    pub eps: f64,
    /// Weight decay (`weight_decay`).
    pub weight_decay: f64,
    /// Gradient scale factor applied by step-provider AdamW (`grad_scale`, default `1.0`).
    pub grad_scale: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: ADAMW_BETA1,
            beta2: ADAMW_BETA2,
            eps: ADAMW_EPS,
            weight_decay: 0.0,
            grad_scale: 1.0,
        }
    }
}

impl AdamWConfig {
    /// Construct an AdamW configuration with explicit `lr`, `beta1`, `beta2`, and `eps`,
    /// defaulting `weight_decay` to `0.0` and `grad_scale` to `1.0`.
    pub fn new(lr: f64, beta1: f64, beta2: f64, eps: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay: 0.0,
            grad_scale: 1.0,
        }
    }

    /// Construct the nanolab-default AdamW configuration (`beta1 = 0.9`, `beta2 = 0.95`,
    /// `eps = 1e-8`, `grad_scale = 1.0`).
    pub fn nanolab(lr: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1: ADAMW_BETA1,
            beta2: ADAMW_BETA2,
            eps: ADAMW_EPS,
            weight_decay,
            grad_scale: 1.0,
        }
    }

    /// Return a copy of this configuration with `weight_decay` set.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Return a copy of this configuration with `grad_scale` set.
    pub fn with_grad_scale(mut self, grad_scale: f64) -> Self {
        self.grad_scale = grad_scale;
        self
    }
}

/// Torch `torch.optim.SGD` configuration.
///
/// Order matching PyTorch single-tensor SGD (`step` is 0-based before update):
/// 1. `d_p = grad` (if `weight_decay != 0`, `d_p = d_p + weight_decay * param`).
/// 2. If `momentum != 0`:
///    - if `step == 0`: `buf = d_p`, else `buf = momentum * buf + (1 - dampening) * d_p`
///    - if `nesterov`: `d_p = d_p + momentum * buf`, else `d_p = buf`.
/// 3. `param = param - lr * d_p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdConfig {
    /// Learning rate.
    pub lr: f64,
    /// Momentum factor (`0.0` disables momentum).
    pub momentum: f64,
    /// Dampening for momentum.
    pub dampening: f64,
    /// Coupled L2 weight decay penalty.
    pub weight_decay: f64,
    /// Whether to use Nesterov momentum.
    pub nesterov: bool,
}

impl SgdConfig {
    /// Construct an SGD configuration with the given learning rate and zero
    /// momentum, dampening, and weight decay.
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        }
    }
}

/// Validate [`SgdConfig`] before any charge or write.
pub fn check_sgd(config: SgdConfig, has_momentum_buf: bool) -> Result<(), OjasError> {
    const OP: &str = "sgd_step";
    let scalars = [
        config.lr,
        config.momentum,
        config.dampening,
        config.weight_decay,
    ];
    if scalars.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    if config.lr < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("lr {} is negative", config.lr),
        });
    }
    if config.momentum < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("momentum {} is negative", config.momentum),
        });
    }
    if config.weight_decay < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("weight_decay {} is negative", config.weight_decay),
        });
    }
    if config.nesterov && (config.momentum <= 0.0 || config.dampening != 0.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "nesterov momentum requires momentum > 0 and dampening == 0".to_string(),
        });
    }
    if config.momentum != 0.0 && !has_momentum_buf {
        return Err(OjasError::Shape {
            op: OP,
            detail: "momentum != 0 requires a momentum_buf tensor".to_string(),
        });
    }
    Ok(())
}

/// Torch `torch.optim.Adam` configuration (coupled L2 weight decay).
///
/// Order matching PyTorch single-tensor Adam (`step` is 0-based before update):
/// 1. `g_eff = grad + weight_decay * param` when `weight_decay != 0`, else `grad`.
/// 2. `m = lerp(m, g_eff, 1 - beta1)`, `v = beta2 * v + (1 - beta2) * g_eff * g_eff`.
/// 3. `denom = sqrt(v) / sqrt(1 - beta2^t) + eps`, `step_size = lr / (1 - beta1^t)`.
/// 4. `param = param - step_size * m / denom`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamConfig {
    /// Learning rate.
    pub lr: f64,
    /// Exponential decay rate for the first moment estimate.
    pub beta1: f64,
    /// Exponential decay rate for the second moment estimate.
    pub beta2: f64,
    /// Denominator epsilon for numerical stability.
    pub eps: f64,
    /// Coupled L2 weight decay penalty.
    pub weight_decay: f64,
}

impl AdamConfig {
    /// Construct an Adam configuration with the given learning rate and
    /// PyTorch defaults (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`,
    /// `weight_decay = 0.0`).
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

/// Validate [`AdamConfig`] and advance `step` via [`next_step`].
pub fn check_adam(config: AdamConfig, step: u64) -> Result<(u64, f64, f64), OjasError> {
    const OP: &str = "adam_step";
    let scalars = [
        config.lr,
        config.beta1,
        config.beta2,
        config.eps,
        config.weight_decay,
    ];
    if scalars.iter().any(|value| !value.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    if !(config.beta1 >= 0.0 && config.beta1 < 1.0 && config.beta2 >= 0.0 && config.beta2 < 1.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adam beta must be in [0, 1)".to_string(),
        });
    }
    if config.eps <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adam eps must be > 0".to_string(),
        });
    }
    for (name, value) in [("lr", config.lr), ("weight_decay", config.weight_decay)] {
        if value < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("{name} {value} is negative"),
            });
        }
    }
    let next = next_step(step)?;
    let bc1 = 1.0 - pow_u64(config.beta1, next);
    let bc2 = 1.0 - pow_u64(config.beta2, next);
    if !(bc1.is_finite() && bc2.is_finite() && bc1 > 0.0 && bc2 > 0.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "adam bias correction is not a positive finite value".to_string(),
        });
    }
    Ok((next, bc1, bc2))
}

/// Torch `torch.optim.RMSprop` configuration.
///
/// Order matching PyTorch single-tensor RMSprop:
/// 1. `g_eff = grad + weight_decay * param` when `weight_decay != 0`, else `grad`.
/// 2. `v = alpha * v + (1 - alpha) * g_eff * g_eff`.
/// 3. If `centered`: `g_avg = alpha * g_avg + (1 - alpha) * g_eff`, `avg = sqrt(v - g_avg * g_avg) + eps`;
///    else: `avg = sqrt(v) + eps`.
/// 4. If `momentum > 0`: `buf = momentum * buf + g_eff / avg`, `param = param - lr * buf`;
///    else: `param = param - lr * g_eff / avg`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmspropConfig {
    /// Learning rate.
    pub lr: f64,
    /// Smoothing constant for the running average of squared gradients.
    pub alpha: f64,
    /// Denominator epsilon for numerical stability.
    pub eps: f64,
    /// Coupled L2 weight decay penalty.
    pub weight_decay: f64,
    /// Momentum factor (`0.0` disables momentum).
    pub momentum: f64,
    /// Whether to compute centered RMSprop by normalizing by variance estimate.
    pub centered: bool,
}

/// Type alias for [`RmspropConfig`].
pub type RMSpropConfig = RmspropConfig;

impl RmspropConfig {
    /// Construct an RMSprop configuration with the given learning rate and
    /// PyTorch defaults (`alpha = 0.99`, `eps = 1e-8`, `weight_decay = 0.0`,
    /// `momentum = 0.0`, `centered = false`).
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.0,
            centered: false,
        }
    }
}

/// Validate [`RmspropConfig`] before any charge or write.
pub fn check_rmsprop(
    config: RmspropConfig,
    has_momentum_buf: bool,
    has_grad_avg: bool,
) -> Result<(), OjasError> {
    const OP: &str = "rmsprop_step";
    let scalars = [
        config.lr,
        config.alpha,
        config.eps,
        config.weight_decay,
        config.momentum,
    ];
    if scalars.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    if config.lr < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("lr {} is negative", config.lr),
        });
    }
    if !(config.alpha >= 0.0 && config.alpha <= 1.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("alpha {} must be in [0, 1]", config.alpha),
        });
    }
    if config.eps <= 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "rmsprop eps must be > 0".to_string(),
        });
    }
    if config.weight_decay < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("weight_decay {} is negative", config.weight_decay),
        });
    }
    if config.momentum < 0.0 {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("momentum {} is negative", config.momentum),
        });
    }
    if config.momentum > 0.0 && !has_momentum_buf {
        return Err(OjasError::Shape {
            op: OP,
            detail: "momentum > 0 requires a momentum_buf tensor".to_string(),
        });
    }
    if config.centered && !has_grad_avg {
        return Err(OjasError::Shape {
            op: OP,
            detail: "centered rmsprop requires a grad_avg tensor".to_string(),
        });
    }
    Ok(())
}

/// Adagrad configuration for [`crate::BackendOptim::adagrad_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdagradConfig {
    /// Learning rate.
    pub lr: f64,
    /// Learning rate decay applied per step.
    pub lr_decay: f64,
    /// Coupled L2 weight decay coefficient.
    pub weight_decay: f64,
    /// Numerical stability epsilon added to the denominator.
    pub eps: f64,
}

impl AdagradConfig {
    /// Creates an `AdagradConfig` with the given learning rate and standard defaults.
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            lr_decay: 0.0,
            weight_decay: 0.0,
            eps: 1e-10,
        }
    }
}

/// Which optimizer call [`crate::BackendCore::optimizer_scratch_bytes`] sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    /// `AdamW` variant (adam w).
    AdamW,
    /// `MuonNs5` variant (muon ns5).
    MuonNs5,
    /// `Adam` variant (coupled L2 weight decay Adam).
    Adam,
    /// `RMSprop` variant.
    RMSprop,
    /// `Adagrad` variant.
    Adagrad,
}

/// Precision of the Newton-Schulz iterate in [`crate::BackendOptim::muon_ns5_step`].
///
/// The momentum buffer, the parameter and its update stay f32 under both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Ns5Precision {
    /// The iterate and every intermediate are f32. This is nanolab with
    /// `X = G.float()` in place of `X = G.bfloat16()`.
    #[default]
    F32,
    /// Stock nanolab and PyTorch Muon (`X = G.bfloat16()`, optim.py:46), as
    /// torch's eager bf16 ops run it: every intermediate is rounded to bf16
    /// (round to nearest even), and each GEMM takes bf16 operands and
    /// accumulates in f32 before its output is rounded. Per step:
    /// `A = r(X Xᵀ)`, `B = r(r(b A) + r(c r(A A)))`,
    /// `X = r(r(a X) + r(B X))`. Before the loop `X = r(G)`, the Frobenius
    /// norm is rounded, `+ eps` is a bf16 add, and the division is rounded.
    /// The result is widened back to f32 for the update.
    Bf16,
}

/// Muon NS5 as [`crate::BackendOptim::muon_ns5_step`] runs it.
///
/// Nesterov momentum (`buf = mom * buf + g`, update = `g + mom * buf` when
/// Nesterov is on). Orthogonalize with five Newton-Schulz steps at `ns5`
/// precision. Then scale by `max(1, rows/cols)^0.5`. Decoupled decay is
/// `p *= 1 - lr * weight_decay` before the update is added.
#[derive(Clone, Copy, Debug)]
pub struct MuonNs5Config {
    /// Lr (`lr`).
    pub lr: f64,
    /// Momentum (`momentum`).
    pub momentum: f64,
    /// Weight decay (`weight_decay`).
    pub weight_decay: f64,
    /// Nesterov (`nesterov`).
    pub nesterov: bool,
    /// Ns5 (`ns5`).
    pub ns5: Ns5Precision,
}

impl MuonNs5Config {
    /// `lr` 0.025, momentum 0.99, weight decay 0.1, Nesterov on.
    /// Those are the nanolab defaults (`matrix_lr`, `muon_momentum`, `weight_decay`).
    /// Newton-Schulz is [`Ns5Precision::F32`]; stock nanolab's is
    /// [`Ns5Precision::Bf16`].
    pub fn nanolab_default() -> Self {
        Self {
            lr: 0.025,
            momentum: 0.99,
            weight_decay: 0.1,
            nesterov: true,
            ns5: Ns5Precision::F32,
        }
    }
}

/// Gradients of the per-head sigmoid output gate.
#[derive(Clone, Debug)]
pub struct PerHeadGateGrad {
    /// Input (`input`).
    pub input: Tensor,
    /// Weight (`weight`).
    pub weight: Tensor,
    /// Bias (`bias`).
    pub bias: Tensor,
    /// Attn out (`attn_out`).
    pub attn_out: Tensor,
}

/// How [`crate::BackendModule::attention_forward`] masks and biases the scores
/// `scale * q . k`, with `scale` from [`attention_scale`]
/// ([`sdpa_scale`]`(D)` unless [`AttentionOpts::scale`] says otherwise). The default is
/// bidirectional attention over every key, no bias, `scale` and `radius`
/// unset, and it is byte for byte the call before those two fields existed.
///
/// A key is visible to query `i` of batch `b` when it passes every mask
/// that is set, and a row that sees no key outputs zeros (its
/// log-sum-exp is stored as 0; see [`crate::BackendModule::attention_forward_saving`]):
///
/// - `causal`: query `i` sits at position `p = i + Tk - Tq` and sees keys
///   `j <= p`. With `Tq == Tk` that is the usual lower triangle; with
///   `Tq < Tk` the queries are the last `Tq` positions (a KV-cache prefill),
///   and with `Tq > Tk` the first `Tq - Tk` queries see nothing.
/// - `window` (only with `causal`, at least 1): also `j + window > p`. A
///   window of at least `Tk` is no window.
/// - `key_lens`: a `U32` tensor `[B]`; also `j < key_lens[b]`. A length
///   above `Tk` is `Tk`, and 0 hides every key of that batch row. This is
///   the mask of a padded text prompt: the padded keys are the tail.
/// - `radius` (only without `causal` and `window`, `Tq == Tk`, at least 1):
///   the symmetric band of a bidirectional sliding window. Key `j` is
///   visible to query `i` when `|i - j| <= radius`, inclusive on both
///   sides, so a query sees up to `2 * radius + 1` keys. This is
///   transformers' `abs(q_idx - kv_idx) <= sliding_window` verbatim (EmbeddingGemma 2
///   passes its `sliding_window`, 512, unchanged). A radius of at least
///   `Tk - 1` hides nothing and is no radius. 0 is refused rather than read
///   as "no band", because tessl's own `window: 0` means every key.
///
/// `scale` replaces the `1 / sqrt(D)` score scale, applied to `q . k` as
/// the default scale is (EmbeddingGemma 2 passes `Some(1.0)`, after its
/// QK norm). It must be finite. `None` is [`sdpa_scale`]`(D)`. The causal
/// pair [`crate::BackendModule::causal_sdpa_forward`] and
/// [`crate::BackendModule::causal_sdpa_backward`] has no scale parameter, so
/// [`crate::BackendModule::attention_forward`] with `causal` equals the causal pair bit
/// for bit only with `scale: None` and `radius: None`.
///
/// `bias` is added to the scores before the softmax: `F32` (or `Bf16`)
/// `[Bb, Hb, Tqb, Tk]` with `Bb` in `{1, B}`, `Hb` in `{1, H}` and `Tqb` in
/// `{1, Tq}`; an extent of 1 broadcasts. By default (`allow_neg_inf_bias == false`)
/// every bias element must be finite; setting `allow_neg_inf_bias = true`
/// permits `-inf` entries to mask keys (emitting `0.0` output and `0.0`
/// log-sum-exp for all-masked rows, and `0.0` bias gradient for `-inf`
/// entries) while still rejecting `NaN` and `+inf` with [`OjasError::NonFinite`].
///
/// `mask` is an explicit boolean visibility predicate: `DType::Bool`
/// `[Bm, Hm, Tqm, Tk]` with `Bm` in `{1, B}`, `Hm` in `{1, H}`, and `Tqm` in
/// `{1, Tq}`; an extent of 1 broadcasts. Non-zero bytes allow attention and `0`
/// bytes hide keys. When combined with `causal`, `window`, `radius`, or
/// `key_lens`, the visible key sets are intersected. Cannot be combined with
/// `cu_seqlens`. A query row with no visible keys outputs `0.0`, stores `0.0`
/// in `lse`, and produces zero gradients.
///
/// `AttentionOpts` is not on the C ABI; build it with `..Default::default()`
/// so a field added later does not break the call.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionOpts<'a> {
    /// Causal (`causal`).
    pub causal: bool,
    /// Window (`window`).
    pub window: Option<usize>,
    /// Bias (`bias`).
    pub bias: Option<&'a Tensor>,
    /// Explicit 4D boolean visibility mask (`DType::Bool`, `[Bm, Hm, Tqm, Tk]`).
    /// Non-zero bytes allow attention and `0` bytes hide keys.
    pub mask: Option<&'a Tensor>,
    /// Key lens (`key_lens`).
    pub key_lens: Option<&'a Tensor>,
    /// The score scale; `None` is `1 / sqrt(D)`. See [`attention_scale`].
    pub scale: Option<f32>,
    /// The half-width of a non-causal sliding band; `None` is every key.
    pub radius: Option<usize>,
    /// Cumulative segment lengths `[0, T_0, T_0 + T_1, ..., T]` for packed
    /// multi-sequence causal attention (`B == 1`, `Tq == Tk == T`, `causal == true`,
    /// no `key_lens`, `radius`, `bias`, or `mask`). When `Some`, query `i` in segment `s`
    /// (`cu_seqlens[s] <= i < cu_seqlens[s + 1]`) attends only to keys in
    /// `cu_seqlens[s]..=i`, isolating segments completely.
    pub cu_seqlens: Option<&'a [u32]>,
    /// Permit `-inf` entries in `bias` to mask keys (`0.0` visible, `-inf`
    /// hidden, as in PyTorch 4D float attention masks). Defaults to `false`
    /// so standard callers retain strict finite-bias validation. Even when
    /// `true`, `NaN` and `+inf` in `bias` (and any non-finite value in non-bias
    /// operands) still fail closed with [`OjasError::NonFinite`].
    pub allow_neg_inf_bias: bool,
}

/// Options for configurable binary cross-entropy losses
/// ([`crate::BackendModule::bce_loss_with_opts_forward`],
/// [`crate::BackendModule::bce_with_logits_with_opts_forward`], and their
/// backward counterparts).
///
/// Build with `..BceOpts::default()` so fields added later do not break callers.
#[derive(Clone, Copy, Debug)]
pub struct BceOpts<'a> {
    /// Reduction mode applied across active (unmasked) elements.
    /// Defaults to [`crate::LossReduction::Mean`].
    pub reduction: crate::LossReduction,
    /// Optional positive-class weight (`pos_weight >= 0`), shaped `[1]`,
    /// `[last_dim]`, or identical to `target`. When `None`, positive terms use `1.0`.
    pub pos_weight: Option<&'a Tensor>,
    /// Optional per-element sample weight (`weight >= 0`), shaped identically to `target`.
    pub weight: Option<&'a Tensor>,
    /// Optional ignore mask (`mask >= 0`), shaped identically to `target`.
    /// `0.0` masks (ignores) an element; positive values include it.
    pub mask: Option<&'a Tensor>,
}

impl Default for BceOpts<'_> {
    fn default() -> Self {
        Self {
            reduction: crate::LossReduction::Mean,
            pos_weight: None,
            weight: None,
            mask: None,
        }
    }
}

/// Gradients of [`crate::BackendModule::attention_backward`].
#[derive(Clone, Debug)]
pub struct AttentionGrad {
    /// Q (`q`).
    pub q: Tensor,
    /// K (`k`).
    pub k: Tensor,
    /// V (`v`).
    pub v: Tensor,
    /// Shaped like the bias, summed over the extents it broadcast across.
    /// `None` unless the caller asked for it.
    pub bias: Option<Tensor>,
}

/// Gradients of the value-residual blend. `lambda` is the scalar parameter.
#[derive(Clone, Debug)]
pub struct ValueResidualGrad {
    /// Value (`value`).
    pub value: Tensor,
    /// Value0 (`value0`).
    pub value0: Tensor,
    /// Lambda (`lambda`).
    pub lambda: Tensor,
}

/// Tokens between the states [`crate::BackendModule::chunked_gdn_forward`] saves. The
/// backward recomputes each chunk's states from its checkpoint, as tessl's
/// `gdn_train` kernels do (`GDN_TRAIN_CKPT`).
pub const GDN_CHECKPOINT_TOKENS: usize = 64;

/// The epsilon of the gated delta rule's in-kernel `l2norm` on `q` and `k`:
/// `x * rsqrt(|x|^2 + eps)` (transformers `modeling_qwen3_5.py`).
pub const GDN_L2NORM_EPS: f32 = 1e-6;

/// The key head dim tessl's Metal `gdn_train` kernels are compiled for.
pub const METAL_GDN_KEY_DIM: usize = 128;

/// Metal's `gdn_train` kernels split the value dim into blocks of this many
/// columns, so the value dim must be a multiple of it.
pub const METAL_GDN_VALUE_BLOCK: usize = 16;

/// Operands of the gated delta rule (Gated DeltaNet), at transformers'
/// training seam `torch_chunk_gated_delta_rule(q, k, v, g, beta,
/// initial_state, use_qk_l2norm_in_kernel=True)`, with the gates already
/// computed.
///
/// `q`, `k` are `[B, T, H, Dk]`, `v` is `[B, T, H, Dv]`, `g` (the log decay)
/// and `beta` are `[B, T, H]`, and `initial_state` is `[B, H, Dk, Dv]`
/// (zeros when `None`). All `F32`. There is no head grouping: value heads
/// equal key heads, and a grouped model repeats its key heads before the
/// call, as transformers does.
#[derive(Clone, Copy, Debug)]
pub struct GdnInputs<'a> {
    /// Q (`q`).
    pub q: &'a Tensor,
    /// K (`k`).
    pub k: &'a Tensor,
    /// V (`v`).
    pub v: &'a Tensor,
    /// G (`g`).
    pub g: &'a Tensor,
    /// Beta (`beta`).
    pub beta: &'a Tensor,
    /// Initial state (`initial_state`).
    pub initial_state: Option<&'a Tensor>,
    /// Cumulative segment lengths `[0, T_0, T_0 + T_1, ..., T]` for packed
    /// multi-sequence GDN scans (`B == 1`). When `Some`, each segment starts
    /// from its slice of `initial_state` (`[segments, H, Dk, Dv]`) or zeros
    /// when `initial_state` is `None`.
    pub cu_seqlens: Option<&'a [u32]>,
}

/// What [`crate::BackendModule::chunked_gdn_forward`] produces.
#[derive(Clone, Debug)]
pub struct GdnForward {
    /// `[B, T, H, Dv]`.
    pub output: Tensor,
    /// The state after the last token, `[B, H, Dk, Dv]`.
    pub final_state: Tensor,
    /// `[B, H, ceil(T / GDN_CHECKPOINT_TOKENS), Dk, Dv]`: checkpoint `c` is
    /// the state entering token `64 c`, before that token's decay. The
    /// backward consumes it.
    pub checkpoints: Tensor,
}

/// Gradients of the gated delta rule, each shaped like its input.
/// `initial_state` is `Some` exactly when the forward had one.
#[derive(Clone, Debug)]
pub struct GdnGrad {
    /// Q (`q`).
    pub q: Tensor,
    /// K (`k`).
    pub k: Tensor,
    /// V (`v`).
    pub v: Tensor,
    /// G (`g`).
    pub g: Tensor,
    /// Beta (`beta`).
    pub beta: Tensor,
    /// Initial state (`initial_state`).
    pub initial_state: Option<Tensor>,
}

/// Gradients of [`crate::BackendModule::gated_rms_norm_forward`], each shaped like its
/// input.
#[derive(Clone, Debug)]
pub struct GatedRmsGrad {
    /// Input (`input`).
    pub input: Tensor,
    /// Gate (`gate`).
    pub gate: Tensor,
    /// Weight (`weight`).
    pub weight: Tensor,
}

/// Gradients of an op with an input, a weight and a bias
/// ([`crate::BackendModule::layer_norm_backward`], [`crate::BackendModule::channel_layer_norm_backward`]
/// and [`crate::BackendModule::linear_bias_backward`]), each shaped like its operand.
#[derive(Clone, Debug)]
pub struct AffineGrad {
    /// Input (`input`).
    pub input: Tensor,
    /// Weight (`weight`).
    pub weight: Tensor,
    /// Bias (`bias`).
    pub bias: Tensor,
}

/// Gradients of [`crate::BackendModule::gdn_log_decay_forward`], each shaped like its
/// input.
#[derive(Clone, Debug)]
pub struct GdnDecayGrad {
    /// Input (`input`).
    pub input: Tensor,
    /// A log (`a_log`).
    pub a_log: Tensor,
    /// Dt bias (`dt_bias`).
    pub dt_bias: Tensor,
}

/// `host` where `backend` computes: as given on the CPU, uploaded otherwise.
fn place_host<B: BackendCore + ?Sized>(backend: &B, host: Tensor) -> Result<Tensor, OjasError> {
    if backend.id() == BackendId::Cpu {
        Ok(host)
    } else {
        backend.upload(&host)
    }
}

/// `scalar` (one element, where `backend` computes) repeated over `shape`,
/// built on the backend without reading `scalar` back: `ones[cols, 1] @
/// s[1, 1]^T` is a `[cols, 1]` column of `s`, and `ones[rows, 1] @
/// column^T` is `[rows, cols]`. Each output is one product with 1, so it is
/// `s` exactly. Holds `rows + cols` ones besides the result.
pub fn broadcast_scalar<B: BackendModule + ?Sized>(
    backend: &B,
    scalar: &Tensor,
    shape: &[usize],
) -> Result<Tensor, OjasError> {
    const OP: &str = "broadcast_scalar";
    let cols = *shape.last().ok_or_else(|| OjasError::Shape {
        op: OP,
        detail: "cannot broadcast a scalar over rank 0".to_string(),
    })?;
    let n = crate::shape_product(shape)?;
    if n == 0 {
        return Err(OjasError::Shape {
            op: OP,
            detail: "empty tensor".to_string(),
        });
    }
    let rows = n / cols;
    let _guard = backend.autocast_region(AutocastMode::Off)?;
    let ones = |len: usize| {
        let host = Tensor::from_f32(&vec![1.0; len], &[len, 1], backend.budget())?;
        place_host(backend, host)
    };
    let s = scalar.reshape(&[1, 1])?;
    let column = backend.linear_forward(&ones(cols)?, &s)?;
    let full = backend.linear_forward(&ones(rows)?, &column)?;
    full.reshape(shape)
}

/// The refusal of an op that backend `id` does not implement: the default
/// body of every provided `Backend` method that has no host fallback (the
/// Qwen3.5 hybrid ops, the SAM encoder and spatial ops, attention, the KV
/// cache). One helper, so the text a caller matches on cannot drift per
/// op family.
fn unsupported_op(id: BackendId, op: &'static str) -> OjasError {
    OjasError::Unsupported {
        op,
        detail: format!("{id:?} backend does not implement {op}"),
    }
}

/// Metal runs the gated delta rule on tessl's `gdn_train` kernels, which are
/// compiled for a key dim of [`METAL_GDN_KEY_DIM`] and a value dim that is a
/// multiple of [`METAL_GDN_VALUE_BLOCK`]. Any other shape on Metal is
/// [`OjasError::Unsupported`]; other backends take any positive dims. This
/// does not pad.
pub fn refuse_unsupported_metal_gdn(
    backend: BackendId,
    key_dim: usize,
    value_dim: usize,
) -> Result<(), OjasError> {
    if backend != BackendId::Metal {
        return Ok(());
    }
    if key_dim != METAL_GDN_KEY_DIM {
        return Err(OjasError::Unsupported {
            op: "chunked_gdn",
            detail: format!(
                "Metal gdn_train is compiled for key dim {METAL_GDN_KEY_DIM}, got {key_dim}"
            ),
        });
    }
    if !value_dim.is_multiple_of(METAL_GDN_VALUE_BLOCK) {
        return Err(OjasError::Unsupported {
            op: "chunked_gdn",
            detail: format!(
                "Metal gdn_train needs a value dim that is a multiple of \
                 {METAL_GDN_VALUE_BLOCK}, got {value_dim}"
            ),
        });
    }
    Ok(())
}

/// The host defaults of the dtype casts do not download: a device tensor is
/// [`OjasError::Unsupported`], and the device backend overrides the cast.
fn refuse_device_cast(op: &'static str, tensor: &Tensor) -> Result<(), OjasError> {
    match tensor.device() {
        None => Ok(()),
        Some(found) => Err(OjasError::Unsupported {
            op,
            detail: format!(
                "{found:?} tensor is not downloaded to cast it; there is no CPU fallback"
            ),
        }),
    }
}

/// Refuse a `Bf16` operand on a backend whose [`crate::BackendCore::bf16_operands`] is
/// `false`, with [`OjasError::Unsupported`] naming `op` and `backend`.
///
/// Such a backend calls this right after the op's shape validator, which
/// accepts `Bf16` for the matmul-class operands, and before it reads,
/// charges or writes anything, so a bf16 operand is never read as `f32`
/// bytes.
pub fn refuse_bf16_operands(
    op: &'static str,
    backend: BackendId,
    operands: &[&Tensor],
) -> Result<(), OjasError> {
    match operands.iter().position(|t| t.dtype() == DType::Bf16) {
        None => Ok(()),
        Some(slot) => Err(OjasError::Unsupported {
            op,
            detail: format!(
                "{backend:?} backend does not take bf16 operands (operand {slot}); \
                 widen it with to_f32 first"
            ),
        }),
    }
}

/// Refuse a `Bf16` tied table on a backend that has no bf16 table lane
/// ([`crate::BackendCore::bf16_operands`]): [`OjasError::Dtype`] naming `op`, expecting
/// `F32`, as the validators refused it before the lane existed.
///
/// Such a backend calls this right after the op's shape validator, which
/// accepts a `Bf16` table, and before it reads, charges or writes anything,
/// so the table's 2-byte elements are never read as `f32` bytes.
pub fn refuse_bf16_table(op: &'static str, table: &Tensor) -> Result<(), OjasError> {
    match table.dtype() {
        DType::Bf16 => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: DType::Bf16,
        }),
        _ => Ok(()),
    }
}

/// Refuse a `Bf16` operand on a pointwise, residual, RoPE, or data-movement op
/// on a backend that does not implement native bf16 kernels for that op:
/// [`OjasError::Dtype`] naming `op`, expecting `F32`, before allocating or
/// mutating buffers.
pub fn refuse_bf16_pointwise(op: &'static str, operands: &[&Tensor]) -> Result<(), OjasError> {
    for t in operands {
        if t.dtype() == DType::Bf16 {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: DType::Bf16,
            });
        }
    }
    Ok(())
}

/// Refuse a `Bf16` or `F16` operand on a pointwise, residual, RoPE, or
/// data-movement op on a backend that does not implement native half-precision
/// kernels for that op: [`OjasError::Dtype`] naming `op`, expecting `F32`,
/// before allocating or mutating buffers.
pub fn refuse_half_pointwise(op: &'static str, operands: &[&Tensor]) -> Result<(), OjasError> {
    for t in operands {
        if matches!(t.dtype(), DType::Bf16 | DType::F16) {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: t.dtype(),
            });
        }
    }
    Ok(())
}

/// Refuse an `F16` operand on a pointwise, RoPE, or data-movement op on a
/// backend that runs that op on `F32` and `Bf16` only: [`OjasError::Dtype`]
/// naming `op`, expecting `F32`, before allocating or mutating buffers. The
/// core validators admit `F16` on these ops for backends with native `F16`
/// kernels; this keeps the others fail-closed instead of returning a widened
/// `F32` result.
pub fn refuse_f16_pointwise(op: &'static str, operands: &[&Tensor]) -> Result<(), OjasError> {
    for t in operands {
        if t.dtype() == DType::F16 {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: DType::F16,
            });
        }
    }
    Ok(())
}

/// Residency, numerics, casts, and the autocast region.
pub trait BackendCore {
    /// Executes or returns id.
    fn id(&self) -> BackendId;

    /// Budget this backend charges for outputs and scratch probes.
    fn budget(&self) -> &Budget;

    /// Arithmetic contract this backend reports.
    ///
    /// Defaults fail-closed to [`Numerics::Fast`] (matching
    /// [`Numerics::default`]) so a backend cannot falsely advertise
    /// [`Numerics::Exact`] by omitting this override. A backend that
    /// implements strict [`Numerics::Exact`] overrides this explicitly and
    /// refuses any non-exact op with [`OjasError::Unsupported`] rather than
    /// silently running fast kernels; partial fixed-order modes must report
    /// [`Numerics::Fast`]. Inspect [`BackendCore::capabilities`] for the
    /// supported and exact-mode op sets.
    fn numerics(&self) -> Numerics {
        Numerics::Fast
    }

    /// Machine-readable op support and per-op [`Numerics::Exact`] coverage.
    ///
    /// Defaults fail-closed to [`BackendCapabilities::empty`] (no ops
    /// supported, no ops exact). Backends override this to publish their
    /// verified supported and exact-mode op sets for preflight validation and
    /// CI conformance checks.
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::empty()
    }

    /// Make `tensor` resident where this backend computes.
    ///
    /// A tensor already there is returned as a shared clone. The default
    /// fits a host backend: a device tensor is copied back to the host and
    /// counted in [`crate::Budget::device_readbacks`]. On a backend whose id is not
    /// [`BackendId::Cpu`], the default refuses a host tensor with
    /// [`OjasError::Unsupported`] rather than pretend it is resident, and
    /// refuses another device's tensor with [`OjasError::Placement`]. A
    /// device backend overrides this to copy host bytes up.
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        match tensor.device() {
            None if self.id() == BackendId::Cpu => Ok(tensor.clone()),
            None => Err(OjasError::Unsupported {
                op: "Backend::upload",
                detail: format!(
                    "{:?} backend does not implement upload of a host tensor; \
                     there is no CPU fallback",
                    self.id()
                ),
            }),
            Some(_) if self.id() == BackendId::Cpu => tensor.to_host(self.budget()),
            Some(found) if found == self.id() => Ok(tensor.clone()),
            Some(found) => Err(OjasError::Placement {
                op: "Backend::upload",
                expected: Some(self.id()),
                found: Some(found),
            }),
        }
    }

    /// Host copy of a tensor this backend produced.
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        tensor.to_host(self.budget())
    }

    /// Lend each tensor's contiguous window, read-only and in argument
    /// order, to `fold`, after waiting for the work that writes them and
    /// reporting any fault this backend deferred, as
    /// [`BackendCore::download`] would. Callers use [`crate::lend`], which
    /// checks the contract and counts the lend; the module docs there say
    /// what a fold may do.
    ///
    /// The default is [`crate::lend_by_download`]: this backend's own
    /// `download` per tensor, its fault checks included, lent as host copies
    /// ([`crate::LendRoute::Copied`]). A backend that can read its results
    /// where they live overrides this and reports
    /// [`crate::LendRoute::InPlace`], for a whole call or not at all. A
    /// strided view is refused on every route.
    fn lend_host(&self, tensors: &[&Tensor], fold: Box<dyn HostFold>) -> Result<Lent, OjasError> {
        crate::lend::lend_by_download(self, tensors, fold)
    }

    /// Summarise each contiguous `F32` gradient tensor in `tensors` (per-tensor
    /// squared L2 norm when `norm` is `true`, largest magnitude `|x|`, and
    /// finiteness).
    ///
    /// The default delegates to [`crate::scan_f32_grads_by_lend`] (through
    /// [`crate::lend_at`]), so host and unified-memory backends fold in place
    /// and match the sequential host `f64` sum bit for bit. A discrete GPU
    /// backend may override this with an opt-in multi-tensor device reduction
    /// to avoid per-tensor host readbacks.
    fn scan_f32_grads(
        &self,
        tensors: &[&Tensor],
        norm: bool,
    ) -> Result<Vec<crate::GradScanSummary>, OjasError> {
        crate::lend::scan_f32_grads_by_lend(self, tensors, norm)
    }

    /// A new tensor of `shape` and `dtype` on this backend, its values
    /// written once by `source` into a [`crate::HostSink`] of exactly its
    /// element count. Callers use [`crate::upload_from`], which validates the
    /// request, refuses a short or long write, and checks the contract; the
    /// module docs there say what a source may do.
    ///
    /// The default is [`crate::upload_by_staging`]: the source writes a host
    /// scratch charged to this backend's budget, and this backend's own
    /// `upload` copies it ([`crate::SourceRoute::Staged`]). A backend that can
    /// write its own memory from the host overrides this and reports
    /// [`crate::SourceRoute::Direct`]. A failed or refused write keeps
    /// nothing.
    fn upload_from(
        &self,
        shape: &[usize],
        dtype: DType,
        source: Box<dyn HostSource>,
    ) -> Result<Sourced, OjasError> {
        crate::source::upload_by_staging(self, shape, dtype, source)
    }

    /// The most bytes one [`crate::BackendOptim::adamw_step`] or [`crate::BackendOptim::muon_ns5_step`]
    /// on a `[rows, cols]` parameter charges to this backend's budget beyond
    /// its operands (a vector is `[1, len]`). `None`: this backend does not
    /// say.
    ///
    /// A training loop checks this room before its first optimizer call, so
    /// a refusal arrives while every parameter is still unchanged. It is an
    /// upper bound on what the step itself reserves, never below it; each
    /// backend derives both from one sizing rule, and a test per backend
    /// compares the figure with the budget's measured peak.
    fn optimizer_scratch_bytes(
        &self,
        kind: OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        let _ = (kind, rows, cols);
        Ok(None)
    }

    /// Wait for every op this backend has submitted, then report any fault
    /// it deferred.
    ///
    /// A backend that reports every fault from the op that caused it (CPU)
    /// keeps this default. A backend that defers non-finite faults to a later
    /// call (Metal and wgpu; see `docs/metal-deferred-faults.md`) must override
    /// it so the fault surfaces here as [`OjasError::NonFinite`]. A training loop calls `sync` after
    /// its optimizer calls and before it advances its step counter.
    fn sync(&self) -> Result<(), OjasError> {
        Ok(())
    }

    /// Round a host f32 tensor to bf16 and widen it back to f32.
    ///
    /// A non-f32 tensor is [`OjasError::Dtype`]. A device tensor is
    /// [`OjasError::Unsupported`]: this default does not download. An empty
    /// host tensor stays empty. A non-contiguous host tensor fails with the
    /// [`Tensor::f32_slice`] shape error. [`crate::Autocast`] overrides this
    /// to skip a tensor whose compute tag is already bf16.
    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_bf16";
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        refuse_device_cast(OP, tensor)?;
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), DType::F32, self.budget())?;
        {
            let dst = out.f32_slice_mut()?;
            for (dst, src) in dst.iter_mut().zip(src.iter()) {
                *dst = round_f32_to_bf16(*src);
            }
        }
        Ok(out)
    }

    /// A new `F32` tensor holding `tensor`'s values rounded to IEEE-754 f16
    /// ([`round_f32_to_f16`]), on the same backend.
    ///
    /// Mirrors [`Self::cast_bf16`] for [`AutocastMode::F16`].
    fn cast_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "cast_f16";
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        refuse_device_cast(OP, tensor)?;
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), DType::F32, self.budget())?;
        {
            let dst = out.f32_slice_mut()?;
            for (dst, src) in dst.iter_mut().zip(src.iter()) {
                *dst = round_f32_to_f16(*src);
            }
        }
        Ok(out)
    }

    /// Whether the matmul-class ops take `Bf16` storage as operands.
    ///
    /// The matmul-class ops are [`BackendModule::linear_forward`],
    /// [`BackendModule::linear_backward`], [`BackendModule::causal_sdpa_forward`] and
    /// [`BackendModule::causal_sdpa_backward`] (except its `lse`, which stays `F32`).
    /// Their validators accept each operand as `F32` or `Bf16`, mixed freely.
    /// A bf16 operand is widened exactly to `f32` (`bits << 16`), every
    /// product and sum accumulates in `f32`, and every output is `F32`. So an
    /// operand whose `f32` values are bf16-exact gives the same bits whether
    /// it arrives as `F32` or as `Bf16`, under the same [`Self::numerics`].
    ///
    /// The tied table takes the same rule (decided 2026-10-14): the `table`
    /// of [`BackendModule::embedding_forward`] and [`BackendModule::embedding_backward`] and
    /// the `weight` of [`BackendModule::linear_cross_entropy_mean`]. Their other
    /// operands stay `F32` (`U32` for ids and targets). The table lane reads
    /// bf16 rows in place, a gathered row or one vocabulary chunk at a time,
    /// so a frozen bf16 table never costs an `f32` copy of itself. The CPU
    /// and Metal backends take it; a backend without the lane refuses a `Bf16` table
    /// with [`OjasError::Dtype`] ([`refuse_bf16_table`]), whatever this flag
    /// says. Every other op refuses `Bf16` with [`OjasError::Dtype`].
    ///
    /// The default is `false`. Such a backend refuses a matmul-class `Bf16`
    /// operand with [`OjasError::Unsupported`] ([`refuse_bf16_operands`])
    /// before it charges or writes anything. [`crate::Autocast`] rounds its operand
    /// copies in `f32` storage on every backend; this flag decides only
    /// whether a `Bf16` tensor the caller holds is accepted.
    fn bf16_operands(&self) -> bool {
        false
    }

    /// Whether this backend computes matmul-class ops natively on 2-byte
    /// `DType::Bf16` storage (for example cuBLAS bf16 tensor-core GEMM) without
    /// widening operands into an extra 4-byte `F32` scratch buffer.
    ///
    /// When `true`, [`crate::Autocast`] allocates 2-byte `DType::Bf16` copies
    /// via [`Self::to_bf16`] for ops that accept `Bf16` operands instead of
    /// 4-byte rounded `F32` copies via [`Self::cast_bf16`]. A backend that
    /// returns `true` must also accept `Bf16` operands ([`Self::bf16_operands`]).
    ///
    /// The default is `false`, so CPU and wgpu keep the 4-byte `cast_bf16`
    /// rounding path and avoid double 2-byte plus 4-byte widening scratch.
    fn native_bf16_compute(&self) -> bool {
        false
    }

    /// Whether this backend computes matmul-class ops natively on 2-byte
    /// `DType::F16` storage (for example cuBLAS `CUDA_R_16F` tensor-core GEMM)
    /// without widening operands into an extra 4-byte `F32` scratch buffer.
    ///
    /// When `true`, [`crate::Autocast`] in [`AutocastMode::F16`] allocates
    /// 2-byte `DType::F16` copies via [`Self::to_f16`] instead of 4-byte
    /// rounded `F32` copies via [`Self::cast_f16`].
    fn native_f16_compute(&self) -> bool {
        false
    }

    /// Whether this backend computes matmul-class ops natively on 1-byte
    /// `DType::Fp8E4M3` storage with device-resident delayed scaling factors
    /// (for example cuBLASLt `CUDA_R_8F_E4M3` tensor-core GEMM on `sm_89`/`sm_90`)
    /// without host readbacks or `F32` emulation passes.
    ///
    /// When `true`, [`crate::Autocast`] in [`AutocastMode::Fp8`] quantizes
    /// operands and outputs via [`Self::to_fp8_e4m3_scaled`] into 1-byte
    /// `DType::Fp8E4M3` buffers instead of calling `scan_f32_grads` and
    /// `cast_fp8_e4m3`.
    fn native_fp8_compute(&self) -> bool {
        false
    }

    /// A new `Bf16` tensor holding `tensor`'s `F32` values rounded to nearest
    /// even ([`f32_to_bf16`]), on the same backend.
    ///
    /// A `Bf16` input is returned as a shared clone. Any other dtype is
    /// [`OjasError::Dtype`]. A NaN stays a NaN and an infinity stays an
    /// infinity; a finite value above the bf16 range rounds to an infinity,
    /// which the matmul-class ops then refuse as [`OjasError::NonFinite`].
    /// The default converts a contiguous host tensor and refuses a device
    /// tensor with [`OjasError::Unsupported`]; it does not download.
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
        refuse_device_cast(OP, tensor)?;
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), DType::Bf16, self.budget())?;
        for (dst, src) in out.bf16_slice_mut()?.iter_mut().zip(src) {
            *dst = f32_to_bf16(*src);
        }
        Ok(out)
    }

    /// A new `F16` tensor holding `tensor`'s `F32` values rounded to nearest
    /// even ([`f32_to_f16`]), on the same backend.
    ///
    /// An `F16` input is returned as a shared clone. Any other dtype is
    /// [`OjasError::Dtype`]. The default converts a contiguous host tensor and
    /// refuses a device tensor with [`OjasError::Unsupported`]; it does not download.
    fn to_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f16";
        match tensor.dtype() {
            DType::F16 => return Ok(tensor.clone()),
            DType::F32 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got,
                })
            }
        }
        refuse_device_cast(OP, tensor)?;
        let src = tensor.f32_slice()?;
        let mut out = Tensor::zeros(tensor.shape(), DType::F16, self.budget())?;
        for (dst, src) in out.f16_slice_mut()?.iter_mut().zip(src) {
            *dst = f32_to_f16(*src);
        }
        Ok(out)
    }

    /// A new `F32` tensor holding `tensor`'s `Bf16` or `F16` values widened
    /// exactly ([`bf16_to_f32`] / [`f16_to_f32`]), on the same backend.
    ///
    /// An `F32` input is returned as a shared clone. Any other dtype is
    /// [`OjasError::Dtype`]. The default converts a contiguous host tensor and
    /// refuses a device tensor with [`OjasError::Unsupported`].
    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "to_f32";
        match tensor.dtype() {
            DType::F32 => return Ok(tensor.clone()),
            DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2 => {}
            got => {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got,
                })
            }
        }
        refuse_device_cast(OP, tensor)?;
        let mut out = Tensor::zeros(tensor.shape(), DType::F32, self.budget())?;
        match tensor.dtype() {
            DType::Bf16 => {
                let src = tensor.bf16_slice()?;
                for (dst, src) in out.f32_slice_mut()?.iter_mut().zip(src) {
                    *dst = bf16_to_f32(*src);
                }
            }
            DType::F16 => {
                let src = tensor.f16_slice()?;
                for (dst, src) in out.f32_slice_mut()?.iter_mut().zip(src) {
                    *dst = f16_to_f32(*src);
                }
            }
            DType::Fp8E4M3 => {
                let src = tensor.fp8_slice()?;
                for (dst, src) in out.f32_slice_mut()?.iter_mut().zip(src) {
                    *dst = fp8_e4m3_to_f32(*src);
                }
            }
            DType::Fp8E5M2 => {
                let src = tensor.fp8_slice()?;
                for (dst, src) in out.f32_slice_mut()?.iter_mut().zip(src) {
                    *dst = fp8_e5m2_to_f32(*src);
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }

    /// A new `F32` tensor holding `tensor`'s `F32` values rounded to OCP FP8
    /// E4M3FN and widened back to `f32`. Backends without FP8 support fail
    /// closed with [`OjasError::Unsupported`].
    fn cast_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let _ = tensor;
        Err(unsupported_op(self.id(), "cast_fp8_e4m3"))
    }

    /// A new `F32` tensor holding `tensor`'s `F32` values rounded to OCP FP8
    /// E5M2 and widened back to `f32`. Backends without FP8 support fail closed
    /// with [`OjasError::Unsupported`].
    fn cast_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let _ = tensor;
        Err(unsupported_op(self.id(), "cast_fp8_e5m2"))
    }

    /// A new `Fp8E4M3` tensor holding `tensor`'s `F32` values rounded to
    /// nearest even. Backends without FP8 support fail closed with
    /// [`OjasError::Unsupported`].
    fn to_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let _ = tensor;
        Err(unsupported_op(self.id(), "to_fp8_e4m3"))
    }

    /// A new `Fp8E5M2` tensor holding `tensor`'s `F32` values rounded to
    /// nearest even. Backends without FP8 support fail closed with
    /// [`OjasError::Unsupported`].
    fn to_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let _ = tensor;
        Err(unsupported_op(self.id(), "to_fp8_e5m2"))
    }

    /// Quantize an `F32` tensor to 1-byte `DType::Fp8E4M3` using this backend's
    /// device-resident delayed scaling state for `key`, updating the per-tensor
    /// `amax` history and finiteness state asynchronously on the device without
    /// host readbacks.
    ///
    /// [`crate::Autocast`] calls it only when [`Self::native_fp8_compute`] is
    /// `true`. The default fails closed with [`OjasError::Unsupported`]. The
    /// CPU reference keeps no scaling state: it ignores `key` and returns
    /// [`Self::to_fp8_e4m3`] (unit scale, finite values beyond ±448 saturate),
    /// which is why it reports `native_fp8_compute() == false`.
    fn to_fp8_e4m3_scaled(&self, key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (key, tensor);
        Err(unsupported_op(self.id(), "to_fp8_e4m3_scaled"))
    }

    /// Enter an autocast region.
    ///
    /// [`AutocastMode::Off`] is a no-op guard. Lower-precision modes are
    /// [`OjasError::Unsupported`] unless the backend is [`crate::Autocast`],
    /// which owns the region stack.
    fn autocast_region(&self, mode: AutocastMode) -> Result<AutocastGuard, OjasError> {
        match mode {
            AutocastMode::Off => Ok(AutocastGuard::noop()),
            AutocastMode::Bf16 | AutocastMode::F16 | AutocastMode::Fp8 => {
                Err(OjasError::Unsupported {
                    op: "autocast_region",
                    detail: format!(
                        "{:?} backend has no {mode:?} autocast region; wrap it in Autocast",
                        self.id()
                    ),
                })
            }
        }
    }

    /// The active autocast mode on the current thread.
    ///
    /// Returns [`AutocastMode::Off`] on backends without an autocast region
    /// stack. [`crate::Autocast`] returns the innermost active region mode on
    /// this thread, or [`OjasError::Poisoned`] if the wrapper is poisoned.
    fn autocast_mode(&self) -> Result<AutocastMode, OjasError> {
        Ok(AutocastMode::Off)
    }

    /// Advance delayed FP8 per-tensor scaling histories by one step.
    ///
    /// No-op on backends that do not manage FP8 delayed scaling state.
    /// [`crate::Autocast`] overrides this to update its per-tensor scale table
    /// from the recorded `amax` history window.
    fn step_fp8_scaling(&self) -> Result<(), OjasError> {
        Ok(())
    }

    /// Execute a validated, bounded strided elementwise/reduction [`IrGraph`]
    /// over `inputs` on this backend.
    ///
    /// Backends enforce strict fail-closed capability checks before lowering
    /// or dispatching, returning [`OjasError::Dtype`], [`OjasError::Shape`],
    /// or [`OjasError::Unsupported`] with zero silent CPU fallback.
    fn execute_ir(
        &self,
        op: &'static str,
        graph: &IrGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, OjasError> {
        let _ = (op, graph, inputs);
        Err(unsupported_op(self.id(), "execute_ir"))
    }
}
/// Activations, elementwise ops, and float reductions.
pub trait BackendFloat: BackendCore + BackendModule {
    /// A contiguous copy of an f32 `input` with its axes reordered:
    /// output axis `i` is input axis `dims[i]`, as in
    /// `torch.permute(input, dims).contiguous()`.
    ///
    /// This is how `[B, T, H, D]` (RoPE, the per-head gate) reaches
    /// `[B, H, T, D]` (causal attention) and back. The gradient of a permute
    /// is the upstream gradient permuted by [`crate::shapes::inverse_permutation`], so
    /// there is no separate backward method. Implementations validate with
    /// [`crate::shapes::permute_dims`] before anything else, keep the result on this
    /// backend, and move
    /// values without arithmetic, so a finite output's bits equal the input's
    /// bits. A non-finite input is [`OjasError::NonFinite`], reported the way
    /// this backend reports it for every other op; it is not passed through.
    ///
    /// The default refuses with [`OjasError::Unsupported`]. A backend that
    /// has not implemented it says so; there is no host fallback.
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        let _ = (input, dims);
        Err(unsupported_op(self.id(), "permute"))
    }

    /// Elementwise logistic sigmoid `1 / (1 + e^-x)`: Qwen3.5's attention
    /// output gate (`attn * sigmoid(gate)`) and the delta rule's `beta`.
    /// [`crate::shapes::sigmoid_forward_dims`] validates the shape. The default
    /// refuses with [`OjasError::Unsupported`].
    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "sigmoid_forward"))
    }

    /// `grad_output * s * (1 - s)` with `s = sigmoid(input)`.
    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "sigmoid_backward"))
    }

    /// Executes or returns silu forward.
    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError>;

    /// Executes or returns silu backward.
    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError>;

    /// Executes or returns mul forward.
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError>;

    /// `(grad_a, grad_b)`.
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// Executes or returns residual add forward.
    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError>;

    /// `(grad_x, grad_y)` for an unbroadcast add.
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// The exact GELU `x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`, torch's
    /// `F.gelu(x, approximate="none")`, not the tanh approximation. On the
    /// CPU it is [`crate::gelu_erf_exact`], the same bits on every platform.
    /// [`crate::shapes::gelu_erf_forward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn gelu_erf_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "gelu_erf_forward"))
    }

    /// `grad_output * gelu'(input)` for the exact GELU's derivative `Phi(x) +
    /// x * phi(x)`: on the CPU [`crate::gelu_erf_backward_exact`], one `f32`
    /// rounding of an `f64` value, the same bits on every platform. A
    /// product that overflows `f32` is [`OjasError::NonFinite`].
    /// [`crate::shapes::gelu_erf_backward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn gelu_erf_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "gelu_erf_backward"))
    }

    /// The tanh-approximate GELU, torch's `F.gelu(x, approximate="tanh")`
    /// (`gelu_pytorch_tanh`): `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715
    /// * x^3)))`. On the CPU it is computed in `f64` and rounded to `f32`
    /// once. A product that overflows `f32` is [`OjasError::NonFinite`].
    /// [`crate::shapes::gelu_tanh_forward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn gelu_tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "gelu_tanh_forward"))
    }

    /// `grad_output * gelu_tanh'(input)` with `gelu_tanh'(x) = 0.5 * (1 + t) +
    /// 0.5 * x * (1 - t^2) * sqrt(2 / pi) * (1 + 3 * 0.044715 * x^2)` and `t`
    /// the forward's `tanh`. On the CPU one `f32` rounding of an `f64`
    /// value; a product that overflows `f32` is [`OjasError::NonFinite`].
    /// [`crate::shapes::gelu_tanh_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn gelu_tanh_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "gelu_tanh_backward"))
    }

    /// `max(x, 0)`, torch's `F.relu`: `x` where `x >= 0` and `+0` where
    /// `x < 0`, so every output is an input value or zero and no rounding
    /// happens. [`crate::shapes::relu_forward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn relu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "relu_forward"))
    }

    /// Gradient of [`Self::relu_forward`]: `grad_output` where `input > 0`
    /// and zero elsewhere. [`crate::shapes::relu_backward_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "relu_backward"))
    }

    /// Elementwise `tanh`, torch's `torch.tanh`: one `f32` rounding of the
    /// `f64` value [`crate::tanh_exact`] forms, the same bits on every
    /// platform and under every thread count on the CPU. A NaN or infinite
    /// input is [`OjasError::NonFinite`]. [`crate::shapes::tanh_forward_dims`]
    /// validates. The default refuses with [`OjasError::Unsupported`].
    fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "tanh_forward"))
    }

    /// Gradient of [`Self::tanh_forward`] from the forward's *output* `y`:
    /// `grad_output * (1 - y^2)`, the way [`Self::softmax_backward`] takes its
    /// output (the tape holds the output, so nothing is recomputed;
    /// [`Self::sigmoid_backward`] takes the input, which tanh's backward
    /// would have to run the forward on again). On the CPU one `f32` rounding
    /// of an `f64` value (the difference and the product round at `f64`
    /// precision first, see [`crate::tanh_backward_exact`]). [`crate::shapes::tanh_backward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn tanh_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (output, grad_output);
        Err(unsupported_op(self.id(), "tanh_backward"))
    }

    /// The sum of `input` over `axis`, removing that axis, torch's
    /// `input.sum(axis)` (a rank-1 input gives a rank-0 output). On the CPU
    /// each output is one `f64` sum, ascending in the axis, rounded once. An
    /// `axis` at or past the rank, or an empty extent anywhere, is
    /// [`OjasError::Shape`]; a sum that overflows `f32` is
    /// [`OjasError::NonFinite`]. [`crate::shapes::reduce_sum_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn reduce_sum(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let _ = (input, axis);
        Err(unsupported_op(self.id(), "reduce_sum"))
    }

    /// Gradient of [`Self::reduce_sum`]: `grad_output` (shaped `in_shape`
    /// without `axis`) broadcast along `axis` back to `in_shape`, so every
    /// element of a lane gets its lane's gradient. A pure copy: no
    /// arithmetic, like `broadcast_add_backward`'s forward half.
    /// [`crate::shapes::reduce_sum_backward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn reduce_sum_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (grad_output, in_shape, axis);
        Err(unsupported_op(self.id(), "reduce_sum_backward"))
    }

    /// The mean of `input` over `axis`, removing that axis, torch's
    /// `input.mean(axis)`. On the CPU the `f64` sum of [`Self::reduce_sum`]
    /// divided by the extent in `f64` and rounded once. Refusals as for
    /// [`Self::reduce_sum`]. [`crate::shapes::reduce_mean_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn reduce_mean(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let _ = (input, axis);
        Err(unsupported_op(self.id(), "reduce_mean"))
    }

    /// Gradient of [`Self::reduce_mean`]: [`Self::reduce_sum_backward`]'s
    /// broadcast divided by the extent of `axis` (in `f64`, rounded once on
    /// the CPU). [`crate::shapes::reduce_mean_backward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn reduce_mean_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (grad_output, in_shape, axis);
        Err(unsupported_op(self.id(), "reduce_mean_backward"))
    }

    /// Join `inputs` along `axis`, torch's `torch.cat(inputs, axis)`: every
    /// input has the first one's shape except on `axis`, and the output's
    /// extent there is their sum. Values move without arithmetic, so an
    /// output's bits are the inputs' bits; as for [`Self::permute`], a
    /// non-finite input is [`OjasError::NonFinite`], not passed through. The
    /// output stays on this backend. [`crate::shapes::concat_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let _ = (inputs, axis);
        Err(unsupported_op(self.id(), "concat"))
    }

    /// The rows `start..start + len` of `input` along `axis`, torch's
    /// `input.narrow(axis, start, len).contiguous()`: a copy, `len` at least
    /// 1 and `start + len` within the axis. Values move without arithmetic,
    /// as for [`Self::concat`]. [`crate::shapes::slice_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, axis, start, len);
        Err(unsupported_op(self.id(), "slice"))
    }

    /// Gradient of [`Self::slice`]: a tensor of shape `in_shape` with zeros
    /// everywhere except `start..start + len` along `axis`, where
    /// `grad_output` is placed. [`crate::shapes::slice_backward_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (grad_output, in_shape, axis, start);
        Err(unsupported_op(self.id(), "slice_backward"))
    }

    /// A new tensor of `shape` and `dtype` with every element `value`, torch's
    /// `torch.full(shape, value, dtype=dtype)`, made on this backend: no host
    /// buffer is uploaded. `F32` stores `value`'s bits; `Bf16` takes only a
    /// value a bf16 holds exactly and `U32` only an integer in `0..2^32`, and
    /// anything else is [`OjasError::OutOfRange`], never rounded; a NaN or an
    /// infinity is [`OjasError::NonFinite`], as no op takes or stores one.
    /// The output is the only charge. [`crate::shapes::fill_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        let _ = (shape, dtype, value);
        Err(unsupported_op(self.id(), "fill"))
    }

    /// `a + b` with numpy broadcasting ([`crate::shapes::broadcast_shapes`]): shapes
    /// aligned at the last axis, each pair of extents equal or one of them
    /// 1, rank at most [`crate::shapes::MAX_BROADCAST_RANK`]. One `f32` add per
    /// output element. Unlike [`Self::residual_add_forward`] the shapes may
    /// differ. The default refuses with [`OjasError::Unsupported`].
    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "broadcast_add_forward"))
    }

    /// `(grad_a, grad_b)` of [`Self::broadcast_add_forward`] for
    /// `grad_output` shaped like the sum: each is `grad_output` summed over
    /// the axes its operand was stretched along, so it is shaped like its
    /// operand. Each element is an `f64` sum of the output elements it fed,
    /// in ascending output order, rounded once. A shape the forward refuses
    /// is refused, never broadcast another way.
    /// [`crate::shapes::broadcast_add_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "broadcast_add_backward"))
    }

    /// `a * b` with numpy broadcasting, as [`Self::broadcast_add_forward`]:
    /// one `f32` multiply per output element. The default refuses with
    /// [`OjasError::Unsupported`].
    fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "broadcast_mul_forward"))
    }

    /// `(grad_a, grad_b)` of [`Self::broadcast_mul_forward`]: `grad_a` sums
    /// `grad_output * b` and `grad_b` sums `grad_output * a` over the axes
    /// each operand was stretched along, as
    /// [`Self::broadcast_add_backward`] sums (the `f32` product is exact
    /// in `f64`). [`crate::shapes::broadcast_mul_backward_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn broadcast_mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "broadcast_mul_backward"))
    }

    /// `input * scale` into a new tensor, for a finite `scale`
    /// ([`OjasError::NonFinite`] otherwise): one `f32` multiply per element.
    /// [`BackendOptim::scale_grad`] is the in-place gradient form. The default
    /// refuses with [`OjasError::Unsupported`].
    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        let _ = (input, scale);
        Err(unsupported_op(self.id(), "scale_forward"))
    }

    /// Softmax over the last axis of `input` (`[..., dim]`):
    /// `e^(x - max) / sum(e^(x - max))`. The row maximum is exact. On the
    /// CPU the exponential is [`crate::exp_exact`] under [`Numerics::Exact`]
    /// and the sum ascends from index 0 in `f32`, so a row of `dim` equal
    /// values gives `1 / dim` each; under [`Numerics::Fast`] it is the
    /// vector exponential with fixed lane sums. Neither depends on the
    /// thread count. To softmax another axis, [`Self::permute`] first. The
    /// default refuses with [`OjasError::Unsupported`].
    fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "softmax_forward"))
    }

    /// The input gradient of [`Self::softmax_forward`] from its `output`
    /// `y` (not its input) and `grad_output` `g`, both `[..., dim]`:
    /// `y * (g - sum(g * y))` per row. The dot is an `f64` sum that ascends
    /// from index 0, and each value is rounded once, so the bits do not
    /// depend on the thread count and `Fast` and `Exact` agree. A row that
    /// is not a probability row is not checked: the gradient is
    /// that formula's. [`crate::shapes::softmax_backward_dims`] validates. The
    /// default refuses with [`OjasError::Unsupported`].
    fn softmax_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (output, grad_output);
        Err(unsupported_op(self.id(), "softmax_backward"))
    }

    /// The mean over time of each sequence of `x` `[B, T, D]` (`F32`) under
    /// `key_lens` (`U32`, `[B]`), the masked mean pooling of a sentence
    /// embedding model: `out[b, d]` is the mean of `x[b, t, d]` over the rows
    /// `t < min(key_lens[b], T)`, so it takes the same `key_lens` tensor the
    /// attention does. The sum is `f64`, ascends from `t = 0` and is divided
    /// by the count and rounded once, so the bits do not depend on the thread
    /// count. A length of 0 gives a row of zeros (sentence-transformers
    /// clamps the count to `1e-9`, and `0 / 1e-9 = 0`). Rows at or past the
    /// length are never read. Returns `[B, D]`.
    ///
    /// [`Self::seq_mean_backward`] is its gradient.
    /// [`crate::shapes::seq_mean_forward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn seq_mean_forward(&self, x: &Tensor, key_lens: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (x, key_lens);
        Err(unsupported_op(self.id(), "seq_mean_forward"))
    }

    /// The gradient of [`Self::seq_mean_forward`]: with `n = min(key_lens[b],
    /// T)`, `grad_x[b, t, d]` is `grad_output[b, d] / n` for `t < n` and `+0.0`
    /// at or past `n`, because the forward never read those rows. A sequence
    /// of `n = 0` takes a row of zeros, matching a forward that returned
    /// zeros. Every output element reads one gradient element, so nothing is
    /// summed and the bits do not depend on the thread count.
    ///
    /// `x` is the forward's input, taken for its shape and to pair with
    /// `key_lens`; none of its values are read, so a non-finite value in it
    /// does not refuse this call. Returns `[B, T, D]`.
    /// [`crate::shapes::seq_mean_backward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn seq_mean_backward(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (x, key_lens, grad_output);
        Err(unsupported_op(self.id(), "seq_mean_backward"))
    }

    /// `x / max(||x||_2, eps)` over the last axis of `x` `[rows, dim]`,
    /// torch's `F.normalize(x, p=2, dim=-1, eps)` (`norm.clamp_min(eps)`;
    /// the caller passes `1e-12`). The squared norm is an `f64` sum that
    /// ascends from index 0, and each output is `x / max(norm, eps)` in `f64`
    /// rounded once. A zero row stays zero. `eps` is finite and above 0. A
    /// Matryoshka prefix is [`Self::slice`] first, then this: there is no
    /// leading-dimension parameter.
    ///
    /// [`Self::l2_normalize_backward`] is its gradient.
    /// [`crate::shapes::l2_normalize_forward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn l2_normalize_forward(&self, x: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        let _ = (x, eps);
        Err(unsupported_op(self.id(), "l2_normalize_forward"))
    }

    /// The gradient of [`Self::l2_normalize_forward`], with `n = ||x||_2`
    /// over the row and `y = x / n`:
    ///
    /// - `n > eps`: `grad_x = (grad_output - y (y . grad_output)) / n`, the
    ///   gradient of `x / ||x||`.
    /// - `n <= eps`: `grad_x = grad_output / eps`. Below the clamp the
    ///   forward divided by the constant `eps`, so it is linear there and
    ///   its Jacobian is `I / eps`: no projection is subtracted. A zero row
    ///   takes `grad_output / eps`, not zero, and the tie `n == eps` is this
    ///   branch, as `max(n, eps)` returning `eps` is.
    ///
    /// The squared norm and the dot product are `f64` sums that ascend from
    /// index 0 and belong to one row, as the forward's norm does, so the
    /// bits do not depend on the thread count. The forward's output is not
    /// an operand: `n` is recomputed from `x`, so the branch is decided from
    /// the same values the forward decided it from.
    /// [`crate::shapes::l2_normalize_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn l2_normalize_backward(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (x, grad_output, eps);
        Err(unsupported_op(self.id(), "l2_normalize_backward"))
    }
    /// `acc += input @ weight^T`: the sum [`crate::BackendModule::linear_forward`] of `input` and `weight`
    /// followed by [`Self::residual_add_forward`] of `acc` and that product
    /// would give, bit for bit, with no product tensor in between. `acc` is `F32` and shaped
    /// like the product. Validate with [`crate::shapes::linear_accumulate_dims`].
    ///
    /// The default validates (refusing under `linear_accumulate`), then composes those two ops
    /// and replaces `acc` with the sum, so every backend answers it with the bits of the
    /// unfused pair. A backend that overrides it may add the product into a uniquely owned
    /// `acc` in place ([`Tensor::device_buffer_mut`]) when that gives the same bits, and
    /// replaces a shared one with a new tensor (the other handles keep the old values). On an
    /// error after validation `acc`'s values are unspecified: the caller discards it.
    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        crate::shapes::linear_accumulate_dims(acc, input, weight)?;
        let product = self.linear_forward(input, weight)?;
        *acc = self.residual_add_forward(acc, &product)?;
        Ok(())
    }

    /// Elementwise `a - b` of one shape. [`crate::shapes::sub_forward_dims`] validates.
    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "sub_forward"))
    }

    /// `(grad_a, grad_b) = (grad_output, -grad_output)`. [`crate::shapes::sub_backward_dims`] validates.
    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "sub_backward"))
    }

    /// Elementwise `a / b` of one shape. Zero or non-finite quotients are
    /// [`OjasError::NonFinite`]. [`crate::shapes::div_forward_dims`] validates.
    fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "div_forward"))
    }

    /// `(grad_a, grad_b) = (grad_output / b, -grad_output * a / (b * b))`.
    /// [`crate::shapes::div_backward_dims`] validates.
    fn div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "div_backward"))
    }

    /// Elementwise `input^exponent`. [`crate::shapes::pow_forward_dims`] validates.
    fn pow_forward(&self, input: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        let _ = (input, exponent);
        Err(unsupported_op(self.id(), "pow_forward"))
    }

    /// `grad_output * exponent * input^(exponent - 1)`. [`crate::shapes::pow_backward_dims`] validates.
    fn pow_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, exponent);
        Err(unsupported_op(self.id(), "pow_backward"))
    }

    /// Elementwise `sqrt(input)`. Negative inputs are [`OjasError::NonFinite`].
    /// [`crate::shapes::sqrt_forward_dims`] validates.
    fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "sqrt_forward"))
    }

    /// `grad_output / (2 * output)` where `output = sqrt(input)`.
    /// [`crate::shapes::sqrt_backward_dims`] validates.
    fn sqrt_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (output, grad_output);
        Err(unsupported_op(self.id(), "sqrt_backward"))
    }

    /// Elementwise `exp(input)`. Overflow is [`OjasError::NonFinite`].
    /// [`crate::shapes::exp_forward_dims`] validates.
    fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "exp_forward"))
    }

    /// `grad_output * output` where `output = exp(input)`.
    /// [`crate::shapes::exp_backward_dims`] validates.
    fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (output, grad_output);
        Err(unsupported_op(self.id(), "exp_backward"))
    }

    /// Elementwise natural logarithm `ln(input)`. Non-positive inputs are
    /// [`OjasError::NonFinite`]. [`crate::shapes::log_forward_dims`] validates.
    fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "log_forward"))
    }

    /// `grad_output / input`. [`crate::shapes::log_backward_dims`] validates.
    fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "log_backward"))
    }

    /// Deterministic inverted dropout with drop probability `p` in `[0, 1)`
    /// keyed by `(seed, stream)`. Returns `(output, mask)` where `mask` holds
    /// `0.0` for dropped elements and `1.0 / (1.0 - p)` for kept elements.
    /// [`crate::shapes::dropout_forward_dims`] validates.
    fn dropout_forward(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (input, p, seed, stream);
        Err(unsupported_op(self.id(), "dropout_forward"))
    }

    /// `grad_output * mask`. [`crate::shapes::dropout_backward_dims`] validates.
    fn dropout_backward(&self, mask: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (mask, grad_output);
        Err(unsupported_op(self.id(), "dropout_backward"))
    }

    /// Elementwise `a - b` with numpy broadcasting. [`crate::shapes::broadcast_sub_forward_dims`] validates.
    fn broadcast_sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "broadcast_sub_forward"))
    }

    /// Gradients `(grad_a, grad_b)` of [`Self::broadcast_sub_forward`].
    /// [`crate::shapes::broadcast_sub_backward_dims`] validates.
    fn broadcast_sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "broadcast_sub_backward"))
    }

    /// Elementwise `a / b` with numpy broadcasting. Zero or non-finite quotients
    /// are [`OjasError::NonFinite`]. [`crate::shapes::broadcast_div_forward_dims`] validates.
    fn broadcast_div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "broadcast_div_forward"))
    }

    /// Gradients `(grad_a, grad_b)` of [`Self::broadcast_div_forward`].
    /// [`crate::shapes::broadcast_div_backward_dims`] validates.
    fn broadcast_div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "broadcast_div_backward"))
    }

    /// Elementwise `|input|`. [`crate::shapes::abs_forward_dims`] validates.
    fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "abs_forward"))
    }

    /// `sign(input) * grad_output` (0 at 0). [`crate::shapes::abs_backward_dims`] validates.
    fn abs_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "abs_backward"))
    }

    /// Elementwise `-input`. [`crate::shapes::neg_forward_dims`] validates.
    fn neg_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "neg_forward"))
    }

    /// Elementwise `-grad_output`. [`crate::shapes::neg_backward_dims`] validates.
    fn neg_backward(&self, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = grad_output;
        Err(unsupported_op(self.id(), "neg_backward"))
    }

    /// Elementwise clamp of `input` to `[min, max]`. [`crate::shapes::clamp_forward_dims`] validates.
    fn clamp_forward(&self, input: &Tensor, min: f32, max: f32) -> Result<Tensor, OjasError> {
        let _ = (input, min, max);
        Err(unsupported_op(self.id(), "clamp_forward"))
    }

    /// Gradient of [`Self::clamp_forward`]: `grad_output` where `min <= input <= max`, else `0`.
    /// [`crate::shapes::clamp_backward_dims`] validates.
    fn clamp_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        min: f32,
        max: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, min, max);
        Err(unsupported_op(self.id(), "clamp_backward"))
    }

    /// Maximum of `input` over `axis`, removing that axis. [`crate::shapes::reduce_max_dims`] validates.
    fn reduce_max(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let _ = (input, axis);
        Err(unsupported_op(self.id(), "reduce_max"))
    }

    /// Gradient of [`Self::reduce_max`] w.r.t. `input` (ties routed to lowest index).
    /// [`crate::shapes::reduce_max_backward_dims`] validates.
    fn reduce_max_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, axis);
        Err(unsupported_op(self.id(), "reduce_max_backward"))
    }

    /// Minimum of `input` over `axis`, removing that axis. [`crate::shapes::reduce_min_dims`] validates.
    fn reduce_min(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let _ = (input, axis);
        Err(unsupported_op(self.id(), "reduce_min"))
    }

    /// Gradient of [`Self::reduce_min`] w.r.t. `input` (ties routed to lowest index).
    /// [`crate::shapes::reduce_min_backward_dims`] validates.
    fn reduce_min_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, axis);
        Err(unsupported_op(self.id(), "reduce_min_backward"))
    }

    /// Numerically stable `log(softmax(input))` over the last axis.
    /// [`crate::shapes::log_softmax_forward_dims`] validates.
    fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "log_softmax_forward"))
    }

    /// Gradient of [`Self::log_softmax_forward`] given `output = log_softmax(input)`:
    /// `grad_output - exp(output) * sum(grad_output)`.
    /// [`crate::shapes::log_softmax_backward_dims`] validates.
    fn log_softmax_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (output, grad_output);
        Err(unsupported_op(self.id(), "log_softmax_backward"))
    }

    /// Numerically stable elementwise `softplus(input) = log(1 + exp(input))`.
    /// [`crate::shapes::softplus_forward_dims`] validates.
    fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "softplus_forward"))
    }

    /// Gradient of [`Self::softplus_forward`]: `grad_output * sigmoid(input)`.
    /// [`crate::shapes::softplus_backward_dims`] validates.
    fn softplus_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "softplus_backward"))
    }

    /// Per-position token log-probability gather:
    /// `out[r] = log_softmax(logits[r])[targets[r]]` for non-ignored rows, and `0.0`
    /// where `ignore_index == Some(targets[r])`.
    /// [`crate::shapes::sequence_log_probs_forward_dims`] validates.
    fn sequence_log_probs_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let _ = (logits, targets, ignore_index);
        Err(unsupported_op(self.id(), "sequence_log_probs_forward"))
    }

    /// Gradient of [`Self::sequence_log_probs_forward`] with respect to `logits`:
    /// `grad_logits[r, v] = grad_output[r] * (1[v == targets[r]] - softmax(logits[r])[v])`
    /// for non-ignored rows, and `0.0` where `ignore_index == Some(targets[r])`.
    /// [`crate::shapes::sequence_log_probs_backward_dims`] validates.
    fn sequence_log_probs_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        grad_output: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let _ = (logits, targets, grad_output, ignore_index);
        Err(unsupported_op(self.id(), "sequence_log_probs_backward"))
    }
}
/// Row reductions that return integer ids.
pub trait BackendInt: BackendCore {
    /// The column of each row's largest value: `x` `F32` `[rows, cols]` to
    /// `U32` `[rows]`, ties to the lowest column (greedy decoding's pick).
    /// Any NaN or infinity is [`OjasError::NonFinite`]; a device backend may
    /// report it at the next [`crate::BackendCore::sync`]. Every id is below `cols`, so
    /// a backend may let the result index an `embedding_forward` table of at
    /// least `cols` rows without reading the ids back. Validate with
    /// [`crate::shapes::argmax_rows_dims`].
    ///
    /// The default runs on the host for [`BackendId::Cpu`] with host tensors
    /// and returns a host tensor charged to this backend's budget. For any
    /// device tensor or non-CPU backend it fails closed with
    /// [`OjasError::Unsupported`] without reading the tensor back.
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "argmax_rows";
        let (rows, cols) = crate::shapes::argmax_rows_dims(x)?;
        if let Some(found) = x.device() {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "{found:?} tensor is not downloaded for {OP}; there is no CPU fallback"
                ),
            });
        }
        if self.id() != BackendId::Cpu {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "{:?} backend does not implement {OP}; there is no CPU fallback",
                    self.id()
                ),
            });
        }
        let values = x.to_f32_vec()?;
        let mut ids = Vec::with_capacity(rows);
        for row in values.chunks_exact(cols) {
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(OjasError::NonFinite { op: OP });
                }
                if v > row[best] {
                    best = i;
                }
            }
            // `argmax_rows_dims` checked that `cols` fits u32.
            ids.push(best as u32);
        }
        Tensor::from_u32(&ids, &[rows], self.budget())
    }

    /// The `k` leaders of each row of `x` (`F32` `[rows, cols]`, `1 <= k <= cols`),
    /// ranked by [`rank_logits`]: value descending with `+0.0` and `-0.0` one
    /// value and `-inf` after every finite value, then column ascending (the
    /// order `ojas_infer::sample_token` ranks candidates in). Returns
    /// `(values, ids)`: `F32` `[rows, k]` and `U32` `[rows, k]`, every id
    /// `< cols`. Any NaN or `+inf` in a row is
    /// `OjasError::NonFinite` (a device backend may report it at the next sync);
    /// `-inf` is a value (a masked logit). Validate with `topk_rows_dims`.
    ///
    /// As with [`crate::BackendInt::argmax_rows`], a backend may let the ids index an
    /// `embedding_forward` table of at least `cols` rows without reading them
    /// back. A device kernel may refuse a large `k` as
    /// [`OjasError::Unsupported`] (CUDA, Metal and wgpu take `k <= 1024`). The
    /// default runs on the host for [`BackendId::Cpu`] with host tensors
    /// (`O(cols + k log k)` per row: a selection, then a sort of the `k`
    /// leaders, returning two host tensors charged to this backend's budget),
    /// and fails closed with [`OjasError::Unsupported`] for any device tensor
    /// or non-CPU backend without reading the tensor back.
    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "topk_rows";
        let (rows, cols) = crate::shapes::topk_rows_dims(x, k)?;
        if let Some(found) = x.device() {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "{found:?} tensor is not downloaded for {OP}; there is no CPU fallback"
                ),
            });
        }
        if self.id() != BackendId::Cpu {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "{:?} backend does not implement {OP}; there is no CPU fallback",
                    self.id()
                ),
            });
        }
        let values = x.to_f32_vec()?;
        // `rows * k <= rows * cols`, the element count of `x`.
        let mut top_values = Vec::with_capacity(rows * k);
        let mut top_ids = Vec::with_capacity(rows * k);
        // `topk_rows_dims` checked that `cols` fits u32.
        let mut order: Vec<u32> = Vec::with_capacity(cols);
        for row in values.chunks_exact(cols) {
            if row.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
                return Err(OjasError::NonFinite { op: OP });
            }
            let rank = |a: &u32, b: &u32| rank_logits(row, *a as usize, *b as usize);
            order.clear();
            order.extend(0..cols as u32);
            if k < cols {
                order.select_nth_unstable_by(k - 1, rank);
            }
            let leaders = &mut order[..k];
            leaders.sort_unstable_by(rank);
            top_values.extend(leaders.iter().map(|&i| row[i as usize]));
            top_ids.extend_from_slice(leaders);
        }
        let values = Tensor::from_f32(&top_values, &[rows, k], self.budget())?;
        let ids = Tensor::from_u32(&top_ids, &[rows, k], self.budget())?;
        Ok((values, ids))
    }
}
/// Layers: embeddings, matmul, norms, attention, convolution, and optimizers.
pub trait BackendModule: BackendCore {
    /// The rows of `table` (`[vocab, dim]`) that `token_ids` pick, as an
    /// `F32` tensor shaped `ids.shape ++ [dim]`. A `Bf16` table is a
    /// bf16-operand slot ([`BackendCore::bf16_operands`]): each picked row is
    /// widened exactly as it is read, never through an `f32` copy of the
    /// table. Validate with [`crate::shapes::embedding_forward_dims`].
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError>;

    /// The table gradient of [`Self::embedding_forward`], `F32` shaped like
    /// `table`. The table is read for its shape (and scanned as every other
    /// operand is), so a `Bf16` table gives the `F32` table's bits.
    /// Validate with [`crate::shapes::embedding_backward_dims`].
    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError>;

    /// Executes or returns linear forward.
    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError>;

    /// `(grad_input, grad_weight)`.
    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// `grad_input` of [`crate::BackendModule::linear_backward`] alone, for a frozen
    /// weight: the same operands and the same bits, with no weight
    /// gradient. `input` is not read by the product, but it is checked
    /// (shape, dtype, finiteness) exactly as the full path checks it, so
    /// both return the same verdict.
    ///
    /// The default runs `linear_backward` and drops the weight gradient,
    /// so every backend answers it correctly; CPU, Metal, and wgpu override it
    /// with a body that never allocates, charges or computes that
    /// gradient.
    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.linear_backward(input, weight, grad_output)
            .map(|(grad_input, _)| grad_input)
    }

    /// `grad_weight` of [`crate::BackendModule::linear_backward`] alone, for a frozen
    /// input (an activation that takes no gradient): the same operands and
    /// the same bits as that path's weight gradient, with no input
    /// gradient. `weight` is not read by the product, but it is checked
    /// (shape, dtype, finiteness) exactly as the full path checks it, so
    /// both return the same verdict, as `input` is for
    /// [`Self::linear_backward_input`].
    ///
    /// The default validates with [`crate::shapes::linear_backward_weight_dims`]
    /// (refusing under `linear_backward_weight`), then runs
    /// `linear_backward` and drops the input gradient, so
    /// every backend answers it correctly (a frozen
    /// leaf can feed a linear on any backend, `ojas-model/src/image_mlp.rs`);
    /// CPU, Metal, and wgpu override it with a body that never allocates, charges
    /// or computes that gradient.
    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        // Refused under this op's name before composing, so a malformed call
        // is not reported as `linear_backward`'s.
        crate::shapes::linear_backward_weight_dims(input, weight, grad_output)?;
        self.linear_backward(input, weight, grad_output)
            .map(|(_, grad_weight)| grad_weight)
    }

    /// Executes or returns rms norm forward.
    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError>;

    /// `(grad_input, grad_weight)`.
    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// Executes or returns rope half split forward.
    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError>;

    /// Executes or returns rope half split backward.
    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError>;

    /// Executes or returns rms qk norm forward.
    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// `(grad_q, grad_k, grad_q_weight, grad_k_weight)`.
    #[allow(clippy::too_many_arguments)]
    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError>;

    /// Gemma 2 attention normalization: normalizes `q` (with optional `q_weight`),
    /// `k` (with optional `k_weight`), and `v` without weights (weightless RMSNorm)
    /// across the last dimension.
    ///
    /// [`crate::shapes::rms_qkv_norm_forward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn rms_qkv_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: Option<&Tensor>,
        k_weight: Option<&Tensor>,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let _ = (q, k, v, q_weight, k_weight, eps);
        Err(unsupported_op(self.id(), "rms_qkv_norm_forward"))
    }

    /// Causal SDPA. `q` is `[B, H, T, D]`; `k` and `v` are `[B, Hkv, T, D]`.
    /// `H` is a positive multiple of `Hkv`. Query head `h` reads KV head
    /// `h / (H / Hkv)`. `T` is the same on every operand. With `window`
    /// `Some(W)` (`W >= 1`) query `t` attends to keys `t - W < j <= t`;
    /// with `None`, to `0..=t`. A window of at least `T` is `None`.
    ///
    /// Returns the output, shaped like `q`, and each query row's
    /// log-sum-exp `ln sum_j e^(s_tj)` over the keys it attends to, `[B, H,
    /// T]`, which [`Self::causal_sdpa_backward`] consumes. A device may
    /// refuse `D` above its own limit.
    ///
    /// This and [`Self::causal_sdpa_backward`] stay separate methods beside
    /// `attention_*` instead of defaulting to them, though
    /// [`Self::attention_forward`] with `causal` set equals this bit for bit
    /// (only with [`AttentionOpts`]'s `scale` and `radius` both `None`: the
    /// causal pair has no scale parameter and no radius).
    /// The causal pair is required: every backend implements it (CPU, Metal
    /// and wgpu here) and the autograd tape and the model graph call it. The
    /// `attention_*` methods have a refusing default and only the CPU and
    /// Metal backends implement them (checked 2026-10-27 with
    /// `rg 'fn attention_forward' ojas-{cpu,metal,wgpu}/src`), so a
    /// causal pair wrapped over them would send wgpu training to
    /// that refusal. On the CPU the two share the score, softmax and value
    /// kernels in `ojas-cpu/src/attn.rs`, so no arithmetic is duplicated.
    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError>;

    /// `(grad_q, grad_k, grad_v)`, shaped like `q`, `k` and `v`, from the
    /// forward's `output` and `lse` for the same operands and window: the
    /// probabilities are `e^(s - lse)` and each row's `Dr = dO · O`, so no
    /// row maximum or sum is formed again. `grad_k` and `grad_v` sum the
    /// query heads of each KV head in increasing query-head order.
    #[allow(clippy::too_many_arguments)]
    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError>;

    /// [`Self::causal_sdpa_backward`] for a caller that did not keep the
    /// forward's output and log-sum-exp: the forward runs again first. The
    /// gradient's shape is checked before that forward runs.
    fn causal_sdpa_backward_recompute(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        crate::shapes::causal_sdpa_grad_shape(q, grad_output)?;
        let (output, lse) = self.causal_sdpa_forward(q, k, v, window)?;
        self.causal_sdpa_backward(q, k, v, &output, &lse, grad_output, window)
    }

    /// Scaled dot-product attention with the masks and bias of
    /// [`AttentionOpts`]: bidirectional by default, and the query and key
    /// lengths may differ (cross-attention).
    ///
    /// `q` is `[B, H, Tq, D]`; `k` and `v` are `[B, Hkv, Tk, D]`, with `H` a
    /// positive multiple of `Hkv` (query head `h` reads KV head `h / (H /
    /// Hkv)`). Returns the output, shaped like `q`. With `causal` set,
    /// `Tq == Tk`, no bias, no `key_lens`, no `scale` and no `radius` it
    /// equals [`Self::causal_sdpa_forward`]. A device may refuse `D` above its own
    /// limit. Validate with [`crate::shapes::attention_forward_dims`].
    ///
    /// The inference form: a backend that does not need the log-sum-exp
    /// can skip it. A backend without the op returns
    /// [`OjasError::Unsupported`] under this method's own name, not under
    /// [`Self::attention_forward_saving`]'s: the default does not delegate,
    /// so a backend that implements the saving form implements this one too
    /// (the CPU and Metal backends both do).
    fn attention_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let _ = (q, k, v, opts);
        Err(unsupported_op(self.id(), "attention_forward"))
    }

    /// [`Self::attention_forward`] and each query row's log-sum-exp `ln
    /// sum_j e^(s_ij)` over the keys it sees, `[B, H, Tq]`, which
    /// [`Self::attention_backward`] consumes. A row that sees no key has
    /// output zeros and log-sum-exp 0 (the empty sum's `-inf` is not a
    /// finite value); the backward gives it no gradient.
    fn attention_forward_saving(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (q, k, v, opts);
        Err(unsupported_op(self.id(), "attention_forward_saving"))
    }

    /// The gradients of [`Self::attention_forward_saving`] from its `output`
    /// and `lse` for the same operands and `opts`: the probabilities are
    /// `e^(s - lse)` and each row's `Dr = dO . O`. `bias_grad` asks for the
    /// bias gradient too, which needs a bias in `opts`; a constant bias
    /// (a mask) leaves it off and pays nothing for it. `grad_k` and `grad_v`
    /// sum the query heads of each KV head in increasing query-head order.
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
    ) -> Result<AttentionGrad, OjasError> {
        let _ = (q, k, v, output, lse, grad_output, opts, bias_grad);
        Err(unsupported_op(self.id(), "attention_backward"))
    }

    /// Executes or returns per head sigmoid gate forward.
    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError>;

    /// Executes or returns per head sigmoid gate backward.
    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError>;

    /// Forward, and the per-head sigmoid `[rows, heads]` when this backend
    /// keeps it for backward. The default runs the forward and saves nothing.
    fn per_head_sigmoid_gate_forward_saving(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        Ok((
            self.per_head_sigmoid_gate_forward(input, weight, bias, attn_out)?,
            None,
        ))
    }

    /// Backward using a scale from [`Self::per_head_sigmoid_gate_forward_saving`].
    /// The default ignores `scales` and recomputes.
    fn per_head_sigmoid_gate_backward_saved(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        let _ = scales;
        self.per_head_sigmoid_gate_backward(input, weight, bias, attn_out, grad_output)
    }

    /// Executes or returns value residual blend forward.
    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError>;

    /// Executes or returns value residual blend backward.
    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError>;

    /// The gated delta rule (Gated DeltaNet's mixer), published form
    /// (`arXiv:2412.06464` eq. 8, transformers' recurrence). Per `(b, h)`,
    /// with the state `S` `[Dk, Dv]` starting at `initial_state` or zeros:
    ///
    /// ```text
    /// q^ = l2norm(q_t) / sqrt(Dk),  k^ = l2norm(k_t)   l2norm(x) = x / sqrt(|x|^2 + 1e-6)
    /// S^ = exp(g_t) S
    /// S  = S^ + k^ (beta_t (v_t - S^^T k^))^T
    /// o_t = S^T q^
    /// ```
    ///
    /// The correction reads the decayed state. Shapes are [`GdnInputs`];
    /// [`crate::shapes::chunked_gdn_forward_dims`] validates them. The forward also
    /// returns the state every [`GDN_CHECKPOINT_TOKENS`] tokens, which
    /// [`Self::chunked_gdn_backward`] consumes in place of the per-token
    /// states. A device may refuse dims its kernels are not compiled for
    /// ([`refuse_unsupported_metal_gdn`]).
    ///
    /// The default refuses with [`OjasError::Unsupported`]. There is no host
    /// fallback.
    fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        let _ = inputs;
        Err(OjasError::Unsupported {
            op: "chunked_gdn_forward",
            detail: format!(
                "{:?} backend does not implement the gated delta rule",
                self.id()
            ),
        })
    }

    /// Gradients of `sum(grad_output * o) + sum(grad_final_state * S_T)`
    /// with respect to every input of [`Self::chunked_gdn_forward`], given
    /// the same inputs and the `checkpoints` that forward returned.
    /// `grad_final_state` is zeros when `None`.
    fn chunked_gdn_backward(
        &self,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        let _ = (inputs, checkpoints, grad_output, grad_final_state);
        Err(OjasError::Unsupported {
            op: "chunked_gdn_backward",
            detail: format!(
                "{:?} backend does not implement the gated delta rule",
                self.id()
            ),
        })
    }

    /// Fused SwiGLU activation: `out = silu(gate) * up`.
    ///
    /// `gate` and `up` must have identical shape and dtype (`F32` or `Bf16`);
    /// [`crate::shapes::swiglu_forward_dims`] validates both. The default refuses with
    /// [`OjasError::Unsupported`].
    fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (gate, up);
        Err(unsupported_op(self.id(), "swiglu_forward"))
    }

    /// `(grad_gate, grad_up)` of [`Self::swiglu_forward`] for `grad_output`
    /// shaped like `gate` and `up`. [`crate::shapes::swiglu_backward_dims`] validates
    /// all three. The default refuses with [`OjasError::Unsupported`].
    fn swiglu_backward(
        &self,
        gate: &Tensor,
        up: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (gate, up, grad_output);
        Err(unsupported_op(self.id(), "swiglu_backward"))
    }

    /// Depthwise causal convolution over time, then SiLU: Qwen3.5's
    /// `conv1d` in front of the gated delta rule, from a zero state.
    ///
    /// ```text
    /// y[b, t, c] = silu(sum_{j < K} weight[c, j] * x[b, t + j - (K - 1), c])
    /// ```
    ///
    /// with `x` zero before `t = 0`. `input` is `[B, T, C]`, `weight`
    /// `[C, K]` (transformers' `conv1d.weight.squeeze(1)`); the output is
    /// shaped like `input`. [`crate::shapes::causal_conv1d_silu_forward_dims`]
    /// validates the shapes. The default refuses with
    /// [`OjasError::Unsupported`].
    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight);
        Err(unsupported_op(self.id(), "causal_conv1d_silu_forward"))
    }

    /// `(grad_input, grad_weight)` of [`Self::causal_conv1d_silu_forward`]
    /// for `grad_output` shaped like `input`.
    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (input, weight, grad_output);
        Err(unsupported_op(self.id(), "causal_conv1d_silu_backward"))
    }

    /// Segment-isolated [`Self::causal_conv1d_silu_forward`] over packed sequences
    /// `[1, T, C]` with cumulative segment offsets `cu_seqlens` (`[0, T_0, ..., T]`):
    /// taps before a segment's start read zero instead of the previous segment.
    /// [`crate::shapes::causal_conv1d_silu_packed_forward_dims`] validates the shapes and offsets.
    fn causal_conv1d_silu_packed_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, cu_seqlens);
        Err(unsupported_op(
            self.id(),
            "causal_conv1d_silu_packed_forward",
        ))
    }

    /// `(grad_input, grad_weight)` of [`Self::causal_conv1d_silu_packed_forward`]
    /// for `grad_output` shaped like `input`, isolating gradients at segment boundaries.
    fn causal_conv1d_silu_packed_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (input, weight, cu_seqlens, grad_output);
        Err(unsupported_op(
            self.id(),
            "causal_conv1d_silu_packed_backward",
        ))
    }

    /// Gated RMSNorm (`Qwen3_5RMSNormGated`), elementwise in the gate:
    ///
    /// ```text
    /// out = x / sqrt(mean(x^2) + eps) * weight * silu(gate)
    /// ```
    ///
    /// over the last axis of `input`; `gate` is shaped like `input` and
    /// `weight` is `[dim]` (a plain scale, not `1 + w`). A head is a row.
    /// [`crate::shapes::gated_rms_norm_forward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, gate, weight, eps);
        Err(unsupported_op(self.id(), "gated_rms_norm_forward"))
    }

    /// Gradients of [`Self::gated_rms_norm_forward`] for `grad_output`
    /// shaped like `input`.
    fn gated_rms_norm_backward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        let _ = (input, gate, weight, grad_output, eps);
        Err(unsupported_op(self.id(), "gated_rms_norm_backward"))
    }

    /// Partial half-split RoPE: the leading `R` values of each head rotate
    /// as [`Self::rope_half_split_forward`] rotates a whole head (pairs `p`,
    /// `p + R / 2`), and the other `D - R` pass through unchanged. `x` is
    /// `[B, T, H, D]`; `cos` and `sin` are `[T, R]` with `R` even and at
    /// most `D`. Qwen3.5 rotates 64 of 256.
    ///
    /// Qwen3.5's multimodal RoPE assigns each frequency to a time, height
    /// or width position stream; on text-only input every stream is the
    /// token position, so it collapses to this op with the tables
    /// [`crate::mrope_text_tables`] builds.
    /// [`crate::shapes::rope_partial_forward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (x, cos, sin);
        Err(unsupported_op(self.id(), "rope_partial_forward"))
    }

    /// Gradient of [`Self::rope_partial_forward`]: the rotation by `-angle`
    /// on the leading `R` values, the rest passed through.
    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (grad_output, cos, sin);
        Err(unsupported_op(self.id(), "rope_partial_backward"))
    }

    /// The gated delta rule's log decay (transformers
    /// `Qwen3_5GatedDeltaNet`):
    ///
    /// ```text
    /// g[..., h] = -exp(a_log[h]) * softplus(a[..., h] + dt_bias[h])
    /// ```
    ///
    /// with torch's `softplus` at its defaults (linear above 20). `a` is
    /// `[..., H]` (`in_proj_a`'s output), `a_log` and `dt_bias` `[H]`; the
    /// output, the `g` of [`GdnInputs`], is shaped like `a`.
    /// [`crate::shapes::gdn_log_decay_forward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (a, a_log, dt_bias);
        Err(unsupported_op(self.id(), "gdn_log_decay_forward"))
    }

    /// Gradients of [`Self::gdn_log_decay_forward`] for `grad_output` shaped
    /// like `a`: `da = grad * -exp(a_log) * softplus'(a + dt_bias)`, `ddt_bias`
    /// the sum of `da` over rows, and `da_log` the sum of `grad * g`.
    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        let _ = (a, a_log, dt_bias, grad_output);
        Err(unsupported_op(self.id(), "gdn_log_decay_backward"))
    }

    /// 2D convolution over `NCHW` images: `input` `[N, C, H, W]`, `weight`
    /// `[O, C / groups, kh, kw]` (PyTorch's layout) and an optional `bias`
    /// `[O]`, giving `[N, O, Ho, Wo]`. A group is an im2col matrix times
    /// the group's weight, so patch embedding, 1x1 and strided 3x3
    /// convolutions are one GEMM per image; `groups == C` is the depthwise
    /// convolution. Each output sums its taps in `(channel, kh, kw)` order
    /// and adds the bias last.
    /// [`crate::spatial::conv2d_forward_dims`] validates the shapes. The default
    /// refuses with [`OjasError::Unsupported`].
    fn conv2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias, params);
        Err(unsupported_op(self.id(), "conv2d_forward"))
    }

    /// Transposed 2D convolution (`torch.nn.ConvTranspose2d`, one group):
    /// `input` `[N, C, H, W]`, `weight` `[C, O, kh, kw]`, an optional `bias`
    /// `[O]`, giving `[N, O, Ho, Wo]`. Each input pixel scatters a
    /// weighted `kh x kw` patch; an output pixel sums its contributions in
    /// ascending `(kh, kw)` order, then adds the bias.
    /// [`crate::spatial::conv_transpose2d_forward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn conv_transpose2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias, params);
        Err(unsupported_op(self.id(), "conv_transpose2d_forward"))
    }

    /// `torch.nn.functional.max_pool2d` without padding or dilation over
    /// `[N, C, H, W]`. [`crate::spatial::max_pool2d_forward_dims`] validates the
    /// shapes. The default refuses with [`OjasError::Unsupported`].
    fn max_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let _ = (input, kernel, stride);
        Err(unsupported_op(self.id(), "max_pool2d_forward"))
    }

    /// The gradients of [`Self::conv2d_forward`] for `grad_output` shaped
    /// like its output, from the forward's operands. `bias` is read only to
    /// check it as the forward does, and the bias gradient is `Some` exactly
    /// when it is given. Every sum has a fixed order (no scatter), so the
    /// bits do not depend on the thread count.
    /// [`crate::spatial::conv2d_backward_dims`] validates the shapes. The default
    /// refuses with [`OjasError::Unsupported`].
    fn conv2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let _ = (input, weight, bias, grad_output, params);
        Err(unsupported_op(self.id(), "conv2d_backward"))
    }

    /// The gradients of [`Self::conv_transpose2d_forward`], as
    /// [`Self::conv2d_backward`] gives them for the convolution.
    /// [`crate::spatial::conv_transpose2d_backward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn conv_transpose2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let _ = (input, weight, bias, grad_output, params);
        Err(unsupported_op(self.id(), "conv_transpose2d_backward"))
    }

    /// The input gradient of [`Self::max_pool2d_forward`]: each window's
    /// `grad_output` goes to the first input of the window, in `(kh, kw)`
    /// order, that holds its maximum (`torch`'s choice on a tie). An input
    /// sums the windows that chose it in ascending output order.
    /// [`crate::spatial::max_pool2d_backward_dims`] validates the shapes. The
    /// default refuses with [`OjasError::Unsupported`].
    fn max_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, kernel, stride);
        Err(unsupported_op(self.id(), "max_pool2d_backward"))
    }

    /// `torch.nn.functional.avg_pool2d` without padding or dilation over
    /// `[N, C, H, W]`: each output is the mean of its `kh * kw` window, floor
    /// mode, a window never leaving the input. Global average pooling is
    /// `kernel = stride = [H, W]`. On the CPU each output is one `f64` sum,
    /// ascending in `(kh, kw)`, divided by the window size in `f64` and
    /// rounded once. A non-finite value anywhere in `input`, a pixel no
    /// window covers included, is [`OjasError::NonFinite`].
    /// [`crate::spatial::avg_pool2d_forward_dims`] validates the shapes. The default
    /// refuses with [`OjasError::Unsupported`].
    fn avg_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let _ = (input, kernel, stride);
        Err(unsupported_op(self.id(), "avg_pool2d_forward"))
    }

    /// The input gradient of [`Self::avg_pool2d_forward`]: each input sums
    /// `grad_output / (kh * kw)` of the windows that cover it (a gather in
    /// ascending output order, no scatter, so the result is deterministic);
    /// an input no window covers gets 0. `input` is read for its shape
    /// only, as in [`Self::interpolate_bilinear_backward`]: its values are
    /// not scanned. [`crate::spatial::avg_pool2d_backward_dims`] validates the
    /// shapes. The default refuses with [`OjasError::Unsupported`].
    fn avg_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, kernel, stride);
        Err(unsupported_op(self.id(), "avg_pool2d_backward"))
    }

    /// BatchNorm2d over the channel axis of `input` `[N, C, H, W]`, torch's
    /// `nn.BatchNorm2d`, as a function with no hidden state: `weight`,
    /// `bias`, `running_mean` and `running_var` are each `[C]`.
    ///
    /// In training mode (`training`) channel `c` is normalised with the
    /// biased batch statistics over its `N * H * W` values,
    /// `y = (x - mean) * invstd * weight[c] + bias[c]` with `invstd = 1 /
    /// sqrt(var + eps)`, and the updated running statistics come back in
    /// [`BatchNormOut::running`]: `rm' = (1 - momentum) * rm + momentum *
    /// mean` and `rv' = (1 - momentum) * rv + momentum * var * n / (n - 1)`.
    /// `N * H * W == 1` is refused ([`OjasError::Shape`]), as torch refuses
    /// it. In eval mode the running statistics are the statistics, nothing
    /// updates and `running` is `None`. `eps` must be finite and above 0,
    /// `momentum` in `[0, 1]`. A NaN or infinity in any operand, or a
    /// statistic that overflows `f32`, is [`OjasError::NonFinite`].
    ///
    /// On the CPU the statistics are `f64` two-pass sums in ascending
    /// `(n, h, w)` order, rounded once to the saved `f32` values; the
    /// normalisation reads those saved values. A backend with another
    /// summation order agrees to the `f32` rounding of its sums, not bit
    /// for bit. [`crate::shapes::batch_norm_forward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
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
    ) -> Result<BatchNormOut, OjasError> {
        let _ = (
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        );
        Err(unsupported_op(self.id(), "batch_norm_forward"))
    }

    /// The gradients of [`Self::batch_norm_forward`] for `grad_output` shaped
    /// like `input`, from the forward's `saved_mean` and `saved_invstd` (the
    /// bias is not an operand: its gradient does not read it). With `xhat =
    /// (x - saved_mean) * saved_invstd`, `dbias[c] = sum(g)` and
    /// `dweight[c] = sum(g * xhat)` over the channel's `N * H * W` values.
    /// In training mode the statistics depend on `x`, so `dx = weight *
    /// invstd * (g - dbias / n - xhat * dweight / n)`; in eval mode they are
    /// constants and `dx = g * weight * invstd`. The sums are `f64` in
    /// ascending `(n, h, w)` order on the CPU, rounded once.
    /// [`crate::shapes::batch_norm_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<AffineGrad, OjasError> {
        let _ = (
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        );
        Err(unsupported_op(self.id(), "batch_norm_backward"))
    }

    /// `torch.nn.functional.interpolate(mode="bilinear")` of `[N, C, H, W]`
    /// to `out_size = [out_h, out_w]`, without antialiasing. With
    /// `align_corners` false, source coordinate `(dst + 0.5) * in / out -
    /// 0.5` clamped at 0; with it true, `dst * (in - 1) / (out - 1)`.
    /// [`crate::spatial::interpolate_bilinear_forward_dims`] validates the shapes.
    /// The default refuses with [`OjasError::Unsupported`].
    fn interpolate_bilinear_forward(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, out_size, align_corners);
        Err(unsupported_op(self.id(), "interpolate_bilinear_forward"))
    }

    /// The input gradient of [`Self::interpolate_bilinear_forward`] for
    /// `grad_output` `[N, C, out_h, out_w]` (the forward's output shape, which
    /// is where `out_size` comes from) and the forward's `align_corners`. The
    /// result is shaped like `input`, which is read for its shape only (as the
    /// convolution backwards read their bias). Each input pixel gathers, in
    /// ascending output `(oh, ow)` order, the taps of the output pixels that
    /// read it, weighted as the forward's coordinate tables weight them; there
    /// is no scatter, so the bits do not depend on the thread count.
    /// [`crate::spatial::interpolate_bilinear_backward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn interpolate_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output, align_corners);
        Err(unsupported_op(self.id(), "interpolate_bilinear_backward"))
    }

    /// RoPE that rotates adjacent pairs `(x[2i], x[2i + 1])`, the complex
    /// multiplication of SAM2 and SAM3's `apply_rotary_enc`, with no norm:
    ///
    /// ```text
    /// out[2i]     = x[2i] * cos[t, i] - x[2i + 1] * sin[t, i]
    /// out[2i + 1] = x[2i] * sin[t, i] + x[2i + 1] * cos[t, i]
    /// ```
    ///
    /// `x` is `[B, T, H, D]` with `D` even and the tables `[T, D / 2]`.
    /// [`crate::spatial::axial_rope_2d_tables`] builds the 2D axial tables; any
    /// position scheme works. [`crate::spatial::rope_interleaved_forward_dims`]
    /// validates the shapes. The default refuses with
    /// [`OjasError::Unsupported`].
    fn rope_interleaved_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (x, cos, sin);
        Err(unsupported_op(self.id(), "rope_interleaved_forward"))
    }

    /// Gradient of [`Self::rope_interleaved_forward`]: the rotation by
    /// `-angle`.
    fn rope_interleaved_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (grad_output, cos, sin);
        Err(unsupported_op(self.id(), "rope_interleaved_backward"))
    }

    /// `LayerNorm(x) * weight + bias` over the last axis of `input`
    /// (`[..., dim]`, `weight` and `bias` `[dim]`): torch's
    /// `F.layer_norm`. Each row is centred on its mean, divided by
    /// `sqrt(var + eps)` with the biased variance (divisor `dim`), then
    /// scaled and shifted. The mean and variance are two-pass `f64` sums
    /// that ascend from index 0 (the deviations are taken from the `f64`
    /// mean), so a row whose mean is far from zero keeps its accuracy and the
    /// value does not depend on the thread count; a `var + eps` that is not
    /// finite and positive is [`OjasError::NonFinite`].
    /// [`crate::shapes::layer_norm_forward_dims`] validates. The default refuses with
    /// [`OjasError::Unsupported`].
    fn layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias, eps);
        Err(unsupported_op(self.id(), "layer_norm_forward"))
    }

    /// The gradients of [`Self::layer_norm_forward`] for `grad_output`
    /// shaped like `input`, from the forward's operands (`bias` is read only
    /// to check it as the forward does). With `xhat = (x - mean) * rstd`
    /// from the forward's own `f64` row statistics, `dx = rstd * (g * w -
    /// mean(g * w) - xhat * mean(g * w * xhat))` per row, `dw = sum(g *
    /// xhat)` and `db = sum(g)` over the rows. Every sum is `f64`, ascends
    /// from index 0 (rows ascend for `dw` and `db`) and is rounded once, so
    /// the bits do not depend on the thread count; a `var + eps` that is
    /// not finite and positive is [`OjasError::NonFinite`], as in the
    /// forward. [`crate::shapes::layer_norm_backward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let _ = (input, weight, bias, grad_output, eps);
        Err(unsupported_op(self.id(), "layer_norm_backward"))
    }

    /// LayerNorm across the channel axis of an image-shaped tensor:
    /// `input` `[batch, channels, *spatial]` (`[N, C, H, W]`), `weight` and
    /// `bias` `[channels]`. Every position `(n, *spatial)` is normalized
    /// over its `channels` values as [`Self::layer_norm_forward`] does, then
    /// `weight[c]` and `bias[c]` scale and shift channel `c`. This is
    /// SAM's `LayerNorm2d`, and it equals permuting to channels-last,
    /// `layer_norm_forward`, and permuting back, without the two copies.
    /// [`crate::shapes::channel_layer_norm_forward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn channel_layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias, eps);
        Err(unsupported_op(self.id(), "channel_layer_norm_forward"))
    }

    /// The gradients of [`Self::channel_layer_norm_forward`], as
    /// [`Self::layer_norm_backward`] gives them for each position's
    /// channels: `dw[c]` and `db[c]` sum over the batch and every spatial
    /// position, ascending. [`crate::shapes::channel_layer_norm_backward_dims`]
    /// validates. The default refuses with [`OjasError::Unsupported`].
    fn channel_layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let _ = (input, weight, bias, grad_output, eps);
        Err(unsupported_op(self.id(), "channel_layer_norm_backward"))
    }

    /// GroupNorm over `input` `[N, C, H, W]`, torch's `nn.GroupNorm`: the `C`
    /// channels split into `groups` runs of `C / groups`, and each run of
    /// every image is normalized over its channels and all `H * W`
    /// positions with the biased variance, `(x - mean) / sqrt(var + eps)`,
    /// then channel `c` is scaled and shifted by `weight[c]` and `bias[c]`
    /// (both `[C]`). `groups == C` is instance norm and `groups == 1`
    /// normalizes the whole image. `eps` must be finite and above 0.
    /// [`crate::shapes::group_norm_forward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn group_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias, groups, eps);
        Err(unsupported_op(self.id(), "group_norm_forward"))
    }

    /// The gradients of [`Self::group_norm_forward`] for `grad_output`
    /// shaped like `input`, from the forward's operands (`bias` is read only
    /// to check it as the forward does). Each `(image, group)` row is
    /// handled as [`Self::layer_norm_backward`] handles a row: `xhat = (x -
    /// mean) * rstd` from the forward's own `f64` statistics over the
    /// group's `C / groups * H * W` values, `dx = rstd * (g * w - mean(g * w)
    /// - xhat * mean(g * w * xhat))` with `w` the channel's weight. `dw\[c\]`
    /// and `db\[c\]` sum `g * xhat` and `g` over the positions of channel `c`
    /// and then the images, ascending. Every sum is `f64` in a fixed
    /// ascending order and rounded once, so the bits do not depend on the
    /// thread count. `groups` and `eps` are the forward's.
    /// [`crate::shapes::group_norm_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn group_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let _ = (input, weight, bias, grad_output, groups, eps);
        Err(unsupported_op(self.id(), "group_norm_backward"))
    }

    /// `y = x @ W^T + b` for `x` `[..., in]`, `W` `[out, in]` and an `F32`
    /// `bias` `[out]`: [`Self::linear_forward`] and then one `f32` add of the
    /// bias, so the product is the `linear_forward` bits and the bias adds
    /// one rounding. `x` and `W` follow `linear_forward`'s `F32` or `Bf16`
    /// rules. [`crate::shapes::linear_bias_forward_dims`] validates. The default
    /// refuses with [`OjasError::Unsupported`].
    fn linear_bias_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, weight, bias);
        Err(unsupported_op(self.id(), "linear_bias_forward"))
    }

    /// The gradients of [`Self::linear_bias_forward`] for `grad_output`
    /// shaped like its output: `input` and `weight` gradients as
    /// [`Self::linear_backward`] gives them (same bits), and the bias
    /// gradient `db[o] = sum(grad_output[r, o])`, an `f64` sum over the
    /// rows from row 0, rounded once. `bias` is read only to check it as
    /// the forward does. `input` and `weight` follow `linear_backward`'s
    /// `F32` or `Bf16` rules; the gradients are `F32`.
    /// [`crate::shapes::linear_bias_backward_dims`] validates. The default refuses
    /// with [`OjasError::Unsupported`].
    fn linear_bias_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        let _ = (input, weight, bias, grad_output);
        Err(unsupported_op(self.id(), "linear_bias_backward"))
    }

    /// Scalar mean cross-entropy. Targets are `U32`.
    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError>;

    /// Gradient w.r.t. logits. The denominator is the valid-row count. An
    /// all-ignored batch returns [`OjasError::NonFinite`] and does not write.
    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError>;

    /// Mean cross-entropy of `input @ weight^T` without materializing the
    /// `[N, V]` logits, plus the gradients `grads` asks for: each of
    /// [`LinearCe`]'s gradients is present exactly when its flag is set, and
    /// one that is not asked for is neither computed nor charged (a frozen
    /// tied head takes no `[V, d]` gradient).
    ///
    /// `input` is `[N, d]` `F32`, `weight` is `[V, d]` `F32` or `Bf16` (the
    /// tied embedding, a bf16-operand slot of [`BackendCore::bf16_operands`]),
    /// `targets` is `[N]` `U32`. A `Bf16` weight is widened exactly one
    /// vocabulary chunk at a time (`chunk.cols * d` values, charged as
    /// scratch), never as a whole-table `f32` copy, and every gradient is
    /// `F32`. Values equal
    /// [`crate::BackendModule::linear_forward`] → [`crate::BackendModule::cross_entropy_mean_forward`],
    /// and the gradients equal [`crate::BackendModule::cross_entropy_mean_backward`] →
    /// [`crate::BackendModule::linear_backward`] at seed 1, within the backend's
    /// [`Numerics`]. The valid-row count is global, not per chunk; an
    /// all-ignored batch is [`OjasError::NonFinite`]. Logit scratch must stay
    /// within `chunk.rows * chunk.cols` elements: an implementation that
    /// allocates `N * V` logits does not meet this contract. Validate with
    /// [`linear_ce_dims`](crate::shapes::linear_ce_dims).
    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        let _ = (input, weight, targets, ignore_index, chunk, grads);
        Err(unsupported_op(self.id(), "linear_cross_entropy_mean"))
    }

    /// Causal attention of `Tq` new queries against the `kv_len` positions
    /// written to a KV cache, for decode and for prefill onto a non-empty
    /// cache.
    ///
    /// `q` is `[B, Tq, H, D]`; `k_cache` and `v_cache` are `[B, Tcap, Hkv, D]`,
    /// time-major like `ojas-infer`'s host cache, and a ring: position `j`
    /// is slot `j % Tcap` (as [`crate::BackendModule::kv_cache_write`] puts it), so a
    /// cache never written past `Tcap` is a plain prefix. Query `i` sits at
    /// position `p = kv_len - Tq + i` and attends to positions `0..=p`, or
    /// with a `window` to `p + 1 - window..=p` (as
    /// [`crate::BackendModule::causal_sdpa_forward`]'s window), visited oldest first.
    /// Head `h` reads KV head `h / (H / Hkv)` (grouped-query attention).
    /// Scale is [`sdpa_scale`]`(D)`. Returns `[B, Tq, H, D]`. With `kv_len
    /// == Tq` and `H == Hkv` this equals [`crate::BackendModule::causal_sdpa_forward`]
    /// with the same window after the layout permute. Validate with
    /// [`cached_attention_dims`](crate::shapes::cached_attention_dims), which refuses a
    /// read the ring no longer holds; [`KvDims::visible`](crate::shapes::KvDims::visible)
    /// gives each query's positions.
    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let _ = (q, k_cache, v_cache, kv_len, window);
        Err(unsupported_op(self.id(), "cached_attention_forward"))
    }

    /// Masked causal attention against a KV cache for prefix-cached branched
    /// scoring and tree evaluation.
    ///
    /// Matches [`Self::cached_attention_forward`] with an optional 4D
    /// `DType::Bool` `mask` of shape `[Bm, Hm, Tqm, kv_len]` (`Bm in {1, B}`,
    /// `Hm in {1, H}`, `Tqm in {1, Tq}`). Non-zero bytes allow attention and
    /// `0` bytes hide keys, intersected with the causal/window visibility set
    /// [`KvDims::visible`](crate::shapes::KvDims::visible). A query row whose visible
    /// key set is empty outputs `0.0`. Validate with
    /// [`cached_attention_masked_dims`](crate::shapes::cached_attention_masked_dims).
    fn cached_attention_masked_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, OjasError> {
        let _ = (q, k_cache, v_cache, kv_len, window, mask);
        Err(unsupported_op(self.id(), "cached_attention_masked_forward"))
    }

    /// [`crate::BackendModule::cached_attention_forward`] with an optional 4D
    /// additive float bias mask `[Bb, Hb, Tqb, kv_len]` broadcasting to
    /// `[B, H, Tq, kv_len]` for prefix-cached branched scoring.
    ///
    /// When `allow_neg_inf_bias` is `true`, `-inf` entries in `bias` mask out
    /// the corresponding cache positions (and rows whose visible keys are all
    /// masked emit `0.0`), while `NaN` and `+inf` still fail closed with
    /// [`OjasError::NonFinite`]. When `bias` is `None`, matches
    /// [`crate::BackendModule::cached_attention_forward`]. Validate with
    /// [`cached_attention_with_bias_dims`](crate::shapes::cached_attention_with_bias_dims).
    #[allow(clippy::too_many_arguments)]
    fn cached_attention_forward_with_bias(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        bias: Option<&Tensor>,
        allow_neg_inf_bias: bool,
    ) -> Result<Tensor, OjasError> {
        let _ = (
            q,
            k_cache,
            v_cache,
            kv_len,
            window,
            bias,
            allow_neg_inf_bias,
        );
        Err(unsupported_op(
            self.id(),
            "cached_attention_forward_with_bias",
        ))
    }

    /// Write `src` (`[B, Tn, Hkv, D]`) into `cache` (`[B, Tcap, Hkv, D]`) at
    /// time positions `at..at + Tn`: position `j` goes to slot `j % Tcap`,
    /// so `Tn <= Tcap` and the cache is a ring.
    ///
    /// `cache` must be uniquely owned. On any error the cache is unchanged.
    /// Validate with [`kv_cache_write_dims`](crate::shapes::kv_cache_write_dims).
    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        let _ = (cache, src, at);
        Err(unsupported_op(self.id(), "kv_cache_write"))
    }

    /// Write `src` (`F32 [N, Hkv, D]`) into a paged KV `cache_pool`
    /// (`[num_blocks, block_size, Hkv, page_dtype.last_dim(D)]`) at physical slots
    /// `slot_mapping` (`U32 [N]`).
    ///
    /// Supports [`KvPageDType::F32`](crate::KvPageDType::F32),
    /// [`KvPageDType::Bf16`](crate::KvPageDType::Bf16), and
    /// [`KvPageDType::Q8`](crate::KvPageDType::Q8).
    /// Validate with [`paged_kv_write_dims`](crate::shapes::paged_kv_write_dims).
    fn paged_kv_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
        block_size: usize,
        page_dtype: crate::KvPageDType,
    ) -> Result<(), OjasError> {
        let _ = (cache_pool, src, slot_mapping, block_size, page_dtype);
        Err(unsupported_op(self.id(), "paged_kv_write"))
    }

    /// Paged causal attention of `q` (`F32 [B, Tq, H, D]`) against shared physical KV pools
    /// `k_pool` and `v_pool` indexed by `block_tables` (`U32 [B, max_blocks_per_seq]`) and
    /// per-sequence lengths `seq_lens` (`U32 [B]`).
    ///
    /// Validate with [`paged_kv_attention_dims`](crate::shapes::paged_kv_attention_dims).
    #[allow(clippy::too_many_arguments)]
    fn paged_kv_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        seq_lens: &Tensor,
        block_size: usize,
        page_dtype: crate::KvPageDType,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let _ = (
            q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            block_size,
            page_dtype,
            window,
        );
        Err(unsupported_op(self.id(), "paged_kv_attention_forward"))
    }

    /// Dequantise an MLX affine-quantised weight to a new bf16 `[rows, cols]` tensor.
    ///
    /// `packed` is `U32 [rows, groups * words_per_group]`, `scales` and `biases` are
    /// `Bf16 [rows, groups]`, `cols = groups * spec.group_size()`; the caller supplies `spec`
    /// (width and group size), because a q4/g128 triple has the same words-to-groups ratio as a
    /// q8/g64 one and cannot be told apart from its shapes. Code `i` of a word sits at bits
    /// `[bits * i, bits * (i + 1))`. Each value is `bf16(fma(f32 scale, f32 code, f32 bias))`: one
    /// rounding, the fused multiply-add, subnormal scales, biases and results flushed to zero, as
    /// `mx.dequantize(..., stream=mx.gpu)` does. Elementwise, so no thread count changes a bit.
    ///
    /// Refusals: [`OjasError::Dtype`] for operands that are not `U32`/`Bf16`/`Bf16`;
    /// [`OjasError::Shape`] for a rank other than 2, a zero extent, rows that disagree, differing
    /// `scales` and `biases`, or a packed width that is not `groups * words_per_group` (naming the
    /// bits it implies); [`OjasError::OutOfRange`] for a size that overflows `usize`;
    /// [`OjasError::NonFinite`] when any result is not a finite bf16, which includes a NaN or
    /// infinite scale or bias and a finite pair whose affine map overflows. The output is charged
    /// to the budget before it is written, and a refusal leaves nothing charged. All validated by
    /// [`dequant_affine_bf16_dims`](crate::shapes::dequant_affine_bf16_dims). No gradient: codes are
    /// integers.
    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        let _ = (packed, scales, biases, spec);
        Err(unsupported_op(self.id(), "dequant_affine_bf16"))
    }

    /// Dequantise an OCP FP8 E4M3FN block-scaled weight `[rows, cols]` (`Fp8E4m3` + `Bf16` scales)
    /// to a new `Bf16 [rows, cols]` tensor. Validated by [`crate::shapes::dequant_fp8_bf16_dims`].
    fn dequant_fp8_bf16(
        &self,
        data: &Tensor,
        scales: &Tensor,
        spec: crate::Fp8Spec,
    ) -> Result<Tensor, OjasError> {
        let _ = (data, scales, spec);
        Err(unsupported_op(self.id(), "dequant_fp8_bf16"))
    }

    /// Write `src` (`[N, Hkv, D]`) into a paged KV cache pool (`[num_blocks, block_size, Hkv, D]`)
    /// at the flat physical slots given by `slot_mapping` (`[N]` `U32`, where slot `s` maps to
    /// block `s / block_size`, offset `s % block_size`). `cache_pool` must be uniquely owned.
    ///
    /// If `slot_mapping` contains duplicate slot indices, writes follow deterministic
    /// last-writer-wins order: the highest token index `t` targeting a given slot wins across
    /// the entire `[Hkv, D]` row with no torn writes. Any slot index `>= num_blocks * block_size`
    /// fails with [`OjasError::OutOfRange`] before any pool write occurs.
    ///
    /// Validated by [`crate::shapes::paged_kv_cache_write_dims`].
    fn paged_kv_cache_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        let _ = (cache_pool, src, slot_mapping);
        Err(unsupported_op(self.id(), "paged_kv_cache_write"))
    }

    /// Copy whole physical blocks inside a paged KV cache pool (`[num_blocks, block_size, Hkv, D]`)
    /// according to `block_mapping` (`[num_pairs, 2]` `U32`, where each row is
    /// `[src_block, dst_block]`). `cache_pool` must be uniquely owned, all destination blocks must
    /// be distinct, and no destination block may appear as a source block.
    /// Validated by [`crate::shapes::paged_kv_copy_blocks_dims`].
    fn paged_kv_copy_blocks(
        &self,
        cache_pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        let _ = (cache_pool, block_mapping);
        Err(unsupported_op(self.id(), "paged_kv_copy_blocks"))
    }

    /// Causal paged attention over ragged query batches `q` (`[total_q, H, D]`, `F32`) reading
    /// physical KV block pools `k_pool`, `v_pool` (`[num_blocks, block_size, Hkv, D]`,
    /// `F32 | Bf16 | Fp8E4m3`) indexed by `block_tables` (`[num_seqs, max_blocks_per_seq]`),
    /// `context_lens` (`[num_seqs]`), and `query_offsets` (`[num_seqs + 1]`).
    /// Returns `F32 [total_q, H, D]`. Validated by [`crate::shapes::paged_attention_dims`].
    #[allow(clippy::too_many_arguments)]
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
        let _ = (
            q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        );
        Err(unsupported_op(self.id(), "paged_attention_forward"))
    }

    /// Fused quantised linear forward: `y = input @ dequant(packed, scales, biases)^T`.
    ///
    /// Validated at the boundary by [`linear_q_forward_dims`](crate::shapes::linear_q_forward_dims).
    /// The default composes [`Self::dequant_affine_bf16`] and [`Self::linear_forward`]; a GPU
    /// backend may override it to dequantise tiles on the fly without materialising a full
    /// `[out, in]` weight buffer.
    fn linear_q_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        crate::shapes::linear_q_forward_dims(input, packed, scales, biases, spec)?;
        let w = self.dequant_affine_bf16(packed, scales, biases, spec)?;
        self.linear_forward(input, &w)
    }

    /// Fused quantised linear backward-input: `dx = grad_output @ dequant(packed, scales, biases)`.
    ///
    /// Validated at the boundary by
    /// [`linear_q_backward_input_dims`](crate::shapes::linear_q_backward_input_dims). The default composes
    /// [`Self::dequant_affine_bf16`] and [`Self::linear_backward_input`]; a GPU backend may
    /// override it to dequantise tiles on the fly without materialising a full `[out, in]` weight
    /// buffer. No weight gradient is computed because quantised codes are integers.
    fn linear_q_backward_input(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        crate::shapes::linear_q_backward_input_dims(
            input,
            packed,
            scales,
            biases,
            spec,
            grad_output,
        )?;
        let w = self.dequant_affine_bf16(packed, scales, biases, spec)?;
        self.linear_backward_input(input, &w, grad_output)
    }

    /// Fused unified quantized linear forward: `y = input @ dequant(packed, scales, biases)^T`
    /// across any [`QuantScheme`](crate::QuantScheme) (`Affine`, `GgufQ4K`, `GgufQ6K`,
    /// `Int8PerChannel`) without materializing a full dense weight matrix.
    ///
    /// Validate with [`linear_quant_forward_dims`](crate::shapes::linear_quant_forward_dims).
    #[allow(clippy::too_many_arguments)]
    fn linear_quant_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: Option<&Tensor>,
        biases: Option<&Tensor>,
        scheme: crate::QuantScheme,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, packed, scales, biases, scheme, rows, cols);
        Err(unsupported_op(self.id(), "linear_quant_forward"))
    }

    /// Scalar `[1]` mean squared error `mean((pred - target)^2)`.
    /// [`crate::shapes::mse_loss_forward_dims`] validates.
    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (pred, target);
        Err(unsupported_op(self.id(), "mse_loss_forward"))
    }

    /// Gradient of MSE loss w.r.t. `pred`: `2 * (pred - target) / N`.
    /// [`crate::shapes::mse_loss_backward_dims`] validates.
    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (pred, target);
        Err(unsupported_op(self.id(), "mse_loss_backward"))
    }

    /// Scalar `[1]` mean absolute error `mean(|pred - target|)`.
    /// [`crate::shapes::l1_loss_forward_dims`] validates.
    fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (pred, target);
        Err(unsupported_op(self.id(), "l1_loss_forward"))
    }

    /// Gradient of L1 loss w.r.t. `pred`: `sign(pred - target) / N`.
    /// [`crate::shapes::l1_loss_backward_dims`] validates.
    fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (pred, target);
        Err(unsupported_op(self.id(), "l1_loss_backward"))
    }

    /// Scalar `[1]` Huber loss with threshold `delta > 0`:
    /// `0.5 * d^2` if `|d| <= delta` else `delta * (|d| - 0.5 * delta)`.
    /// [`crate::shapes::huber_loss_forward_dims`] validates.
    fn huber_loss_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (pred, target, delta);
        Err(unsupported_op(self.id(), "huber_loss_forward"))
    }

    /// Gradient of Huber loss w.r.t. `pred`.
    /// [`crate::shapes::huber_loss_backward_dims`] validates.
    fn huber_loss_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        let _ = (pred, target, delta);
        Err(unsupported_op(self.id(), "huber_loss_backward"))
    }

    /// General and batched matrix multiplication `a @ b` with numpy-broadcasted
    /// leading batch dims. [`crate::shapes::matmul_forward_dims`] validates.
    fn matmul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (a, b);
        Err(unsupported_op(self.id(), "matmul_forward"))
    }

    /// Gradients `(grad_a, grad_b)` of [`Self::matmul_forward`].
    /// [`crate::shapes::matmul_backward_dims`] validates.
    fn matmul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let _ = (a, b, grad_output);
        Err(unsupported_op(self.id(), "matmul_backward"))
    }

    /// Scalar `[1]` binary cross-entropy `-mean(target * ln(pred) + (1 - target) * ln(1 - pred))`.
    /// Delegates to [`Self::bce_loss_with_opts_forward`] with unweighted
    /// [`crate::LossReduction::Mean`].
    /// Refuses out-of-domain inputs with [`OjasError::OutOfRange`] or [`OjasError::NonFinite`].
    /// [`crate::shapes::bce_loss_forward_dims`] validates.
    fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.bce_loss_with_opts_forward(pred, target, BceOpts::default())
            .map_err(|e| match e {
                OjasError::Unsupported {
                    op: "bce_loss_with_opts_forward",
                    ..
                } => unsupported_op(self.id(), "bce_loss_forward"),
                other => other,
            })
    }

    /// Gradient of [`Self::bce_loss_forward`] w.r.t. `pred`: `(pred - target) / (pred * (1 - pred) * N)`.
    /// Delegates to [`Self::bce_loss_with_opts_backward`] with unweighted
    /// [`crate::LossReduction::Mean`].
    /// [`crate::shapes::bce_loss_backward_dims`] validates.
    fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.bce_loss_with_opts_backward(pred, target, None, BceOpts::default())
            .map_err(|e| match e {
                OjasError::Unsupported {
                    op: "bce_loss_with_opts_backward",
                    ..
                } => unsupported_op(self.id(), "bce_loss_backward"),
                other => other,
            })
    }

    /// Configurable binary cross-entropy loss supporting [`BceOpts`]
    /// (`pos_weight`, per-element `weight`, ignore `mask`, and [`crate::LossReduction`]).
    /// All-masked reductions under [`crate::LossReduction::Mean`] return [`OjasError::NonFinite`].
    /// [`crate::shapes::bce_loss_with_opts_forward_dims`] validates.
    fn bce_loss_with_opts_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let _ = (pred, target, opts);
        Err(unsupported_op(self.id(), "bce_loss_with_opts_forward"))
    }

    /// Gradient of [`Self::bce_loss_with_opts_forward`] w.r.t. `pred`.
    /// When `grad_output` is `None`, an upstream gradient of `1.0` is used.
    /// [`crate::shapes::bce_loss_with_opts_backward_dims`] validates.
    fn bce_loss_with_opts_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let _ = (pred, target, grad_output, opts);
        Err(unsupported_op(self.id(), "bce_loss_with_opts_backward"))
    }

    /// Scalar `[1]` numerically stable binary cross-entropy from logits:
    /// `mean(max(x, 0) - x * t + ln(1 + exp(-|x|)))`.
    /// Delegates to [`Self::bce_with_logits_with_opts_forward`] with unweighted
    /// [`crate::LossReduction::Mean`].
    /// [`crate::shapes::bce_with_logits_forward_dims`] validates.
    fn bce_with_logits_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.bce_with_logits_with_opts_forward(logits, target, BceOpts::default())
            .map_err(|e| match e {
                OjasError::Unsupported {
                    op: "bce_with_logits_with_opts_forward",
                    ..
                } => unsupported_op(self.id(), "bce_with_logits_forward"),
                other => other,
            })
    }

    /// Gradient of [`Self::bce_with_logits_forward`] w.r.t. `logits`: `(sigmoid(x) - t) / N`.
    /// Delegates to [`Self::bce_with_logits_with_opts_backward`] with unweighted
    /// [`crate::LossReduction::Mean`].
    /// [`crate::shapes::bce_with_logits_backward_dims`] validates.
    fn bce_with_logits_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.bce_with_logits_with_opts_backward(logits, target, None, BceOpts::default())
            .map_err(|e| match e {
                OjasError::Unsupported {
                    op: "bce_with_logits_with_opts_backward",
                    ..
                } => unsupported_op(self.id(), "bce_with_logits_backward"),
                other => other,
            })
    }

    /// Configurable numerically stable binary cross-entropy from logits supporting [`BceOpts`]
    /// (`pos_weight`, per-element `weight`, ignore `mask`, and [`crate::LossReduction`]).
    /// All-masked reductions under [`crate::LossReduction::Mean`] return [`OjasError::NonFinite`].
    /// [`crate::shapes::bce_with_logits_with_opts_forward_dims`] validates.
    fn bce_with_logits_with_opts_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let _ = (logits, target, opts);
        Err(unsupported_op(
            self.id(),
            "bce_with_logits_with_opts_forward",
        ))
    }

    /// Gradient of [`Self::bce_with_logits_with_opts_forward`] w.r.t. `logits`.
    /// When `grad_output` is `None`, an upstream gradient of `1.0` is used.
    /// [`crate::shapes::bce_with_logits_with_opts_backward_dims`] validates.
    fn bce_with_logits_with_opts_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let _ = (logits, target, grad_output, opts);
        Err(unsupported_op(
            self.id(),
            "bce_with_logits_with_opts_backward",
        ))
    }

    /// Elementwise numerically stable `log(sigmoid(x)) = min(x, 0) - ln(1 + exp(-|x|))`.
    /// [`crate::shapes::log_sigmoid_forward_dims`] validates.
    fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let _ = input;
        Err(unsupported_op(self.id(), "log_sigmoid_forward"))
    }

    /// Gradient of [`Self::log_sigmoid_forward`] w.r.t. `input`: `grad_output * sigmoid(-x)`.
    /// [`crate::shapes::log_sigmoid_backward_dims`] validates.
    fn log_sigmoid_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let _ = (input, grad_output);
        Err(unsupported_op(self.id(), "log_sigmoid_backward"))
    }

    /// Scalar `[1]` mean Kullback-Leibler divergence `mean(targets * (ln(targets) - log_probs))`.
    /// Refuses negative `targets` with [`OjasError::OutOfRange`].
    /// [`crate::shapes::kl_div_forward_dims`] validates.
    fn kl_div_forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (log_probs, targets);
        Err(unsupported_op(self.id(), "kl_div_forward"))
    }

    /// Gradient of [`Self::kl_div_forward`] w.r.t. `log_probs`: `-targets / N`.
    /// [`crate::shapes::kl_div_backward_dims`] validates.
    fn kl_div_backward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        let _ = (log_probs, targets);
        Err(unsupported_op(self.id(), "kl_div_backward"))
    }

    /// Scalar `[1]` mean negative log-likelihood over `log_probs` `[..., C]` and `U32` `targets` `[...]`.
    /// [`crate::shapes::nll_loss_forward_dims`] validates.
    fn nll_loss_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let _ = (log_probs, targets, ignore_index);
        Err(unsupported_op(self.id(), "nll_loss_forward"))
    }

    /// Gradient of [`Self::nll_loss_forward`] w.r.t. `log_probs`.
    /// [`crate::shapes::nll_loss_backward_dims`] validates.
    fn nll_loss_backward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let _ = (log_probs, targets, ignore_index);
        Err(unsupported_op(self.id(), "nll_loss_backward"))
    }
}

/// Optimizer updates and gradient-clipping/accumulation utilities.
///
/// Extends [`BackendCore`] (and [`BackendFloat`] + [`BackendModule`] so the
/// default [`Self::accumulate_grad`] and [`Self::scale_grad`] can compose
/// `residual_add_forward`, `broadcast_scalar`, and `mul_forward`).
pub trait BackendOptim: BackendCore + BackendFloat + BackendModule {
    /// In-place global-norm clip of `grads`. Returns the total norm.
    ///
    /// Scale is `min(1, max_norm / (total_norm + CLIP_GRAD_NORM_EPS))`.
    /// A non-finite norm returns [`OjasError::NonFinite`] and does not
    /// scale. `max_norm` is nanolab's `grad_clip` (default 1.0).
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError>;

    /// `acc += grad`, elementwise, same shape and dtype.
    ///
    /// On success `acc` holds the sum and is uniquely owned. A non-finite
    /// sum is [`OjasError::NonFinite`], reported as [`crate::BackendCore::sync`]
    /// describes: a backend that reports synchronously leaves `acc`
    /// unchanged; on a deferring backend, `acc` must be treated as invalid
    /// once `sync` reports the fault. Shapes are checked by
    /// [`crate::shapes::accumulate_grad_dims`] first, so a refusal names
    /// `accumulate_grad` on every backend. The default then composes
    /// [`crate::BackendFloat::residual_add_forward`]; a backend may add in place.
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        crate::shapes::accumulate_grad_dims(acc, grad)?;
        *acc = self.residual_add_forward(acc, grad)?;
        Ok(())
    }

    /// `grad *= scale`, for a gradient its caller owns: the loss seed a
    /// tape applies to a loss's unit gradient when the walk was not seeded
    /// with exactly 1 (a trainer averaging K micro-batches seeds `1 / K`).
    ///
    /// Each value is one rounding of `value * scale`. A non-finite `scale`,
    /// input or product is [`OjasError::NonFinite`], reported as
    /// [`crate::BackendCore::sync`] describes, and `grad`'s values are then
    /// unspecified: the caller discards it. A backend that overrides this
    /// writes a uniquely owned `grad` in place and replaces a shared one
    /// with a new tensor (the other handles keep the old values). The
    /// default replaces `grad` with [`crate::BackendFloat::mul_forward`] of `grad` and
    /// `scale` repeated over its shape ([`broadcast_scalar`]), built on the
    /// backend from one uploaded value, so nothing is read back.
    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        if !scale.is_finite() {
            return Err(OjasError::NonFinite { op: "scale_grad" });
        }
        let scalar = place_host(self, Tensor::from_f32(&[scale], &[1], self.budget())?)?;
        let full = broadcast_scalar(self, &scalar, grad.shape())?;
        *grad = self.mul_forward(grad, &full)?;
        Ok(())
    }

    /// One parameter. `step` is the count before this update; the body calls
    /// [`next_step`]. Gradient is already clipped. This method does not clip again.
    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError>;

    /// One AdamW parameter step with a fused gradient scale (for example the
    /// clip coefficient from `clip_grad_norm`).
    ///
    /// `grad` is never mutated. A non-finite `grad_scale` is refused with
    /// [`OjasError::NonFinite`] before any buffer is touched. When
    /// `grad_scale == 1.0`, the default delegates directly to
    /// [`Self::adamw_step`]; otherwise it scales a local clone of
    /// `grad` via [`Self::scale_grad`] and calls [`Self::adamw_step`].
    #[allow(clippy::too_many_arguments)]
    fn adamw_step_scaled(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        if !grad_scale.is_finite() {
            return Err(OjasError::NonFinite {
                op: "adamw_step_scaled",
            });
        }
        if grad_scale == 1.0 {
            return self.adamw_step(param, grad, moment1, moment2, step, config);
        }
        let mut scaled = grad.clone();
        self.scale_grad(&mut scaled, grad_scale)?;
        self.adamw_step(param, &scaled, moment1, moment2, step, config)
    }

    /// Batched multi-tensor AdamW step across `entries`, applying `grad_scale`
    /// to each gradient as it is read (without mutating `entry.grad`).
    ///
    /// `step` is the count before this update; each entry carries its own
    /// [`AdamWConfig`] (per-entry learning rate and weight decay). Validate at
    /// the boundary with [`crate::shapes::adamw_step_batch_dims`].
    ///
    /// The default implementation validates the batch and steps each entry in
    /// order via [`Self::adamw_step`], scaling gradients on-device when
    /// `grad_scale != 1.0`. Backends with a fused multi-tensor kernel override
    /// this to launch all updates in one pass.
    fn adamw_step_batch(
        &self,
        entries: &mut [AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        let lens = crate::shapes::adamw_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        if grad_scale == 1.0 {
            for e in entries.iter_mut() {
                self.adamw_step(e.param, e.grad, e.moment1, e.moment2, step, e.config)?;
            }
            return Ok(());
        }
        let weight = place_host(
            self,
            Tensor::from_f32(&[grad_scale], &[1, 1], self.budget())?,
        )?;
        for (e, n) in entries.iter_mut().zip(lens) {
            let flat = e.grad.reshape(&[n, 1])?;
            let scaled = self
                .linear_forward(&flat, &weight)?
                .reshape(e.grad.shape())?;
            self.adamw_step(e.param, &scaled, e.moment1, e.moment2, step, e.config)?;
        }
        Ok(())
    }

    /// Batched multi-tensor Adam step across `entries`, applying `grad_scale`
    /// to each gradient as it is read.
    fn adam_step_batch(
        &self,
        entries: &mut [AdamBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        let lens = crate::shapes::adam_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        if grad_scale == 1.0 {
            for e in entries.iter_mut() {
                self.adam_step(e.param, e.grad, e.moment1, e.moment2, step, e.config)?;
            }
            return Ok(());
        }
        let weight = place_host(
            self,
            Tensor::from_f32(&[grad_scale], &[1, 1], self.budget())?,
        )?;
        for (e, n) in entries.iter_mut().zip(lens) {
            let flat = e.grad.reshape(&[n, 1])?;
            let scaled = self
                .linear_forward(&flat, &weight)?
                .reshape(e.grad.shape())?;
            self.adam_step(e.param, &scaled, e.moment1, e.moment2, step, e.config)?;
        }
        Ok(())
    }

    /// Batched multi-tensor RMSprop step across `entries`, applying `grad_scale`
    /// to each gradient as it is read.
    fn rmsprop_step_batch(
        &self,
        entries: &mut [RMSpropBatchEntry<'_>],
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        let lens = crate::shapes::rmsprop_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        if grad_scale == 1.0 {
            for e in entries.iter_mut() {
                self.rmsprop_step(
                    e.param,
                    e.grad,
                    e.square_avg,
                    e.momentum_buf.as_deref_mut(),
                    e.grad_avg.as_deref_mut(),
                    e.config,
                )?;
            }
            return Ok(());
        }
        let weight = place_host(
            self,
            Tensor::from_f32(&[grad_scale], &[1, 1], self.budget())?,
        )?;
        for (e, n) in entries.iter_mut().zip(lens) {
            let flat = e.grad.reshape(&[n, 1])?;
            let scaled = self
                .linear_forward(&flat, &weight)?
                .reshape(e.grad.shape())?;
            self.rmsprop_step(
                e.param,
                &scaled,
                e.square_avg,
                e.momentum_buf.as_deref_mut(),
                e.grad_avg.as_deref_mut(),
                e.config,
            )?;
        }
        Ok(())
    }

    /// Fused Adagrad step for one parameter. The default refuses with
    /// [`OjasError::Unsupported`].
    fn adagrad_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        state_sum: &mut Tensor,
        step: u64,
        config: AdagradConfig,
    ) -> Result<(), OjasError> {
        let _ = (param, grad, state_sum, step, config);
        Err(unsupported_op(self.id(), "adagrad_step"))
    }

    /// Batched multi-tensor Adagrad step across `entries`, applying `grad_scale`
    /// to each gradient as it is read.
    fn adagrad_step_batch(
        &self,
        entries: &mut [AdagradBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        let lens = crate::shapes::adagrad_step_batch_dims(entries, grad_scale)?;
        if entries.is_empty() {
            return Ok(());
        }
        if grad_scale == 1.0 {
            for e in entries.iter_mut() {
                self.adagrad_step(e.param, e.grad, e.state_sum, step, e.config)?;
            }
            return Ok(());
        }
        let weight = place_host(
            self,
            Tensor::from_f32(&[grad_scale], &[1, 1], self.budget())?,
        )?;
        for (e, n) in entries.iter_mut().zip(lens) {
            let flat = e.grad.reshape(&[n, 1])?;
            let scaled = self
                .linear_forward(&flat, &weight)?
                .reshape(e.grad.shape())?;
            self.adagrad_step(e.param, &scaled, e.state_sum, step, e.config)?;
        }
        Ok(())
    }

    /// Fused gradient unscaling and finiteness check across `grads`: multiplies
    /// every element in place by `inv_scale` and returns `Ok(true)` if all
    /// unscaled values are finite or `Ok(false)` if any NaN/Inf was observed
    /// (without requiring host gradient readbacks).
    fn grad_scaler_unscale_check(
        &self,
        grads: &mut [Tensor],
        inv_scale: f32,
    ) -> Result<bool, OjasError> {
        let _ = (grads, inv_scale);
        Err(unsupported_op(self.id(), "grad_scaler_unscale_check"))
    }

    /// Check that every element of every gradient tensor in `grads` is finite
    /// and, when `max_abs` is `Some(limit)`, satisfies `|v| <= limit`.
    ///
    /// Executes on-device without downloading gradients to the host. Returns
    /// `Ok(())` when all elements pass, or `Err(OjasError::NonFinite { op: "check_grads_finite" })`
    /// if any element fails (or if a prior deferred device fault is pending).
    /// Validate at the boundary with [`crate::shapes::check_grads_finite_dims`].
    /// The default refuses with [`OjasError::Unsupported`].
    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        let _ = (grads, max_abs);
        Err(unsupported_op(self.id(), "check_grads_finite"))
    }

    /// One matrix. Newton-Schulz runs at `config.ns5` ([`Ns5Precision`]). A
    /// backend without a [`Ns5Precision::Bf16`] path refuses it with
    /// [`OjasError::Unsupported`] before it charges or writes anything. `step`
    /// uses [`next_step`]. Call [`require_ns5`] if a caller can pass a step
    /// count.
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError>;

    /// Single-tensor SGD step matching `torch.optim.SGD`.
    /// `step` is 0-based before this update (`step == 0` initializes `momentum_buf` to `d_p`).
    fn sgd_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum_buf: Option<&mut Tensor>,
        step: u64,
        config: SgdConfig,
    ) -> Result<(), OjasError> {
        let _ = (param, grad, momentum_buf, step, config);
        Err(unsupported_op(self.id(), "sgd_step"))
    }

    /// Single-tensor Adam step matching `torch.optim.Adam` (coupled L2 weight decay).
    /// `step` is the count before this update; the body calls [`next_step`].
    fn adam_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamConfig,
    ) -> Result<(), OjasError> {
        let _ = (param, grad, moment1, moment2, step, config);
        Err(unsupported_op(self.id(), "adam_step"))
    }

    /// Single-tensor RMSprop step matching `torch.optim.RMSprop`.
    fn rmsprop_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        square_avg: &mut Tensor,
        momentum_buf: Option<&mut Tensor>,
        grad_avg: Option<&mut Tensor>,
        config: RmspropConfig,
    ) -> Result<(), OjasError> {
        let _ = (param, grad, square_avg, momentum_buf, grad_avg, config);
        Err(unsupported_op(self.id(), "rmsprop_step"))
    }
}

/// Nanolab-default training ops.
///
/// Every method returns [`Result`]. Implementations live in `ojas-cpu`
/// and `ojas-metal`. A method that this crate cannot implement has no
/// body here.
///
/// Layout notes shared by the methods:
/// - Linear weights are `[out, in]`, no bias, `y = x @ W^T`, matching
///   `nn.Linear(..., bias=False)`.
/// - Token ids are [`crate::DType::U32`]. An id outside the vocabulary is
///   [`OjasError::OutOfRange`], not a wrapped read.
/// - `ignore_index: Option<u32>` is the unsigned form of nanolab's `-1`.
///   DType has no signed integer. The data loader maps torch's `-1` onto the
///   sentinel before the call. Mean is over valid targets. If every row is
///   ignored, forward and backward return [`OjasError::NonFinite`]. The count
///   is not floored at 1, because that turned an empty reduction into a
///   finite loss of 0.
/// - RoPE is the half-split in `mixers.apply_rope`: last axis split in half,
///   rotate `(-x2, x1)`, then `x * cos + rot * sin`. Strides and `byte_offset`
///   come from the tensor. Do not hard-code a query stride of `2 * head_dim`.
/// - Causal attention scale is [`sdpa_scale`]. Metal's causal forward calls
///   [`refuse_unsupported_metal_head_dim`] (512), and its backward, general
///   and cached attention call [`refuse_unsupported_metal_general_head_dim`]
///   (256); neither truncates.
/// - The per-head gate is `sigmoid(x @ W^T + bias)` with `W` shaped
///   `[n_head, d_model]`, then multiplied onto the attention output.
/// - Value residual is `s = sigmoid(lambda); (1 - s) * v + s * v0`.
/// - Non-finite inputs and gradients are [`OjasError::NonFinite`].
///   Clipping and Adam must not apply them.
///
/// The methods are split the way Burn splits capabilities:
/// [`BackendCore`] (residency, numerics, casts), [`BackendFloat`]
/// (elementwise ops and reductions), [`BackendInt`] (row reductions
/// to ids), [`BackendModule`] (layers), and [`BackendOptim`]
/// (gradient utilities and optimizers). This trait
/// is their aggregate, so a bound on [`Backend`] still names every op
/// and [`crate::with_backend_methods!`] still lists every one. MPS, MLX, and
/// Accelerate are non-exact GEMM choices ([`GemmProvider`]);
/// [`GemmProvider::select`] never returns them for [`Numerics::Exact`].
pub trait Backend: BackendFloat + BackendInt + BackendModule + BackendOptim {}

// `Sized` is required. A `?Sized` blanket also matches `dyn Backend`
// and conflicts with the compiler's `impl Backend for dyn Backend`.
impl<T: BackendFloat + BackendInt + BackendModule + BackendOptim> Backend for T {}

/// The one list of [`Backend`] methods. Every wrapper that must forward the
/// whole trait (`&B`, `Arc<B>`, `Gated`, the test `Probe`) is generated from
/// it, so a method a wrapper forgets cannot silently run the trait default
/// on the wrapper instead of the wrapped backend's override.
///
/// `with_backend_methods!(callback, ctx)` expands to `callback! { ctx
/// <entries> }`. Each entry is `kind fn name(&self, args..) -> ret;` where
/// `kind` is `op` (a computation, which an admission hook may gate) or `pure`
/// (an accessor or size query that is never gated).
///
/// `backend.rs`'s `the_method_list_names_every_trait_method` test reads the
/// capability traits' source and fails when a method there is missing from
/// the list, or the list names a method no trait has.
#[doc(hidden)]
#[macro_export]
macro_rules! with_backend_methods {
    ($callback:ident, $ctx:tt) => {
        $callback! { $ctx
            pure fn id(&self) -> $crate::BackendId;
            pure fn budget(&self) -> &$crate::Budget;
            pure fn numerics(&self) -> $crate::Numerics;
            pure fn capabilities(&self) -> $crate::BackendCapabilities;
            op fn upload(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn download(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn lend_host(&self, tensors: &[&$crate::Tensor], fold: Box<dyn $crate::HostFold>) -> Result<$crate::Lent, $crate::OjasError>;
            op fn scan_f32_grads(&self, tensors: &[&$crate::Tensor], norm: bool) -> Result<Vec<$crate::GradScanSummary>, $crate::OjasError>;
            op fn upload_from(&self, shape: &[usize], dtype: $crate::DType, source: Box<dyn $crate::HostSource>) -> Result<$crate::Sourced, $crate::OjasError>;
            op fn execute_ir(&self, op: &'static str, graph: &$crate::IrGraph, inputs: &[&$crate::Tensor]) -> Result<Vec<$crate::Tensor>, $crate::OjasError>;
            op fn permute(&self, input: &$crate::Tensor, dims: &[usize]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn embedding_forward(&self, table: &$crate::Tensor, token_ids: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn embedding_backward(&self, table: &$crate::Tensor, token_ids: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn linear_backward_input(&self, input: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_backward_weight(&self, input: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rms_norm_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rms_norm_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor, eps: f32) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn rope_half_split_forward(&self, x: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rope_half_split_backward(&self, grad_output: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rms_qk_norm_forward(&self, q: &$crate::Tensor, k: &$crate::Tensor, q_weight: &$crate::Tensor, k_weight: &$crate::Tensor, eps: f32) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn rms_qk_norm_backward(&self, q: &$crate::Tensor, k: &$crate::Tensor, q_weight: &$crate::Tensor, k_weight: &$crate::Tensor, grad_q: &$crate::Tensor, grad_k: &$crate::Tensor, eps: f32) -> Result<($crate::Tensor, $crate::Tensor, $crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn rms_qkv_norm_forward(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, q_weight: Option<&$crate::Tensor>, k_weight: Option<&$crate::Tensor>, eps: f32) -> Result<($crate::Tensor, $crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn causal_sdpa_forward(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, window: Option<usize>) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn causal_sdpa_backward(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, output: &$crate::Tensor, lse: &$crate::Tensor, grad_output: &$crate::Tensor, window: Option<usize>) -> Result<($crate::Tensor, $crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn causal_sdpa_backward_recompute(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, grad_output: &$crate::Tensor, window: Option<usize>) -> Result<($crate::Tensor, $crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn attention_forward(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, opts: $crate::AttentionOpts<'_>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn attention_forward_saving(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, opts: $crate::AttentionOpts<'_>) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn attention_backward(&self, q: &$crate::Tensor, k: &$crate::Tensor, v: &$crate::Tensor, output: &$crate::Tensor, lse: &$crate::Tensor, grad_output: &$crate::Tensor, opts: $crate::AttentionOpts<'_>, bias_grad: bool) -> Result<$crate::AttentionGrad, $crate::OjasError>;
            op fn per_head_sigmoid_gate_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, attn_out: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn per_head_sigmoid_gate_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, attn_out: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::PerHeadGateGrad, $crate::OjasError>;
            op fn per_head_sigmoid_gate_forward_saving(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, attn_out: &$crate::Tensor) -> Result<($crate::Tensor, Option<$crate::Tensor>), $crate::OjasError>;
            op fn per_head_sigmoid_gate_backward_saved(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, attn_out: &$crate::Tensor, grad_output: &$crate::Tensor, scales: &$crate::Tensor) -> Result<$crate::PerHeadGateGrad, $crate::OjasError>;
            op fn value_residual_blend_forward(&self, value: &$crate::Tensor, value0: &$crate::Tensor, lambda: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn value_residual_blend_backward(&self, value: &$crate::Tensor, value0: &$crate::Tensor, lambda: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::ValueResidualGrad, $crate::OjasError>;
            op fn chunked_gdn_forward(&self, inputs: $crate::GdnInputs<'_>) -> Result<$crate::GdnForward, $crate::OjasError>;
            op fn chunked_gdn_backward(&self, inputs: $crate::GdnInputs<'_>, checkpoints: &$crate::Tensor, grad_output: &$crate::Tensor, grad_final_state: Option<&$crate::Tensor>) -> Result<$crate::GdnGrad, $crate::OjasError>;
            op fn swiglu_forward(&self, gate: &$crate::Tensor, up: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn swiglu_backward(&self, gate: &$crate::Tensor, up: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn causal_conv1d_silu_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn causal_conv1d_silu_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn causal_conv1d_silu_packed_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, cu_seqlens: &[u32]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn causal_conv1d_silu_packed_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, cu_seqlens: &[u32], grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn gated_rms_norm_forward(&self, input: &$crate::Tensor, gate: &$crate::Tensor, weight: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gated_rms_norm_backward(&self, input: &$crate::Tensor, gate: &$crate::Tensor, weight: &$crate::Tensor, grad_output: &$crate::Tensor, eps: f32) -> Result<$crate::GatedRmsGrad, $crate::OjasError>;
            op fn rope_partial_forward(&self, x: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rope_partial_backward(&self, grad_output: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sigmoid_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sigmoid_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gdn_log_decay_forward(&self, a: &$crate::Tensor, a_log: &$crate::Tensor, dt_bias: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gdn_log_decay_backward(&self, a: &$crate::Tensor, a_log: &$crate::Tensor, dt_bias: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::GdnDecayGrad, $crate::OjasError>;
            op fn conv2d_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: Option<&$crate::Tensor>, params: $crate::Conv2dParams) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn conv_transpose2d_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: Option<&$crate::Tensor>, params: $crate::ConvTranspose2dParams) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn max_pool2d_forward(&self, input: &$crate::Tensor, kernel: [usize; 2], stride: [usize; 2]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn conv2d_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: Option<&$crate::Tensor>, grad_output: &$crate::Tensor, params: $crate::Conv2dParams) -> Result<$crate::ConvGrad, $crate::OjasError>;
            op fn conv_transpose2d_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: Option<&$crate::Tensor>, grad_output: &$crate::Tensor, params: $crate::ConvTranspose2dParams) -> Result<$crate::ConvGrad, $crate::OjasError>;
            op fn max_pool2d_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, kernel: [usize; 2], stride: [usize; 2]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn avg_pool2d_forward(&self, input: &$crate::Tensor, kernel: [usize; 2], stride: [usize; 2]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn avg_pool2d_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, kernel: [usize; 2], stride: [usize; 2]) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn batch_norm_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, running_mean: &$crate::Tensor, running_var: &$crate::Tensor, training: bool, momentum: f32, eps: f32) -> Result<$crate::BatchNormOut, $crate::OjasError>;
            op fn batch_norm_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, saved_mean: &$crate::Tensor, saved_invstd: &$crate::Tensor, grad_output: &$crate::Tensor, training: bool) -> Result<$crate::AffineGrad, $crate::OjasError>;
            op fn interpolate_bilinear_forward(&self, input: &$crate::Tensor, out_size: [usize; 2], align_corners: bool) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn interpolate_bilinear_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, align_corners: bool) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rope_interleaved_forward(&self, x: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn rope_interleaved_backward(&self, grad_output: &$crate::Tensor, cos: &$crate::Tensor, sin: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn silu_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn silu_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn mul_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn mul_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn residual_add_forward(&self, x: &$crate::Tensor, y: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn residual_add_backward(&self, x: &$crate::Tensor, y: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn layer_norm_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn layer_norm_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, grad_output: &$crate::Tensor, eps: f32) -> Result<$crate::AffineGrad, $crate::OjasError>;
            op fn channel_layer_norm_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn channel_layer_norm_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, grad_output: &$crate::Tensor, eps: f32) -> Result<$crate::AffineGrad, $crate::OjasError>;
            op fn group_norm_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, groups: usize, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn group_norm_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, grad_output: &$crate::Tensor, groups: usize, eps: f32) -> Result<$crate::AffineGrad, $crate::OjasError>;
            op fn gelu_erf_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gelu_erf_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gelu_tanh_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn gelu_tanh_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn relu_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn relu_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn tanh_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn tanh_backward(&self, output: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_sum(&self, input: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_sum_backward(&self, grad_output: &$crate::Tensor, in_shape: &[usize], axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_mean(&self, input: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_mean_backward(&self, grad_output: &$crate::Tensor, in_shape: &[usize], axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn concat(&self, inputs: &[&$crate::Tensor], axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn slice(&self, input: &$crate::Tensor, axis: usize, start: usize, len: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn slice_backward(&self, grad_output: &$crate::Tensor, in_shape: &[usize], axis: usize, start: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn fill(&self, shape: &[usize], dtype: $crate::DType, value: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_bias_forward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_bias_backward(&self, input: &$crate::Tensor, weight: &$crate::Tensor, bias: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::AffineGrad, $crate::OjasError>;
            op fn broadcast_add_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn broadcast_add_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn broadcast_mul_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn broadcast_mul_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn scale_forward(&self, input: &$crate::Tensor, scale: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn softmax_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn softmax_backward(&self, output: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn seq_mean_forward(&self, x: &$crate::Tensor, key_lens: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn seq_mean_backward(&self, x: &$crate::Tensor, key_lens: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn l2_normalize_forward(&self, x: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn l2_normalize_backward(&self, x: &$crate::Tensor, grad_output: &$crate::Tensor, eps: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cross_entropy_mean_forward(&self, logits: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cross_entropy_mean_backward(&self, logits: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn clip_grad_norm(&self, grads: &mut [$crate::Tensor], max_norm: f32) -> Result<f32, $crate::OjasError>;
            op fn adamw_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, moment1: &mut $crate::Tensor, moment2: &mut $crate::Tensor, step: u64, config: $crate::AdamWConfig) -> Result<(), $crate::OjasError>;
            op fn adamw_step_batch(&self, entries: &mut [$crate::AdamWBatchEntry<'_>], step: u64, grad_scale: f32) -> Result<(), $crate::OjasError>;
            op fn adam_step_batch(&self, entries: &mut [$crate::AdamBatchEntry<'_>], step: u64, grad_scale: f32) -> Result<(), $crate::OjasError>;
            op fn rmsprop_step_batch(&self, entries: &mut [$crate::RMSpropBatchEntry<'_>], grad_scale: f32) -> Result<(), $crate::OjasError>;
            op fn adagrad_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, state_sum: &mut $crate::Tensor, step: u64, config: $crate::AdagradConfig) -> Result<(), $crate::OjasError>;
            op fn adagrad_step_batch(&self, entries: &mut [$crate::AdagradBatchEntry<'_>], step: u64, grad_scale: f32) -> Result<(), $crate::OjasError>;
            op fn grad_scaler_unscale_check(&self, grads: &mut [$crate::Tensor], inv_scale: f32) -> Result<bool, $crate::OjasError>;
            op fn check_grads_finite(&self, grads: &[&$crate::Tensor], max_abs: Option<f32>) -> Result<(), $crate::OjasError>;
            op fn muon_ns5_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, momentum: &mut $crate::Tensor, config: $crate::MuonNs5Config) -> Result<(), $crate::OjasError>;
            op fn sgd_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, momentum_buf: Option<&mut $crate::Tensor>, step: u64, config: $crate::SgdConfig) -> Result<(), $crate::OjasError>;
            op fn adam_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, moment1: &mut $crate::Tensor, moment2: &mut $crate::Tensor, step: u64, config: $crate::AdamConfig) -> Result<(), $crate::OjasError>;
            op fn rmsprop_step(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, square_avg: &mut $crate::Tensor, momentum_buf: Option<&mut $crate::Tensor>, grad_avg: Option<&mut $crate::Tensor>, config: $crate::RmspropConfig) -> Result<(), $crate::OjasError>;
            pure fn optimizer_scratch_bytes(&self, kind: $crate::OptimizerKind, rows: usize, cols: usize) -> Result<Option<u64>, $crate::OjasError>;
            op fn sync(&self) -> Result<(), $crate::OjasError>;
            op fn accumulate_grad(&self, acc: &mut $crate::Tensor, grad: &$crate::Tensor) -> Result<(), $crate::OjasError>;
            op fn linear_accumulate(&self, acc: &mut $crate::Tensor, input: &$crate::Tensor, weight: &$crate::Tensor) -> Result<(), $crate::OjasError>;
            op fn scale_grad(&self, grad: &mut $crate::Tensor, scale: f32) -> Result<(), $crate::OjasError>;
            op fn adamw_step_scaled(&self, param: &mut $crate::Tensor, grad: &$crate::Tensor, moment1: &mut $crate::Tensor, moment2: &mut $crate::Tensor, step: u64, config: $crate::AdamWConfig, grad_scale: f32) -> Result<(), $crate::OjasError>;
            op fn sub_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sub_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn div_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn div_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn pow_forward(&self, input: &$crate::Tensor, exponent: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn pow_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, exponent: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sqrt_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sqrt_backward(&self, output: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn exp_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn exp_backward(&self, output: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn dropout_forward(&self, input: &$crate::Tensor, p: f32, seed: u64, stream: u64) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn dropout_backward(&self, mask: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn mse_loss_forward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn mse_loss_backward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn l1_loss_forward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn l1_loss_backward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn huber_loss_forward(&self, pred: &$crate::Tensor, target: &$crate::Tensor, delta: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn huber_loss_backward(&self, pred: &$crate::Tensor, target: &$crate::Tensor, delta: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn broadcast_sub_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn broadcast_sub_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn broadcast_div_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn broadcast_div_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn abs_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn abs_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn neg_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn neg_backward(&self, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn clamp_forward(&self, input: &$crate::Tensor, min: f32, max: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn clamp_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, min: f32, max: f32) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_max(&self, input: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_max_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_min(&self, input: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn reduce_min_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor, axis: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_softmax_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_softmax_backward(&self, output: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn softplus_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn softplus_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sequence_log_probs_forward(&self, logits: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn sequence_log_probs_backward(&self, logits: &$crate::Tensor, targets: &$crate::Tensor, grad_output: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn matmul_forward(&self, a: &$crate::Tensor, b: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn matmul_backward(&self, a: &$crate::Tensor, b: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn bce_loss_forward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_loss_backward(&self, pred: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_loss_with_opts_forward(&self, pred: &$crate::Tensor, target: &$crate::Tensor, opts: $crate::BceOpts<'_>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_loss_with_opts_backward(&self, pred: &$crate::Tensor, target: &$crate::Tensor, grad_output: Option<&$crate::Tensor>, opts: $crate::BceOpts<'_>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_with_logits_forward(&self, logits: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_with_logits_backward(&self, logits: &$crate::Tensor, target: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_with_logits_with_opts_forward(&self, logits: &$crate::Tensor, target: &$crate::Tensor, opts: $crate::BceOpts<'_>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn bce_with_logits_with_opts_backward(&self, logits: &$crate::Tensor, target: &$crate::Tensor, grad_output: Option<&$crate::Tensor>, opts: $crate::BceOpts<'_>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_sigmoid_forward(&self, input: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn log_sigmoid_backward(&self, input: &$crate::Tensor, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn kl_div_forward(&self, log_probs: &$crate::Tensor, targets: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn kl_div_backward(&self, log_probs: &$crate::Tensor, targets: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn nll_loss_forward(&self, log_probs: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn nll_loss_backward(&self, log_probs: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_cross_entropy_mean(&self, input: &$crate::Tensor, weight: &$crate::Tensor, targets: &$crate::Tensor, ignore_index: Option<u32>, chunk: $crate::CeChunk, grads: $crate::CeGrads) -> Result<$crate::LinearCe, $crate::OjasError>;
            op fn cached_attention_forward(&self, q: &$crate::Tensor, k_cache: &$crate::Tensor, v_cache: &$crate::Tensor, kv_len: usize, window: Option<usize>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cached_attention_masked_forward(&self, q: &$crate::Tensor, k_cache: &$crate::Tensor, v_cache: &$crate::Tensor, kv_len: usize, window: Option<usize>, mask: Option<&$crate::Tensor>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cached_attention_forward_with_bias(&self, q: &$crate::Tensor, k_cache: &$crate::Tensor, v_cache: &$crate::Tensor, kv_len: usize, window: Option<usize>, bias: Option<&$crate::Tensor>, allow_neg_inf_bias: bool) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn kv_cache_write(&self, cache: &mut $crate::Tensor, src: &$crate::Tensor, at: usize) -> Result<(), $crate::OjasError>;
            op fn paged_kv_write(&self, cache_pool: &mut $crate::Tensor, src: &$crate::Tensor, slot_mapping: &$crate::Tensor, block_size: usize, page_dtype: $crate::KvPageDType) -> Result<(), $crate::OjasError>;
            op fn paged_kv_attention_forward(&self, q: &$crate::Tensor, k_pool: &$crate::Tensor, v_pool: &$crate::Tensor, block_tables: &$crate::Tensor, seq_lens: &$crate::Tensor, block_size: usize, page_dtype: $crate::KvPageDType, window: Option<usize>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn dequant_affine_bf16(&self, packed: &$crate::Tensor, scales: &$crate::Tensor, biases: &$crate::Tensor, spec: $crate::AffineSpec) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn dequant_fp8_bf16(&self, data: &$crate::Tensor, scales: &$crate::Tensor, spec: $crate::Fp8Spec) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn paged_kv_cache_write(&self, cache_pool: &mut $crate::Tensor, src: &$crate::Tensor, slot_mapping: &$crate::Tensor) -> Result<(), $crate::OjasError>;
            op fn paged_kv_copy_blocks(&self, cache_pool: &mut $crate::Tensor, block_mapping: &$crate::Tensor) -> Result<(), $crate::OjasError>;
            op fn paged_attention_forward(&self, q: &$crate::Tensor, k_pool: &$crate::Tensor, v_pool: &$crate::Tensor, block_tables: &$crate::Tensor, context_lens: &$crate::Tensor, query_offsets: &$crate::Tensor, window: Option<usize>) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_q_forward(&self, input: &$crate::Tensor, packed: &$crate::Tensor, scales: &$crate::Tensor, biases: &$crate::Tensor, spec: $crate::AffineSpec) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_q_backward_input(&self, input: &$crate::Tensor, packed: &$crate::Tensor, scales: &$crate::Tensor, biases: &$crate::Tensor, spec: $crate::AffineSpec, grad_output: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn linear_quant_forward(&self, input: &$crate::Tensor, packed: &$crate::Tensor, scales: Option<&$crate::Tensor>, biases: Option<&$crate::Tensor>, scheme: $crate::QuantScheme, rows: usize, cols: usize) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn argmax_rows(&self, x: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn topk_rows(&self, x: &$crate::Tensor, k: usize) -> Result<($crate::Tensor, $crate::Tensor), $crate::OjasError>;
            op fn cast_bf16(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cast_f16(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            pure fn bf16_operands(&self) -> bool;
            pure fn native_bf16_compute(&self) -> bool;
            pure fn native_f16_compute(&self) -> bool;
            pure fn native_fp8_compute(&self) -> bool;
            op fn to_bf16(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn to_f16(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn to_f32(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cast_fp8_e4m3(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn cast_fp8_e5m2(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn to_fp8_e4m3(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn to_fp8_e5m2(&self, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn to_fp8_e4m3_scaled(&self, key: &str, tensor: &$crate::Tensor) -> Result<$crate::Tensor, $crate::OjasError>;
            op fn autocast_region(&self, mode: $crate::AutocastMode) -> Result<$crate::AutocastGuard, $crate::OjasError>;
            pure fn autocast_mode(&self) -> Result<$crate::AutocastMode, $crate::OjasError>;
            pure fn step_fp8_scaling(&self) -> Result<(), $crate::OjasError>;
        }
    };
}

/// Every name in [`with_backend_methods!`], in trait order.
#[doc(hidden)]
pub use backend_method_names::BACKEND_METHODS;

/// Every `op` method name in [`with_backend_methods!`], in trait order
/// (excluding `pure` metadata accessors).
pub use backend_method_names::BACKEND_OP_METHODS;

mod backend_method_names {
    macro_rules! names {
        ({} $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
            /// Constant `BACKEND_METHODS`.
            pub const BACKEND_METHODS: &[&str] = &[$(stringify!($name)),*];
        };
    }
    with_backend_methods!(names, {});

    // Filter out the `pure` sentinels at compile time into a compact const slice.
    const RAW_OP_NAMES: &[&str] = {
        macro_rules! collect_ops {
            ({} $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
                &[$(collect_ops!(@one $kind, $name)),*]
            };
            (@one op, $name:ident) => { stringify!($name) };
            (@one pure, $name:ident) => { "" };
        }
        with_backend_methods!(collect_ops, {})
    };
    const OP_COUNT: usize = {
        let mut n = 0;
        let mut i = 0;
        while i < RAW_OP_NAMES.len() {
            if !RAW_OP_NAMES[i].is_empty() {
                n += 1;
            }
            i += 1;
        }
        n
    };
    const OP_ARRAY: [&str; OP_COUNT] = {
        let mut out = [""; OP_COUNT];
        let mut i = 0;
        let mut j = 0;
        while i < RAW_OP_NAMES.len() {
            if !RAW_OP_NAMES[i].is_empty() {
                out[j] = RAW_OP_NAMES[i];
                j += 1;
            }
            i += 1;
        }
        out
    };
    /// Constant `BACKEND_OP_METHODS`.
    pub const BACKEND_OP_METHODS: &[&str] = &OP_ARRAY;
}

/// Emit `$then` when `$name` belongs to the capability `$group`
/// (`core`, `float`, `int`, or `module`). Forwarding wrappers pass a
/// group so each capability trait receives only its own methods.
///
/// An unknown group is a compile error:
///
/// ```compile_fail
/// ojas_core::emit_in_group!(flaot, mul_forward, fn never_emitted() {});
/// ```
///
/// A known group emits only its own methods:
///
/// ```
/// ojas_core::emit_in_group!(float, mul_forward, fn emitted() {});
/// ojas_core::emit_in_group!(module, mul_forward, fn not_emitted() {});
/// emitted();
/// ```
///
/// The mismatch arms cannot tell a method of another group from a method
/// that is in no group at all. A listed method with no row here would run
/// the trait default on every wrapper, so
/// `the_method_list_names_every_trait_method` checks that each listed
/// method has exactly one row, in the group of the trait that declares it.
#[doc(hidden)]
#[macro_export]
macro_rules! emit_in_group {
    (core, id, $($then:tt)*) => { $($then)* };
    (core, budget, $($then:tt)*) => { $($then)* };
    (core, numerics, $($then:tt)*) => { $($then)* };
    (core, capabilities, $($then:tt)*) => { $($then)* };
    (core, upload, $($then:tt)*) => { $($then)* };
    (core, download, $($then:tt)*) => { $($then)* };
    (core, lend_host, $($then:tt)*) => { $($then)* };
    (core, scan_f32_grads, $($then:tt)*) => { $($then)* };
    (core, upload_from, $($then:tt)*) => { $($then)* };
    (core, sync, $($then:tt)*) => { $($then)* };
    (core, bf16_operands, $($then:tt)*) => { $($then)* };
    (core, native_bf16_compute, $($then:tt)*) => { $($then)* };
    (core, native_f16_compute, $($then:tt)*) => { $($then)* };
    (core, native_fp8_compute, $($then:tt)*) => { $($then)* };
    (core, autocast_region, $($then:tt)*) => { $($then)* };
    (core, autocast_mode, $($then:tt)*) => { $($then)* };
    (core, step_fp8_scaling, $($then:tt)*) => { $($then)* };
    (core, to_bf16, $($then:tt)*) => { $($then)* };
    (core, to_f16, $($then:tt)*) => { $($then)* };
    (core, to_f32, $($then:tt)*) => { $($then)* };
    (core, cast_bf16, $($then:tt)*) => { $($then)* };
    (core, cast_f16, $($then:tt)*) => { $($then)* };
    (core, cast_fp8_e4m3, $($then:tt)*) => { $($then)* };
    (core, cast_fp8_e5m2, $($then:tt)*) => { $($then)* };
    (core, to_fp8_e4m3, $($then:tt)*) => { $($then)* };
    (core, to_fp8_e5m2, $($then:tt)*) => { $($then)* };
    (core, to_fp8_e4m3_scaled, $($then:tt)*) => { $($then)* };
    (core, optimizer_scratch_bytes, $($then:tt)*) => { $($then)* };
    (core, execute_ir, $($then:tt)*) => { $($then)* };
    (float, permute, $($then:tt)*) => { $($then)* };
    (float, sigmoid_forward, $($then:tt)*) => { $($then)* };
    (float, sigmoid_backward, $($then:tt)*) => { $($then)* };
    (float, silu_forward, $($then:tt)*) => { $($then)* };
    (float, silu_backward, $($then:tt)*) => { $($then)* };
    (float, mul_forward, $($then:tt)*) => { $($then)* };
    (float, mul_backward, $($then:tt)*) => { $($then)* };
    (float, residual_add_forward, $($then:tt)*) => { $($then)* };
    (float, residual_add_backward, $($then:tt)*) => { $($then)* };
    (float, gelu_erf_forward, $($then:tt)*) => { $($then)* };
    (float, gelu_erf_backward, $($then:tt)*) => { $($then)* };
    (float, gelu_tanh_forward, $($then:tt)*) => { $($then)* };
    (float, gelu_tanh_backward, $($then:tt)*) => { $($then)* };
    (float, relu_forward, $($then:tt)*) => { $($then)* };
    (float, relu_backward, $($then:tt)*) => { $($then)* };
    (float, tanh_forward, $($then:tt)*) => { $($then)* };
    (float, tanh_backward, $($then:tt)*) => { $($then)* };
    (float, reduce_sum, $($then:tt)*) => { $($then)* };
    (float, reduce_sum_backward, $($then:tt)*) => { $($then)* };
    (float, reduce_mean, $($then:tt)*) => { $($then)* };
    (float, reduce_mean_backward, $($then:tt)*) => { $($then)* };
    (float, concat, $($then:tt)*) => { $($then)* };
    (float, slice, $($then:tt)*) => { $($then)* };
    (float, slice_backward, $($then:tt)*) => { $($then)* };
    (float, fill, $($then:tt)*) => { $($then)* };
    (float, broadcast_add_forward, $($then:tt)*) => { $($then)* };
    (float, broadcast_add_backward, $($then:tt)*) => { $($then)* };
    (float, broadcast_mul_forward, $($then:tt)*) => { $($then)* };
    (float, broadcast_mul_backward, $($then:tt)*) => { $($then)* };
    (float, scale_forward, $($then:tt)*) => { $($then)* };
    (float, softmax_forward, $($then:tt)*) => { $($then)* };
    (float, softmax_backward, $($then:tt)*) => { $($then)* };
    (float, seq_mean_forward, $($then:tt)*) => { $($then)* };
    (float, seq_mean_backward, $($then:tt)*) => { $($then)* };
    (float, l2_normalize_forward, $($then:tt)*) => { $($then)* };
    (float, l2_normalize_backward, $($then:tt)*) => { $($then)* };
    (float, linear_accumulate, $($then:tt)*) => { $($then)* };
    (float, sub_forward, $($then:tt)*) => { $($then)* };
    (float, sub_backward, $($then:tt)*) => { $($then)* };
    (float, div_forward, $($then:tt)*) => { $($then)* };
    (float, div_backward, $($then:tt)*) => { $($then)* };
    (float, pow_forward, $($then:tt)*) => { $($then)* };
    (float, pow_backward, $($then:tt)*) => { $($then)* };
    (float, sqrt_forward, $($then:tt)*) => { $($then)* };
    (float, sqrt_backward, $($then:tt)*) => { $($then)* };
    (float, exp_forward, $($then:tt)*) => { $($then)* };
    (float, exp_backward, $($then:tt)*) => { $($then)* };
    (float, log_forward, $($then:tt)*) => { $($then)* };
    (float, log_backward, $($then:tt)*) => { $($then)* };
    (float, dropout_forward, $($then:tt)*) => { $($then)* };
    (float, dropout_backward, $($then:tt)*) => { $($then)* };
    (float, broadcast_sub_forward, $($then:tt)*) => { $($then)* };
    (float, broadcast_sub_backward, $($then:tt)*) => { $($then)* };
    (float, broadcast_div_forward, $($then:tt)*) => { $($then)* };
    (float, broadcast_div_backward, $($then:tt)*) => { $($then)* };
    (float, abs_forward, $($then:tt)*) => { $($then)* };
    (float, abs_backward, $($then:tt)*) => { $($then)* };
    (float, neg_forward, $($then:tt)*) => { $($then)* };
    (float, neg_backward, $($then:tt)*) => { $($then)* };
    (float, clamp_forward, $($then:tt)*) => { $($then)* };
    (float, clamp_backward, $($then:tt)*) => { $($then)* };
    (float, reduce_max, $($then:tt)*) => { $($then)* };
    (float, reduce_max_backward, $($then:tt)*) => { $($then)* };
    (float, reduce_min, $($then:tt)*) => { $($then)* };
    (float, reduce_min_backward, $($then:tt)*) => { $($then)* };
    (float, log_softmax_forward, $($then:tt)*) => { $($then)* };
    (float, log_softmax_backward, $($then:tt)*) => { $($then)* };
    (float, softplus_forward, $($then:tt)*) => { $($then)* };
    (float, softplus_backward, $($then:tt)*) => { $($then)* };
    (float, sequence_log_probs_forward, $($then:tt)*) => { $($then)* };
    (float, sequence_log_probs_backward, $($then:tt)*) => { $($then)* };
    (int, argmax_rows, $($then:tt)*) => { $($then)* };
    (int, topk_rows, $($then:tt)*) => { $($then)* };
    (module, embedding_forward, $($then:tt)*) => { $($then)* };
    (module, embedding_backward, $($then:tt)*) => { $($then)* };
    (module, linear_forward, $($then:tt)*) => { $($then)* };
    (module, linear_backward, $($then:tt)*) => { $($then)* };
    (module, linear_backward_input, $($then:tt)*) => { $($then)* };
    (module, linear_backward_weight, $($then:tt)*) => { $($then)* };
    (module, rms_norm_forward, $($then:tt)*) => { $($then)* };
    (module, rms_norm_backward, $($then:tt)*) => { $($then)* };
    (module, rope_half_split_forward, $($then:tt)*) => { $($then)* };
    (module, rope_half_split_backward, $($then:tt)*) => { $($then)* };
    (module, rms_qk_norm_forward, $($then:tt)*) => { $($then)* };
    (module, rms_qk_norm_backward, $($then:tt)*) => { $($then)* };
    (module, rms_qkv_norm_forward, $($then:tt)*) => { $($then)* };
    (module, causal_sdpa_forward, $($then:tt)*) => { $($then)* };
    (module, causal_sdpa_backward, $($then:tt)*) => { $($then)* };
    (module, causal_sdpa_backward_recompute, $($then:tt)*) => { $($then)* };
    (module, attention_forward, $($then:tt)*) => { $($then)* };
    (module, attention_forward_saving, $($then:tt)*) => { $($then)* };
    (module, attention_backward, $($then:tt)*) => { $($then)* };
    (module, per_head_sigmoid_gate_forward, $($then:tt)*) => { $($then)* };
    (module, per_head_sigmoid_gate_backward, $($then:tt)*) => { $($then)* };
    (module, per_head_sigmoid_gate_forward_saving, $($then:tt)*) => { $($then)* };
    (module, per_head_sigmoid_gate_backward_saved, $($then:tt)*) => { $($then)* };
    (module, value_residual_blend_forward, $($then:tt)*) => { $($then)* };
    (module, value_residual_blend_backward, $($then:tt)*) => { $($then)* };
    (module, chunked_gdn_forward, $($then:tt)*) => { $($then)* };
    (module, chunked_gdn_backward, $($then:tt)*) => { $($then)* };
    (module, swiglu_forward, $($then:tt)*) => { $($then)* };
    (module, swiglu_backward, $($then:tt)*) => { $($then)* };
    (module, causal_conv1d_silu_forward, $($then:tt)*) => { $($then)* };
    (module, causal_conv1d_silu_backward, $($then:tt)*) => { $($then)* };
    (module, causal_conv1d_silu_packed_forward, $($then:tt)*) => { $($then)* };
    (module, causal_conv1d_silu_packed_backward, $($then:tt)*) => { $($then)* };
    (module, gated_rms_norm_forward, $($then:tt)*) => { $($then)* };
    (module, gated_rms_norm_backward, $($then:tt)*) => { $($then)* };
    (module, rope_partial_forward, $($then:tt)*) => { $($then)* };
    (module, rope_partial_backward, $($then:tt)*) => { $($then)* };
    (module, gdn_log_decay_forward, $($then:tt)*) => { $($then)* };
    (module, gdn_log_decay_backward, $($then:tt)*) => { $($then)* };
    (module, conv2d_forward, $($then:tt)*) => { $($then)* };
    (module, conv_transpose2d_forward, $($then:tt)*) => { $($then)* };
    (module, max_pool2d_forward, $($then:tt)*) => { $($then)* };
    (module, conv2d_backward, $($then:tt)*) => { $($then)* };
    (module, conv_transpose2d_backward, $($then:tt)*) => { $($then)* };
    (module, max_pool2d_backward, $($then:tt)*) => { $($then)* };
    (module, avg_pool2d_forward, $($then:tt)*) => { $($then)* };
    (module, avg_pool2d_backward, $($then:tt)*) => { $($then)* };
    (module, batch_norm_forward, $($then:tt)*) => { $($then)* };
    (module, batch_norm_backward, $($then:tt)*) => { $($then)* };
    (module, interpolate_bilinear_forward, $($then:tt)*) => { $($then)* };
    (module, interpolate_bilinear_backward, $($then:tt)*) => { $($then)* };
    (module, rope_interleaved_forward, $($then:tt)*) => { $($then)* };
    (module, rope_interleaved_backward, $($then:tt)*) => { $($then)* };
    (module, layer_norm_forward, $($then:tt)*) => { $($then)* };
    (module, layer_norm_backward, $($then:tt)*) => { $($then)* };
    (module, channel_layer_norm_forward, $($then:tt)*) => { $($then)* };
    (module, channel_layer_norm_backward, $($then:tt)*) => { $($then)* };
    (module, group_norm_forward, $($then:tt)*) => { $($then)* };
    (module, group_norm_backward, $($then:tt)*) => { $($then)* };
    (module, linear_bias_forward, $($then:tt)*) => { $($then)* };
    (module, linear_bias_backward, $($then:tt)*) => { $($then)* };
    (module, cross_entropy_mean_forward, $($then:tt)*) => { $($then)* };
    (module, cross_entropy_mean_backward, $($then:tt)*) => { $($then)* };
    (module, linear_cross_entropy_mean, $($then:tt)*) => { $($then)* };
    (module, cached_attention_forward, $($then:tt)*) => { $($then)* };
    (module, cached_attention_masked_forward, $($then:tt)*) => { $($then)* };
    (module, cached_attention_forward_with_bias, $($then:tt)*) => { $($then)* };
    (module, kv_cache_write, $($then:tt)*) => { $($then)* };
    (module, paged_kv_write, $($then:tt)*) => { $($then)* };
    (module, paged_kv_attention_forward, $($then:tt)*) => { $($then)* };
    (module, dequant_affine_bf16, $($then:tt)*) => { $($then)* };
    (module, dequant_fp8_bf16, $($then:tt)*) => { $($then)* };
    (module, paged_kv_cache_write, $($then:tt)*) => { $($then)* };
    (module, paged_kv_copy_blocks, $($then:tt)*) => { $($then)* };
    (module, paged_attention_forward, $($then:tt)*) => { $($then)* };
    (module, linear_q_forward, $($then:tt)*) => { $($then)* };
    (module, linear_q_backward_input, $($then:tt)*) => { $($then)* };
    (module, linear_quant_forward, $($then:tt)*) => { $($then)* };
    (module, mse_loss_forward, $($then:tt)*) => { $($then)* };
    (module, mse_loss_backward, $($then:tt)*) => { $($then)* };
    (module, l1_loss_forward, $($then:tt)*) => { $($then)* };
    (module, l1_loss_backward, $($then:tt)*) => { $($then)* };
    (module, huber_loss_forward, $($then:tt)*) => { $($then)* };
    (module, huber_loss_backward, $($then:tt)*) => { $($then)* };
    (module, matmul_forward, $($then:tt)*) => { $($then)* };
    (module, matmul_backward, $($then:tt)*) => { $($then)* };
    (module, bce_loss_forward, $($then:tt)*) => { $($then)* };
    (module, bce_loss_backward, $($then:tt)*) => { $($then)* };
    (module, bce_loss_with_opts_forward, $($then:tt)*) => { $($then)* };
    (module, bce_loss_with_opts_backward, $($then:tt)*) => { $($then)* };
    (module, bce_with_logits_forward, $($then:tt)*) => { $($then)* };
    (module, bce_with_logits_backward, $($then:tt)*) => { $($then)* };
    (module, bce_with_logits_with_opts_forward, $($then:tt)*) => { $($then)* };
    (module, bce_with_logits_with_opts_backward, $($then:tt)*) => { $($then)* };
    (module, log_sigmoid_forward, $($then:tt)*) => { $($then)* };
    (module, log_sigmoid_backward, $($then:tt)*) => { $($then)* };
    (module, kl_div_forward, $($then:tt)*) => { $($then)* };
    (module, kl_div_backward, $($then:tt)*) => { $($then)* };
    (module, nll_loss_forward, $($then:tt)*) => { $($then)* };
    (module, nll_loss_backward, $($then:tt)*) => { $($then)* };
    (optim, clip_grad_norm, $($then:tt)*) => { $($then)* };
    (optim, accumulate_grad, $($then:tt)*) => { $($then)* };
    (optim, scale_grad, $($then:tt)*) => { $($then)* };
    (optim, adamw_step, $($then:tt)*) => { $($then)* };
    (optim, adamw_step_scaled, $($then:tt)*) => { $($then)* };
    (optim, adamw_step_batch, $($then:tt)*) => { $($then)* };
    (optim, adam_step_batch, $($then:tt)*) => { $($then)* };
    (optim, rmsprop_step_batch, $($then:tt)*) => { $($then)* };
    (optim, adagrad_step, $($then:tt)*) => { $($then)* };
    (optim, adagrad_step_batch, $($then:tt)*) => { $($then)* };
    (optim, grad_scaler_unscale_check, $($then:tt)*) => { $($then)* };
    (optim, check_grads_finite, $($then:tt)*) => { $($then)* };
    (optim, muon_ns5_step, $($then:tt)*) => { $($then)* };
    (optim, sgd_step, $($then:tt)*) => { $($then)* };
    (optim, adam_step, $($then:tt)*) => { $($then)* };
    (optim, rmsprop_step, $($then:tt)*) => { $($then)* };
    // A method of another group emits nothing. One arm per known group, so
    // a misspelled target group falls through to the `compile_error!` below
    // instead of silently emitting nothing for every method.
    (core, $name:ident, $($then:tt)*) => {};
    (float, $name:ident, $($then:tt)*) => {};
    (int, $name:ident, $($then:tt)*) => {};
    (module, $name:ident, $($then:tt)*) => {};
    (optim, $name:ident, $($then:tt)*) => {};
    ($group:ident, $name:ident, $($then:tt)*) => {
        compile_error!(concat!(
            "emit_in_group!: unknown capability group `",
            stringify!($group),
            "` (expected core, float, int, module, or optim)"
        ));
    };
}

/// Generates forwarding impls of every [`Backend`] method from
/// [`with_backend_methods!`]. The context is
/// `{ self_ident, inner_expr, admit, hand }` or, for one capability
/// trait, `{ self_ident, inner_expr, admit, hand, group }` with
/// `group` of `core`, `float`, `int`, or `module`:
///
/// - `inner_expr` is the backend each method forwards to (`(**self)`,
///   `self.inner`);
/// - `admit` is `none`, or the name of a `&self` method taking the op name
///   and returning `Result<(), OjasError>`; it runs before every `op`
///   method and a refusal returns before the inner backend is touched;
/// - `hand` is a macro `(name, { item.. })` that emits the generated `item`
///   or, for the methods the wrapper writes itself, nothing.
///   [`forward_backend_keep`] emits them all.
#[doc(hidden)]
#[macro_export]
macro_rules! forward_backend_methods {
    ({ $s:ident, $inner:expr, $admit:tt, $hand:ident, $group:ident }
     $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(
            $crate::forward_backend_methods!(
                @grouped $group, $s, $inner, $admit, $hand, $kind, $name, [$($arg: $ty),*], $ret
            );
        )*
    };
    (@grouped $group:ident, $s:ident, $inner:expr, $admit:tt, $hand:ident, $kind:ident,
     $name:ident, [$($arg:ident : $ty:ty),*], $ret:ty) => {
        $crate::emit_in_group!(
            $group,
            $name,
            $crate::forward_backend_methods!(
                @one $s, $inner, $admit, $hand, $kind, $name, [$($arg: $ty),*], $ret
            );
        );
    };
    ({ $s:ident, $inner:expr, $admit:tt, $hand:ident }
     $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
        $(
            $crate::forward_backend_methods!(
                @one $s, $inner, $admit, $hand, $kind, $name, [$($arg: $ty),*], $ret
            );
        )*
    };
    (@one $s:ident, $inner:expr, none, $hand:ident, $kind:ident, $name:ident,
     [$($arg:ident : $ty:ty),*], $ret:ty) => {
        $hand! { $name, {
            #[allow(clippy::too_many_arguments)]
            fn $name(&$s $(, $arg: $ty)*) -> $ret {
                $inner.$name($($arg),*)
            }
        } }
    };
    (@one $s:ident, $inner:expr, $admit:ident, $hand:ident, pure, $name:ident,
     [$($arg:ident : $ty:ty),*], $ret:ty) => {
        $hand! { $name, {
            #[allow(clippy::too_many_arguments)]
            fn $name(&$s $(, $arg: $ty)*) -> $ret {
                $inner.$name($($arg),*)
            }
        } }
    };
    (@one $s:ident, $inner:expr, $admit:ident, $hand:ident, op, $name:ident,
     [$($arg:ident : $ty:ty),*], $ret:ty) => {
        $hand! { $name, {
            #[allow(clippy::too_many_arguments)]
            fn $name(&$s $(, $arg: $ty)*) -> $ret {
                $s.$admit(stringify!($name))?;
                $inner.$name($($arg),*)
            }
        } }
    };
}

/// The `hand` argument of [`forward_backend_methods`] that keeps every
/// generated method.
#[doc(hidden)]
#[macro_export]
macro_rules! forward_backend_keep {
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

/// A shared reference to a backend is a backend, so one backend can serve a
/// `Tape` and a trainer at once.
impl<B: Backend + ?Sized> BackendCore for &B {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, core}
    );
}

impl<B: Backend + ?Sized> BackendFloat for &B {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, float}
    );
}

impl<B: Backend + ?Sized> BackendInt for &B {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, int}
    );
}

impl<B: Backend + ?Sized> BackendModule for &B {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, module}
    );
}

impl<B: Backend + ?Sized> BackendOptim for &B {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, optim}
    );
}

/// An `Arc` of a backend is a backend, for backends shared across sessions via `Arc`.
impl<B: Backend + ?Sized> BackendCore for std::sync::Arc<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, core}
    );
}

impl<B: Backend + ?Sized> BackendFloat for std::sync::Arc<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, float}
    );
}

impl<B: Backend + ?Sized> BackendInt for std::sync::Arc<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, int}
    );
}

impl<B: Backend + ?Sized> BackendModule for std::sync::Arc<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, module}
    );
}

impl<B: Backend + ?Sized> BackendOptim for std::sync::Arc<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, (**self), none, forward_backend_keep, optim}
    );
}

/// One entry in a batched [`BackendOptim::adamw_step_batch`] call: its
/// parameter, gradient, moments, and per-entry hyperparameters.
pub struct AdamWBatchEntry<'a> {
    /// Param (`param`).
    pub param: &'a mut Tensor,
    /// Grad (`grad`).
    pub grad: &'a Tensor,
    /// Moment1 (`moment1`).
    pub moment1: &'a mut Tensor,
    /// Moment2 (`moment2`).
    pub moment2: &'a mut Tensor,
    /// Config (`config`).
    pub config: AdamWConfig,
}

/// One entry in a batched [`BackendOptim::adam_step_batch`] call.
pub struct AdamBatchEntry<'a> {
    /// Parameter tensor updated in place.
    pub param: &'a mut Tensor,
    /// Gradient tensor.
    pub grad: &'a Tensor,
    /// First-moment buffer updated in place.
    pub moment1: &'a mut Tensor,
    /// Second-moment buffer updated in place.
    pub moment2: &'a mut Tensor,
    /// Adam hyperparameters for this parameter.
    pub config: AdamConfig,
}

/// One entry in a batched [`BackendOptim::rmsprop_step_batch`] call.
pub struct RMSpropBatchEntry<'a> {
    /// Parameter tensor updated in place.
    pub param: &'a mut Tensor,
    /// Gradient tensor.
    pub grad: &'a Tensor,
    /// Running average of squared gradients updated in place.
    pub square_avg: &'a mut Tensor,
    /// Optional momentum buffer updated in place when `config.momentum > 0.0`.
    pub momentum_buf: Option<&'a mut Tensor>,
    /// Optional running average of gradients updated in place when `config.centered` is true.
    pub grad_avg: Option<&'a mut Tensor>,
    /// RMSprop hyperparameters for this parameter.
    pub config: RMSpropConfig,
}

/// One entry in a batched [`BackendOptim::adagrad_step_batch`] call.
pub struct AdagradBatchEntry<'a> {
    /// Parameter tensor updated in place.
    pub param: &'a mut Tensor,
    /// Gradient tensor.
    pub grad: &'a Tensor,
    /// Running sum of squared gradients updated in place.
    pub state_sum: &'a mut Tensor,
    /// Adagrad hyperparameters for this parameter.
    pub config: AdagradConfig,
}

/// Per-entry [`BackendOptim::adamw_step_batch`] helper for backends that
/// implement [`BackendOptim::scale_grad`] and [`BackendOptim::adamw_step`].
///
/// Validates the batch with [`crate::shapes::adamw_step_batch_dims`] first, then steps
/// each entry in order, cloning and scaling each gradient handle with
/// `scale_grad` when `grad_scale != 1.0` so `entry.grad` is never mutated.
pub fn adamw_step_batch_via_scale_grad<B: Backend + ?Sized>(
    backend: &B,
    entries: &mut [AdamWBatchEntry<'_>],
    step: u64,
    grad_scale: f32,
) -> Result<(), OjasError> {
    crate::shapes::adamw_step_batch_dims(entries, grad_scale)?;
    for e in entries.iter_mut() {
        check_adamw(e.config, step)?;
    }
    if grad_scale == 1.0 {
        for e in entries.iter_mut() {
            backend.adamw_step(e.param, e.grad, e.moment1, e.moment2, step, e.config)?;
        }
    } else {
        for e in entries.iter_mut() {
            let mut scaled = e.grad.clone();
            backend.scale_grad(&mut scaled, grad_scale)?;
            backend.adamw_step(e.param, &scaled, e.moment1, e.moment2, step, e.config)?;
        }
    }
    Ok(())
}

/// Tiling of [`crate::BackendModule::linear_cross_entropy_mean`]: at most `rows` rows and
/// `cols` vocabulary columns of logits exist at once.
///
/// Both dimensions matter. At Qwen's vocabulary of 248,320, a row-only chunk
/// of 1,024 rows is 1 GB of `f32` logits; tessl bounds scratch by walking the
/// vocabulary in 8,192-column chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeChunk {
    /// Rows (`rows`).
    pub rows: usize,
    /// Cols (`cols`).
    pub cols: usize,
}

/// Which gradients [`crate::BackendModule::linear_cross_entropy_mean`] returns, one flag
/// per operand: [`LinearCe::grad_input`] for `input`, [`LinearCe::grad_weight`]
/// for `weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeGrads {
    /// Input (`input`).
    pub input: bool,
    /// Weight (`weight`).
    pub weight: bool,
}

impl CeGrads {
    /// The loss alone.
    pub const NONE: Self = Self {
        input: false,
        weight: false,
    };
    /// Both gradients.
    pub const BOTH: Self = Self {
        input: true,
        weight: true,
    };
    /// Every combination, for a sweep over the op's contract.
    pub const EACH: [Self; 4] = [
        Self::NONE,
        Self {
            input: true,
            weight: false,
        },
        Self {
            input: false,
            weight: true,
        },
        Self::BOTH,
    ];

    /// Whether any gradient is asked for.
    pub fn any(self) -> bool {
        self.input || self.weight
    }
}

/// Loss and, when requested, gradients from [`crate::BackendModule::linear_cross_entropy_mean`].
///
/// `loss` has the shape [`crate::BackendModule::cross_entropy_mean_forward`] returns.
/// `grad_input` is `[N, d]` and `grad_weight` is `[V, d]`; each is `Some`
/// exactly when its [`CeGrads`] flag was set.
#[derive(Debug)]
pub struct LinearCe {
    /// Loss (`loss`).
    pub loss: Tensor,
    /// Grad input (`grad_input`).
    pub grad_input: Option<Tensor>,
    /// Grad weight (`grad_weight`).
    pub grad_weight: Option<Tensor>,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn step_counter_refuses_wrap() {
        assert_eq!(next_step(0).unwrap(), 1);
        assert_eq!(next_step(u64::MAX - 1).unwrap(), u64::MAX);
        assert!(matches!(
            next_step(u64::MAX),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    #[test]
    fn attention_scale_defaults_to_sdpa_scale_and_takes_any_finite_override() {
        for d in [1u32, 32, 64, 256, 512] {
            assert_eq!(
                attention_scale(d, None).unwrap().to_bits(),
                sdpa_scale(d).unwrap().to_bits()
            );
        }
        assert!(attention_scale(0, None).is_err());
        // An explicit scale is returned as given, the head dim notwithstanding.
        for s in [1.0f32, 0.0, -0.5, 1e-30, f32::MAX] {
            assert_eq!(
                attention_scale(512, Some(s)).unwrap().to_bits(),
                s.to_bits()
            );
        }
        for s in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                attention_scale(64, Some(s)),
                Err(OjasError::NonFinite { .. })
            ));
        }
    }

    #[test]
    fn head_dim_edges() {
        assert!(sdpa_scale(0).is_err());
        assert_eq!(sdpa_scale(1).unwrap(), 1.0);
        assert_eq!(sdpa_scale(64).unwrap(), 0.125);
        let tiny = sdpa_scale(u32::MAX).unwrap();
        assert!(tiny.is_finite() && tiny > 0.0);
        for backend in [BackendId::Cpu, BackendId::Metal] {
            assert!(refuse_unsupported_metal_head_dim(backend, 0).is_err());
            assert!(refuse_unsupported_metal_head_dim(backend, 64).is_ok());
            assert!(refuse_unsupported_metal_head_dim(backend, 128).is_ok());
            assert!(refuse_unsupported_metal_head_dim(backend, 256).is_ok());
            assert!(refuse_unsupported_metal_head_dim(backend, 257).is_ok());
            assert!(refuse_unsupported_metal_head_dim(backend, 512).is_ok());
            assert!(refuse_unsupported_metal_general_head_dim(backend, 0).is_err());
            assert!(refuse_unsupported_metal_general_head_dim(backend, 256).is_ok());
        }
        assert!(refuse_unsupported_metal_head_dim(BackendId::Cpu, u32::MAX).is_ok());
        assert!(refuse_unsupported_metal_general_head_dim(BackendId::Cpu, u32::MAX).is_ok());
        // The forward ceiling is 512 and names it; every other path names 256.
        assert!(matches!(
            refuse_unsupported_metal_head_dim(BackendId::Metal, 513),
            Err(OjasError::UnsupportedHeadDim {
                head_dim: 513,
                limit: 512
            })
        ));
        assert!(matches!(
            refuse_unsupported_metal_general_head_dim(BackendId::Metal, 257),
            Err(OjasError::UnsupportedHeadDim {
                head_dim: 257,
                limit: 256
            })
        ));
    }

    use crate::{DType, DeviceBuffer};
    use std::any::Any;
    use std::sync::Arc;

    #[derive(Debug)]
    struct Resident(BackendId);

    impl DeviceBuffer for Resident {
        fn backend(&self) -> BackendId {
            self.0
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn read_bytes(&self, _offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            Ok(vec![0; len])
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Implements only the required methods, so every defaulted method
    /// (`upload`, `permute`, `sync`, the framework ops) is the trait default.
    struct NoUpload {
        id: BackendId,
        budget: Budget,
    }

    fn none(op: &'static str) -> OjasError {
        OjasError::Unsupported {
            op,
            detail: "test double".to_string(),
        }
    }

    impl BackendCore for NoUpload {
        fn id(&self) -> BackendId {
            self.id
        }
        fn budget(&self) -> &Budget {
            &self.budget
        }
    }

    impl BackendFloat for NoUpload {
        fn silu_forward(&self, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(none("silu_forward"))
        }
        fn silu_backward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(none("silu_backward"))
        }
        fn mul_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(none("mul_forward"))
        }
        fn mul_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("mul_backward"))
        }
        /// A host sum, so the default `accumulate_grad` can be checked end to end.
        fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
            if x.shape() != y.shape() {
                return Err(none("residual_add_forward"));
            }
            let (x_values, y_values) = (x.to_f32_vec()?, y.to_f32_vec()?);
            let sum: Vec<f32> = x_values.iter().zip(&y_values).map(|(a, b)| a + b).collect();
            Tensor::from_f32(&sum, x.shape(), &self.budget)
        }
        fn residual_add_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("residual_add_backward"))
        }
    }

    impl BackendInt for NoUpload {}

    impl BackendModule for NoUpload {
        fn embedding_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(none("embedding_forward"))
        }
        fn embedding_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(none("embedding_backward"))
        }
        /// A host product, so the default `linear_accumulate` can be checked end to end.
        fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
            let dims = crate::shapes::linear_forward_dims(x, w)?;
            let (x_values, w_values) = (x.to_f32_vec()?, w.to_f32_vec()?);
            let (k, n) = (dims.in_features, dims.out_features);
            let mut out = vec![0.0f32; dims.rows * n];
            for (r, row) in out.chunks_mut(n).enumerate() {
                for (o, value) in row.iter_mut().enumerate() {
                    *value = (0..k)
                        .map(|i| x_values[r * k + i] * w_values[o * k + i])
                        .sum();
                }
            }
            Tensor::from_f32(&out, &dims.out_shape, &self.budget)
        }
        fn linear_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("linear_backward"))
        }
        fn rms_norm_forward(&self, _: &Tensor, _: &Tensor, _: f32) -> Result<Tensor, OjasError> {
            Err(none("rms_norm_forward"))
        }
        fn rms_norm_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("rms_norm_backward"))
        }
        fn rope_half_split_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(none("rope_half_split_forward"))
        }
        fn rope_half_split_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(none("rope_half_split_backward"))
        }
        fn rms_qk_norm_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("rms_qk_norm_forward"))
        }
        fn rms_qk_norm_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
            Err(none("rms_qk_norm_backward"))
        }
        fn causal_sdpa_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(none("causal_sdpa_forward"))
        }
        fn causal_sdpa_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            Err(none("causal_sdpa_backward"))
        }
        fn per_head_sigmoid_gate_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(none("per_head_sigmoid_gate_forward"))
        }
        fn per_head_sigmoid_gate_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<PerHeadGateGrad, OjasError> {
            Err(none("per_head_sigmoid_gate_backward"))
        }
        fn value_residual_blend_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(none("value_residual_blend_forward"))
        }
        fn value_residual_blend_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<ValueResidualGrad, OjasError> {
            Err(none("value_residual_blend_backward"))
        }
        fn cross_entropy_mean_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            Err(none("cross_entropy_mean_forward"))
        }
        fn cross_entropy_mean_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            Err(none("cross_entropy_mean_backward"))
        }
    }

    impl BackendOptim for NoUpload {
        fn clip_grad_norm(&self, _: &mut [Tensor], _: f32) -> Result<f32, OjasError> {
            Err(none("clip_grad_norm"))
        }
        fn adamw_step(
            &self,
            _: &mut Tensor,
            _: &Tensor,
            _: &mut Tensor,
            _: &mut Tensor,
            _: u64,
            _: AdamWConfig,
        ) -> Result<(), OjasError> {
            Err(none("adamw_step"))
        }
        fn muon_ns5_step(
            &self,
            _: &mut Tensor,
            _: &Tensor,
            _: &mut Tensor,
            _: MuonNs5Config,
        ) -> Result<(), OjasError> {
            Err(none("muon_ns5_step"))
        }
    }

    #[test]
    fn default_upload_never_pretends_a_host_tensor_is_on_a_device() {
        let budget = Budget::new(1 << 10);
        let host = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        let on = |id: BackendId| {
            Tensor::from_device(Arc::new(Resident(id)), &[1], DType::F32, &budget).unwrap()
        };
        let wgpu = NoUpload {
            id: BackendId::Wgpu,
            budget: budget.clone(),
        };
        match wgpu.upload(&host) {
            Err(OjasError::Unsupported { op, detail }) => {
                assert_eq!(op, "Backend::upload");
                assert!(detail.contains("Wgpu"), "{detail}");
                assert!(detail.contains("does not implement upload"), "{detail}");
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(matches!(
            wgpu.upload(&on(BackendId::Metal)),
            Err(OjasError::Placement {
                expected: Some(BackendId::Wgpu),
                found: Some(BackendId::Metal),
                ..
            })
        ));
        let resident = wgpu.upload(&on(BackendId::Wgpu)).unwrap();
        assert_eq!(resident.device(), Some(BackendId::Wgpu));

        let cpu = NoUpload {
            id: BackendId::Cpu,
            budget: budget.clone(),
        };
        let live = budget.live_bytes().unwrap();
        let same = cpu.upload(&host).unwrap();
        assert_eq!(same.device(), None);
        assert_eq!(budget.live_bytes().unwrap(), live, "host on Cpu is a clone");
        assert_eq!(same.to_f32_vec().unwrap(), [1.0, 2.0]);
        assert_eq!(cpu.numerics(), Numerics::Fast);
        assert_eq!(cpu.capabilities(), BackendCapabilities::empty());
    }

    #[test]
    fn only_five_newton_schulz_steps() {
        assert!(require_ns5(5).is_ok());
        for steps in [0u32, 4, 6, u32::MAX] {
            assert!(require_ns5(steps).is_err());
        }
    }

    #[test]
    fn default_permute_refuses_instead_of_falling_back() {
        let budget = Budget::new(1 << 10);
        let host = Tensor::from_f32(&[1.0, 2.0], &[1, 2], &budget).unwrap();
        let backend = NoUpload {
            id: BackendId::Metal,
            budget: budget.clone(),
        };
        match backend.permute(&host, &[1, 0]) {
            Err(OjasError::Unsupported { op, .. }) => assert_eq!(op, "permute"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn default_attention_forward_refuses_under_its_own_name() {
        let budget = Budget::new(1 << 10);
        let t = Tensor::from_f32(&[1.0], &[1, 1, 1, 1], &budget).unwrap();
        for id in [BackendId::Wgpu, BackendId::Cuda, BackendId::Hip] {
            let backend = NoUpload {
                id,
                budget: budget.clone(),
            };
            match backend.attention_forward(&t, &t, &t, AttentionOpts::default()) {
                Err(OjasError::Unsupported { op, detail }) => {
                    assert_eq!(op, "attention_forward", "{id:?}");
                    assert!(
                        detail.contains(&format!("{id:?}"))
                            && detail.contains("does not implement attention_forward"),
                        "{detail}"
                    );
                }
                other => panic!("{id:?}: expected Unsupported, got {other:?}"),
            }
            match backend.attention_forward_saving(&t, &t, &t, AttentionOpts::default()) {
                Err(OjasError::Unsupported { op, .. }) => {
                    assert_eq!(op, "attention_forward_saving", "{id:?}");
                }
                other => panic!("{id:?}: expected Unsupported, got {other:?}"),
            }
        }
    }

    #[test]
    fn pow_u64_matches_repeated_multiplication_and_underflows() {
        // Squaring and repeated multiplication round differently, so compare
        // with a relative tolerance of 64 ulps rather than bits.
        for base in [0.0f64, 0.5, 0.9, 0.95, 0.999, 1.0] {
            let mut naive = 1.0f64;
            for exp in 0..64u64 {
                let fast = pow_u64(base, exp);
                assert!(
                    (fast - naive).abs() <= 64.0 * f64::EPSILON * naive.max(f64::MIN_POSITIVE),
                    "{base}^{exp}: {fast} vs {naive}"
                );
                naive *= base;
            }
        }
        assert_eq!(pow_u64(0.5, 3), 0.125);
        assert_eq!(pow_u64(0.999, u64::MAX), 0.0);
        assert_eq!(pow_u64(1.0, u64::MAX), 1.0);
    }

    #[test]
    fn clip_scale_refuses_nonfinite_and_negative() {
        assert_eq!(clip_scale(1.0, 0.5).unwrap(), 1.0);
        // torch's max_norm 0 zeroes the gradients; it is not "off".
        assert_eq!(clip_scale(0.0, 4.0).unwrap(), 0.0);
        let coef = clip_scale(1.0, 4.0).unwrap();
        assert!(coef < 0.25 && coef > 0.2499);
        for (max_norm, norm) in [
            (f32::NAN, 1.0),
            (1.0, f32::NAN),
            (f32::NEG_INFINITY, 1.0),
            (f32::INFINITY, f32::NAN),
            (f32::INFINITY, f32::INFINITY),
            (1.0, f32::INFINITY),
        ] {
            assert!(matches!(
                clip_scale(max_norm, norm),
                Err(OjasError::NonFinite { .. })
            ));
        }
        assert!(matches!(
            clip_scale(-1.0, 1.0),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    /// ft-9c13f472 D3b: torch's `clamp(max=1.0)` turns `max_norm = +inf`
    /// and an overflowing coefficient into 1 (no clipping) instead of an
    /// error (`clip_grad.py:164-168`).
    #[test]
    fn clip_scale_matches_torch_for_infinite_max_norm_and_overflow() {
        assert_eq!(clip_scale(f32::INFINITY, 1.0).unwrap(), 1.0);
        assert_eq!(clip_scale(f32::INFINITY, 0.0).unwrap(), 1.0);
        assert_eq!(clip_scale(f32::INFINITY, 1e30).unwrap(), 1.0);
        // `f32::MAX / (0.5 + 1e-6)` and `f32::MAX / 1e-6` overflow to +inf.
        assert_eq!(clip_scale(f32::MAX, 0.5).unwrap(), 1.0);
        assert_eq!(clip_scale(f32::MAX, 0.0).unwrap(), 1.0);
        // A finite coefficient above 1 still clamps, and one below stays.
        assert_eq!(
            clip_scale(f32::MAX, f32::MAX).unwrap().to_bits(),
            1.0f32.to_bits()
        );
        assert!(clip_scale(1.0, 4.0).unwrap() < 0.25);
    }

    #[test]
    fn clip_scale_refuses_a_negative_total_norm() {
        // `-1e-6 + CLIP_GRAD_NORM_EPS == 0` would give `+inf`, which the
        // overflow rule reads as 1; a negative norm is refused instead.
        for total in [-1.0e-6f32, -2.0, f32::MIN] {
            assert!(
                matches!(clip_scale(1.0, total), Err(OjasError::OutOfRange { .. })),
                "{total}"
            );
            assert!(
                matches!(
                    clip_scale(f32::INFINITY, total),
                    Err(OjasError::OutOfRange { .. })
                ),
                "{total}"
            );
        }
        assert_eq!(clip_scale(1.0, -0.0).unwrap(), 1.0);
    }

    #[test]
    fn check_adamw_refuses_before_any_update() {
        let ok = AdamWConfig::nanolab(1e-3, 0.1);
        let (next, bc1, bc2) = check_adamw(ok, 0).unwrap();
        assert_eq!(next, 1);
        assert_eq!(bc1, 1.0 - ok.beta1);
        assert_eq!(bc2, 1.0 - ok.beta2);
        assert!(matches!(
            check_adamw(ok, u64::MAX),
            Err(OjasError::OutOfRange { .. })
        ));
        let bad = [
            AdamWConfig { lr: f64::NAN, ..ok },
            AdamWConfig {
                eps: f64::INFINITY,
                ..ok
            },
        ];
        for config in bad {
            assert!(matches!(
                check_adamw(config, 0),
                Err(OjasError::NonFinite { .. })
            ));
        }
        let out_of_range = [
            AdamWConfig { beta1: 1.0, ..ok },
            AdamWConfig { beta2: -0.1, ..ok },
            AdamWConfig { eps: 0.0, ..ok },
            AdamWConfig { lr: -1e-3, ..ok },
            AdamWConfig {
                weight_decay: -0.1,
                ..ok
            },
        ];
        for config in out_of_range {
            assert!(
                matches!(check_adamw(config, 0), Err(OjasError::OutOfRange { .. })),
                "{config:?}"
            );
        }
    }

    /// Overrides every method, required and defaulted, with a distinct
    /// marker, so a wrapper that runs a trait default instead of forwarding
    /// is caught. `autocast.rs` reuses it for [`crate::Autocast`].
    pub(crate) struct Marker {
        pub(crate) budget: Budget,
    }

    /// A fold that keeps nothing, for calls that only check where a lend
    /// went.
    pub(crate) struct NoFold;

    impl HostFold for NoFold {
        fn fold(&mut self, _: usize, _: crate::HostSlice<'_>) -> Result<(), OjasError> {
            Ok(())
        }
    }

    /// A source that writes nothing, for calls that only check where an
    /// upload from a source went.
    pub(crate) struct NoSource;

    impl HostSource for NoSource {
        fn write(&mut self, _: &mut crate::HostSink<'_>) -> Result<(), OjasError> {
            Ok(())
        }
    }

    fn mark(op: &str) -> OjasError {
        OjasError::Backend {
            id: BackendId::Wgpu,
            detail: format!("marker:{op}"),
        }
    }

    /// One `op` method of [`Marker`]; the `pure` ones are written by hand.
    macro_rules! marker_method {
        ($name:ident, pure, [$($ty:ty),*], $ret:ty) => {};
        ($name:ident, op, [$($ty:ty),*], $ret:ty) => {
            fn $name(&self $(, _: $ty)*) -> $ret {
                Err(mark(stringify!($name)))
            }
        };
    }

    macro_rules! marker_methods {
        ({ $group:ident } $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
            $(
                crate::emit_in_group!($group, $name,
                    marker_method!($name, $kind, [$($ty),*], $ret);
                );
            )*
        };
    }

    impl BackendCore for Marker {
        fn id(&self) -> BackendId {
            BackendId::Wgpu
        }
        fn budget(&self) -> &Budget {
            &self.budget
        }
        fn numerics(&self) -> Numerics {
            Numerics::Fast
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                supported_ops: &["linear_forward"],
                exact_ops: &[],
                supported_dtypes: &[DType::F32],
                subnormals: SubnormalMode::FlushToZero,
            }
        }
        fn bf16_operands(&self) -> bool {
            true
        }
        fn native_bf16_compute(&self) -> bool {
            true
        }
        fn native_f16_compute(&self) -> bool {
            true
        }
        fn native_fp8_compute(&self) -> bool {
            true
        }
        fn optimizer_scratch_bytes(
            &self,
            _: OptimizerKind,
            _: usize,
            _: usize,
        ) -> Result<Option<u64>, OjasError> {
            Err(mark("optimizer_scratch_bytes"))
        }
        fn autocast_mode(&self) -> Result<AutocastMode, OjasError> {
            Err(mark("autocast_mode"))
        }
        fn step_fp8_scaling(&self) -> Result<(), OjasError> {
            Err(mark("step_fp8_scaling"))
        }
        with_backend_methods!(marker_methods, { core });
    }

    impl BackendFloat for Marker {
        with_backend_methods!(marker_methods, { float });
    }

    impl BackendInt for Marker {
        with_backend_methods!(marker_methods, { int });
    }

    impl BackendModule for Marker {
        with_backend_methods!(marker_methods, { module });
    }

    impl BackendOptim for Marker {
        with_backend_methods!(marker_methods, { optim });
    }

    /// Call every method through `backend` (a wrapper, dispatched
    /// statically through its own impl) and require each to reach `inner`.
    /// Returns the number of methods checked.
    fn every_call_reaches<B: Backend + ?Sized>(backend: &B, inner: &Marker) -> usize {
        every_call_reaches_except(backend, inner, &[])
    }

    /// [`every_call_reaches`], except that the methods named in `owned`
    /// are ones the wrapper answers itself by design; each must be a method
    /// the harness calls, and must not reach `inner`.
    pub(crate) fn every_call_reaches_except<B: Backend + ?Sized>(
        backend: &B,
        inner: &Marker,
        owned: &[&str],
    ) -> usize {
        let budget = &inner.budget;
        let t = Tensor::from_f32(&[1.0], &[1], budget).unwrap();
        let mut m = t.clone();
        let mut m2 = t.clone();
        let mut m3 = t.clone();
        let adamw = AdamWConfig::nanolab(1e-3, 0.0);
        let muon = MuonNs5Config::nanolab_default();
        let chunk = CeChunk { rows: 1, cols: 1 };
        let gdn = GdnInputs {
            q: &t,
            k: &t,
            v: &t,
            g: &t,
            beta: &t,
            initial_state: None,
            cu_seqlens: None,
        };
        /// The marker the call reached, or `"-"` when it did not.
        fn op<T: std::fmt::Debug>(result: Result<T, OjasError>) -> String {
            match result {
                Err(OjasError::Backend {
                    id: BackendId::Wgpu,
                    detail,
                }) if detail.starts_with("marker:") => detail["marker:".len()..].to_string(),
                _ => "-".to_string(),
            }
        }
        let reached = [
            op(backend.upload(&t)),
            op(backend.download(&t)),
            op(backend.lend_host(&[&t], Box::new(NoFold)).map(drop)),
            op(backend.scan_f32_grads(&[&t], true).map(drop)),
            op(backend
                .upload_from(&[1], DType::F32, Box::new(NoSource))
                .map(drop)),
            op(backend
                .execute_ir(
                    "execute_ir",
                    &crate::ir::ops::sqrt_forward(&t).unwrap(),
                    &[&t],
                )
                .map(drop)),
            op(backend.permute(&t, &[0])),
            op(backend.embedding_forward(&t, &t)),
            op(backend.embedding_backward(&t, &t, &t)),
            op(backend.linear_forward(&t, &t)),
            op(backend.linear_accumulate(&mut m, &t, &t)),
            op(backend.linear_backward(&t, &t, &t)),
            op(backend.linear_backward_input(&t, &t, &t)),
            op(backend.linear_backward_weight(&t, &t, &t)),
            op(backend.rms_norm_forward(&t, &t, 1e-6)),
            op(backend.rms_norm_backward(&t, &t, &t, 1e-6)),
            op(backend.rope_half_split_forward(&t, &t, &t)),
            op(backend.rope_half_split_backward(&t, &t, &t)),
            op(backend.rms_qk_norm_forward(&t, &t, &t, &t, 1e-6)),
            op(backend.rms_qk_norm_backward(&t, &t, &t, &t, &t, &t, 1e-6)),
            op(backend.rms_qkv_norm_forward(&t, &t, &t, None, None, 1e-6)),
            op(backend.causal_sdpa_forward(&t, &t, &t, None)),
            op(backend.causal_sdpa_backward(&t, &t, &t, &t, &t, &t, None)),
            op(backend.causal_sdpa_backward_recompute(&t, &t, &t, &t, None)),
            op(backend.attention_forward(&t, &t, &t, AttentionOpts::default())),
            op(backend
                .attention_forward_saving(&t, &t, &t, AttentionOpts::default())
                .map(drop)),
            op(backend
                .attention_backward(&t, &t, &t, &t, &t, &t, AttentionOpts::default(), false)
                .map(drop)),
            op(backend.per_head_sigmoid_gate_forward(&t, &t, &t, &t)),
            op(backend.per_head_sigmoid_gate_backward(&t, &t, &t, &t, &t)),
            op(backend
                .per_head_sigmoid_gate_forward_saving(&t, &t, &t, &t)
                .map(drop)),
            op(backend.per_head_sigmoid_gate_backward_saved(&t, &t, &t, &t, &t, &t)),
            op(backend.value_residual_blend_forward(&t, &t, &t)),
            op(backend.value_residual_blend_backward(&t, &t, &t, &t)),
            op(backend.chunked_gdn_forward(gdn).map(drop)),
            op(backend.chunked_gdn_backward(gdn, &t, &t, None).map(drop)),
            op(backend.swiglu_forward(&t, &t)),
            op(backend.swiglu_backward(&t, &t, &t)),
            op(backend.causal_conv1d_silu_forward(&t, &t)),
            op(backend.causal_conv1d_silu_backward(&t, &t, &t)),
            op(backend.causal_conv1d_silu_packed_forward(&t, &t, &[0, 1])),
            op(backend.causal_conv1d_silu_packed_backward(&t, &t, &[0, 1], &t)),
            op(backend.gated_rms_norm_forward(&t, &t, &t, 1e-6)),
            op(backend.gated_rms_norm_backward(&t, &t, &t, &t, 1e-6)),
            op(backend.rope_partial_forward(&t, &t, &t)),
            op(backend.rope_partial_backward(&t, &t, &t)),
            op(backend.sigmoid_forward(&t)),
            op(backend.sigmoid_backward(&t, &t)),
            op(backend.gdn_log_decay_forward(&t, &t, &t)),
            op(backend.gdn_log_decay_backward(&t, &t, &t, &t).map(drop)),
            op(backend.conv2d_forward(&t, &t, None, Conv2dParams::new())),
            op(backend.conv_transpose2d_forward(&t, &t, None, ConvTranspose2dParams::new())),
            op(backend.max_pool2d_forward(&t, [2, 2], [2, 2])),
            op(backend.avg_pool2d_forward(&t, [2, 2], [2, 2])),
            op(backend.avg_pool2d_backward(&t, &t, [2, 2], [2, 2])),
            op(backend
                .batch_norm_forward(&t, &t, &t, &t, &t, true, 0.1, 1e-5)
                .map(drop)),
            op(backend
                .batch_norm_backward(&t, &t, &t, &t, &t, true)
                .map(drop)),
            op(backend
                .conv2d_backward(&t, &t, None, &t, Conv2dParams::new())
                .map(drop)),
            op(backend
                .conv_transpose2d_backward(&t, &t, None, &t, ConvTranspose2dParams::new())
                .map(drop)),
            op(backend.max_pool2d_backward(&t, &t, [2, 2], [2, 2])),
            op(backend.interpolate_bilinear_forward(&t, [2, 2], false)),
            op(backend.interpolate_bilinear_backward(&t, &t, false)),
            op(backend.rope_interleaved_forward(&t, &t, &t)),
            op(backend.rope_interleaved_backward(&t, &t, &t)),
            op(backend.silu_forward(&t)),
            op(backend.silu_backward(&t, &t)),
            op(backend.mul_forward(&t, &t)),
            op(backend.mul_backward(&t, &t, &t)),
            op(backend.residual_add_forward(&t, &t)),
            op(backend.residual_add_backward(&t, &t, &t)),
            op(backend.layer_norm_forward(&t, &t, &t, 1e-6)),
            op(backend.layer_norm_backward(&t, &t, &t, &t, 1e-6).map(drop)),
            op(backend.channel_layer_norm_forward(&t, &t, &t, 1e-6)),
            op(backend
                .channel_layer_norm_backward(&t, &t, &t, &t, 1e-6)
                .map(drop)),
            op(backend.group_norm_forward(&t, &t, &t, 1, 1e-5)),
            op(backend
                .group_norm_backward(&t, &t, &t, &t, 1, 1e-5)
                .map(drop)),
            op(backend.gelu_erf_forward(&t)),
            op(backend.gelu_erf_backward(&t, &t)),
            op(backend.gelu_tanh_forward(&t)),
            op(backend.gelu_tanh_backward(&t, &t)),
            op(backend.relu_forward(&t)),
            op(backend.relu_backward(&t, &t)),
            op(backend.tanh_forward(&t)),
            op(backend.tanh_backward(&t, &t)),
            op(backend.reduce_sum(&t, 0)),
            op(backend.reduce_sum_backward(&t, &[1], 0)),
            op(backend.reduce_mean(&t, 0)),
            op(backend.reduce_mean_backward(&t, &[1], 0)),
            op(backend.concat(&[&t, &t], 0)),
            op(backend.slice(&t, 0, 0, 1)),
            op(backend.slice_backward(&t, &[1], 0, 0)),
            op(backend.fill(&[1], DType::F32, 0.0)),
            op(backend.linear_bias_forward(&t, &t, &t)),
            op(backend.linear_bias_backward(&t, &t, &t, &t).map(drop)),
            op(backend.broadcast_add_forward(&t, &t)),
            op(backend.broadcast_add_backward(&t, &t, &t).map(drop)),
            op(backend.broadcast_mul_forward(&t, &t)),
            op(backend.broadcast_mul_backward(&t, &t, &t).map(drop)),
            op(backend.scale_forward(&t, 0.5)),
            op(backend.softmax_forward(&t)),
            op(backend.softmax_backward(&t, &t)),
            op(backend.seq_mean_forward(&t, &t)),
            op(backend.seq_mean_backward(&t, &t, &t)),
            op(backend.l2_normalize_forward(&t, 1e-12)),
            op(backend.l2_normalize_backward(&t, &t, 1e-12)),
            op(backend.cross_entropy_mean_forward(&t, &t, None)),
            op(backend.cross_entropy_mean_backward(&t, &t, None)),
            op(backend.clip_grad_norm(std::slice::from_mut(&mut m), 1.0)),
            op(backend.adamw_step(&mut m, &t, &mut m2, &mut m3, 0, adamw)),
            op(backend.adamw_step_batch(&mut [], 0, 1.0)),
            op(backend.adam_step_batch(&mut [], 0, 1.0)),
            op(backend.rmsprop_step_batch(&mut [], 1.0)),
            op(backend.adagrad_step(&mut m, &t, &mut m2, 0, AdagradConfig::new(1e-3))),
            op(backend.adagrad_step_batch(&mut [], 0, 1.0)),
            op(backend.grad_scaler_unscale_check(std::slice::from_mut(&mut m), 1.0)),
            op(backend.check_grads_finite(&[], None)),
            op(backend.muon_ns5_step(&mut m, &t, &mut m2, muon)),
            op(backend.sgd_step(&mut m, &t, None, 0, SgdConfig::new(1e-3))),
            op(backend.adam_step(&mut m, &t, &mut m2, &mut m3, 0, AdamConfig::new(1e-3))),
            op(backend.rmsprop_step(&mut m, &t, &mut m2, None, None, RmspropConfig::new(1e-3))),
            op(backend.optimizer_scratch_bytes(OptimizerKind::MuonNs5, 1, 1)),
            op(backend.sync()),
            op(backend.accumulate_grad(&mut m, &t)),
            op(backend.scale_grad(&mut m, 0.5)),
            op(backend.adamw_step_scaled(&mut m, &t, &mut m2, &mut m3, 0, adamw, 0.5)),
            op(backend.sub_forward(&t, &t)),
            op(backend.sub_backward(&t, &t, &t)),
            op(backend.div_forward(&t, &t)),
            op(backend.div_backward(&t, &t, &t)),
            op(backend.pow_forward(&t, 2.0)),
            op(backend.pow_backward(&t, &t, 2.0)),
            op(backend.sqrt_forward(&t)),
            op(backend.sqrt_backward(&t, &t)),
            op(backend.exp_forward(&t)),
            op(backend.exp_backward(&t, &t)),
            op(backend.log_forward(&t)),
            op(backend.log_backward(&t, &t)),
            op(backend.dropout_forward(&t, 0.1, 1, 2)),
            op(backend.dropout_backward(&t, &t)),
            op(backend.mse_loss_forward(&t, &t)),
            op(backend.mse_loss_backward(&t, &t)),
            op(backend.l1_loss_forward(&t, &t)),
            op(backend.l1_loss_backward(&t, &t)),
            op(backend.huber_loss_forward(&t, &t, 1.0)),
            op(backend.huber_loss_backward(&t, &t, 1.0)),
            op(backend.broadcast_sub_forward(&t, &t)),
            op(backend.broadcast_sub_backward(&t, &t, &t)),
            op(backend.broadcast_div_forward(&t, &t)),
            op(backend.broadcast_div_backward(&t, &t, &t)),
            op(backend.abs_forward(&t)),
            op(backend.abs_backward(&t, &t)),
            op(backend.neg_forward(&t)),
            op(backend.neg_backward(&t)),
            op(backend.clamp_forward(&t, -1.0, 1.0)),
            op(backend.clamp_backward(&t, &t, -1.0, 1.0)),
            op(backend.reduce_max(&t, 0)),
            op(backend.reduce_max_backward(&t, &t, 0)),
            op(backend.reduce_min(&t, 0)),
            op(backend.reduce_min_backward(&t, &t, 0)),
            op(backend.log_softmax_forward(&t)),
            op(backend.log_softmax_backward(&t, &t)),
            op(backend.softplus_forward(&t)),
            op(backend.softplus_backward(&t, &t)),
            op(backend.sequence_log_probs_forward(&t, &t, None)),
            op(backend.sequence_log_probs_backward(&t, &t, &t, None)),
            op(backend.matmul_forward(&t, &t)),
            op(backend.matmul_backward(&t, &t, &t)),
            op(backend.bce_loss_forward(&t, &t)),
            op(backend.bce_loss_backward(&t, &t)),
            op(backend.bce_loss_with_opts_forward(&t, &t, BceOpts::default())),
            op(backend.bce_loss_with_opts_backward(&t, &t, None, BceOpts::default())),
            op(backend.bce_with_logits_forward(&t, &t)),
            op(backend.bce_with_logits_backward(&t, &t)),
            op(backend.bce_with_logits_with_opts_forward(&t, &t, BceOpts::default())),
            op(backend.bce_with_logits_with_opts_backward(&t, &t, None, BceOpts::default())),
            op(backend.log_sigmoid_forward(&t)),
            op(backend.log_sigmoid_backward(&t, &t)),
            op(backend.kl_div_forward(&t, &t)),
            op(backend.kl_div_backward(&t, &t)),
            op(backend.nll_loss_forward(&t, &t, None)),
            op(backend.nll_loss_backward(&t, &t, None)),
            op(backend.linear_cross_entropy_mean(&t, &t, &t, None, chunk, CeGrads::BOTH)),
            op(backend.cached_attention_forward(&t, &t, &t, 1, None)),
            op(backend.cached_attention_masked_forward(&t, &t, &t, 1, None, None)),
            op(backend.cached_attention_forward_with_bias(&t, &t, &t, 1, None, None, false)),
            op(backend.kv_cache_write(&mut m, &t, 0)),
            op(backend.paged_kv_write(&mut m, &t, &t, 4, crate::KvPageDType::F32)),
            op(backend.paged_kv_attention_forward(
                &t,
                &t,
                &t,
                &t,
                &t,
                4,
                crate::KvPageDType::F32,
                None,
            )),
            op(backend.dequant_affine_bf16(&t, &t, &t, crate::AffineSpec::q8())),
            op(backend.dequant_fp8_bf16(&t, &t, crate::Fp8Spec::g64())),
            op(backend.paged_kv_cache_write(&mut m, &t, &t)),
            op(backend.paged_kv_copy_blocks(&mut m, &t)),
            op(backend.paged_attention_forward(&t, &t, &t, &t, &t, &t, None)),
            op(backend.linear_q_forward(&t, &t, &t, &t, crate::AffineSpec::q8())),
            op(backend.linear_q_backward_input(&t, &t, &t, &t, crate::AffineSpec::q8(), &t)),
            op(backend.linear_quant_forward(
                &t,
                &t,
                None,
                None,
                crate::QuantScheme::GgufQ4K,
                1,
                256,
            )),
            op(backend.argmax_rows(&t)),
            op(backend.topk_rows(&t, 1)),
            op(backend.cast_bf16(&t)),
            op(backend.cast_f16(&t)),
            op(backend.to_bf16(&t)),
            op(backend.to_f16(&t)),
            op(backend.to_f32(&t)),
            op(backend.cast_fp8_e4m3(&t)),
            op(backend.cast_fp8_e5m2(&t)),
            op(backend.to_fp8_e4m3(&t)),
            op(backend.to_fp8_e5m2(&t)),
            op(backend.to_fp8_e4m3_scaled("k", &t)),
            op(backend.autocast_region(AutocastMode::Off).map(drop)),
            op(backend.autocast_mode().map(drop)),
            op(backend.step_fp8_scaling()),
        ];
        let expected = [
            "upload",
            "download",
            "lend_host",
            "scan_f32_grads",
            "upload_from",
            "execute_ir",
            "permute",
            "embedding_forward",
            "embedding_backward",
            "linear_forward",
            "linear_accumulate",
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
            "swiglu_forward",
            "swiglu_backward",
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
            "avg_pool2d_forward",
            "avg_pool2d_backward",
            "batch_norm_forward",
            "batch_norm_backward",
            "conv2d_backward",
            "conv_transpose2d_backward",
            "max_pool2d_backward",
            "interpolate_bilinear_forward",
            "interpolate_bilinear_backward",
            "rope_interleaved_forward",
            "rope_interleaved_backward",
            "silu_forward",
            "silu_backward",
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
            "seq_mean_forward",
            "seq_mean_backward",
            "l2_normalize_forward",
            "l2_normalize_backward",
            "cross_entropy_mean_forward",
            "cross_entropy_mean_backward",
            "clip_grad_norm",
            "adamw_step",
            "adamw_step_batch",
            "adam_step_batch",
            "rmsprop_step_batch",
            "adagrad_step",
            "adagrad_step_batch",
            "grad_scaler_unscale_check",
            "check_grads_finite",
            "muon_ns5_step",
            "sgd_step",
            "adam_step",
            "rmsprop_step",
            "optimizer_scratch_bytes",
            "sync",
            "accumulate_grad",
            "scale_grad",
            "adamw_step_scaled",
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
            "broadcast_sub_forward",
            "broadcast_sub_backward",
            "broadcast_div_forward",
            "broadcast_div_backward",
            "abs_forward",
            "abs_backward",
            "neg_forward",
            "neg_backward",
            "clamp_forward",
            "clamp_backward",
            "reduce_max",
            "reduce_max_backward",
            "reduce_min",
            "reduce_min_backward",
            "log_softmax_forward",
            "log_softmax_backward",
            "softplus_forward",
            "softplus_backward",
            "sequence_log_probs_forward",
            "sequence_log_probs_backward",
            "matmul_forward",
            "matmul_backward",
            "bce_loss_forward",
            "bce_loss_backward",
            "bce_loss_with_opts_forward",
            "bce_loss_with_opts_backward",
            "bce_with_logits_forward",
            "bce_with_logits_backward",
            "bce_with_logits_with_opts_forward",
            "bce_with_logits_with_opts_backward",
            "log_sigmoid_forward",
            "log_sigmoid_backward",
            "kl_div_forward",
            "kl_div_backward",
            "nll_loss_forward",
            "nll_loss_backward",
            "linear_cross_entropy_mean",
            "cached_attention_forward",
            "cached_attention_masked_forward",
            "cached_attention_forward_with_bias",
            "kv_cache_write",
            "paged_kv_write",
            "paged_kv_attention_forward",
            "dequant_affine_bf16",
            "dequant_fp8_bf16",
            "paged_kv_cache_write",
            "paged_kv_copy_blocks",
            "paged_attention_forward",
            "linear_q_forward",
            "linear_q_backward_input",
            "linear_quant_forward",
            "argmax_rows",
            "topk_rows",
            "cast_bf16",
            "cast_f16",
            "to_bf16",
            "to_f16",
            "to_f32",
            "cast_fp8_e4m3",
            "cast_fp8_e5m2",
            "to_fp8_e4m3",
            "to_fp8_e5m2",
            "to_fp8_e4m3_scaled",
            "autocast_region",
            "autocast_mode",
            "step_fp8_scaling",
        ];
        // The harness calls every method in the generated list: a method
        // added to the trait and the list but not called here fails.
        let accessors = [
            "id",
            "budget",
            "numerics",
            "capabilities",
            "bf16_operands",
            "native_bf16_compute",
            "native_f16_compute",
            "native_fp8_compute",
        ];
        let mut called: Vec<&str> = expected.iter().chain(&accessors).copied().collect();
        let mut listed: Vec<&str> = crate::BACKEND_METHODS.to_vec();
        called.sort_unstable();
        listed.sort_unstable();
        assert_eq!(called, listed, "the harness and BACKEND_METHODS disagree");
        for name in owned {
            assert!(
                expected.contains(name),
                "{name} is not a method the harness calls"
            );
        }
        for (got, want) in reached.iter().zip(expected) {
            if owned.contains(&want) {
                assert_eq!(got, "-", "{want} is owned by the wrapper but reached inner");
            } else {
                assert_eq!(got, want, "{want} did not reach the inner backend");
            }
        }
        assert_eq!(reached.len(), expected.len());
        assert_eq!(backend.id(), BackendId::Wgpu);
        assert_eq!(backend.numerics(), Numerics::Fast);
        assert_eq!(
            backend.capabilities(),
            BackendCapabilities {
                supported_ops: &["linear_forward"],
                exact_ops: &[],
                supported_dtypes: &[DType::F32],
                subnormals: SubnormalMode::FlushToZero,
            }
        );
        assert!(backend.bf16_operands(), "bf16_operands did not reach inner");
        assert!(
            backend.native_bf16_compute(),
            "native_bf16_compute did not reach inner"
        );
        assert!(
            backend.native_f16_compute(),
            "native_f16_compute did not reach inner"
        );
        assert!(
            backend.native_fp8_compute(),
            "native_fp8_compute did not reach inner"
        );
        assert!(std::ptr::eq(backend.budget(), budget));
        // The four accessors plus every op above.
        accessors.len() + reached.len()
    }

    /// The generated wrappers forward exactly the methods in
    /// `with_backend_methods!`; this reads the trait's own source so a method
    /// added to the trait but not to the list (which every wrapper then
    /// silently runs as the trait default) fails here, as does a stale name.
    #[test]
    fn the_method_list_names_every_trait_method() {
        let source = include_str!("backend.rs");
        let groups: &[(&str, &[&str])] = &[
            (
                "BackendCore",
                &[
                    "id",
                    "budget",
                    "numerics",
                    "capabilities",
                    "upload",
                    "download",
                    "lend_host",
                    "scan_f32_grads",
                    "upload_from",
                    "sync",
                    "bf16_operands",
                    "native_bf16_compute",
                    "native_f16_compute",
                    "native_fp8_compute",
                    "autocast_region",
                    "autocast_mode",
                    "step_fp8_scaling",
                    "to_bf16",
                    "to_f16",
                    "to_f32",
                    "cast_bf16",
                    "cast_f16",
                    "cast_fp8_e4m3",
                    "cast_fp8_e5m2",
                    "to_fp8_e4m3",
                    "to_fp8_e5m2",
                    "to_fp8_e4m3_scaled",
                    "optimizer_scratch_bytes",
                    "execute_ir",
                ],
            ),
            (
                "BackendFloat",
                &[
                    "permute",
                    "sigmoid_forward",
                    "sigmoid_backward",
                    "silu_forward",
                    "silu_backward",
                    "mul_forward",
                    "mul_backward",
                    "residual_add_forward",
                    "residual_add_backward",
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
                    "broadcast_add_forward",
                    "broadcast_add_backward",
                    "broadcast_mul_forward",
                    "broadcast_mul_backward",
                    "scale_forward",
                    "softmax_forward",
                    "softmax_backward",
                    "seq_mean_forward",
                    "seq_mean_backward",
                    "l2_normalize_forward",
                    "l2_normalize_backward",
                    "linear_accumulate",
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
                    "broadcast_sub_forward",
                    "broadcast_sub_backward",
                    "broadcast_div_forward",
                    "broadcast_div_backward",
                    "abs_forward",
                    "abs_backward",
                    "neg_forward",
                    "neg_backward",
                    "clamp_forward",
                    "clamp_backward",
                    "reduce_max",
                    "reduce_max_backward",
                    "reduce_min",
                    "reduce_min_backward",
                    "log_softmax_forward",
                    "log_softmax_backward",
                    "softplus_forward",
                    "softplus_backward",
                    "sequence_log_probs_forward",
                    "sequence_log_probs_backward",
                ],
            ),
            ("BackendInt", &["argmax_rows", "topk_rows"]),
            (
                "BackendModule",
                &[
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
                    "swiglu_forward",
                    "swiglu_backward",
                    "causal_conv1d_silu_forward",
                    "causal_conv1d_silu_backward",
                    "causal_conv1d_silu_packed_forward",
                    "causal_conv1d_silu_packed_backward",
                    "gated_rms_norm_forward",
                    "gated_rms_norm_backward",
                    "rope_partial_forward",
                    "rope_partial_backward",
                    "gdn_log_decay_forward",
                    "gdn_log_decay_backward",
                    "conv2d_forward",
                    "conv_transpose2d_forward",
                    "max_pool2d_forward",
                    "avg_pool2d_forward",
                    "conv2d_backward",
                    "conv_transpose2d_backward",
                    "max_pool2d_backward",
                    "avg_pool2d_backward",
                    "batch_norm_forward",
                    "batch_norm_backward",
                    "interpolate_bilinear_forward",
                    "interpolate_bilinear_backward",
                    "rope_interleaved_forward",
                    "rope_interleaved_backward",
                    "layer_norm_forward",
                    "layer_norm_backward",
                    "channel_layer_norm_forward",
                    "channel_layer_norm_backward",
                    "group_norm_forward",
                    "group_norm_backward",
                    "linear_bias_forward",
                    "linear_bias_backward",
                    "cross_entropy_mean_forward",
                    "cross_entropy_mean_backward",
                    "linear_cross_entropy_mean",
                    "cached_attention_forward",
                    "cached_attention_masked_forward",
                    "cached_attention_forward_with_bias",
                    "kv_cache_write",
                    "paged_kv_write",
                    "paged_kv_attention_forward",
                    "dequant_affine_bf16",
                    "dequant_fp8_bf16",
                    "paged_kv_cache_write",
                    "paged_kv_copy_blocks",
                    "paged_attention_forward",
                    "linear_q_forward",
                    "linear_q_backward_input",
                    "linear_quant_forward",
                    "mse_loss_forward",
                    "mse_loss_backward",
                    "l1_loss_forward",
                    "l1_loss_backward",
                    "huber_loss_forward",
                    "huber_loss_backward",
                    "matmul_forward",
                    "matmul_backward",
                    "bce_loss_forward",
                    "bce_loss_backward",
                    "bce_loss_with_opts_forward",
                    "bce_loss_with_opts_backward",
                    "bce_with_logits_forward",
                    "bce_with_logits_backward",
                    "bce_with_logits_with_opts_forward",
                    "bce_with_logits_with_opts_backward",
                    "log_sigmoid_forward",
                    "log_sigmoid_backward",
                    "kl_div_forward",
                    "kl_div_backward",
                    "nll_loss_forward",
                    "nll_loss_backward",
                ],
            ),
            (
                "BackendOptim",
                &[
                    "clip_grad_norm",
                    "accumulate_grad",
                    "scale_grad",
                    "adamw_step",
                    "adamw_step_scaled",
                    "adamw_step_batch",
                    "adam_step_batch",
                    "rmsprop_step_batch",
                    "adagrad_step",
                    "adagrad_step_batch",
                    "grad_scaler_unscale_check",
                    "check_grads_finite",
                    "muon_ns5_step",
                    "sgd_step",
                    "adam_step",
                    "rmsprop_step",
                ],
            ),
        ];
        let mut union: Vec<&str> = Vec::new();
        for (name, expect) in groups {
            let marker = format!("pub trait {name}");
            let start = source
                .find(&marker)
                .unwrap_or_else(|| panic!("missing {name}"));
            let end = start + source[start..].find("\n}\n").unwrap();
            let mut found: Vec<&str> = source[start..end]
                .lines()
                .filter_map(|line| {
                    let rest = line.strip_prefix("    fn ")?;
                    Some(&rest[..rest.find(['(', '<']).unwrap()])
                })
                .collect();
            found.sort_unstable();
            let mut want: Vec<&str> = expect.to_vec();
            want.sort_unstable();
            assert_eq!(found, want, "{name} methods drifted");
            union.extend(found);
        }
        union.sort_unstable();
        let mut listed: Vec<&str> = crate::BACKEND_METHODS.to_vec();
        listed.sort_unstable();
        assert_eq!(
            union, listed,
            "capability traits and with_backend_methods! disagree"
        );
        let mut deduped = listed.clone();
        deduped.dedup();
        assert_eq!(deduped, listed, "a method is listed twice");
        // Every listed method has exactly one `emit_in_group!` row, in the
        // group of the trait that declares it. Markers are built at runtime
        // so this test does not match itself.
        let macro_start = source
            .find(concat!("macro_rules! emit_in_", "group {"))
            .expect("emit_in_group definition");
        let macro_end = macro_start + source[macro_start..].find("\n}\n").unwrap();
        let mut rows: Vec<(&str, &str)> = source[macro_start..macro_end]
            .lines()
            .filter_map(|line| {
                let inner = line.trim().strip_prefix('(')?;
                let (group, rest) = inner.split_once(", ")?;
                let (name, tail) = rest.split_once(", ")?;
                tail.starts_with("$($then:tt)*) => { $($then)* };")
                    .then_some((group, name))
            })
            .collect();
        let mut expected_rows: Vec<(&str, &str)> = Vec::new();
        for (trait_name, methods) in groups {
            let group = match *trait_name {
                "BackendCore" => "core",
                "BackendFloat" => "float",
                "BackendInt" => "int",
                "BackendModule" => "module",
                "BackendOptim" => "optim",
                other => panic!("no emit_in_group group for {other}"),
            };
            expected_rows.extend(methods.iter().map(|m| (group, *m)));
        }
        rows.sort_unstable();
        expected_rows.sort_unstable();
        assert_eq!(
            rows, expected_rows,
            "emit_in_group! rows disagree with the capability traits: a method \
             with no row is dropped from every wrapper"
        );
        // Built at runtime so this assertion is not itself a match.
        let bare_backend = concat!("pub trait Backend ", "{");
        assert!(
            !source.contains(bare_backend),
            "Backend is the aggregate; its methods live on the capability traits"
        );
    }

    /// MPS, MLX, and Accelerate are not exact GEMM choices. `select` never
    /// returns them, and an exact request never lands on a provider whose
    /// reduction order is unspecified.
    #[test]
    fn mps_mlx_and_accelerate_are_not_selectable_as_exact() {
        for provider in [
            GemmProvider::Mps,
            GemmProvider::Mlx,
            GemmProvider::Accelerate,
            GemmProvider::Cblas,
            GemmProvider::TesslTensorOps,
            GemmProvider::PortableFast,
        ] {
            assert!(!provider.allows_exact(), "{provider:?}");
            assert_eq!(provider.numerics(), Numerics::Fast);
        }
        assert!(GemmProvider::CpuReference.allows_exact());
        assert!(GemmProvider::TesslFixedOrder.allows_exact());
        let ids = [
            BackendId::Cpu,
            BackendId::Metal,
            BackendId::Wgpu,
            BackendId::Cuda,
            BackendId::Hip,
        ];
        for id in ids {
            let exact = GemmProvider::select(Numerics::Exact, id);
            assert!(exact.allows_exact(), "{id:?} selected {exact:?}");
            assert!(!matches!(
                exact,
                GemmProvider::Mps
                    | GemmProvider::Mlx
                    | GemmProvider::Accelerate
                    | GemmProvider::Cblas
            ));
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let picked = GemmProvider::select(numerics, id);
                assert!(
                    !matches!(picked, GemmProvider::Mps | GemmProvider::Mlx),
                    "{numerics:?} {id:?} selected {picked:?}"
                );
            }
        }
        assert_eq!(
            GemmProvider::select(Numerics::Exact, BackendId::Metal),
            GemmProvider::TesslFixedOrder
        );
        assert_eq!(
            GemmProvider::select(Numerics::Exact, BackendId::Cpu),
            GemmProvider::CpuReference
        );
        #[cfg(target_os = "macos")]
        assert_eq!(
            GemmProvider::select(Numerics::Fast, BackendId::Cpu),
            GemmProvider::Accelerate
        );
        #[cfg(all(not(target_os = "macos"), feature = "cblas"))]
        assert_eq!(
            GemmProvider::select(Numerics::Fast, BackendId::Cpu),
            GemmProvider::Cblas
        );
        #[cfg(all(not(target_os = "macos"), not(feature = "cblas")))]
        assert_eq!(
            GemmProvider::select(Numerics::Fast, BackendId::Cpu),
            GemmProvider::PortableFast
        );
    }

    #[test]
    fn references_and_arcs_forward_every_method() {
        let inner = Arc::new(Marker {
            budget: Budget::new(1 << 10),
        });
        let checked = every_call_reaches(&&*inner, &inner);
        assert_eq!(every_call_reaches(&&&*inner, &inner), checked);
        assert_eq!(every_call_reaches(&inner, &inner), checked);
        let shared: Arc<dyn Backend> = inner.clone();
        assert_eq!(every_call_reaches(&shared, &inner), checked);
        assert_eq!(every_call_reaches(&&shared, &inner), checked);
        // A forwarding impl that misses a method fails above; this pins the
        // count so a new trait method is added to `every_call_reaches` too.
        assert_eq!(checked, crate::BACKEND_METHODS.len());
    }

    #[test]
    fn default_framework_ops_refuse_and_sync_succeeds() {
        let budget = Budget::new(1 << 12);
        let backend = NoUpload {
            id: BackendId::Metal,
            budget: budget.clone(),
        };
        backend.sync().unwrap();
        let x = Tensor::from_f32(&[1.0, 2.0], &[1, 2], &budget).unwrap();
        let ids = Tensor::from_u32(&[0], &[1], &budget).unwrap();
        let chunk = CeChunk { rows: 1, cols: 1 };
        let refused = |result: Result<(), OjasError>, want: &str| match result {
            Err(OjasError::Unsupported { op, detail }) => {
                assert_eq!(op, want);
                assert!(detail.contains("Metal"), "{detail}");
            }
            other => panic!("{want}: expected Unsupported, got {other:?}"),
        };
        refused(
            backend.check_grads_finite(&[&x], None),
            "check_grads_finite",
        );
        refused(
            backend
                .linear_cross_entropy_mean(&x, &x, &ids, None, chunk, CeGrads::BOTH)
                .map(drop),
            "linear_cross_entropy_mean",
        );
        let mut p = x.clone();
        let mut m1 = x.clone();
        let mut m2 = x.clone();
        refused(
            backend.sgd_step(&mut p, &x, None, 0, SgdConfig::new(1e-3)),
            "sgd_step",
        );
        refused(
            backend.adam_step(&mut p, &x, &mut m1, &mut m2, 0, AdamConfig::new(1e-3)),
            "adam_step",
        );
        refused(
            backend.rmsprop_step(&mut p, &x, &mut m1, None, None, RmspropConfig::new(1e-3)),
            "rmsprop_step",
        );
        let q = Tensor::from_f32(&[1.0; 4], &[1, 1, 1, 4], &budget).unwrap();
        refused(
            backend
                .cached_attention_forward(&q, &q, &q, 1, None)
                .map(drop),
            "cached_attention_forward",
        );
        refused(
            backend
                .cached_attention_masked_forward(&q, &q, &q, 1, None, None)
                .map(drop),
            "cached_attention_masked_forward",
        );
        refused(
            backend
                .cached_attention_forward_with_bias(&q, &q, &q, 1, None, None, false)
                .map(drop),
            "cached_attention_forward_with_bias",
        );
        let mut cache = Tensor::from_f32(&[7.0; 8], &[1, 2, 1, 4], &budget).unwrap();
        refused(backend.kv_cache_write(&mut cache, &q, 0), "kv_cache_write");
        let slot_map = Tensor::from_u32(&[0], &[1], &budget).unwrap();
        refused(
            backend.paged_kv_write(&mut cache, &q, &slot_map, 2, crate::KvPageDType::F32),
            "paged_kv_write",
        );
        let bt = Tensor::from_u32(&[0], &[1, 1], &budget).unwrap();
        let sl = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        refused(
            backend
                .paged_kv_attention_forward(
                    &q,
                    &cache,
                    &cache,
                    &bt,
                    &sl,
                    2,
                    crate::KvPageDType::F32,
                    None,
                )
                .map(drop),
            "paged_kv_attention_forward",
        );
        let codes = Tensor::from_u32(&[0; 16], &[1, 16], &budget).unwrap();
        let params = Tensor::from_bf16_bits(&[0x3f80], &[1, 1], &budget).unwrap();
        refused(
            backend
                .dequant_affine_bf16(&codes, &params, &params, crate::AffineSpec::q8())
                .map(drop),
            "dequant_affine_bf16",
        );
        refused(
            backend
                .linear_quant_forward(&q, &codes, None, None, crate::QuantScheme::GgufQ4K, 1, 256)
                .map(drop),
            "linear_quant_forward",
        );
        let fp8 = Tensor::from_fp8_bits(&[0u8; 64], &[1, 64], &budget).unwrap();
        refused(
            backend
                .dequant_fp8_bf16(&fp8, &params, crate::Fp8Spec::g64())
                .map(drop),
            "dequant_fp8_bf16",
        );
        let mut pool = Tensor::from_f32(&[7.0; 8], &[1, 2, 1, 4], &budget).unwrap();
        let src_p = Tensor::from_f32(&[1.0; 4], &[1, 1, 4], &budget).unwrap();
        let slots = Tensor::from_u32(&[0], &[1], &budget).unwrap();
        refused(
            backend.paged_kv_cache_write(&mut pool, &src_p, &slots),
            "paged_kv_cache_write",
        );
        let bm = Tensor::from_u32(&[0, 0], &[1, 2], &budget).unwrap();
        refused(
            backend.paged_kv_copy_blocks(&mut pool, &bm),
            "paged_kv_copy_blocks",
        );
        let bt = Tensor::from_u32(&[0], &[1, 1], &budget).unwrap();
        let cl = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        let qo = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();
        refused(
            backend
                .paged_attention_forward(&src_p, &pool, &pool, &bt, &cl, &qo, None)
                .map(drop),
            "paged_attention_forward",
        );
        assert_eq!(
            cache.to_f32_vec().unwrap(),
            [7.0; 8],
            "refusal wrote the cache"
        );
        let gates = Tensor::from_f32(&[0.0], &[1, 1, 1], &budget).unwrap();
        let gdn = GdnInputs {
            q: &q,
            k: &q,
            v: &q,
            g: &gates,
            beta: &gates,
            initial_state: None,
            cu_seqlens: None,
        };
        refused(
            backend.chunked_gdn_forward(gdn).map(drop),
            "chunked_gdn_forward",
        );
        refused(
            backend.chunked_gdn_backward(gdn, &q, &q, None).map(drop),
            "chunked_gdn_backward",
        );
        refused(
            backend.to_fp8_e4m3_scaled("k", &x).map(drop),
            "to_fp8_e4m3_scaled",
        );
        refused(backend.swiglu_forward(&x, &x).map(drop), "swiglu_forward");
        refused(
            backend.swiglu_backward(&x, &x, &x).map(drop),
            "swiglu_backward",
        );
        refused(
            backend.causal_conv1d_silu_forward(&x, &x).map(drop),
            "causal_conv1d_silu_forward",
        );
        refused(
            backend.causal_conv1d_silu_backward(&x, &x, &x).map(drop),
            "causal_conv1d_silu_backward",
        );
        refused(
            backend
                .causal_conv1d_silu_packed_forward(&x, &x, &[0, 1])
                .map(drop),
            "causal_conv1d_silu_packed_forward",
        );
        refused(
            backend
                .causal_conv1d_silu_packed_backward(&x, &x, &[0, 1], &x)
                .map(drop),
            "causal_conv1d_silu_packed_backward",
        );
        refused(
            backend.gated_rms_norm_forward(&x, &x, &x, 1e-6).map(drop),
            "gated_rms_norm_forward",
        );
        refused(
            backend
                .gated_rms_norm_backward(&x, &x, &x, &x, 1e-6)
                .map(drop),
            "gated_rms_norm_backward",
        );
        refused(
            backend.rope_partial_forward(&x, &x, &x).map(drop),
            "rope_partial_forward",
        );
        refused(
            backend.rope_partial_backward(&x, &x, &x).map(drop),
            "rope_partial_backward",
        );
        refused(backend.sigmoid_forward(&x).map(drop), "sigmoid_forward");
        refused(
            backend.sigmoid_backward(&x, &x).map(drop),
            "sigmoid_backward",
        );
        refused(
            backend.gdn_log_decay_forward(&x, &x, &x).map(drop),
            "gdn_log_decay_forward",
        );
        refused(
            backend.gdn_log_decay_backward(&x, &x, &x, &x).map(drop),
            "gdn_log_decay_backward",
        );
        refused(
            backend
                .conv2d_forward(&x, &x, None, Conv2dParams::new())
                .map(drop),
            "conv2d_forward",
        );
        refused(
            backend
                .conv_transpose2d_forward(&x, &x, None, ConvTranspose2dParams::new())
                .map(drop),
            "conv_transpose2d_forward",
        );
        refused(
            backend.max_pool2d_forward(&x, [2, 2], [2, 2]).map(drop),
            "max_pool2d_forward",
        );
        refused(
            backend
                .conv2d_backward(&x, &x, None, &x, Conv2dParams::new())
                .map(drop),
            "conv2d_backward",
        );
        refused(
            backend
                .conv_transpose2d_backward(&x, &x, None, &x, ConvTranspose2dParams::new())
                .map(drop),
            "conv_transpose2d_backward",
        );
        refused(
            backend
                .max_pool2d_backward(&x, &x, [2, 2], [2, 2])
                .map(drop),
            "max_pool2d_backward",
        );
        refused(
            backend.avg_pool2d_forward(&x, [2, 2], [2, 2]).map(drop),
            "avg_pool2d_forward",
        );
        refused(
            backend
                .avg_pool2d_backward(&x, &x, [2, 2], [2, 2])
                .map(drop),
            "avg_pool2d_backward",
        );
        refused(
            backend
                .batch_norm_forward(&x, &x, &x, &x, &x, true, 0.1, 1e-5)
                .map(drop),
            "batch_norm_forward",
        );
        refused(
            backend
                .batch_norm_backward(&x, &x, &x, &x, &x, true)
                .map(drop),
            "batch_norm_backward",
        );
        refused(
            backend.layer_norm_backward(&x, &x, &x, &x, 1e-6).map(drop),
            "layer_norm_backward",
        );
        refused(
            backend
                .channel_layer_norm_backward(&x, &x, &x, &x, 1e-6)
                .map(drop),
            "channel_layer_norm_backward",
        );
        refused(
            backend.gelu_erf_backward(&x, &x).map(drop),
            "gelu_erf_backward",
        );
        refused(
            backend.linear_bias_backward(&x, &x, &x, &x).map(drop),
            "linear_bias_backward",
        );
        refused(
            backend.broadcast_add_backward(&x, &x, &x).map(drop),
            "broadcast_add_backward",
        );
        refused(
            backend.broadcast_mul_backward(&x, &x, &x).map(drop),
            "broadcast_mul_backward",
        );
        refused(
            backend.softmax_backward(&x, &x).map(drop),
            "softmax_backward",
        );
        refused(
            backend
                .interpolate_bilinear_forward(&x, [2, 2], false)
                .map(drop),
            "interpolate_bilinear_forward",
        );
        refused(
            backend.rope_interleaved_forward(&x, &x, &x).map(drop),
            "rope_interleaved_forward",
        );
        refused(
            backend.rope_interleaved_backward(&x, &x, &x).map(drop),
            "rope_interleaved_backward",
        );
        refused(
            backend
                .group_norm_backward(&x, &x, &x, &x, 1, 1e-5)
                .map(drop),
            "group_norm_backward",
        );
        refused(backend.gelu_tanh_forward(&x).map(drop), "gelu_tanh_forward");
        refused(
            backend.gelu_tanh_backward(&x, &x).map(drop),
            "gelu_tanh_backward",
        );
        refused(
            backend
                .interpolate_bilinear_backward(&x, &x, false)
                .map(drop),
            "interpolate_bilinear_backward",
        );
        refused(
            backend.seq_mean_forward(&x, &ids).map(drop),
            "seq_mean_forward",
        );
        refused(
            backend.seq_mean_backward(&x, &ids, &x).map(drop),
            "seq_mean_backward",
        );
        refused(backend.relu_backward(&x, &x).map(drop), "relu_backward");
        refused(backend.tanh_forward(&x).map(drop), "tanh_forward");
        refused(backend.tanh_backward(&x, &x).map(drop), "tanh_backward");
        refused(backend.reduce_sum(&x, 0).map(drop), "reduce_sum");
        refused(
            backend.reduce_sum_backward(&x, &[1], 0).map(drop),
            "reduce_sum_backward",
        );
        refused(backend.reduce_mean(&x, 0).map(drop), "reduce_mean");
        refused(
            backend.reduce_mean_backward(&x, &[1], 0).map(drop),
            "reduce_mean_backward",
        );
        refused(
            backend.slice_backward(&x, &[1], 0, 0).map(drop),
            "slice_backward",
        );
        refused(
            backend.l2_normalize_forward(&x, 1e-12).map(drop),
            "l2_normalize_forward",
        );
        refused(
            backend.l2_normalize_backward(&x, &x, 1e-12).map(drop),
            "l2_normalize_backward",
        );
        refused(
            backend
                .rms_qkv_norm_forward(&x, &x, &x, None, None, 1e-6)
                .map(drop),
            "rms_qkv_norm_forward",
        );
        refused(backend.sub_forward(&x, &x).map(drop), "sub_forward");
        refused(backend.sub_backward(&x, &x, &x).map(drop), "sub_backward");
        refused(backend.div_forward(&x, &x).map(drop), "div_forward");
        refused(backend.div_backward(&x, &x, &x).map(drop), "div_backward");
        refused(backend.pow_forward(&x, 2.0).map(drop), "pow_forward");
        refused(backend.pow_backward(&x, &x, 2.0).map(drop), "pow_backward");
        refused(backend.sqrt_forward(&x).map(drop), "sqrt_forward");
        refused(backend.sqrt_backward(&x, &x).map(drop), "sqrt_backward");
        refused(backend.exp_forward(&x).map(drop), "exp_forward");
        refused(backend.exp_backward(&x, &x).map(drop), "exp_backward");
        refused(backend.log_forward(&x).map(drop), "log_forward");
        refused(backend.log_backward(&x, &x).map(drop), "log_backward");
        refused(
            backend.dropout_forward(&x, 0.1, 1, 2).map(drop),
            "dropout_forward",
        );
        refused(
            backend.dropout_backward(&x, &x).map(drop),
            "dropout_backward",
        );
        refused(
            backend.mse_loss_forward(&x, &x).map(drop),
            "mse_loss_forward",
        );
        refused(
            backend.mse_loss_backward(&x, &x).map(drop),
            "mse_loss_backward",
        );
        refused(backend.l1_loss_forward(&x, &x).map(drop), "l1_loss_forward");
        refused(
            backend.l1_loss_backward(&x, &x).map(drop),
            "l1_loss_backward",
        );
        refused(
            backend.huber_loss_forward(&x, &x, 1.0).map(drop),
            "huber_loss_forward",
        );
        refused(
            backend.huber_loss_backward(&x, &x, 1.0).map(drop),
            "huber_loss_backward",
        );
        refused(
            backend.broadcast_sub_forward(&x, &x).map(drop),
            "broadcast_sub_forward",
        );
        refused(
            backend.broadcast_sub_backward(&x, &x, &x).map(drop),
            "broadcast_sub_backward",
        );
        refused(
            backend.broadcast_div_forward(&x, &x).map(drop),
            "broadcast_div_forward",
        );
        refused(
            backend.broadcast_div_backward(&x, &x, &x).map(drop),
            "broadcast_div_backward",
        );
        refused(backend.abs_forward(&x).map(drop), "abs_forward");
        refused(backend.abs_backward(&x, &x).map(drop), "abs_backward");
        refused(backend.neg_forward(&x).map(drop), "neg_forward");
        refused(backend.neg_backward(&x).map(drop), "neg_backward");
        refused(
            backend.clamp_forward(&x, -1.0, 1.0).map(drop),
            "clamp_forward",
        );
        refused(
            backend.clamp_backward(&x, &x, -1.0, 1.0).map(drop),
            "clamp_backward",
        );
        refused(backend.reduce_max(&x, 0).map(drop), "reduce_max");
        refused(
            backend.reduce_max_backward(&x, &x, 0).map(drop),
            "reduce_max_backward",
        );
        refused(backend.reduce_min(&x, 0).map(drop), "reduce_min");
        refused(
            backend.reduce_min_backward(&x, &x, 0).map(drop),
            "reduce_min_backward",
        );
        refused(
            backend.log_softmax_forward(&x).map(drop),
            "log_softmax_forward",
        );
        refused(
            backend.log_softmax_backward(&x, &x).map(drop),
            "log_softmax_backward",
        );
        refused(backend.softplus_forward(&x).map(drop), "softplus_forward");
        refused(
            backend.softplus_backward(&x, &x).map(drop),
            "softplus_backward",
        );
        refused(
            backend.sequence_log_probs_forward(&x, &x, None).map(drop),
            "sequence_log_probs_forward",
        );
        refused(
            backend
                .sequence_log_probs_backward(&x, &x, &x, None)
                .map(drop),
            "sequence_log_probs_backward",
        );
        refused(backend.matmul_forward(&x, &x).map(drop), "matmul_forward");
        refused(
            backend.matmul_backward(&x, &x, &x).map(drop),
            "matmul_backward",
        );
        refused(
            backend.bce_loss_forward(&x, &x).map(drop),
            "bce_loss_forward",
        );
        refused(
            backend.bce_loss_backward(&x, &x).map(drop),
            "bce_loss_backward",
        );
        refused(
            backend
                .bce_loss_with_opts_forward(&x, &x, BceOpts::default())
                .map(drop),
            "bce_loss_with_opts_forward",
        );
        refused(
            backend
                .bce_loss_with_opts_backward(&x, &x, None, BceOpts::default())
                .map(drop),
            "bce_loss_with_opts_backward",
        );
        refused(
            backend.bce_with_logits_forward(&x, &x).map(drop),
            "bce_with_logits_forward",
        );
        refused(
            backend.bce_with_logits_backward(&x, &x).map(drop),
            "bce_with_logits_backward",
        );
        refused(
            backend
                .bce_with_logits_with_opts_forward(&x, &x, BceOpts::default())
                .map(drop),
            "bce_with_logits_with_opts_forward",
        );
        refused(
            backend
                .bce_with_logits_with_opts_backward(&x, &x, None, BceOpts::default())
                .map(drop),
            "bce_with_logits_with_opts_backward",
        );
        refused(
            backend.log_sigmoid_forward(&x).map(drop),
            "log_sigmoid_forward",
        );
        refused(
            backend.log_sigmoid_backward(&x, &x).map(drop),
            "log_sigmoid_backward",
        );
        refused(backend.kl_div_forward(&x, &x).map(drop), "kl_div_forward");
        refused(backend.kl_div_backward(&x, &x).map(drop), "kl_div_backward");
        refused(
            backend.nll_loss_forward(&x, &ids, None).map(drop),
            "nll_loss_forward",
        );
        refused(
            backend.nll_loss_backward(&x, &ids, None).map(drop),
            "nll_loss_backward",
        );
    }

    #[test]
    fn metal_gdn_dims_are_refused_not_padded() {
        refuse_unsupported_metal_gdn(BackendId::Metal, METAL_GDN_KEY_DIM, 16).unwrap();
        refuse_unsupported_metal_gdn(BackendId::Metal, METAL_GDN_KEY_DIM, 256).unwrap();
        for (dk, dv) in [
            (64, 16),
            (256, 16),
            (METAL_GDN_KEY_DIM, 8),
            (METAL_GDN_KEY_DIM, 24),
        ] {
            assert!(
                matches!(
                    refuse_unsupported_metal_gdn(BackendId::Metal, dk, dv),
                    Err(OjasError::Unsupported {
                        op: "chunked_gdn",
                        ..
                    })
                ),
                "dk {dk} dv {dv}"
            );
            refuse_unsupported_metal_gdn(BackendId::Cpu, dk, dv).unwrap();
            refuse_unsupported_metal_gdn(BackendId::Wgpu, dk, dv).unwrap();
        }
    }

    /// The default `linear_accumulate` is `linear_forward` then `residual_add_forward` (here the
    /// stub's host sum over the CPU product), and refuses a malformed call under its own name
    /// before composing, leaving `acc` as it was.
    #[test]
    fn default_linear_accumulate_is_the_product_then_the_add() {
        let budget = Budget::new(1 << 12);
        let backend = NoUpload {
            id: BackendId::Cpu,
            budget: budget.clone(),
        };
        let x = Tensor::from_f32(&[1.0, 2.0, -1.0, 0.5], &[2, 2], &budget).unwrap();
        let w = Tensor::from_f32(&[1.0, 0.0, 0.25, -2.0, 3.0, 1.0], &[3, 2], &budget).unwrap();
        let base = [0.5f32, -1.0, 2.0, 4.0, 0.0, -3.0];
        let mut acc = Tensor::from_f32(&base, &[2, 3], &budget).unwrap();
        backend.linear_accumulate(&mut acc, &x, &w).unwrap();
        // x @ w^T = [[1, -3.75, 5], [-1, -1.25, -2.5]], plus base.
        assert_eq!(
            acc.to_f32_vec().unwrap(),
            [1.5, -4.75, 7.0, 3.0, -1.25, -5.5]
        );

        let mut wrong = Tensor::from_f32(&[0.0; 4], &[2, 2], &budget).unwrap();
        match backend.linear_accumulate(&mut wrong, &x, &w) {
            Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_accumulate"),
            other => panic!("expected a linear_accumulate refusal, got {other:?}"),
        }
        assert_eq!(wrong.to_f32_vec().unwrap(), [0.0; 4]);
    }

    #[test]
    fn default_accumulate_grad_adds_and_leaves_acc_alone_on_error() {
        let budget = Budget::new(1 << 12);
        let backend = NoUpload {
            id: BackendId::Cpu,
            budget: budget.clone(),
        };
        let mut acc = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], &budget).unwrap();
        let grad = Tensor::from_f32(&[0.5, -2.0, 4.0], &[3], &budget).unwrap();
        backend.accumulate_grad(&mut acc, &grad).unwrap();
        assert_eq!(acc.to_f32_vec().unwrap(), [1.5, 0.0, 7.0]);
        backend.accumulate_grad(&mut acc, &grad).unwrap();
        assert_eq!(acc.to_f32_vec().unwrap(), [2.0, -2.0, 11.0]);

        let wrong = Tensor::from_f32(&[1.0, 1.0], &[2], &budget).unwrap();
        assert!(backend.accumulate_grad(&mut acc, &wrong).is_err());
        assert_eq!(acc.to_f32_vec().unwrap(), [2.0, -2.0, 11.0]);
    }

    #[derive(Debug)]
    struct CountingDev {
        reads: std::sync::atomic::AtomicU64,
    }

    impl DeviceBuffer for CountingDev {
        fn backend(&self) -> BackendId {
            BackendId::Metal
        }
        fn byte_len(&self) -> usize {
            4
        }
        fn read_bytes(&self, _offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![0; len])
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn default_cast_rounds_host_f32_and_refuses_the_rest() {
        use std::sync::atomic::Ordering;

        let budget = Budget::new(1 << 12);
        let backend = NoUpload {
            id: BackendId::Cpu,
            budget: budget.clone(),
        };
        let x = Tensor::from_f32(&[f32::from_bits(0x3f81_8000)], &[1], &budget).unwrap();
        let y = backend.cast_bf16(&x).unwrap();
        assert_eq!(y.to_f32_vec().unwrap()[0].to_bits(), 0x3f82_0000);
        assert_eq!(y.compute_tag(), 0);

        let empty_budget = Budget::new(0);
        let empty = Tensor::zeros(&[0], DType::F32, &empty_budget).unwrap();
        let empty_backend = NoUpload {
            id: BackendId::Cpu,
            budget: empty_budget,
        };
        let rounded_empty = empty_backend.cast_bf16(&empty).unwrap();
        assert_eq!(rounded_empty.shape(), &[0]);

        let ids = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        assert!(matches!(
            backend.cast_bf16(&ids),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::U32,
                ..
            })
        ));
        let half = Tensor::zeros(&[1], DType::F16, &budget).unwrap();
        assert!(matches!(
            backend.cast_bf16(&half),
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::F16,
                ..
            })
        ));

        let wide = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        let transposed = wide.view(&[2, 2], &[1, 2], 0).unwrap();
        assert!(!transposed.is_contiguous().unwrap());
        assert!(matches!(
            backend.cast_bf16(&transposed),
            Err(OjasError::Shape { .. })
        ));

        let device = Arc::new(CountingDev {
            reads: std::sync::atomic::AtomicU64::new(0),
        });
        let device_tensor = Tensor::from_device(device.clone(), &[1], DType::F32, &budget).unwrap();
        assert!(matches!(
            backend.cast_bf16(&device_tensor),
            Err(OjasError::Unsupported {
                op: "cast_bf16",
                ..
            })
        ));
        assert_eq!(device.reads.load(Ordering::Relaxed), 0);

        let tight = Budget::new(8);
        let tight_backend = NoUpload {
            id: BackendId::Cpu,
            budget: tight.clone(),
        };
        let held = Tensor::from_f32(&[1.0, 2.0], &[2], &tight).unwrap();
        assert_eq!(tight.live_bytes().unwrap(), 8);
        assert!(matches!(
            tight_backend.cast_bf16(&held),
            Err(OjasError::CapacityExceeded {
                requested: 8,
                cap: 8,
                live: 8,
                ..
            })
        ));
        assert_eq!(tight.live_bytes().unwrap(), 8);

        assert_eq!(backend.autocast_mode().unwrap(), AutocastMode::Off);
        let guard = backend.autocast_region(AutocastMode::Off).unwrap();
        drop(guard);
        assert!(matches!(
            backend.autocast_region(AutocastMode::Bf16),
            Err(OjasError::Unsupported {
                op: "autocast_region",
                ..
            })
        ));
    }

    #[test]
    fn default_backend_int_fails_closed_on_device_tensors_and_non_cpu_backends() {
        use std::sync::atomic::Ordering;

        let budget = Budget::new(1 << 12);
        let cpu = NoUpload {
            id: BackendId::Cpu,
            budget: budget.clone(),
        };
        let cuda = NoUpload {
            id: BackendId::Cuda,
            budget: budget.clone(),
        };
        let metal = NoUpload {
            id: BackendId::Metal,
            budget: budget.clone(),
        };

        // Host path on BackendId::Cpu continues to work with exact tie-breaking and -inf rules.
        let host =
            Tensor::from_f32(&[-0.0, 0.0, -1.0, f32::NEG_INFINITY], &[2, 2], &budget).unwrap();
        let argmax_host = Tensor::from_f32(&[-0.0, 0.0, 2.0, 2.0], &[2, 2], &budget).unwrap();
        assert_eq!(
            cpu.argmax_rows(&argmax_host).unwrap().u32_slice().unwrap(),
            &[0, 0]
        );
        let (top_v, top_i) = cpu.topk_rows(&host, 2).unwrap();
        assert_eq!(top_i.u32_slice().unwrap(), &[0, 1, 0, 1]);
        assert_eq!(
            top_v.to_f32_vec().unwrap()[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(top_v.to_f32_vec().unwrap()[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(top_v.to_f32_vec().unwrap()[2], -1.0);
        assert_eq!(top_v.to_f32_vec().unwrap()[3], f32::NEG_INFINITY);

        // Device tensor must be refused without any readback on both CPU and non-CPU backends.
        let device = Arc::new(CountingDev {
            reads: std::sync::atomic::AtomicU64::new(0),
        });
        let device_tensor =
            Tensor::from_device(device.clone(), &[1, 1], DType::F32, &budget).unwrap();
        for b in [&cpu, &cuda, &metal] {
            assert!(matches!(
                b.argmax_rows(&device_tensor),
                Err(OjasError::Unsupported {
                    op: "argmax_rows",
                    ..
                })
            ));
            assert!(matches!(
                b.topk_rows(&device_tensor, 1),
                Err(OjasError::Unsupported {
                    op: "topk_rows",
                    ..
                })
            ));
        }
        assert_eq!(device.reads.load(Ordering::Relaxed), 0);

        // Non-CPU backends must also refuse host tensors instead of falling back to CPU.
        for b in [&cuda, &metal] {
            assert!(matches!(
                b.argmax_rows(&argmax_host),
                Err(OjasError::Unsupported {
                    op: "argmax_rows",
                    ..
                })
            ));
            assert!(matches!(
                b.topk_rows(&host, 1),
                Err(OjasError::Unsupported {
                    op: "topk_rows",
                    ..
                })
            ));
        }

        // Shape and range validation still runs before the fail-closed Unsupported refusal.
        let rank1 = Tensor::from_f32(&[1.0], &[1], &budget).unwrap();
        assert!(matches!(
            cuda.argmax_rows(&rank1),
            Err(OjasError::Shape {
                op: "argmax_rows",
                ..
            })
        ));
        assert!(matches!(
            cuda.topk_rows(&host, 0),
            Err(OjasError::OutOfRange {
                op: "topk_rows",
                ..
            })
        ));
        assert_eq!(device.reads.load(Ordering::Relaxed), 0);
    }
}
