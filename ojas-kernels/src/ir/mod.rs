//! Hardware-agnostic portable kernel IR for all 120 `ojas_core::Backend` ops.
//!
//! Every compute operator in [`OpKind`] is represented once in this IR and
//! lowered to WGSL, CUDA C, HIP C++, and MSL for both [`KernelNumerics::Fast`]
//! and [`KernelNumerics::Exact`].
//!
//! # Exact Arithmetic Invariant
//! - [`ScalarType`] intentionally omits `F64`: no `Exact` kernel can emit
//!   double-precision (`f64` / `double`) instructions, ensuring WGSL achieves
//!   bit-identity with CPU, CUDA, and HIP.
//! - [`KernelIr::validate`] rejects [`Expr::Fma`] in [`KernelNumerics::Exact`]
//!   kernels and enforces ascending-index `f32` reductions.
//! - Apple Silicon Metal flushes subnormal `f32` values to zero in hardware;
//!   see [`crate::bit_exact_eq`] and `ojas-metal` documentation.

pub mod catalog;
pub mod codegen;

use ojas_core::{Numerics, OjasError};

pub use catalog::{all_ops, kernel_ir};
pub use codegen::{emit_ir, emit_kernel, emit_module, CompiledKernel, CompiledModule};

/// Target GPU shading / kernel language emitted by the IR code generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// WebGPU Shading Language (WGSL).
    Wgsl,
    /// NVIDIA CUDA C++ (for NVRTC / nvcc).
    Cuda,
    /// AMD ROCm HIP C++ (for hiprtc / hipcc).
    Hip,
    /// Apple Metal Shading Language (MSL).
    Msl,
}

impl Target {
    /// All four GPU targets supported by the portable kernel IR.
    pub const ALL: [Self; 4] = [Self::Wgsl, Self::Cuda, Self::Hip, Self::Msl];

    /// Short human-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wgsl => "wgsl",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
            Self::Msl => "msl",
        }
    }

    /// Canonical source file extension for this target.
    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::Wgsl => "wgsl",
            Self::Cuda => "cu",
            Self::Hip => "hip",
            Self::Msl => "metal",
        }
    }
}

/// Arithmetic lowering mode for an IR kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelNumerics {
    /// Fast path: allows FMA and vendor-friendly contractions.
    Fast,
    /// Bit-exact path: strict ascending-index `f32`, zero FMA, zero `f64`.
    Exact,
}

impl KernelNumerics {
    /// Both numerics modes.
    pub const ALL: [Self; 2] = [Self::Fast, Self::Exact];

    /// Suffix appended to generated kernel entry point names.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Exact => "exact",
        }
    }
}

impl From<Numerics> for KernelNumerics {
    fn from(n: Numerics) -> Self {
        match n {
            Numerics::Fast => Self::Fast,
            Numerics::Exact => Self::Exact,
        }
    }
}

impl From<KernelNumerics> for Numerics {
    fn from(n: KernelNumerics) -> Self {
        match n {
            KernelNumerics::Fast => Self::Fast,
            KernelNumerics::Exact => Self::Exact,
        }
    }
}

/// Scalar element types permitted in the portable kernel IR.
///
/// `F64` is intentionally absent so all `Exact` kernels remain strictly `f32`
/// across WGSL, CUDA, HIP, and MSL.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    F32,
    U32,
    I32,
    Bool,
}

/// Storage buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    Read,
    ReadWrite,
}

/// Storage buffer parameter bound to a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferParam {
    pub name: &'static str,
    pub ty: ScalarType,
    pub access: BufferAccess,
    /// Binding slot (data buffers start at 2; 0 is params, 1 is fault word).
    pub binding: u32,
}

/// Unary operations in the portable IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Erf,
    CastF32,
    CastU32,
    CastI32,
}

/// Binary operations in the portable IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    Shl,
    Shr,
    Min,
    Max,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// Expression node in the portable kernel IR.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Var(&'static str),
    LitF32(f32),
    LitU32(u32),
    LitI32(i32),
    LitBool(bool),
    /// Read `u32` parameter word `index` (`0..16`).
    ParamU32(u32),
    /// Bitcast `u32` parameter word `index` (`0..16`) to `f32`.
    ParamF32(u32),
    /// 1D global thread index (`gid.x`).
    GlobalIdX,
    /// 1D local thread index within workgroup (`lid.x`).
    LocalIdX,
    /// 1D workgroup index (`wgid.x`).
    GroupIdX,
    /// Workgroup size along X.
    WorkgroupSizeX,
    /// Load element `index` from buffer `buf`.
    Load {
        buf: &'static str,
        index: Box<Expr>,
    },
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// Fused multiply-add `a * b + c`.
    ///
    /// Forbidden in [`KernelNumerics::Exact`] kernels and rejected by
    /// [`KernelIr::validate`].
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    Select {
        cond: Box<Expr>,
        then_val: Box<Expr>,
        else_val: Box<Expr>,
    },
}

impl Expr {
    pub fn var(name: &'static str) -> Self {
        Self::Var(name)
    }

    pub fn f32(v: f32) -> Self {
        Self::LitF32(v)
    }

    pub fn u32(v: u32) -> Self {
        Self::LitU32(v)
    }

    pub fn load(buf: &'static str, index: Expr) -> Self {
        Self::Load {
            buf,
            index: Box::new(index),
        }
    }

    pub fn unary(op: UnaryOp, e: Expr) -> Self {
        Self::Unary(op, Box::new(e))
    }

    pub fn bin(op: BinOp, lhs: Expr, rhs: Expr) -> Self {
        Self::Binary(op, Box::new(lhs), Box::new(rhs))
    }

    /// Multiply-accumulate helper: emits `Fma(a, b, acc)` in `Fast` mode and
    /// strict `Add(acc, Mul(a, b))` (no FMA) in `Exact` mode.
    pub fn mac(numerics: KernelNumerics, a: Expr, b: Expr, acc: Expr) -> Self {
        match numerics {
            KernelNumerics::Fast => Self::Fma(Box::new(a), Box::new(b), Box::new(acc)),
            KernelNumerics::Exact => Self::bin(BinOp::Add, acc, Self::bin(BinOp::Mul, a, b)),
        }
    }

    /// Check whether this expression tree contains any [`Expr::Fma`] node.
    pub fn contains_fma(&self) -> bool {
        match self {
            Self::Fma(_, _, _) => true,
            Self::Load { index, .. } | Self::Unary(_, index) => index.contains_fma(),
            Self::Binary(_, a, b) => a.contains_fma() || b.contains_fma(),
            Self::Select {
                cond,
                then_val,
                else_val,
            } => cond.contains_fma() || then_val.contains_fma() || else_val.contains_fma(),
            Self::Var(_)
            | Self::LitF32(_)
            | Self::LitU32(_)
            | Self::LitI32(_)
            | Self::LitBool(_)
            | Self::ParamU32(_)
            | Self::ParamF32(_)
            | Self::GlobalIdX
            | Self::LocalIdX
            | Self::GroupIdX
            | Self::WorkgroupSizeX => false,
        }
    }
}

/// Statement node in the portable kernel IR.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// Immutable local binding (`let name: ty = expr;`).
    Let {
        name: &'static str,
        ty: ScalarType,
        value: Expr,
    },
    /// Mutable local binding (`var name: ty = expr;`).
    Var {
        name: &'static str,
        ty: ScalarType,
        value: Expr,
    },
    /// Assign to a mutable local variable (`name = value;`).
    Assign { name: &'static str, value: Expr },
    /// Store `value` into `buf[index]`.
    Store {
        buf: &'static str,
        index: Expr,
        value: Expr,
    },
    /// Conditional branch.
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    /// Strict ascending-index loop: `for (var = start; var < end; var += 1)`.
    ForAscending {
        var: &'static str,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
    },
    /// Early return from the kernel.
    Return,
    /// Record a non-finite fault if `value` is NaN or infinite.
    FaultCheck(Expr),
    /// Non-semantic documentation comment emitted into generated source.
    Comment(&'static str),
}

impl Stmt {
    fn contains_fma(&self) -> bool {
        match self {
            Self::Let { value, .. }
            | Self::Var { value, .. }
            | Self::Assign { value, .. }
            | Self::FaultCheck(value) => value.contains_fma(),
            Self::Store { index, value, .. } => index.contains_fma() || value.contains_fma(),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                cond.contains_fma()
                    || then_body.iter().any(Self::contains_fma)
                    || else_body.iter().any(Self::contains_fma)
            }
            Self::ForAscending {
                start, end, body, ..
            } => start.contains_fma() || end.contains_fma() || body.iter().any(Self::contains_fma),
            Self::Return | Self::Comment(_) => false,
        }
    }
}

/// A validated, target-independent kernel IR unit.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelIr {
    pub op: OpKind,
    pub entry_point: String,
    pub numerics: KernelNumerics,
    pub workgroup_size: u32,
    pub buffers: Vec<BufferParam>,
    pub body: Vec<Stmt>,
}

impl KernelIr {
    /// Validate IR structural and numerical invariants before code generation.
    pub fn validate(&self) -> Result<(), OjasError> {
        if self.entry_point.is_empty() {
            return Err(OjasError::OutOfRange {
                op: "ir::validate",
                detail: "kernel entry_point must not be empty".into(),
            });
        }
        if self.workgroup_size == 0 || self.workgroup_size > 1024 {
            return Err(OjasError::OutOfRange {
                op: "ir::validate",
                detail: format!(
                    "workgroup_size {} for {} is outside 1..=1024",
                    self.workgroup_size, self.entry_point
                ),
            });
        }
        if self.numerics == KernelNumerics::Exact && self.body.iter().any(Stmt::contains_fma) {
            return Err(OjasError::Unsupported {
                op: "ir::validate",
                detail: format!(
                    "Exact kernel {} must not contain fused multiply-add (Fma)",
                    self.entry_point
                ),
            });
        }
        let mut seen = Vec::with_capacity(self.buffers.len());
        for buf in &self.buffers {
            if buf.binding < 2 {
                return Err(OjasError::OutOfRange {
                    op: "ir::validate",
                    detail: format!(
                        "buffer {} in {} uses reserved binding {}",
                        buf.name, self.entry_point, buf.binding
                    ),
                });
            }
            if seen.contains(&buf.binding) {
                return Err(OjasError::OutOfRange {
                    op: "ir::validate",
                    detail: format!("duplicate binding {} in {}", buf.binding, self.entry_point),
                });
            }
            seen.push(buf.binding);
        }
        Ok(())
    }
}

/// Every method in `ojas_core::Backend` (all 120 ops, in `BACKEND_METHODS` order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    Id,
    Budget,
    Numerics,
    Upload,
    Download,
    LendHost,
    UploadFrom,
    Permute,
    EmbeddingForward,
    EmbeddingBackward,
    LinearForward,
    LinearBackward,
    LinearBackwardInput,
    LinearBackwardWeight,
    RmsNormForward,
    RmsNormBackward,
    RopeHalfSplitForward,
    RopeHalfSplitBackward,
    RmsQkNormForward,
    RmsQkNormBackward,
    RmsQkvNormForward,
    CausalSdpaForward,
    CausalSdpaBackward,
    CausalSdpaBackwardRecompute,
    AttentionForward,
    AttentionForwardSaving,
    AttentionBackward,
    PerHeadSigmoidGateForward,
    PerHeadSigmoidGateBackward,
    PerHeadSigmoidGateForwardSaving,
    PerHeadSigmoidGateBackwardSaved,
    ValueResidualBlendForward,
    ValueResidualBlendBackward,
    ChunkedGdnForward,
    ChunkedGdnBackward,
    CausalConv1dSiluForward,
    CausalConv1dSiluBackward,
    GatedRmsNormForward,
    GatedRmsNormBackward,
    RopePartialForward,
    RopePartialBackward,
    SigmoidForward,
    SigmoidBackward,
    GdnLogDecayForward,
    GdnLogDecayBackward,
    Conv2dForward,
    ConvTranspose2dForward,
    MaxPool2dForward,
    Conv2dBackward,
    ConvTranspose2dBackward,
    MaxPool2dBackward,
    AvgPool2dForward,
    AvgPool2dBackward,
    BatchNormForward,
    BatchNormBackward,
    InterpolateBilinearForward,
    InterpolateBilinearBackward,
    RopeInterleavedForward,
    RopeInterleavedBackward,
    SiluForward,
    SiluBackward,
    MulForward,
    MulBackward,
    ResidualAddForward,
    ResidualAddBackward,
    LayerNormForward,
    LayerNormBackward,
    ChannelLayerNormForward,
    ChannelLayerNormBackward,
    GroupNormForward,
    GroupNormBackward,
    GeluErfForward,
    GeluErfBackward,
    GeluTanhForward,
    GeluTanhBackward,
    ReluForward,
    ReluBackward,
    TanhForward,
    TanhBackward,
    ReduceSum,
    ReduceSumBackward,
    ReduceMean,
    ReduceMeanBackward,
    Concat,
    Slice,
    SliceBackward,
    Fill,
    LinearBiasForward,
    LinearBiasBackward,
    BroadcastAddForward,
    BroadcastAddBackward,
    BroadcastMulForward,
    BroadcastMulBackward,
    ScaleForward,
    SoftmaxForward,
    SoftmaxBackward,
    SeqMeanForward,
    SeqMeanBackward,
    L2NormalizeForward,
    L2NormalizeBackward,
    CrossEntropyMeanForward,
    CrossEntropyMeanBackward,
    ClipGradNorm,
    AdamwStep,
    MuonNs5Step,
    OptimizerScratchBytes,
    Sync,
    AccumulateGrad,
    ScaleGrad,
    LinearCrossEntropyMean,
    CachedAttentionForward,
    KvCacheWrite,
    DequantAffineBf16,
    ArgmaxRows,
    TopkRows,
    CastBf16,
    Bf16Operands,
    ToBf16,
    ToF32,
    AutocastRegion,
}

impl OpKind {
    /// Complete ordered list of all 120 `Backend` methods.
    pub const ALL: [Self; 120] = [
        Self::Id,
        Self::Budget,
        Self::Numerics,
        Self::Upload,
        Self::Download,
        Self::LendHost,
        Self::UploadFrom,
        Self::Permute,
        Self::EmbeddingForward,
        Self::EmbeddingBackward,
        Self::LinearForward,
        Self::LinearBackward,
        Self::LinearBackwardInput,
        Self::LinearBackwardWeight,
        Self::RmsNormForward,
        Self::RmsNormBackward,
        Self::RopeHalfSplitForward,
        Self::RopeHalfSplitBackward,
        Self::RmsQkNormForward,
        Self::RmsQkNormBackward,
        Self::RmsQkvNormForward,
        Self::CausalSdpaForward,
        Self::CausalSdpaBackward,
        Self::CausalSdpaBackwardRecompute,
        Self::AttentionForward,
        Self::AttentionForwardSaving,
        Self::AttentionBackward,
        Self::PerHeadSigmoidGateForward,
        Self::PerHeadSigmoidGateBackward,
        Self::PerHeadSigmoidGateForwardSaving,
        Self::PerHeadSigmoidGateBackwardSaved,
        Self::ValueResidualBlendForward,
        Self::ValueResidualBlendBackward,
        Self::ChunkedGdnForward,
        Self::ChunkedGdnBackward,
        Self::CausalConv1dSiluForward,
        Self::CausalConv1dSiluBackward,
        Self::GatedRmsNormForward,
        Self::GatedRmsNormBackward,
        Self::RopePartialForward,
        Self::RopePartialBackward,
        Self::SigmoidForward,
        Self::SigmoidBackward,
        Self::GdnLogDecayForward,
        Self::GdnLogDecayBackward,
        Self::Conv2dForward,
        Self::ConvTranspose2dForward,
        Self::MaxPool2dForward,
        Self::Conv2dBackward,
        Self::ConvTranspose2dBackward,
        Self::MaxPool2dBackward,
        Self::AvgPool2dForward,
        Self::AvgPool2dBackward,
        Self::BatchNormForward,
        Self::BatchNormBackward,
        Self::InterpolateBilinearForward,
        Self::InterpolateBilinearBackward,
        Self::RopeInterleavedForward,
        Self::RopeInterleavedBackward,
        Self::SiluForward,
        Self::SiluBackward,
        Self::MulForward,
        Self::MulBackward,
        Self::ResidualAddForward,
        Self::ResidualAddBackward,
        Self::LayerNormForward,
        Self::LayerNormBackward,
        Self::ChannelLayerNormForward,
        Self::ChannelLayerNormBackward,
        Self::GroupNormForward,
        Self::GroupNormBackward,
        Self::GeluErfForward,
        Self::GeluErfBackward,
        Self::GeluTanhForward,
        Self::GeluTanhBackward,
        Self::ReluForward,
        Self::ReluBackward,
        Self::TanhForward,
        Self::TanhBackward,
        Self::ReduceSum,
        Self::ReduceSumBackward,
        Self::ReduceMean,
        Self::ReduceMeanBackward,
        Self::Concat,
        Self::Slice,
        Self::SliceBackward,
        Self::Fill,
        Self::LinearBiasForward,
        Self::LinearBiasBackward,
        Self::BroadcastAddForward,
        Self::BroadcastAddBackward,
        Self::BroadcastMulForward,
        Self::BroadcastMulBackward,
        Self::ScaleForward,
        Self::SoftmaxForward,
        Self::SoftmaxBackward,
        Self::SeqMeanForward,
        Self::SeqMeanBackward,
        Self::L2NormalizeForward,
        Self::L2NormalizeBackward,
        Self::CrossEntropyMeanForward,
        Self::CrossEntropyMeanBackward,
        Self::ClipGradNorm,
        Self::AdamwStep,
        Self::MuonNs5Step,
        Self::OptimizerScratchBytes,
        Self::Sync,
        Self::AccumulateGrad,
        Self::ScaleGrad,
        Self::LinearCrossEntropyMean,
        Self::CachedAttentionForward,
        Self::KvCacheWrite,
        Self::DequantAffineBf16,
        Self::ArgmaxRows,
        Self::TopkRows,
        Self::CastBf16,
        Self::Bf16Operands,
        Self::ToBf16,
        Self::ToF32,
        Self::AutocastRegion,
    ];

    /// Exact `ojas_core::Backend` trait method name.
    pub const fn method_name(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::Budget => "budget",
            Self::Numerics => "numerics",
            Self::Upload => "upload",
            Self::Download => "download",
            Self::LendHost => "lend_host",
            Self::UploadFrom => "upload_from",
            Self::Permute => "permute",
            Self::EmbeddingForward => "embedding_forward",
            Self::EmbeddingBackward => "embedding_backward",
            Self::LinearForward => "linear_forward",
            Self::LinearBackward => "linear_backward",
            Self::LinearBackwardInput => "linear_backward_input",
            Self::LinearBackwardWeight => "linear_backward_weight",
            Self::RmsNormForward => "rms_norm_forward",
            Self::RmsNormBackward => "rms_norm_backward",
            Self::RopeHalfSplitForward => "rope_half_split_forward",
            Self::RopeHalfSplitBackward => "rope_half_split_backward",
            Self::RmsQkNormForward => "rms_qk_norm_forward",
            Self::RmsQkNormBackward => "rms_qk_norm_backward",
            Self::RmsQkvNormForward => "rms_qkv_norm_forward",
            Self::CausalSdpaForward => "causal_sdpa_forward",
            Self::CausalSdpaBackward => "causal_sdpa_backward",
            Self::CausalSdpaBackwardRecompute => "causal_sdpa_backward_recompute",
            Self::AttentionForward => "attention_forward",
            Self::AttentionForwardSaving => "attention_forward_saving",
            Self::AttentionBackward => "attention_backward",
            Self::PerHeadSigmoidGateForward => "per_head_sigmoid_gate_forward",
            Self::PerHeadSigmoidGateBackward => "per_head_sigmoid_gate_backward",
            Self::PerHeadSigmoidGateForwardSaving => "per_head_sigmoid_gate_forward_saving",
            Self::PerHeadSigmoidGateBackwardSaved => "per_head_sigmoid_gate_backward_saved",
            Self::ValueResidualBlendForward => "value_residual_blend_forward",
            Self::ValueResidualBlendBackward => "value_residual_blend_backward",
            Self::ChunkedGdnForward => "chunked_gdn_forward",
            Self::ChunkedGdnBackward => "chunked_gdn_backward",
            Self::CausalConv1dSiluForward => "causal_conv1d_silu_forward",
            Self::CausalConv1dSiluBackward => "causal_conv1d_silu_backward",
            Self::GatedRmsNormForward => "gated_rms_norm_forward",
            Self::GatedRmsNormBackward => "gated_rms_norm_backward",
            Self::RopePartialForward => "rope_partial_forward",
            Self::RopePartialBackward => "rope_partial_backward",
            Self::SigmoidForward => "sigmoid_forward",
            Self::SigmoidBackward => "sigmoid_backward",
            Self::GdnLogDecayForward => "gdn_log_decay_forward",
            Self::GdnLogDecayBackward => "gdn_log_decay_backward",
            Self::Conv2dForward => "conv2d_forward",
            Self::ConvTranspose2dForward => "conv_transpose2d_forward",
            Self::MaxPool2dForward => "max_pool2d_forward",
            Self::Conv2dBackward => "conv2d_backward",
            Self::ConvTranspose2dBackward => "conv_transpose2d_backward",
            Self::MaxPool2dBackward => "max_pool2d_backward",
            Self::AvgPool2dForward => "avg_pool2d_forward",
            Self::AvgPool2dBackward => "avg_pool2d_backward",
            Self::BatchNormForward => "batch_norm_forward",
            Self::BatchNormBackward => "batch_norm_backward",
            Self::InterpolateBilinearForward => "interpolate_bilinear_forward",
            Self::InterpolateBilinearBackward => "interpolate_bilinear_backward",
            Self::RopeInterleavedForward => "rope_interleaved_forward",
            Self::RopeInterleavedBackward => "rope_interleaved_backward",
            Self::SiluForward => "silu_forward",
            Self::SiluBackward => "silu_backward",
            Self::MulForward => "mul_forward",
            Self::MulBackward => "mul_backward",
            Self::ResidualAddForward => "residual_add_forward",
            Self::ResidualAddBackward => "residual_add_backward",
            Self::LayerNormForward => "layer_norm_forward",
            Self::LayerNormBackward => "layer_norm_backward",
            Self::ChannelLayerNormForward => "channel_layer_norm_forward",
            Self::ChannelLayerNormBackward => "channel_layer_norm_backward",
            Self::GroupNormForward => "group_norm_forward",
            Self::GroupNormBackward => "group_norm_backward",
            Self::GeluErfForward => "gelu_erf_forward",
            Self::GeluErfBackward => "gelu_erf_backward",
            Self::GeluTanhForward => "gelu_tanh_forward",
            Self::GeluTanhBackward => "gelu_tanh_backward",
            Self::ReluForward => "relu_forward",
            Self::ReluBackward => "relu_backward",
            Self::TanhForward => "tanh_forward",
            Self::TanhBackward => "tanh_backward",
            Self::ReduceSum => "reduce_sum",
            Self::ReduceSumBackward => "reduce_sum_backward",
            Self::ReduceMean => "reduce_mean",
            Self::ReduceMeanBackward => "reduce_mean_backward",
            Self::Concat => "concat",
            Self::Slice => "slice",
            Self::SliceBackward => "slice_backward",
            Self::Fill => "fill",
            Self::LinearBiasForward => "linear_bias_forward",
            Self::LinearBiasBackward => "linear_bias_backward",
            Self::BroadcastAddForward => "broadcast_add_forward",
            Self::BroadcastAddBackward => "broadcast_add_backward",
            Self::BroadcastMulForward => "broadcast_mul_forward",
            Self::BroadcastMulBackward => "broadcast_mul_backward",
            Self::ScaleForward => "scale_forward",
            Self::SoftmaxForward => "softmax_forward",
            Self::SoftmaxBackward => "softmax_backward",
            Self::SeqMeanForward => "seq_mean_forward",
            Self::SeqMeanBackward => "seq_mean_backward",
            Self::L2NormalizeForward => "l2_normalize_forward",
            Self::L2NormalizeBackward => "l2_normalize_backward",
            Self::CrossEntropyMeanForward => "cross_entropy_mean_forward",
            Self::CrossEntropyMeanBackward => "cross_entropy_mean_backward",
            Self::ClipGradNorm => "clip_grad_norm",
            Self::AdamwStep => "adamw_step",
            Self::MuonNs5Step => "muon_ns5_step",
            Self::OptimizerScratchBytes => "optimizer_scratch_bytes",
            Self::Sync => "sync",
            Self::AccumulateGrad => "accumulate_grad",
            Self::ScaleGrad => "scale_grad",
            Self::LinearCrossEntropyMean => "linear_cross_entropy_mean",
            Self::CachedAttentionForward => "cached_attention_forward",
            Self::KvCacheWrite => "kv_cache_write",
            Self::DequantAffineBf16 => "dequant_affine_bf16",
            Self::ArgmaxRows => "argmax_rows",
            Self::TopkRows => "topk_rows",
            Self::CastBf16 => "cast_bf16",
            Self::Bf16Operands => "bf16_operands",
            Self::ToBf16 => "to_bf16",
            Self::ToF32 => "to_f32",
            Self::AutocastRegion => "autocast_region",
        }
    }

    /// Look up an `OpKind` by its `ojas_core::Backend` method name.
    pub fn from_method_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|op| op.method_name() == name)
    }

    /// `true` when this op executes device compute (vs. host metadata/runtime).
    pub const fn is_compute(self) -> bool {
        !matches!(
            self,
            Self::Id
                | Self::Budget
                | Self::Numerics
                | Self::Upload
                | Self::Download
                | Self::LendHost
                | Self::UploadFrom
                | Self::OptimizerScratchBytes
                | Self::Sync
                | Self::Bf16Operands
                | Self::AutocastRegion
        )
    }
}
