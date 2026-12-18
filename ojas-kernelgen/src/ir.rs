//! Typed expression IR for pointwise, broadcast, and deterministic reduction GPU kernels.
//!
//! Scoped strictly to elementwise unary/binary/ternary/RNG kernels, broadcast binary ops,
//! deterministic fixed-chunk block reductions, axis reductions, and row-wise softmax.
//! Complex tiled kernels (GEMM, FlashAttention, Conv2d, multi-pass spatial norms) stay
//! hand-authored outside this IR.

/// Scalar value types supported by the shared IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// 32-bit IEEE-754 floating-point scalar.
    F32,
    /// 32-bit unsigned integer scalar.
    U32,
    /// 64-bit unsigned integer scalar.
    U64,
    /// Boolean scalar.
    Bool,
}

/// Buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    /// Read-only input buffer binding.
    Read,
    /// Write-only output buffer binding.
    Write,
}

/// A typed buffer binding for a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDecl {
    /// Identifier of the buffer parameter in generated kernel signatures.
    pub name: &'static str,
    /// Element scalar type stored in the buffer.
    pub ty: ScalarType,
    /// Whether the kernel reads from or writes to this buffer.
    pub access: BufferAccess,
}

/// A scalar uniform / kernel parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParamDecl {
    /// Identifier of the scalar parameter in generated kernel signatures.
    pub name: &'static str,
    /// Scalar type of the parameter.
    pub ty: ScalarType,
}

/// Unary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Absolute value (`|x|`).
    Abs,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Natural exponential (`e^x`).
    Exp,
    /// Natural logarithm (`ln(x)`).
    Log,
    /// Hyperbolic tangent (`tanh(x)`).
    Tanh,
    /// Gauss error function (`erf(x)`).
    Erf,
    /// Logical negation (`!x`).
    Not,
    /// Finiteness predicate (`isfinite(x)`).
    IsFinite,
}

/// Binary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// Addition (`a + b`).
    Add,
    /// Subtraction (`a - b`).
    Sub,
    /// Multiplication (`a * b`).
    Mul,
    /// Division (`a / b`).
    Div,
    /// Minimum (`min(a, b)`).
    Min,
    /// Maximum (`max(a, b)`).
    Max,
    /// Exact-domain power `pow(base, exp)` with safe negative-base and integer-exponent handling.
    Pow,
    /// Equality comparison (`a == b`).
    Eq,
    /// Inequality comparison (`a != b`).
    Ne,
    /// Less-than comparison (`a < b`).
    Lt,
    /// Less-than-or-equal comparison (`a <= b`).
    Le,
    /// Greater-than comparison (`a > b`).
    Gt,
    /// Greater-than-or-equal comparison (`a >= b`).
    Ge,
    /// Logical conjunction (`a && b`).
    And,
    /// Logical disjunction (`a || b`).
    Or,
}

/// Typed expression tree inside a kernel body.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// Local variable bound by `Stmt::Let` or a kernel-kind implicit variable (e.g., `i`).
    Var(&'static str),
    /// Scalar uniform parameter declared in `KernelSpec::params`.
    Param(&'static str),
    /// Constant f32 literal (finite).
    ConstF32(f32),
    /// Constant IEEE-754 quiet NaN (used to signal domain violations like `div` by 0 or `sqrt(x < 0)`).
    NanF32,
    /// Constant u32 literal.
    ConstU32(u32),
    /// Constant bool literal.
    ConstBool(bool),
    /// Load element `i` (the current lane index) from a read buffer.
    Load {
        /// Name of the read buffer declared in [`KernelSpec::buffers`].
        buf: &'static str,
    },
    /// Unary operation.
    Unary(UnaryOp, Box<Expr>),
    /// Binary operation.
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// Conditional expression `if cond { then_val } else { else_val }`.
    Select {
        /// Boolean condition expression.
        cond: Box<Expr>,
        /// Value selected when `cond` evaluates to `true`.
        then_val: Box<Expr>,
        /// Value selected when `cond` evaluates to `false`.
        else_val: Box<Expr>,
    },
    /// Deterministic counter-based SplitMix64 uniform float in `[0, 1)` from `(base_u64, lane_index)`.
    ///
    /// Matches `ojas_core::splitmix64_counter(base, i) >> 40` divided by `2^24`.
    /// Lowered to native 64-bit integer arithmetic in MSL/CUDA/Rust and exact dual-`u32`
    /// emulated 64-bit arithmetic in WGSL.
    SplitMix64Uniform {
        /// Name of the `u32` scalar parameter carrying the low 32 bits of the 64-bit RNG base.
        base_lo_param: &'static str,
        /// Name of the `u32` scalar parameter carrying the high 32 bits of the 64-bit RNG base.
        base_hi_param: &'static str,
    },
}

/// Statements inside an elementwise kernel body.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// Local typed binding.
    Let {
        /// Local variable identifier.
        name: &'static str,
        /// Scalar type of the bound value.
        ty: ScalarType,
        /// Initializer expression.
        value: Expr,
    },
    /// Check that an expression is finite (raising the backend's deferred fault if not).
    CheckFinite(Expr),
    /// Store `value` to `buf[i]` (with optional finiteness check).
    Store {
        /// Name of the write buffer declared in [`KernelSpec::buffers`].
        buf: &'static str,
        /// Value expression written to `buf[i]`.
        value: Expr,
        /// When `true`, emit a finiteness check on `value` before storing.
        check_finite: bool,
    },
}

/// Broadcast binary operator kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BroadcastOp {
    /// Elementwise broadcast addition (`a + b`).
    Add,
    /// Elementwise broadcast multiplication (`a * b`).
    Mul,
}

/// Reduction kind for axis reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    /// Sum elements along the reduced axis.
    Sum,
    /// Arithmetic mean of elements along the reduced axis.
    Mean,
}

/// Which target backends should emit a given kernel spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetMask {
    /// Emit a WGSL shader entry point for `ojas-wgpu`.
    pub wgsl: bool,
    /// Emit an MSL shader entry point for `ojas-metal`.
    pub msl: bool,
    /// Emit an `#include`-free CUDA C entry point for `ojas-cuda`.
    pub cuda: bool,
    /// Emit a Rust host-mirror function in `generated_host`.
    pub rust: bool,
}

impl TargetMask {
    /// Emit for all four targets (WGSL, MSL, CUDA C, Rust host mirror).
    pub const ALL: Self = Self {
        wgsl: true,
        msl: true,
        cuda: true,
        rust: true,
    };

    /// Emit for CUDA C and Rust host mirror (ops already hand-implemented in WGSL/MSL).
    pub const CUDA_AND_RUST: Self = Self {
        wgsl: false,
        msl: false,
        cuda: true,
        rust: true,
    };
}

/// Regression loss family for two-pass max-rescaled `f32` block reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaledLossKind {
    /// Mean squared error: `mean((pred - target)^2)`.
    Mse,
    /// Mean absolute error: `mean(|pred - target|)`.
    L1,
    /// Huber loss with threshold parameter `delta`: `mean(huber(|pred - target|, delta))`.
    Huber,
}

/// Structural pattern of a generated kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelKind {
    /// 1D pointwise kernel over `n` elements (`i in 0..n`).
    Elementwise {
        /// Ordered statements executed per element `i`.
        stmts: Vec<Stmt>,
    },
    /// Two-stage deterministic fixed-chunk block reduction (`CHUNK = 4096`, `BLOCK = 256`)
    /// producing a scalar mean `sum(map(x0[i], x1[i], ...)) / n`.
    BlockReduceMean {
        /// Per-element map expression evaluated for each `i in 0..n`.
        map_stmts: Vec<Stmt>,
        /// Expression yielding the f32 term to accumulate for element `i`.
        term: Expr,
    },
    /// Two-pass max-rescaled deterministic fixed-chunk block reduction (`CHUNK = 4096`,
    /// `BLOCK = 256`) for regression losses over `(x0 = pred, x1 = target)`.
    ///
    /// Pass 1 computes `M = max_i |0.5 * pred[i] - 0.5 * target[i]|` across chunks so `M`
    /// never overflows even for opposite-sign `FLT_MAX` inputs. Pass 2 normalizes each
    /// difference by `M` (when `M > 0`), accumulates bounded `[0, 1]` terms in `f32`,
    /// divides by `n`, and rescales back in safe multiplication order.
    BlockReduceMaxScaledMean {
        /// Regression loss formula to apply.
        loss: ScaledLossKind,
    },
    /// General N-D broadcast binary forward (up to rank 8).
    BroadcastForward {
        /// Binary operation applied to broadcasted operands.
        op: BroadcastOp,
    },
    /// General N-D broadcast binary backward (deterministic reduction over broadcast axes).
    BroadcastBackward {
        /// Binary operation whose gradients are accumulated.
        op: BroadcastOp,
    },
    /// Axis reduction forward (`[outer, axis, inner] -> [outer, inner]`).
    AxisReduceForward {
        /// Reduction mode (`Sum` or `Mean`) applied along the reduced axis.
        kind: ReduceKind,
    },
    /// Axis reduction backward (`[outer, inner] -> [outer, axis, inner]`).
    AxisReduceBackward {
        /// Reduction mode (`Sum` or `Mean`) whose gradient is broadcast back.
        kind: ReduceKind,
    },
    /// Numerically stable row-wise softmax forward (`[rows, cols] -> [rows, cols]`).
    RowSoftmaxForward,
    /// Row-wise softmax backward (`dx = y * (g - dot(g, y))`).
    RowSoftmaxBackward,
}

/// Complete declarative specification of one kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSpec {
    /// Canonical op name (e.g. `"sub_forward"`).
    pub op_name: &'static str,
    /// Short base function identifier (e.g. `"sub_fwd"`).
    /// Emitters derive target names: WGSL `gen_<name>`, MSL `ojas_gen_<name>`, CUDA `qd_gen_<name>_f32`.
    pub kernel_name: &'static str,
    /// Human-readable one-line doc comment.
    pub doc: &'static str,
    /// Ordered buffer bindings (inputs first, then outputs).
    pub buffers: Vec<BufferDecl>,
    /// Ordered scalar parameters (beyond implicit `n` / shape metadata).
    pub params: Vec<ParamDecl>,
    /// Structural kind and body.
    pub kind: KernelKind,
    /// Targets that emit this kernel.
    pub targets: TargetMask,
}

// --- Ergonomic AST constructors ---

/// Construct a local variable reference [`Expr::Var`].
pub fn var(name: &'static str) -> Expr {
    Expr::Var(name)
}

/// Construct a scalar uniform parameter reference [`Expr::Param`].
pub fn param(name: &'static str) -> Expr {
    Expr::Param(name)
}

/// Construct a finite `f32` literal [`Expr::ConstF32`].
pub fn f32_lit(v: f32) -> Expr {
    Expr::ConstF32(v)
}

/// Construct a quiet `f32` NaN literal [`Expr::NanF32`].
pub fn nan_f32() -> Expr {
    Expr::NanF32
}

/// Construct a lane load [`Expr::Load`] from the named read buffer.
pub fn load(buf: &'static str) -> Expr {
    Expr::Load { buf }
}

/// Construct a unary expression [`Expr::Unary`].
pub fn unary(op: UnaryOp, e: Expr) -> Expr {
    Expr::Unary(op, Box::new(e))
}

/// Construct a binary expression [`Expr::Binary`].
pub fn binary(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::Binary(op, Box::new(a), Box::new(b))
}

/// Construct a conditional select expression [`Expr::Select`].
pub fn select(cond: Expr, then_val: Expr, else_val: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(cond),
        then_val: Box::new(then_val),
        else_val: Box::new(else_val),
    }
}

/// Construct an `f32` local binding statement [`Stmt::Let`].
pub fn let_f32(name: &'static str, value: Expr) -> Stmt {
    Stmt::Let {
        name,
        ty: ScalarType::F32,
        value,
    }
}

/// Construct a `bool` local binding statement [`Stmt::Let`].
pub fn let_bool(name: &'static str, value: Expr) -> Stmt {
    Stmt::Let {
        name,
        ty: ScalarType::Bool,
        value,
    }
}

/// Construct a finiteness guard statement [`Stmt::CheckFinite`].
pub fn check_finite(value: Expr) -> Stmt {
    Stmt::CheckFinite(value)
}

/// Construct a finite-checked buffer store statement [`Stmt::Store`].
pub fn store(buf: &'static str, value: Expr) -> Stmt {
    Stmt::Store {
        buf,
        value,
        check_finite: true,
    }
}

/// Declare a read-only `f32` buffer binding.
pub fn read_f32(name: &'static str) -> BufferDecl {
    BufferDecl {
        name,
        ty: ScalarType::F32,
        access: BufferAccess::Read,
    }
}

/// Declare a write-only `f32` buffer binding.
pub fn write_f32(name: &'static str) -> BufferDecl {
    BufferDecl {
        name,
        ty: ScalarType::F32,
        access: BufferAccess::Write,
    }
}

/// Declare an `f32` scalar kernel parameter.
pub fn param_f32(name: &'static str) -> ParamDecl {
    ParamDecl {
        name,
        ty: ScalarType::F32,
    }
}

/// Declare a `u32` scalar kernel parameter.
pub fn param_u32(name: &'static str) -> ParamDecl {
    ParamDecl {
        name,
        ty: ScalarType::U32,
    }
}
