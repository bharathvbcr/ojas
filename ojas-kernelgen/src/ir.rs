//! Typed expression IR for pointwise, broadcast, and deterministic reduction GPU kernels.
//!
//! Scoped strictly to elementwise unary/binary/ternary/RNG kernels, broadcast binary ops,
//! deterministic fixed-chunk block reductions, axis reductions, and row-wise softmax.
//! Complex tiled kernels (GEMM, FlashAttention, Conv2d, multi-pass spatial norms) stay
//! hand-authored outside this IR.

/// Scalar value types supported by the shared IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    F32,
    U32,
    U64,
    Bool,
}

/// Buffer access mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    Read,
    Write,
}

/// A typed buffer binding for a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDecl {
    pub name: &'static str,
    pub ty: ScalarType,
    pub access: BufferAccess,
}

/// A scalar uniform / kernel parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParamDecl {
    pub name: &'static str,
    pub ty: ScalarType,
}

/// Unary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Tanh,
    Erf,
    Not,
}

/// Binary scalar operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    /// Exact-domain power `pow(base, exp)` with safe negative-base and integer-exponent handling.
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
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
    Load { buf: &'static str },
    /// Unary operation.
    Unary(UnaryOp, Box<Expr>),
    /// Binary operation.
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    /// Conditional expression `if cond { then_val } else { else_val }`.
    Select {
        cond: Box<Expr>,
        then_val: Box<Expr>,
        else_val: Box<Expr>,
    },
    /// Deterministic counter-based SplitMix64 uniform float in `[0, 1)` from `(base_u64, lane_index)`.
    ///
    /// Matches `ojas_core::splitmix64_counter(base, i) >> 40` divided by `2^24`.
    /// Lowered to native 64-bit integer arithmetic in MSL/CUDA/Rust and exact dual-`u32`
    /// emulated 64-bit arithmetic in WGSL.
    SplitMix64Uniform {
        base_lo_param: &'static str,
        base_hi_param: &'static str,
    },
}

/// Statements inside an elementwise kernel body.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// Local typed binding.
    Let {
        name: &'static str,
        ty: ScalarType,
        value: Expr,
    },
    /// Check that an expression is finite (raising the backend's deferred fault if not).
    CheckFinite(Expr),
    /// Store `value` to `buf[i]` (with optional finiteness check).
    Store {
        buf: &'static str,
        value: Expr,
        check_finite: bool,
    },
}

/// Broadcast binary operator kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BroadcastOp {
    Add,
    Mul,
}

/// Reduction kind for axis reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Sum,
    Mean,
}

/// Which target backends should emit a given kernel spec.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetMask {
    pub wgsl: bool,
    pub msl: bool,
    pub cuda: bool,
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

/// Structural pattern of a generated kernel.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelKind {
    /// 1D pointwise kernel over `n` elements (`i in 0..n`).
    Elementwise { stmts: Vec<Stmt> },
    /// Two-stage deterministic fixed-chunk block reduction (`CHUNK = 4096`, `BLOCK = 256`)
    /// producing a scalar mean `sum(map(x0[i], x1[i], ...)) / n`.
    BlockReduceMean {
        /// Per-element map expression evaluated for each `i in 0..n`.
        map_stmts: Vec<Stmt>,
        /// Expression yielding the f32 term to accumulate for element `i`.
        term: Expr,
    },
    /// General N-D broadcast binary forward (up to rank 8).
    BroadcastForward { op: BroadcastOp },
    /// General N-D broadcast binary backward (deterministic reduction over broadcast axes).
    BroadcastBackward { op: BroadcastOp },
    /// Axis reduction forward (`[outer, axis, inner] -> [outer, inner]`).
    AxisReduceForward { kind: ReduceKind },
    /// Axis reduction backward (`[outer, inner] -> [outer, axis, inner]`).
    AxisReduceBackward { kind: ReduceKind },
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

pub fn var(name: &'static str) -> Expr {
    Expr::Var(name)
}

pub fn param(name: &'static str) -> Expr {
    Expr::Param(name)
}

pub fn f32_lit(v: f32) -> Expr {
    Expr::ConstF32(v)
}

pub fn nan_f32() -> Expr {
    Expr::NanF32
}

pub fn load(buf: &'static str) -> Expr {
    Expr::Load { buf }
}

pub fn unary(op: UnaryOp, e: Expr) -> Expr {
    Expr::Unary(op, Box::new(e))
}

pub fn binary(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::Binary(op, Box::new(a), Box::new(b))
}

pub fn select(cond: Expr, then_val: Expr, else_val: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(cond),
        then_val: Box::new(then_val),
        else_val: Box::new(else_val),
    }
}

pub fn let_f32(name: &'static str, value: Expr) -> Stmt {
    Stmt::Let {
        name,
        ty: ScalarType::F32,
        value,
    }
}

pub fn let_bool(name: &'static str, value: Expr) -> Stmt {
    Stmt::Let {
        name,
        ty: ScalarType::Bool,
        value,
    }
}

pub fn check_finite(value: Expr) -> Stmt {
    Stmt::CheckFinite(value)
}

pub fn store(buf: &'static str, value: Expr) -> Stmt {
    Stmt::Store {
        buf,
        value,
        check_finite: true,
    }
}

pub fn read_f32(name: &'static str) -> BufferDecl {
    BufferDecl {
        name,
        ty: ScalarType::F32,
        access: BufferAccess::Read,
    }
}

pub fn write_f32(name: &'static str) -> BufferDecl {
    BufferDecl {
        name,
        ty: ScalarType::F32,
        access: BufferAccess::Write,
    }
}

pub fn param_f32(name: &'static str) -> ParamDecl {
    ParamDecl {
        name,
        ty: ScalarType::F32,
    }
}

pub fn param_u32(name: &'static str) -> ParamDecl {
    ParamDecl {
        name,
        ty: ScalarType::U32,
    }
}
