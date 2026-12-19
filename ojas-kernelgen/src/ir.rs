//! Typed expression IR for pointwise, broadcast, and deterministic reduction GPU kernels.
//!
//! Scoped strictly to elementwise unary/binary/ternary/RNG kernels, broadcast binary ops,
//! deterministic fixed-chunk block reductions, axis reductions, and row-wise softmax.
//! Complex tiled kernels (GEMM, FlashAttention, Conv2d, multi-pass spatial norms) stay
//! hand-authored outside this IR.

use std::collections::HashMap;

/// Scalar value types supported by the shared IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// 32-bit IEEE-754 floating-point scalar.
    F32,
    /// Wide-range intermediate floating-point scalar (local intermediates only).
    ///
    /// Lowered to native `double` / `f64` on CUDA and Rust host mirrors, and to an
    /// extended-range `(mantissa: f32, exponent: i32)` representation on f32-only GPU
    /// targets (MSL and WGSL) to avoid intermediate overflow and underflow.
    ///
    /// Buffer bindings and kernel parameters must remain in `F32` (or integer types);
    /// [`validate_spec`] rejects `WideFloat` in buffers or parameters.
    WideFloat,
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
    /// Constant wide-range floating-point literal (finite).
    ConstWide(f64),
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
    /// Widen an `F32` expression to `WideFloat`.
    WidenF32(Box<Expr>),
    /// Narrow a `WideFloat` expression back to `F32`.
    NarrowF32(Box<Expr>),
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
    /// Check that a boolean domain predicate holds (raising the backend's deferred
    /// `OutOfRange` fault if `false`).
    CheckRange(Expr),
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
    /// Numerically stable row-wise log-softmax forward (`[rows, cols] -> [rows, cols]`).
    RowLogSoftmaxForward,
    /// Row-wise log-softmax backward (`dx = g - exp(y) * sum(g)`).
    RowLogSoftmaxBackward,
    /// Two-stage chunked NLL loss forward over `log_probs` `[rows, cols]` and `u32` `targets` `[rows]`.
    NllLossForward,
    /// NLL loss backward scattering `scale` to `[r, targets[r]]` and zero elsewhere.
    NllLossBackward,
    /// Configurable BCE forward (`pos_weight`, `weight`, `mask`, and `Mean`/`Sum`/`None` reduction).
    BceOptsForward {
        /// When `true`, inputs are logits; when `false`, inputs are probabilities in `[0, 1]`.
        from_logits: bool,
    },
    /// Configurable BCE backward (`pos_weight`, `weight`, `mask`, optional `grad_output`).
    BceOptsBackward {
        /// When `true`, inputs are logits; when `false`, inputs are probabilities in `[0, 1]`.
        from_logits: bool,
    },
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

/// Construct a finite wide-range floating-point literal [`Expr::ConstWide`].
pub fn wide_lit(v: f64) -> Expr {
    Expr::ConstWide(v)
}

/// Construct an explicit widen conversion from `F32` to `WideFloat` ([`Expr::WidenF32`]).
pub fn widen(e: Expr) -> Expr {
    Expr::WidenF32(Box::new(e))
}

/// Construct an explicit narrow conversion from `WideFloat` to `F32` ([`Expr::NarrowF32`]).
pub fn narrow(e: Expr) -> Expr {
    Expr::NarrowF32(Box::new(e))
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

/// Construct a `WideFloat` local binding statement [`Stmt::Let`].
pub fn let_wide(name: &'static str, value: Expr) -> Stmt {
    Stmt::Let {
        name,
        ty: ScalarType::WideFloat,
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

/// Construct a domain range guard statement [`Stmt::CheckRange`].
pub fn check_range(cond: Expr) -> Stmt {
    Stmt::CheckRange(cond)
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

/// Validate a [`KernelSpec`] for IR type invariants.
///
/// Enforces that `ScalarType::WideFloat` is restricted to local intermediates and never
/// appears in buffer bindings or kernel parameters, and verifies statement/expression types.
pub fn validate_spec(spec: &KernelSpec) -> Result<(), String> {
    for buf in &spec.buffers {
        if buf.ty == ScalarType::WideFloat {
            return Err(format!(
                "kernel `{}` buffer `{}` cannot use WideFloat; buffers must stay in F32",
                spec.op_name, buf.name
            ));
        }
    }
    for p in &spec.params {
        if p.ty == ScalarType::WideFloat {
            return Err(format!(
                "kernel `{}` param `{}` cannot use WideFloat; kernel params must stay in F32/U32",
                spec.op_name, p.name
            ));
        }
    }
    match &spec.kind {
        KernelKind::Elementwise { stmts } => {
            let mut env = HashMap::new();
            for stmt in stmts {
                validate_stmt(spec, stmt, &mut env)?;
            }
        }
        KernelKind::BlockReduceMean { map_stmts, term } => {
            let mut env = HashMap::new();
            for stmt in map_stmts {
                validate_stmt(spec, stmt, &mut env)?;
            }
            let term_ty = infer_expr_type(spec, term, &env)?;
            if term_ty != ScalarType::F32 {
                return Err(format!(
                    "kernel `{}` BlockReduceMean term must have type F32, got {term_ty:?}",
                    spec.op_name
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_stmt(
    spec: &KernelSpec,
    stmt: &Stmt,
    env: &mut HashMap<&'static str, ScalarType>,
) -> Result<(), String> {
    match stmt {
        Stmt::Let { name, ty, value } => {
            let inferred = infer_expr_type(spec, value, env)?;
            if inferred != *ty {
                return Err(format!(
                    "kernel `{}` let `{name}` declared as {ty:?} but initialized with {inferred:?}",
                    spec.op_name
                ));
            }
            env.insert(*name, *ty);
        }
        Stmt::CheckFinite(expr) => {
            let ty = infer_expr_type(spec, expr, env)?;
            if ty != ScalarType::F32 {
                return Err(format!(
                    "kernel `{}` CheckFinite requires F32 expression, got {ty:?}",
                    spec.op_name
                ));
            }
        }
        Stmt::CheckRange(expr) => {
            let ty = infer_expr_type(spec, expr, env)?;
            if ty != ScalarType::Bool {
                return Err(format!(
                    "kernel `{}` CheckRange requires Bool expression, got {ty:?}",
                    spec.op_name
                ));
            }
        }
        Stmt::Store { buf, value, .. } => {
            let decl = spec
                .buffers
                .iter()
                .find(|b| b.name == *buf && b.access == BufferAccess::Write)
                .ok_or_else(|| {
                    format!(
                        "kernel `{}` stores to unknown write buffer `{buf}`",
                        spec.op_name
                    )
                })?;
            let ty = infer_expr_type(spec, value, env)?;
            if ty != decl.ty {
                return Err(format!(
                    "kernel `{}` store to `{buf}` expects {:?}, got {ty:?}",
                    spec.op_name, decl.ty
                ));
            }
        }
    }
    Ok(())
}

/// Infer the [`ScalarType`] of an [`Expr`] given the enclosing [`KernelSpec`] and local variable map.
pub fn infer_expr_type(
    spec: &KernelSpec,
    expr: &Expr,
    env: &HashMap<&'static str, ScalarType>,
) -> Result<ScalarType, String> {
    match expr {
        Expr::Var(name) => env.get(name).copied().ok_or_else(|| {
            format!(
                "kernel `{}` references unbound local `{name}`",
                spec.op_name
            )
        }),
        Expr::Param(name) => spec
            .params
            .iter()
            .find(|p| p.name == *name)
            .map(|p| p.ty)
            .ok_or_else(|| {
                format!(
                    "kernel `{}` references unknown param `{name}`",
                    spec.op_name
                )
            }),
        Expr::ConstF32(_) | Expr::NanF32 => Ok(ScalarType::F32),
        Expr::ConstWide(v) => {
            if !v.is_finite() {
                return Err(format!(
                    "kernel `{}` ConstWide must be finite, got {v}",
                    spec.op_name
                ));
            }
            Ok(ScalarType::WideFloat)
        }
        Expr::ConstU32(_) => Ok(ScalarType::U32),
        Expr::ConstBool(_) => Ok(ScalarType::Bool),
        Expr::Load { buf } => spec
            .buffers
            .iter()
            .find(|b| b.name == *buf && b.access == BufferAccess::Read)
            .map(|b| b.ty)
            .ok_or_else(|| {
                format!(
                    "kernel `{}` loads from unknown read buffer `{buf}`",
                    spec.op_name
                )
            }),
        Expr::WidenF32(inner) => {
            let ty = infer_expr_type(spec, inner, env)?;
            if ty != ScalarType::F32 {
                return Err(format!(
                    "kernel `{}` WidenF32 requires F32 input, got {ty:?}",
                    spec.op_name
                ));
            }
            Ok(ScalarType::WideFloat)
        }
        Expr::NarrowF32(inner) => {
            let ty = infer_expr_type(spec, inner, env)?;
            if ty != ScalarType::WideFloat {
                return Err(format!(
                    "kernel `{}` NarrowF32 requires WideFloat input, got {ty:?}",
                    spec.op_name
                ));
            }
            Ok(ScalarType::F32)
        }
        Expr::Unary(op, inner) => {
            let ty = infer_expr_type(spec, inner, env)?;
            match op {
                UnaryOp::Not => {
                    if ty != ScalarType::Bool {
                        return Err(format!(
                            "kernel `{}` UnaryOp::Not requires Bool, got {ty:?}",
                            spec.op_name
                        ));
                    }
                    Ok(ScalarType::Bool)
                }
                UnaryOp::IsFinite => {
                    if ty != ScalarType::F32 {
                        return Err(format!(
                            "kernel `{}` UnaryOp::IsFinite requires F32, got {ty:?}",
                            spec.op_name
                        ));
                    }
                    Ok(ScalarType::Bool)
                }
                _ => Ok(ty),
            }
        }
        Expr::Binary(op, lhs, rhs) => {
            let lt = infer_expr_type(spec, lhs, env)?;
            let rt = infer_expr_type(spec, rhs, env)?;
            if lt != rt {
                return Err(format!(
                    "kernel `{}` BinaryOp::{op:?} operand type mismatch: {lt:?} vs {rt:?}",
                    spec.op_name
                ));
            }
            match op {
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::And
                | BinaryOp::Or => Ok(ScalarType::Bool),
                _ => Ok(lt),
            }
        }
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let ct = infer_expr_type(spec, cond, env)?;
            if ct != ScalarType::Bool {
                return Err(format!(
                    "kernel `{}` Select condition must be Bool, got {ct:?}",
                    spec.op_name
                ));
            }
            let tt = infer_expr_type(spec, then_val, env)?;
            let et = infer_expr_type(spec, else_val, env)?;
            if tt != et {
                return Err(format!(
                    "kernel `{}` Select branch type mismatch: {tt:?} vs {et:?}",
                    spec.op_name
                ));
            }
            Ok(tt)
        }
        Expr::SplitMix64Uniform { .. } => Ok(ScalarType::F32),
    }
}
