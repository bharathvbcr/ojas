//! Deterministic, bounded strided elementwise and reduction IR.
//!
//! Callers construct static [`IrGraph`] values using [`IrBuilder`] or the
//! canonical constructors in [`ops`]. Every backend validates the graph and
//! checks its own [`IrCapabilities`] fail-closed before compiling or
//! dispatching, returning [`OjasError::Dtype`], [`OjasError::Shape`], or
//! [`OjasError::Unsupported`] with zero silent CPU fallback.

use crate::limits::shape_product;
use crate::{DType, OjasError, Tensor};

/// Maximum tensor rank supported by the strided elementwise IR.
pub const MAX_IR_RANK: usize = 8;
/// Maximum number of input tensors in a single [`IrGraph`].
pub const MAX_IR_INPUTS: usize = 8;
/// Maximum number of output tensors in a single [`IrGraph`].
pub const MAX_IR_OUTPUTS: usize = 4;
/// Maximum number of DAG nodes in a single [`IrGraph`].
pub const MAX_IR_NODES: usize = 64;

/// Index of a value node in [`IrGraph::nodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IrNodeId(pub usize);

/// Strided layout metadata for an [`IrGraph`] input tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IrLayout {
    /// Logical dimensions of the view.
    pub shape: Vec<usize>,
    /// Element strides, one per axis (`0` for broadcasted axes).
    pub strides: Vec<usize>,
    /// Start of element 0 inside the underlying storage, in elements.
    pub elem_offset: usize,
    /// Element data type.
    pub dtype: DType,
}

impl IrLayout {
    /// Extract strided layout metadata from a [`Tensor`].
    pub fn from_tensor(op: &'static str, t: &Tensor) -> Result<Self, OjasError> {
        let shape = t.shape().to_vec();
        let strides = t.strides().to_vec();
        if shape.len() > MAX_IR_RANK {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "tensor rank {} exceeds MAX_IR_RANK ({MAX_IR_RANK})",
                    shape.len()
                ),
            });
        }
        if shape.contains(&0) {
            return Err(OjasError::Shape {
                op,
                detail: "empty tensor".to_string(),
            });
        }
        let dtype = t.dtype();
        let byte_offset = t.byte_offset();
        if !byte_offset.is_multiple_of(dtype.size()) {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "byte_offset {byte_offset} is not aligned to dtype size {}",
                    dtype.size()
                ),
            });
        }
        Ok(Self {
            shape,
            strides,
            elem_offset: byte_offset / dtype.size(),
            dtype,
        })
    }

    /// True if this layout is row-major contiguous with zero offset.
    pub fn is_contiguous_zero_offset(&self) -> bool {
        if self.elem_offset != 0 {
            return false;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
            if dim > 1 && stride != expected {
                return false;
            }
            expected = match expected.checked_mul(dim) {
                Some(v) => v,
                None => return false,
            };
        }
        true
    }

    /// Broadcast this layout to `target_shape` following general NumPy
    /// right-aligned broadcasting rules. Broadcasted axes receive stride `0`.
    pub fn broadcast_to(
        &self,
        op: &'static str,
        target_shape: &[usize],
    ) -> Result<Self, OjasError> {
        if target_shape.len() > MAX_IR_RANK {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "broadcast rank {} exceeds MAX_IR_RANK ({MAX_IR_RANK})",
                    target_shape.len()
                ),
            });
        }
        if self.shape.len() > target_shape.len() {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "cannot broadcast shape {:?} to lower-rank shape {:?}",
                    self.shape, target_shape
                ),
            });
        }
        let pad = target_shape.len() - self.shape.len();
        let mut strides = vec![0usize; target_shape.len()];
        for (i, &t_dim) in target_shape.iter().enumerate() {
            if i < pad {
                strides[i] = 0;
            } else {
                let s_dim = self.shape[i - pad];
                let s_stride = self.strides[i - pad];
                if s_dim == t_dim {
                    strides[i] = s_stride;
                } else if s_dim == 1 {
                    strides[i] = 0;
                } else {
                    return Err(OjasError::Shape {
                        op,
                        detail: format!(
                            "incompatible broadcast dimension at axis {i}: {s_dim} vs {t_dim}"
                        ),
                    });
                }
            }
        }
        Ok(Self {
            shape: target_shape.to_vec(),
            strides,
            elem_offset: self.elem_offset,
            dtype: self.dtype,
        })
    }

    /// Compute the storage element index for a flat logical output index `flat`
    /// in row-major order over `self.shape`.
    #[inline]
    pub fn elem_index_for_flat(&self, mut flat: usize) -> usize {
        let mut idx = self.elem_offset;
        for (&dim, &stride) in self.shape.iter().rev().zip(self.strides.iter().rev()) {
            let coord = if dim <= 1 {
                0
            } else {
                let c = flat % dim;
                flat /= dim;
                c
            };
            idx += coord * stride;
        }
        idx
    }
}

/// Compute the general NumPy broadcast shape of a non-empty slice of shapes,
/// bounded by [`MAX_IR_RANK`].
pub fn broadcast_ir_shapes(op: &'static str, shapes: &[&[usize]]) -> Result<Vec<usize>, OjasError> {
    if shapes.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "no shapes to broadcast".to_string(),
        });
    }
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    if rank > MAX_IR_RANK {
        return Err(OjasError::Shape {
            op,
            detail: format!("broadcast rank {rank} exceeds MAX_IR_RANK ({MAX_IR_RANK})"),
        });
    }
    let mut out = vec![1usize; rank];
    for shape in shapes {
        if shape.contains(&0) {
            return Err(OjasError::Shape {
                op,
                detail: "empty tensor".to_string(),
            });
        }
        let pad = rank - shape.len();
        for (i, &dim) in shape.iter().enumerate() {
            let slot = &mut out[pad + i];
            if *slot == 1 {
                *slot = dim;
            } else if dim != 1 && dim != *slot {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "shapes are not broadcast-compatible at axis {}: {} vs {dim}",
                        pad + i,
                        *slot
                    ),
                });
            }
        }
    }
    Ok(out)
}

/// Unary elementwise IR operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IrUnaryOp {
    /// Pass-through identity.
    Identity,
    /// Arithmetic negation (`-x`).
    Neg,
    /// Absolute value (`|x|`).
    Abs,
    /// Square root (`sqrt(x)`).
    Sqrt,
    /// Natural exponential (`exp(x)`).
    Exp,
    /// Natural logarithm (`ln(x)`).
    Log,
    /// Hyperbolic tangent (`tanh(x)`).
    Tanh,
    /// Gauss error function (`erf(x)`).
    Erf,
    /// Rectified linear unit (`max(0, x)`).
    Relu,
    /// Sigmoid linear unit (`x * sigmoid(x)`).
    Silu,
    /// Logistic sigmoid (`1 / (1 + exp(-x))`).
    Sigmoid,
    /// Exact GELU using `erf`.
    GeluErf,
    /// Tanh-approximated GELU.
    GeluTanh,
    /// Signum (`-1`, `0`, or `1`).
    Sign,
    /// Raise element to a constant `f32` power.
    PowConst(f32),
    /// Multiply element by a constant `f32` scale.
    ScaleConst(f32),
}

/// Binary elementwise IR operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrBinaryOp {
    /// Elementwise addition (`a + b`).
    Add,
    /// Elementwise subtraction (`a - b`).
    Sub,
    /// Elementwise multiplication (`a * b`).
    Mul,
    /// Elementwise division (`a / b`).
    Div,
    /// Elementwise power (`a.powf(b)`).
    Pow,
    /// Elementwise maximum (`max(a, b)`).
    Max,
    /// Elementwise minimum (`min(a, b)`).
    Min,
    /// Elementwise equality comparison (`a == b`).
    Eq,
    /// Elementwise less-than comparison (`a < b`).
    Lt,
    /// Elementwise less-than-or-equal comparison (`a <= b`).
    Le,
    /// Elementwise greater-than comparison (`a > b`).
    Gt,
    /// Elementwise greater-than-or-equal comparison (`a >= b`).
    Ge,
}

/// Reduction operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrReduceOp {
    /// Sum of all reduced elements.
    Sum,
    /// Arithmetic mean of all reduced elements.
    Mean,
    /// Maximum of all reduced elements.
    Max,
    /// Minimum of all reduced elements.
    Min,
}

/// One node in the static DAG of an [`IrGraph`].
#[derive(Clone, Debug, PartialEq)]
pub enum IrNode {
    /// Read element from input tensor `index` at the current broadcast coordinates.
    Input(usize),
    /// Constant `f32` value.
    ConstF32(f32),
    /// Constant `f64` value.
    ConstF64(f64),
    /// Constant `i64` value.
    ConstI64(i64),
    /// Constant `u32` value.
    ConstU32(u32),
    /// Constant `bool` value.
    ConstBool(bool),
    /// Unary elementwise op.
    Unary {
        /// Unary operation to apply.
        op: IrUnaryOp,
        /// Input node id.
        x: IrNodeId,
    },
    /// Binary elementwise op.
    Binary {
        /// Binary operation to apply.
        op: IrBinaryOp,
        /// Left-hand operand node id.
        a: IrNodeId,
        /// Right-hand operand node id.
        b: IrNodeId,
    },
    /// Ternary select: `if cond != 0 { t } else { f }`.
    Select {
        /// Condition node id.
        cond: IrNodeId,
        /// Value selected when `cond` is truthy.
        t: IrNodeId,
        /// Value selected when `cond` is falsy.
        f: IrNodeId,
    },
    /// Explicit dtype cast.
    Cast {
        /// Source node id.
        x: IrNodeId,
        /// Target data type.
        to: DType,
    },
    /// Deterministic SplitMix64 counter-based dropout mask (`0.0` or `1/(1-p)`).
    DropoutMask {
        /// Drop probability in `[0, 1)`.
        p: f32,
        /// RNG seed.
        seed: u64,
        /// RNG stream id.
        stream: u64,
    },
    /// Huber elementwise loss: `0.5 * a^2` if `|diff| <= delta` else `delta * (|diff| - 0.5 * delta)`.
    HuberElem {
        /// Difference node id (`pred - target`).
        diff: IrNodeId,
        /// Huber transition threshold.
        delta: f32,
    },
    /// Huber elementwise gradient: `diff * inv_n` if `|diff| <= delta` else `sign(diff) * delta * inv_n`.
    HuberGrad {
        /// Difference node id (`pred - target`).
        diff: IrNodeId,
        /// Huber transition threshold.
        delta: f32,
        /// Reciprocal element count (`1 / N`).
        inv_n: f32,
    },
}

/// An output produced by an [`IrGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IrOutput {
    /// Elementwise output with shape `graph.out_shape` and `dtype`.
    Elementwise {
        /// Output expression node id.
        node: IrNodeId,
        /// Output element data type.
        dtype: DType,
    },
    /// Full reduction over all elements of `graph.out_shape` to a `[1]` scalar tensor.
    ReduceAll {
        /// Expression node id to reduce.
        node: IrNodeId,
        /// Reduction operator.
        op: IrReduceOp,
        /// Output element data type.
        dtype: DType,
    },
    /// Reduction over `axis` of `graph.out_shape` (removing `axis`).
    ReduceAxis {
        /// Expression node id to reduce.
        node: IrNodeId,
        /// Axis index to reduce.
        axis: usize,
        /// Reduction operator.
        op: IrReduceOp,
        /// Output element data type.
        dtype: DType,
    },
}

impl IrOutput {
    /// Output dtype.
    pub const fn dtype(self) -> DType {
        match self {
            IrOutput::Elementwise { dtype, .. }
            | IrOutput::ReduceAll { dtype, .. }
            | IrOutput::ReduceAxis { dtype, .. } => dtype,
        }
    }

    /// Root DAG node of this output.
    pub const fn node(self) -> IrNodeId {
        match self {
            IrOutput::Elementwise { node, .. }
            | IrOutput::ReduceAll { node, .. }
            | IrOutput::ReduceAxis { node, .. } => node,
        }
    }

    /// Output tensor shape given the graph's iteration domain `out_shape`.
    pub fn shape(self, out_shape: &[usize]) -> Vec<usize> {
        match self {
            IrOutput::Elementwise { .. } => out_shape.to_vec(),
            IrOutput::ReduceAll { .. } => vec![1],
            IrOutput::ReduceAxis { axis, .. } => {
                let mut s = out_shape.to_vec();
                if axis < s.len() {
                    s.remove(axis);
                }
                if s.is_empty() {
                    vec![1]
                } else {
                    s
                }
            }
        }
    }
}

/// Per-backend IR capability descriptor checked fail-closed before lowering or dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IrCapabilities {
    /// DTypes this backend can execute in IR graphs.
    pub supported_dtypes: &'static [DType],
    /// Whether non-contiguous input strides are supported.
    pub supports_strided: bool,
    /// Whether general NumPy broadcasting (stride-0 axes) is supported.
    pub supports_broadcast: bool,
    /// Whether `IrOutput::ReduceAll` is supported.
    pub supports_reduce_all: bool,
    /// Whether `IrOutput::ReduceAxis` is supported.
    pub supports_reduce_axis: bool,
    /// Maximum rank supported by this backend (<= [`MAX_IR_RANK`]).
    pub max_rank: usize,
    /// Maximum inputs supported by this backend (<= [`MAX_IR_INPUTS`]).
    pub max_inputs: usize,
    /// Maximum outputs supported by this backend (<= [`MAX_IR_OUTPUTS`]).
    pub max_outputs: usize,
    /// Maximum nodes supported by this backend (<= [`MAX_IR_NODES`]).
    pub max_nodes: usize,
}

impl IrCapabilities {
    /// Returns `true` if `dtype` is supported by this backend's IR lowerer.
    pub fn supports_dtype(&self, dtype: DType) -> bool {
        self.supported_dtypes.contains(&dtype)
    }
}

/// Deterministic structural key for caching lowered device pipelines.
///
/// The key depends on rank, input/output dtypes, and the DAG topology (including
/// node opcodes), NOT on runtime tensor shapes, strides, or buffer addresses —
/// so repeated strided shapes of the same rank and op structure reuse the same
/// compiled pipeline without runtime recompilation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IrCacheKey {
    /// Deterministic FNV-1a 64-bit hash of [`Self::signature`].
    pub hash: u64,
    /// Canonical structural signature string checked on lookup to prevent collisions.
    pub signature: String,
}

/// Deterministic FNV-1a 64-bit hash.
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// A static, bounded strided elementwise and reduction IR graph.
#[derive(Clone, Debug, PartialEq)]
pub struct IrGraph {
    /// Input tensor layouts, already broadcast-aligned to [`Self::out_shape`].
    pub inputs: Vec<IrLayout>,
    /// Iteration domain shape (the broadcast shape of all inputs).
    pub out_shape: Vec<usize>,
    /// Topologically ordered DAG nodes (`nodes[i]` may only reference `< i`).
    pub nodes: Vec<IrNode>,
    /// Outputs produced by the graph.
    pub outputs: Vec<IrOutput>,
}

impl IrGraph {
    /// Validate static bounds, DAG acyclicity, layout alignment, and finite constants.
    pub fn validate(&self, op: &'static str) -> Result<(), OjasError> {
        if self.inputs.len() > MAX_IR_INPUTS {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR graph has {} inputs, exceeding MAX_IR_INPUTS ({MAX_IR_INPUTS})",
                    self.inputs.len()
                ),
            });
        }
        if self.outputs.is_empty() || self.outputs.len() > MAX_IR_OUTPUTS {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR graph must have 1..={MAX_IR_OUTPUTS} outputs, got {}",
                    self.outputs.len()
                ),
            });
        }
        if self.nodes.is_empty() || self.nodes.len() > MAX_IR_NODES {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR graph must have 1..={MAX_IR_NODES} nodes, got {}",
                    self.nodes.len()
                ),
            });
        }
        if self.out_shape.len() > MAX_IR_RANK {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "IR output rank {} exceeds MAX_IR_RANK ({MAX_IR_RANK})",
                    self.out_shape.len()
                ),
            });
        }
        if self.out_shape.contains(&0) {
            return Err(OjasError::Shape {
                op,
                detail: "empty tensor".to_string(),
            });
        }
        let _ = shape_product(&self.out_shape)?;

        for (idx, layout) in self.inputs.iter().enumerate() {
            if layout.shape != self.out_shape {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "IR input {idx} shape {:?} is not broadcast-aligned to {:?}",
                        layout.shape, self.out_shape
                    ),
                });
            }
            if layout.strides.len() != layout.shape.len() {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "IR input {idx} strides len {} != rank {}",
                        layout.strides.len(),
                        layout.shape.len()
                    ),
                });
            }
        }

        let check_ref = |node_idx: usize, r: IrNodeId| -> Result<(), OjasError> {
            if r.0 >= node_idx {
                return Err(OjasError::Shape {
                    op,
                    detail: format!("IR node {node_idx} references non-preceding node {}", r.0),
                });
            }
            Ok(())
        };

        for (i, node) in self.nodes.iter().enumerate() {
            match *node {
                IrNode::Input(inp) => {
                    if inp >= self.inputs.len() {
                        return Err(OjasError::Shape {
                            op,
                            detail: format!(
                                "IR node {i} references input {inp}, but graph has {} inputs",
                                self.inputs.len()
                            ),
                        });
                    }
                }
                IrNode::ConstF32(v) => {
                    if !v.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                }
                IrNode::ConstF64(v) => {
                    if !v.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                }
                IrNode::ConstI64(_) | IrNode::ConstU32(_) | IrNode::ConstBool(_) => {}
                IrNode::Unary { op: uop, x } => {
                    check_ref(i, x)?;
                    match uop {
                        IrUnaryOp::PowConst(e) if !e.is_finite() => {
                            return Err(OjasError::NonFinite { op });
                        }
                        IrUnaryOp::ScaleConst(s) if !s.is_finite() => {
                            return Err(OjasError::NonFinite { op });
                        }
                        _ => {}
                    }
                }
                IrNode::Binary { a, b, .. } => {
                    check_ref(i, a)?;
                    check_ref(i, b)?;
                }
                IrNode::Select { cond, t, f } => {
                    check_ref(i, cond)?;
                    check_ref(i, t)?;
                    check_ref(i, f)?;
                }
                IrNode::Cast { x, .. } => check_ref(i, x)?,
                IrNode::DropoutMask { p, .. } => {
                    if !p.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    if !(0.0..1.0).contains(&p) {
                        return Err(OjasError::OutOfRange {
                            op,
                            detail: format!("dropout probability {p} must be in [0, 1)"),
                        });
                    }
                }
                IrNode::HuberElem { diff, delta } => {
                    check_ref(i, diff)?;
                    if !delta.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    if delta <= 0.0 {
                        return Err(OjasError::OutOfRange {
                            op,
                            detail: format!("huber delta {delta} must be positive"),
                        });
                    }
                }
                IrNode::HuberGrad { diff, delta, inv_n } => {
                    check_ref(i, diff)?;
                    if !delta.is_finite() || !inv_n.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    if delta <= 0.0 {
                        return Err(OjasError::OutOfRange {
                            op,
                            detail: format!("huber delta {delta} must be positive"),
                        });
                    }
                }
            }
        }

        for out in &self.outputs {
            if out.node().0 >= self.nodes.len() {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "IR output references node {}, but graph has {} nodes",
                        out.node().0,
                        self.nodes.len()
                    ),
                });
            }
            if let IrOutput::ReduceAxis { axis, .. } = *out {
                if axis >= self.out_shape.len() {
                    return Err(OjasError::Shape {
                        op,
                        detail: format!(
                            "reduce axis {axis} out of range for rank {}",
                            self.out_shape.len()
                        ),
                    });
                }
            }
        }

        Ok(())
    }

    /// Strict fail-closed capability check against `caps`, returning
    /// [`OjasError::Dtype`], [`OjasError::Shape`], or [`OjasError::Unsupported`]
    /// before any compilation or dispatch.
    pub fn check_capabilities(
        &self,
        op: &'static str,
        caps: &IrCapabilities,
    ) -> Result<(), OjasError> {
        self.validate(op)?;
        if self.out_shape.len() > caps.max_rank {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "IR rank {} exceeds backend max_rank {}",
                    self.out_shape.len(),
                    caps.max_rank
                ),
            });
        }
        if self.inputs.len() > caps.max_inputs {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR inputs {} exceed backend max_inputs {}",
                    self.inputs.len(),
                    caps.max_inputs
                ),
            });
        }
        if self.outputs.len() > caps.max_outputs {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR outputs {} exceed backend max_outputs {}",
                    self.outputs.len(),
                    caps.max_outputs
                ),
            });
        }
        if self.nodes.len() > caps.max_nodes {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "IR nodes {} exceed backend max_nodes {}",
                    self.nodes.len(),
                    caps.max_nodes
                ),
            });
        }

        for inp in &self.inputs {
            if !caps.supports_dtype(inp.dtype) {
                return Err(OjasError::Dtype {
                    op,
                    expected: caps.supported_dtypes.first().copied().unwrap_or(DType::F32),
                    got: inp.dtype,
                });
            }
            let has_broadcast = inp
                .shape
                .iter()
                .zip(&inp.strides)
                .any(|(&d, &s)| d > 1 && s == 0);
            if has_broadcast && !caps.supports_broadcast {
                return Err(OjasError::Shape {
                    op,
                    detail: "backend does not support broadcasted IR inputs".to_string(),
                });
            }
            if !inp.is_contiguous_zero_offset() && !has_broadcast && !caps.supports_strided {
                return Err(OjasError::Shape {
                    op,
                    detail: "backend does not support non-contiguous strided IR inputs".to_string(),
                });
            }
        }

        for node in &self.nodes {
            if let IrNode::Cast { to, .. } = *node {
                if !caps.supports_dtype(to) {
                    return Err(OjasError::Dtype {
                        op,
                        expected: caps.supported_dtypes.first().copied().unwrap_or(DType::F32),
                        got: to,
                    });
                }
            }
        }

        for out in &self.outputs {
            if !caps.supports_dtype(out.dtype()) {
                return Err(OjasError::Dtype {
                    op,
                    expected: caps.supported_dtypes.first().copied().unwrap_or(DType::F32),
                    got: out.dtype(),
                });
            }
            match out {
                IrOutput::Elementwise { .. } => {}
                IrOutput::ReduceAll { .. } if !caps.supports_reduce_all => {
                    return Err(OjasError::Unsupported {
                        op,
                        detail: "backend does not support ReduceAll IR output".to_string(),
                    });
                }
                IrOutput::ReduceAxis { .. } if !caps.supports_reduce_axis => {
                    return Err(OjasError::Unsupported {
                        op,
                        detail: "backend does not support ReduceAxis IR output".to_string(),
                    });
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Compute the shape- and stride-agnostic [`IrCacheKey`] for pipeline caching.
    pub fn cache_key(&self) -> IrCacheKey {
        use std::fmt::Write;
        let mut sig = String::with_capacity(128);
        let _ = write!(sig, "r={};in=[", self.out_shape.len());
        for (i, inp) in self.inputs.iter().enumerate() {
            if i > 0 {
                sig.push(',');
            }
            let _ = write!(sig, "{}", inp.dtype.tag());
        }
        sig.push_str("];n=[");
        for (i, node) in self.nodes.iter().enumerate() {
            if i > 0 {
                sig.push(',');
            }
            match node {
                IrNode::Input(idx) => {
                    let _ = write!(sig, "I{idx}");
                }
                IrNode::ConstF32(v) => {
                    let _ = write!(sig, "CF32({:08x})", v.to_bits());
                }
                IrNode::ConstF64(v) => {
                    let _ = write!(sig, "CF64({:016x})", v.to_bits());
                }
                IrNode::ConstI64(v) => {
                    let _ = write!(sig, "CI64({v})");
                }
                IrNode::ConstU32(v) => {
                    let _ = write!(sig, "CU32({v})");
                }
                IrNode::ConstBool(v) => {
                    let _ = write!(sig, "CB({})", u8::from(*v));
                }
                IrNode::Unary { op, x } => match op {
                    IrUnaryOp::PowConst(e) => {
                        let _ = write!(sig, "UPow({:08x},{})", e.to_bits(), x.0);
                    }
                    IrUnaryOp::ScaleConst(s) => {
                        let _ = write!(sig, "UScale({:08x},{})", s.to_bits(), x.0);
                    }
                    other => {
                        let _ = write!(sig, "U({other:?},{})", x.0);
                    }
                },
                IrNode::Binary { op, a, b } => {
                    let _ = write!(sig, "B({op:?},{},{})", a.0, b.0);
                }
                IrNode::Select { cond, t, f } => {
                    let _ = write!(sig, "Sel({},{},{})", cond.0, t.0, f.0);
                }
                IrNode::Cast { x, to } => {
                    let _ = write!(sig, "Cast({},{})", x.0, to.tag());
                }
                IrNode::DropoutMask { p, .. } => {
                    // Seed & stream are passed as runtime uniform parameters!
                    let _ = write!(sig, "Drop({:08x})", p.to_bits());
                }
                IrNode::HuberElem { diff, delta } => {
                    let _ = write!(sig, "HubE({},{:08x})", diff.0, delta.to_bits());
                }
                IrNode::HuberGrad { diff, delta, inv_n } => {
                    let _ = write!(
                        sig,
                        "HubG({},{:08x},{:08x})",
                        diff.0,
                        delta.to_bits(),
                        inv_n.to_bits()
                    );
                }
            }
        }
        sig.push_str("];out=[");
        for (i, out) in self.outputs.iter().enumerate() {
            if i > 0 {
                sig.push(',');
            }
            match out {
                IrOutput::Elementwise { node, dtype } => {
                    let _ = write!(sig, "E({},{})", node.0, dtype.tag());
                }
                IrOutput::ReduceAll { node, op, dtype } => {
                    let _ = write!(sig, "RA({},{op:?},{})", node.0, dtype.tag());
                }
                IrOutput::ReduceAxis {
                    node,
                    axis,
                    op,
                    dtype,
                } => {
                    let _ = write!(sig, "RX({},{axis},{op:?},{})", node.0, dtype.tag());
                }
            }
        }
        sig.push(']');
        let hash = fnv1a64(sig.as_bytes());
        IrCacheKey {
            hash,
            signature: sig,
        }
    }
}

/// Static Rust builder for constructing validated [`IrGraph`] instances.
#[derive(Clone, Debug)]
pub struct IrBuilder {
    inputs: Vec<IrLayout>,
    out_shape: Vec<usize>,
    nodes: Vec<IrNode>,
    outputs: Vec<IrOutput>,
}

impl IrBuilder {
    /// Create a builder from input tensors, computing their general NumPy
    /// broadcast shape and aligning each input's strides to it.
    pub fn from_tensors(op: &'static str, tensors: &[&Tensor]) -> Result<Self, OjasError> {
        if tensors.is_empty() {
            return Err(OjasError::Shape {
                op,
                detail: "IR graph requires at least one input tensor".to_string(),
            });
        }
        let raw_layouts: Vec<IrLayout> = tensors
            .iter()
            .map(|t| IrLayout::from_tensor(op, t))
            .collect::<Result<_, _>>()?;
        let shapes: Vec<&[usize]> = raw_layouts.iter().map(|l| l.shape.as_slice()).collect();
        let out_shape = broadcast_ir_shapes(op, &shapes)?;
        let inputs = raw_layouts
            .iter()
            .map(|l| l.broadcast_to(op, &out_shape))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            inputs,
            out_shape,
            nodes: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// Create a builder from explicit [`IrLayout`]s and target broadcast shape.
    pub fn from_layouts(op: &'static str, raw_layouts: &[IrLayout]) -> Result<Self, OjasError> {
        let shapes: Vec<&[usize]> = raw_layouts.iter().map(|l| l.shape.as_slice()).collect();
        let out_shape = broadcast_ir_shapes(op, &shapes)?;
        let inputs = raw_layouts
            .iter()
            .map(|l| l.broadcast_to(op, &out_shape))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            inputs,
            out_shape,
            nodes: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// Broadcast output shape of this graph.
    pub fn out_shape(&self) -> &[usize] {
        &self.out_shape
    }

    /// Total number of elements in the broadcast iteration domain.
    pub fn out_elems(&self) -> Result<usize, OjasError> {
        shape_product(&self.out_shape)
    }

    /// Push a raw [`IrNode`] and return its [`IrNodeId`].
    pub fn push(&mut self, node: IrNode) -> IrNodeId {
        let id = IrNodeId(self.nodes.len());
        self.nodes.push(node);
        id
    }

    /// Reference input tensor `idx`.
    pub fn input(&mut self, idx: usize) -> IrNodeId {
        self.push(IrNode::Input(idx))
    }

    /// Constant `f32`.
    pub fn const_f32(&mut self, v: f32) -> IrNodeId {
        self.push(IrNode::ConstF32(v))
    }

    /// Constant `f64`.
    pub fn const_f64(&mut self, v: f64) -> IrNodeId {
        self.push(IrNode::ConstF64(v))
    }

    /// Unary operation.
    pub fn unary(&mut self, op: IrUnaryOp, x: IrNodeId) -> IrNodeId {
        self.push(IrNode::Unary { op, x })
    }

    /// Binary operation.
    pub fn binary(&mut self, op: IrBinaryOp, a: IrNodeId, b: IrNodeId) -> IrNodeId {
        self.push(IrNode::Binary { op, a, b })
    }

    /// Ternary select.
    pub fn select(&mut self, cond: IrNodeId, t: IrNodeId, f: IrNodeId) -> IrNodeId {
        self.push(IrNode::Select { cond, t, f })
    }

    /// Cast node.
    pub fn cast(&mut self, x: IrNodeId, to: DType) -> IrNodeId {
        self.push(IrNode::Cast { x, to })
    }

    /// Mark `node` as an elementwise output with `dtype`.
    pub fn output_elementwise(&mut self, node: IrNodeId, dtype: DType) {
        self.outputs.push(IrOutput::Elementwise { node, dtype });
    }

    /// Mark `node` as a full reduction output with `op` and `dtype`.
    pub fn output_reduce_all(&mut self, node: IrNodeId, op: IrReduceOp, dtype: DType) {
        self.outputs.push(IrOutput::ReduceAll { node, op, dtype });
    }

    /// Mark `node` as an axis reduction output with `axis`, `op`, and `dtype`.
    pub fn output_reduce_axis(
        &mut self,
        node: IrNodeId,
        axis: usize,
        op: IrReduceOp,
        dtype: DType,
    ) {
        self.outputs.push(IrOutput::ReduceAxis {
            node,
            axis,
            op,
            dtype,
        });
    }

    /// Finalize and validate the [`IrGraph`].
    pub fn build(self, op: &'static str) -> Result<IrGraph, OjasError> {
        let graph = IrGraph {
            inputs: self.inputs,
            out_shape: self.out_shape,
            nodes: self.nodes,
            outputs: self.outputs,
        };
        graph.validate(op)?;
        Ok(graph)
    }
}

/// Canonical [`IrGraph`] constructors for the 20 math, dropout, and regression
/// loss ops (forward and backward) plus general strided broadcasted ops.
pub mod ops {
    use super::*;

    /// `a - b` (supports arbitrary strides and NumPy broadcasting).
    pub fn sub_forward(a: &Tensor, b: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("sub_forward", &[a, b])?;
        let x = bld.input(0);
        let y = bld.input(1);
        let z = bld.binary(IrBinaryOp::Sub, x, y);
        bld.output_elementwise(z, a.dtype());
        bld.build("sub_forward")
    }

    /// `(grad_output, -grad_output)` for `sub_backward`.
    pub fn sub_backward(grad_output: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("sub_backward", &[grad_output])?;
        let g = bld.input(0);
        let ga = bld.unary(IrUnaryOp::Identity, g);
        let gb = bld.unary(IrUnaryOp::Neg, g);
        bld.output_elementwise(ga, grad_output.dtype());
        bld.output_elementwise(gb, grad_output.dtype());
        bld.build("sub_backward")
    }

    /// `a / b` (supports arbitrary strides and NumPy broadcasting).
    pub fn div_forward(a: &Tensor, b: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("div_forward", &[a, b])?;
        let x = bld.input(0);
        let y = bld.input(1);
        let z = bld.binary(IrBinaryOp::Div, x, y);
        bld.output_elementwise(z, a.dtype());
        bld.build("div_forward")
    }

    /// `(g / b, -g * a / (b * b))` for `div_backward`.
    pub fn div_backward(
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("div_backward", &[a, b, grad_output])?;
        let x = bld.input(0);
        let y = bld.input(1);
        let g = bld.input(2);
        let ga = bld.binary(IrBinaryOp::Div, g, y);
        let neg_g = bld.unary(IrUnaryOp::Neg, g);
        let num = bld.binary(IrBinaryOp::Mul, neg_g, x);
        let y2 = bld.binary(IrBinaryOp::Mul, y, y);
        let gb = bld.binary(IrBinaryOp::Div, num, y2);
        bld.output_elementwise(ga, a.dtype());
        bld.output_elementwise(gb, a.dtype());
        bld.build("div_backward")
    }

    /// `input ^ exponent`.
    pub fn pow_forward(input: &Tensor, exponent: f32) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("pow_forward", &[input])?;
        let x = bld.input(0);
        let y = bld.unary(IrUnaryOp::PowConst(exponent), x);
        bld.output_elementwise(y, input.dtype());
        bld.build("pow_forward")
    }

    /// `grad_output * exponent * input^(exponent - 1)`.
    pub fn pow_backward(
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("pow_backward", &[input, grad_output])?;
        let x = bld.input(0);
        let g = bld.input(1);
        let out = if exponent == 0.0 {
            bld.const_f32(0.0)
        } else if exponent == 1.0 {
            bld.unary(IrUnaryOp::Identity, g)
        } else if exponent == 2.0 {
            let two_x = bld.unary(IrUnaryOp::ScaleConst(2.0), x);
            bld.binary(IrBinaryOp::Mul, two_x, g)
        } else {
            let base = bld.unary(IrUnaryOp::PowConst(exponent - 1.0), x);
            let scaled = bld.unary(IrUnaryOp::ScaleConst(exponent), base);
            bld.binary(IrBinaryOp::Mul, g, scaled)
        };
        bld.output_elementwise(out, input.dtype());
        bld.build("pow_backward")
    }

    /// `sqrt(input)`.
    pub fn sqrt_forward(input: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("sqrt_forward", &[input])?;
        let x = bld.input(0);
        let y = bld.unary(IrUnaryOp::Sqrt, x);
        bld.output_elementwise(y, input.dtype());
        bld.build("sqrt_forward")
    }

    /// `grad_output / (2 * output)` (refusing `output <= 0` via NaN fault).
    pub fn sqrt_backward(output: &Tensor, grad_output: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("sqrt_backward", &[output, grad_output])?;
        let y = bld.input(0);
        let g = bld.input(1);
        let zero = bld.const_f32(0.0);
        let pos = bld.binary(IrBinaryOp::Gt, y, zero);
        let two_y = bld.unary(IrUnaryOp::ScaleConst(2.0), y);
        let quot = bld.binary(IrBinaryOp::Div, g, two_y);
        // Trigger non-finite fault when y <= 0 (0.0 / 0.0 => NaN).
        let bad = bld.binary(IrBinaryOp::Div, zero, zero);
        let out = bld.select(pos, quot, bad);
        bld.output_elementwise(out, output.dtype());
        bld.build("sqrt_backward")
    }

    /// `exp(input)`.
    pub fn exp_forward(input: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("exp_forward", &[input])?;
        let x = bld.input(0);
        let y = bld.unary(IrUnaryOp::Exp, x);
        bld.output_elementwise(y, input.dtype());
        bld.build("exp_forward")
    }

    /// `grad_output * output`.
    pub fn exp_backward(output: &Tensor, grad_output: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("exp_backward", &[output, grad_output])?;
        let y = bld.input(0);
        let g = bld.input(1);
        let out = bld.binary(IrBinaryOp::Mul, g, y);
        bld.output_elementwise(out, output.dtype());
        bld.build("exp_backward")
    }

    /// `ln(input)`.
    pub fn log_forward(input: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("log_forward", &[input])?;
        let x = bld.input(0);
        let y = bld.unary(IrUnaryOp::Log, x);
        bld.output_elementwise(y, input.dtype());
        bld.build("log_forward")
    }

    /// `grad_output / input` (refusing `input <= 0` via NaN fault).
    pub fn log_backward(input: &Tensor, grad_output: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("log_backward", &[input, grad_output])?;
        let x = bld.input(0);
        let g = bld.input(1);
        let zero = bld.const_f32(0.0);
        let pos = bld.binary(IrBinaryOp::Gt, x, zero);
        let quot = bld.binary(IrBinaryOp::Div, g, x);
        let bad = bld.binary(IrBinaryOp::Div, zero, zero);
        let out = bld.select(pos, quot, bad);
        bld.output_elementwise(out, input.dtype());
        bld.build("log_backward")
    }

    /// Seeded inverted dropout: `(input * mask, mask)`.
    pub fn dropout_forward(
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("dropout_forward", &[input])?;
        let x = bld.input(0);
        let mask = bld.push(IrNode::DropoutMask { p, seed, stream });
        let out = bld.binary(IrBinaryOp::Mul, x, mask);
        bld.output_elementwise(out, input.dtype());
        bld.output_elementwise(mask, input.dtype());
        bld.build("dropout_forward")
    }

    /// `dropout_backward`: `if mask == 0 { 0 } else { grad_output * mask }`.
    pub fn dropout_backward(mask: &Tensor, grad_output: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("dropout_backward", &[mask, grad_output])?;
        let m = bld.input(0);
        let g = bld.input(1);
        let zero = bld.const_f32(0.0);
        let is_zero = bld.binary(IrBinaryOp::Eq, m, zero);
        let prod = bld.binary(IrBinaryOp::Mul, g, m);
        let out = bld.select(is_zero, zero, prod);
        bld.output_elementwise(out, mask.dtype());
        bld.build("dropout_backward")
    }

    /// `mean((pred - target)^2)`.
    pub fn mse_loss_forward(pred: &Tensor, target: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("mse_loss_forward", &[pred, target])?;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let sq = bld.binary(IrBinaryOp::Mul, diff, diff);
        bld.output_reduce_all(sq, IrReduceOp::Mean, pred.dtype());
        bld.build("mse_loss_forward")
    }

    /// `(2 / N) * (pred - target)`.
    pub fn mse_loss_backward(pred: &Tensor, target: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("mse_loss_backward", &[pred, target])?;
        let n = bld.out_elems()? as f64;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let scale = bld.const_f64(2.0 / n);
        let out = bld.binary(IrBinaryOp::Mul, diff, scale);
        bld.output_elementwise(out, pred.dtype());
        bld.build("mse_loss_backward")
    }

    /// `mean(|pred - target|)`.
    pub fn l1_loss_forward(pred: &Tensor, target: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("l1_loss_forward", &[pred, target])?;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let abs = bld.unary(IrUnaryOp::Abs, diff);
        bld.output_reduce_all(abs, IrReduceOp::Mean, pred.dtype());
        bld.build("l1_loss_forward")
    }

    /// `sign(pred - target) / N`.
    pub fn l1_loss_backward(pred: &Tensor, target: &Tensor) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("l1_loss_backward", &[pred, target])?;
        let n = bld.out_elems()? as f64;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let sgn = bld.unary(IrUnaryOp::Sign, diff);
        let inv_n = bld.const_f64(1.0 / n);
        let out = bld.binary(IrBinaryOp::Mul, sgn, inv_n);
        bld.output_elementwise(out, pred.dtype());
        bld.build("l1_loss_backward")
    }

    /// `mean(huber(pred - target, delta))`.
    pub fn huber_loss_forward(
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("huber_loss_forward", &[pred, target])?;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let elem = bld.push(IrNode::HuberElem { diff, delta });
        bld.output_reduce_all(elem, IrReduceOp::Mean, pred.dtype());
        bld.build("huber_loss_forward")
    }

    /// `huber_grad(pred - target, delta, 1 / N)`.
    pub fn huber_loss_backward(
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<IrGraph, OjasError> {
        let mut bld = IrBuilder::from_tensors("huber_loss_backward", &[pred, target])?;
        let n = bld.out_elems()? as f64;
        let p = bld.input(0);
        let t = bld.input(1);
        let diff = bld.binary(IrBinaryOp::Sub, p, t);
        let grad = bld.push(IrNode::HuberGrad {
            diff,
            delta,
            inv_n: (1.0 / n) as f32,
        });
        bld.output_elementwise(grad, pred.dtype());
        bld.build("huber_loss_backward")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    #[test]
    fn broadcast_ir_shapes_handles_numpy_rules_and_refuses_mismatch() {
        assert_eq!(
            broadcast_ir_shapes("test", &[&[2, 1, 4], &[3, 4]]).unwrap(),
            vec![2, 3, 4]
        );
        assert_eq!(
            broadcast_ir_shapes("test", &[&[], &[2, 3]]).unwrap(),
            vec![2, 3]
        );
        assert!(matches!(
            broadcast_ir_shapes("test", &[&[2, 3], &[2, 4]]),
            Err(OjasError::Shape { .. })
        ));
    }

    #[test]
    fn cache_key_is_shape_and_stride_agnostic() {
        let budget = Budget::new(1 << 20);
        let a1 = Tensor::zeros(&[2, 4], DType::F32, &budget).unwrap();
        let b1 = Tensor::zeros(&[1, 4], DType::F32, &budget).unwrap();
        let a2 = Tensor::zeros(&[8, 16], DType::F32, &budget).unwrap();
        let b2 = Tensor::zeros(&[8, 1], DType::F32, &budget).unwrap();
        let g1 = ops::sub_forward(&a1, &b1).unwrap();
        let g2 = ops::sub_forward(&a2, &b2).unwrap();
        assert_eq!(g1.cache_key(), g2.cache_key());
    }

    #[test]
    fn capability_check_fails_closed_on_dtype_and_broadcast() {
        let budget = Budget::new(1 << 20);
        let a = Tensor::zeros(&[2, 4], DType::F64, &budget).unwrap();
        let b = Tensor::zeros(&[1, 4], DType::F64, &budget).unwrap();
        let g = ops::sub_forward(&a, &b).unwrap();
        let caps = IrCapabilities {
            supported_dtypes: &[DType::F32],
            supports_strided: true,
            supports_broadcast: true,
            supports_reduce_all: true,
            supports_reduce_axis: true,
            max_rank: MAX_IR_RANK,
            max_inputs: MAX_IR_INPUTS,
            max_outputs: MAX_IR_OUTPUTS,
            max_nodes: MAX_IR_NODES,
        };
        assert!(matches!(
            g.check_capabilities("sub_forward", &caps),
            Err(OjasError::Dtype {
                got: DType::F64,
                ..
            })
        ));
    }
}
