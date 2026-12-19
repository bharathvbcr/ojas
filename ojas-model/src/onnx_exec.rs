//! ONNX graph-lowering frontend onto [`ojas_core::Backend`].
//!
//! [`OnnxProgram::lower`] validates operator coverage, attributes, shapes, and
//! dtypes for the entire graph **before** allocating any device memory.
//! Unsupported operators (including dynamic/custom Python ops) fail closed with
//! [`OnnxLowerError::UnsupportedOp`].

use std::collections::BTreeMap;
use std::fmt;

use ojas_core::{Backend, OjasError, Tensor};
use ojas_io::onnx_graph::{OnnxAttr, OnnxDType, OnnxError, OnnxModel, OnnxNode};

/// Errors produced during ONNX graph lowering or execution.
#[derive(Debug)]
pub enum OnnxLowerError {
    /// Error returned by the ONNX protobuf parser or graph validator.
    Parse(OnnxError),
    /// Graph contains an operator type not supported by `ojas`.
    UnsupportedOp {
        /// Name of the unsupported ONNX node.
        node: String,
        /// ONNX operator type string.
        op_type: String,
    },
    /// Tensor shape validation failed while lowering a node.
    ShapeMismatch {
        /// Name of the ONNX node.
        node: String,
        /// Human-readable mismatch description.
        detail: String,
    },
    /// Tensor dtype validation failed while lowering a node.
    DTypeMismatch {
        /// Name of the ONNX node.
        node: String,
        /// Human-readable mismatch description.
        detail: String,
    },
    /// Backend or tensor error from `ojas_core`.
    Core(OjasError),
}

impl fmt::Display for OnnxLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "{e}"),
            Self::UnsupportedOp { node, op_type } => {
                write!(f, "unsupported ONNX op '{op_type}' at node '{node}'")
            }
            Self::ShapeMismatch { node, detail } => {
                write!(f, "ONNX shape mismatch at node '{node}': {detail}")
            }
            Self::DTypeMismatch { node, detail } => {
                write!(f, "ONNX dtype mismatch at node '{node}': {detail}")
            }
            Self::Core(e) => write!(f, "ONNX execution error: {e}"),
        }
    }
}

impl std::error::Error for OnnxLowerError {}

impl From<OnnxError> for OnnxLowerError {
    fn from(e: OnnxError) -> Self {
        Self::Parse(e)
    }
}

impl From<OjasError> for OnnxLowerError {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

#[derive(Clone, Debug)]
enum LoweredOp {
    MatMul {
        lhs: String,
        rhs_transposed: String,
        out: String,
    },
    Gemm {
        lhs: String,
        rhs_weight: String,
        bias: Option<String>,
        out: String,
    },
    Add {
        a: String,
        b: String,
        broadcast: bool,
        out: String,
    },
    Mul {
        a: String,
        b: String,
        broadcast: bool,
        out: String,
    },
    Relu {
        x: String,
        out: String,
    },
    Gelu {
        x: String,
        tanh: bool,
        out: String,
    },
    Silu {
        x: String,
        out: String,
    },
    Sigmoid {
        x: String,
        out: String,
    },
    Tanh {
        x: String,
        out: String,
    },
    Softmax {
        x: String,
        out: String,
    },
    LayerNorm {
        x: String,
        scale: String,
        bias: String,
        eps: f32,
        out: String,
    },
    RmsNorm {
        x: String,
        scale: String,
        eps: f32,
        out: String,
    },
    Transpose {
        x: String,
        perm: Vec<usize>,
        out: String,
    },
}

/// Validated and lowered ONNX program resident on `B`.
pub struct OnnxProgram<B: Backend> {
    backend: B,
    input_specs: BTreeMap<String, Vec<usize>>,
    output_names: Vec<String>,
    weights: BTreeMap<String, Tensor>,
    ops: Vec<LoweredOp>,
}

fn node_label(node: &OnnxNode, idx: usize) -> String {
    if node.name.is_empty() {
        format!("{}#{idx}", node.op_type)
    } else {
        node.name.clone()
    }
}

fn attr_f32(node: &OnnxNode, key: &str, default: f32) -> f32 {
    match node.attrs.get(key) {
        Some(OnnxAttr::Float(v)) => *v,
        _ => default,
    }
}

fn attr_i64(node: &OnnxNode, key: &str, default: i64) -> i64 {
    match node.attrs.get(key) {
        Some(OnnxAttr::Int(v)) => *v,
        _ => default,
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

impl<B: Backend> OnnxProgram<B> {
    /// Validate op coverage, shapes, and dtypes for every node in `model` BEFORE
    /// allocating any device memory, then upload initializers to `backend`.
    pub fn lower(backend: B, model: &OnnxModel) -> Result<Self, OnnxLowerError> {
        let g = &model.graph;

        // Track known shapes & dtypes during static validation (zero device allocations!).
        let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut dtypes: BTreeMap<String, OnnxDType> = BTreeMap::new();
        let mut input_specs: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        for inp in &g.inputs {
            if inp.dtype != OnnxDType::Float {
                return Err(OnnxLowerError::DTypeMismatch {
                    node: "<graph_input>".into(),
                    detail: format!(
                        "input '{}' has dtype {:?}, expected Float",
                        inp.name, inp.dtype
                    ),
                });
            }
            shapes.insert(inp.name.clone(), inp.shape.clone());
            dtypes.insert(inp.name.clone(), inp.dtype);
            input_specs.insert(inp.name.clone(), inp.shape.clone());
        }

        for (name, init) in &g.initializers {
            if init.dtype != OnnxDType::Float {
                return Err(OnnxLowerError::DTypeMismatch {
                    node: "<initializer>".into(),
                    detail: format!(
                        "initializer '{name}' has dtype {:?}, expected Float",
                        init.dtype
                    ),
                });
            }
            shapes.insert(name.clone(), init.shape.clone());
            dtypes.insert(name.clone(), init.dtype);
        }

        // Static lowering + shape inference pass (zero device memory allocated).
        let mut ops = Vec::with_capacity(g.nodes.len());
        // Track initializers that need 2D transpose [K, N] -> [N, K] for linear_forward.
        let mut transposed_weights: BTreeMap<String, (String, usize, usize)> = BTreeMap::new();

        for (idx, node) in g.nodes.iter().enumerate() {
            let label = node_label(node, idx);
            let req_in = |i: usize| -> Result<(&str, &[usize]), OnnxLowerError> {
                let name = node
                    .inputs
                    .get(i)
                    .ok_or_else(|| OnnxLowerError::ShapeMismatch {
                        node: label.clone(),
                        detail: format!("missing input #{i}"),
                    })?;
                let sh = shapes
                    .get(name)
                    .ok_or_else(|| OnnxLowerError::ShapeMismatch {
                        node: label.clone(),
                        detail: format!("unknown input shape for '{name}'"),
                    })?;
                Ok((name.as_str(), sh.as_slice()))
            };
            let req_out = |i: usize| -> Result<&str, OnnxLowerError> {
                node.outputs.get(i).map(String::as_str).ok_or_else(|| {
                    OnnxLowerError::ShapeMismatch {
                        node: label.clone(),
                        detail: format!("missing output #{i}"),
                    }
                })
            };

            match node.op_type.as_str() {
                "MatMul" => {
                    let (lhs, lsh) = req_in(0)?;
                    let (rhs, rsh) = req_in(1)?;
                    let out = req_out(0)?;
                    if lsh.len() < 2 || rsh.len() != 2 {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!(
                                "MatMul expects rank>=2 lhs and 2D rhs, got {lsh:?} @ {rsh:?}"
                            ),
                        });
                    }
                    let k = lsh[lsh.len() - 1];
                    if rsh[0] != k {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!("MatMul inner dim mismatch: {lsh:?} @ {rsh:?}"),
                        });
                    }
                    if !g.initializers.contains_key(rhs) {
                        return Err(OnnxLowerError::UnsupportedOp {
                            node: label,
                            op_type: "MatMul(dynamic rhs)".into(),
                        });
                    }
                    let rhs_t = format!("{rhs}__T");
                    transposed_weights.insert(rhs_t.clone(), (rhs.to_string(), rsh[0], rsh[1]));
                    let mut out_sh = lsh.to_vec();
                    let last = out_sh.len() - 1;
                    out_sh[last] = rsh[1];
                    shapes.insert(out.to_string(), out_sh);
                    ops.push(LoweredOp::MatMul {
                        lhs: lhs.to_string(),
                        rhs_transposed: rhs_t,
                        out: out.to_string(),
                    });
                }
                "Gemm" => {
                    let (lhs, lsh) = req_in(0)?;
                    let (rhs, rsh) = req_in(1)?;
                    let out = req_out(0)?;
                    let trans_a = attr_i64(node, "transA", 0);
                    let trans_b = attr_i64(node, "transB", 0);
                    if trans_a != 0 || lsh.len() != 2 || rsh.len() != 2 {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!(
                                "Gemm expects 2D inputs with transA=0, got {lsh:?}, {rsh:?}"
                            ),
                        });
                    }
                    if !g.initializers.contains_key(rhs) {
                        return Err(OnnxLowerError::UnsupportedOp {
                            node: label,
                            op_type: "Gemm(dynamic B)".into(),
                        });
                    }
                    let (k, n, rhs_weight) = if trans_b != 0 {
                        (rsh[1], rsh[0], rhs.to_string())
                    } else {
                        let t_name = format!("{rhs}__T");
                        transposed_weights
                            .insert(t_name.clone(), (rhs.to_string(), rsh[0], rsh[1]));
                        (rsh[0], rsh[1], t_name)
                    };
                    if lsh[1] != k {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!(
                                "Gemm K mismatch: lhs {lsh:?}, rhs {rsh:?}, transB={trans_b}"
                            ),
                        });
                    }
                    let bias = if let Some(b_name) = node.inputs.get(2).filter(|s| !s.is_empty()) {
                        let bsh =
                            shapes
                                .get(b_name)
                                .ok_or_else(|| OnnxLowerError::ShapeMismatch {
                                    node: label.clone(),
                                    detail: format!("unknown bias '{b_name}'"),
                                })?;
                        if bsh != &[n] {
                            return Err(OnnxLowerError::ShapeMismatch {
                                node: label,
                                detail: format!("Gemm bias {bsh:?} != [{n}]"),
                            });
                        }
                        Some(b_name.clone())
                    } else {
                        None
                    };
                    shapes.insert(out.to_string(), vec![lsh[0], n]);
                    ops.push(LoweredOp::Gemm {
                        lhs: lhs.to_string(),
                        rhs_weight,
                        bias,
                        out: out.to_string(),
                    });
                }
                "Add" | "Mul" => {
                    let (a, ash) = req_in(0)?;
                    let (b, bsh) = req_in(1)?;
                    let out = req_out(0)?;
                    let broadcast = if ash == bsh {
                        false
                    } else if bsh.len() == 1 && ash.last() == Some(&bsh[0]) {
                        true
                    } else {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!(
                                "{} shapes {ash:?} and {bsh:?} incompatible",
                                node.op_type
                            ),
                        });
                    };
                    shapes.insert(out.to_string(), ash.to_vec());
                    if node.op_type == "Add" {
                        ops.push(LoweredOp::Add {
                            a: a.to_string(),
                            b: b.to_string(),
                            broadcast,
                            out: out.to_string(),
                        });
                    } else {
                        ops.push(LoweredOp::Mul {
                            a: a.to_string(),
                            b: b.to_string(),
                            broadcast,
                            out: out.to_string(),
                        });
                    }
                }
                "Relu" | "Silu" | "Sigmoid" | "Tanh" | "Softmax" => {
                    let (x, xsh) = req_in(0)?;
                    let out = req_out(0)?;
                    shapes.insert(out.to_string(), xsh.to_vec());
                    let op = match node.op_type.as_str() {
                        "Relu" => LoweredOp::Relu {
                            x: x.to_string(),
                            out: out.to_string(),
                        },
                        "Silu" => LoweredOp::Silu {
                            x: x.to_string(),
                            out: out.to_string(),
                        },
                        "Sigmoid" => LoweredOp::Sigmoid {
                            x: x.to_string(),
                            out: out.to_string(),
                        },
                        "Tanh" => LoweredOp::Tanh {
                            x: x.to_string(),
                            out: out.to_string(),
                        },
                        _ => LoweredOp::Softmax {
                            x: x.to_string(),
                            out: out.to_string(),
                        },
                    };
                    ops.push(op);
                }
                "Gelu" => {
                    let (x, xsh) = req_in(0)?;
                    let out = req_out(0)?;
                    let tanh = matches!(
                        node.attrs.get("approximate"),
                        Some(OnnxAttr::String(s)) if s == "tanh"
                    );
                    shapes.insert(out.to_string(), xsh.to_vec());
                    ops.push(LoweredOp::Gelu {
                        x: x.to_string(),
                        tanh,
                        out: out.to_string(),
                    });
                }
                "LayerNormalization" => {
                    let (x, xsh) = req_in(0)?;
                    let (scale, ssh) = req_in(1)?;
                    let (bias, bsh) = req_in(2)?;
                    let out = req_out(0)?;
                    let last = *xsh.last().unwrap_or(&0);
                    if ssh != [last] || bsh != [last] {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!("LayerNorm scale {ssh:?} / bias {bsh:?} != [{last}]"),
                        });
                    }
                    let eps = attr_f32(node, "epsilon", 1e-5);
                    shapes.insert(out.to_string(), xsh.to_vec());
                    ops.push(LoweredOp::LayerNorm {
                        x: x.to_string(),
                        scale: scale.to_string(),
                        bias: bias.to_string(),
                        eps,
                        out: out.to_string(),
                    });
                }
                "RMSNormalization" => {
                    let (x, xsh) = req_in(0)?;
                    let (scale, ssh) = req_in(1)?;
                    let out = req_out(0)?;
                    let last = *xsh.last().unwrap_or(&0);
                    if ssh != [last] {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!("RMSNorm scale {ssh:?} != [{last}]"),
                        });
                    }
                    let eps = attr_f32(node, "epsilon", 1e-5);
                    shapes.insert(out.to_string(), xsh.to_vec());
                    ops.push(LoweredOp::RmsNorm {
                        x: x.to_string(),
                        scale: scale.to_string(),
                        eps,
                        out: out.to_string(),
                    });
                }
                "Transpose" => {
                    let (x, xsh) = req_in(0)?;
                    let out = req_out(0)?;
                    let perm: Vec<usize> = match node.attrs.get("perm") {
                        Some(OnnxAttr::Ints(v)) => v
                            .iter()
                            .map(|&a| {
                                usize::try_from(a).map_err(|_| OnnxLowerError::ShapeMismatch {
                                    node: label.clone(),
                                    detail: format!("negative perm axis {a}"),
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                        _ => (0..xsh.len()).rev().collect(),
                    };
                    if perm.len() != xsh.len() {
                        return Err(OnnxLowerError::ShapeMismatch {
                            node: label,
                            detail: format!("perm {perm:?} rank != input {xsh:?}"),
                        });
                    }
                    let out_sh: Vec<usize> = perm.iter().map(|&a| xsh[a]).collect();
                    shapes.insert(out.to_string(), out_sh);
                    ops.push(LoweredOp::Transpose {
                        x: x.to_string(),
                        perm,
                        out: out.to_string(),
                    });
                }
                other => {
                    return Err(OnnxLowerError::UnsupportedOp {
                        node: label,
                        op_type: other.to_string(),
                    });
                }
            }
        }

        // Validate declared output shapes match inferred shapes before any allocation.
        let mut output_names = Vec::with_capacity(g.outputs.len());
        for out_vi in &g.outputs {
            let inferred =
                shapes
                    .get(&out_vi.name)
                    .ok_or_else(|| OnnxLowerError::ShapeMismatch {
                        node: "<graph_output>".into(),
                        detail: format!("output '{}' was not produced", out_vi.name),
                    })?;
            if inferred != &out_vi.shape {
                return Err(OnnxLowerError::ShapeMismatch {
                    node: "<graph_output>".into(),
                    detail: format!(
                        "output '{}' inferred shape {inferred:?} != declared {:?}",
                        out_vi.name, out_vi.shape
                    ),
                });
            }
            output_names.push(out_vi.name.clone());
        }

        // Phase 2: All validations passed! Now allocate & upload initializers to `backend`.
        let mut weights = BTreeMap::new();
        for (name, init) in &g.initializers {
            let vals = init.to_f32_vec()?;
            let host = Tensor::from_f32(&vals, &init.shape, backend.budget())?;
            let dev = backend.upload(&host)?;
            weights.insert(name.clone(), dev);
        }
        for (t_name, (orig_name, rows, cols)) in transposed_weights {
            let orig = g
                .initializers
                .get(&orig_name)
                .expect("validated initializer");
            let vals = orig.to_f32_vec()?;
            let t_vals = transpose_2d(&vals, rows, cols);
            let host = Tensor::from_f32(&t_vals, &[cols, rows], backend.budget())?;
            let dev = backend.upload(&host)?;
            weights.insert(t_name, dev);
        }

        Ok(Self {
            backend,
            input_specs,
            output_names,
            weights,
            ops,
        })
    }

    /// Borrow the backend executing this lowered ONNX program.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Execute the lowered ONNX graph with the supplied device-resident inputs.
    pub fn run(
        &self,
        inputs: &BTreeMap<String, Tensor>,
    ) -> Result<BTreeMap<String, Tensor>, OnnxLowerError> {
        let mut env: BTreeMap<String, Tensor> = self.weights.clone();
        for (name, expected_shape) in &self.input_specs {
            let t = inputs
                .get(name)
                .ok_or_else(|| OnnxLowerError::ShapeMismatch {
                    node: "<run_input>".into(),
                    detail: format!("missing required input '{name}'"),
                })?;
            if t.shape() != expected_shape.as_slice() {
                return Err(OnnxLowerError::ShapeMismatch {
                    node: "<run_input>".into(),
                    detail: format!(
                        "input '{name}' shape {:?} != expected {expected_shape:?}",
                        t.shape()
                    ),
                });
            }
            env.insert(name.clone(), t.clone());
        }

        let b = &self.backend;
        for op in &self.ops {
            match op {
                LoweredOp::MatMul {
                    lhs,
                    rhs_transposed,
                    out,
                } => {
                    let y = b.linear_forward(&env[lhs], &env[rhs_transposed])?;
                    env.insert(out.clone(), y);
                }
                LoweredOp::Gemm {
                    lhs,
                    rhs_weight,
                    bias,
                    out,
                } => {
                    let y = match bias {
                        Some(bias_name) => {
                            b.linear_bias_forward(&env[lhs], &env[rhs_weight], &env[bias_name])?
                        }
                        None => b.linear_forward(&env[lhs], &env[rhs_weight])?,
                    };
                    env.insert(out.clone(), y);
                }
                LoweredOp::Add {
                    a,
                    b: rhs,
                    broadcast,
                    out,
                } => {
                    let y = if *broadcast {
                        b.broadcast_add_forward(&env[a], &env[rhs])?
                    } else {
                        b.residual_add_forward(&env[a], &env[rhs])?
                    };
                    env.insert(out.clone(), y);
                }
                LoweredOp::Mul {
                    a,
                    b: rhs,
                    broadcast,
                    out,
                } => {
                    let y = if *broadcast {
                        b.broadcast_mul_forward(&env[a], &env[rhs])?
                    } else {
                        b.mul_forward(&env[a], &env[rhs])?
                    };
                    env.insert(out.clone(), y);
                }
                LoweredOp::Relu { x, out } => {
                    env.insert(out.clone(), b.relu_forward(&env[x])?);
                }
                LoweredOp::Gelu { x, tanh, out } => {
                    let y = if *tanh {
                        b.gelu_tanh_forward(&env[x])?
                    } else {
                        b.gelu_erf_forward(&env[x])?
                    };
                    env.insert(out.clone(), y);
                }
                LoweredOp::Silu { x, out } => {
                    env.insert(out.clone(), b.silu_forward(&env[x])?);
                }
                LoweredOp::Sigmoid { x, out } => {
                    env.insert(out.clone(), b.sigmoid_forward(&env[x])?);
                }
                LoweredOp::Tanh { x, out } => {
                    env.insert(out.clone(), b.tanh_forward(&env[x])?);
                }
                LoweredOp::Softmax { x, out } => {
                    env.insert(out.clone(), b.softmax_forward(&env[x])?);
                }
                LoweredOp::LayerNorm {
                    x,
                    scale,
                    bias,
                    eps,
                    out,
                } => {
                    env.insert(
                        out.clone(),
                        b.layer_norm_forward(&env[x], &env[scale], &env[bias], *eps)?,
                    );
                }
                LoweredOp::RmsNorm { x, scale, eps, out } => {
                    env.insert(out.clone(), b.rms_norm_forward(&env[x], &env[scale], *eps)?);
                }
                LoweredOp::Transpose { x, perm, out } => {
                    env.insert(out.clone(), b.permute(&env[x], perm)?);
                }
            }
        }
        b.sync()?;

        let mut results = BTreeMap::new();
        for name in &self.output_names {
            if let Some(t) = env.remove(name) {
                results.insert(name.clone(), t);
            }
        }
        Ok(results)
    }
}
