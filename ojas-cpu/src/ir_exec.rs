//! Deterministic strided IR executor for [`crate::CpuBackend`].
//!
//! Executes [`IrGraph`]s over arbitrary non-contiguous strided host tensors
//! with general NumPy broadcasting across all 13 [`DType`]s. Under
//! [`ojas_core::Numerics::Exact`], transcendentals use `exp_exact`, `ln_exact`,
//! `pow_exact`, `erf_exact`, and `tanh_exact`, and reductions accumulate in
//! `f64` in fixed ascending index order.

use ojas_core::{
    erf_exact, exp_exact, gelu_erf_exact, gelu_tanh_exact, ln_exact, mix_seed_stream, pow_exact,
    shape_product, splitmix64_counter, tanh_exact, Budget, DType, IrBinaryOp, IrCapabilities,
    IrGraph, IrNode, IrOutput, IrReduceOp, IrUnaryOp, OjasError, Tensor, MAX_IR_INPUTS,
    MAX_IR_NODES, MAX_IR_OUTPUTS, MAX_IR_RANK,
};

/// Capability table for `CpuBackend` IR execution: all 13 standard dtypes,
/// arbitrary non-contiguous strides, general NumPy broadcasting, and reductions.
pub const CPU_IR_CAPS: IrCapabilities = IrCapabilities {
    supported_dtypes: &DType::ALL,
    supports_strided: true,
    supports_broadcast: true,
    supports_reduce_all: true,
    supports_reduce_axis: true,
    max_rank: MAX_IR_RANK,
    max_inputs: MAX_IR_INPUTS,
    max_outputs: MAX_IR_OUTPUTS,
    max_nodes: MAX_IR_NODES,
};

/// Execute `graph` over `inputs` on the CPU, charging all outputs to `budget`.
pub(crate) fn execute_ir_cpu(
    op: &'static str,
    budget: &Budget,
    graph: &IrGraph,
    inputs: &[&Tensor],
) -> Result<Vec<Tensor>, OjasError> {
    graph.check_capabilities(op, &CPU_IR_CAPS)?;
    if inputs.len() != graph.inputs.len() {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "IR graph expects {} inputs, got {}",
                graph.inputs.len(),
                inputs.len()
            ),
        });
    }
    for (idx, (t, spec)) in inputs.iter().zip(&graph.inputs).enumerate() {
        if let Some(dev) = t.device() {
            return Err(OjasError::Placement {
                op,
                expected: None,
                found: Some(dev),
            });
        }
        if t.dtype() != spec.dtype {
            return Err(OjasError::Dtype {
                op,
                expected: spec.dtype,
                got: t.dtype(),
            });
        }
        if t.shape().len() > graph.out_shape.len() {
            return Err(OjasError::Shape {
                op,
                detail: format!("input {idx} rank exceeds graph output rank"),
            });
        }
    }

    let total_elems = shape_product(&graph.out_shape)?;

    // Precompute dropout base keys & scales for any DropoutMask nodes.
    let mut dropout_params: Vec<Option<(u64, f32, f64)>> = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        match *node {
            IrNode::DropoutMask { p, seed, stream } => {
                let base = mix_seed_stream(seed, stream);
                let scale = if p == 0.0 {
                    1.0f64
                } else {
                    1.0f64 / (1.0f64 - f64::from(p))
                };
                if !(scale as f32).is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                dropout_params.push(Some((base, p, scale)));
            }
            _ => dropout_params.push(None),
        }
    }

    // Allocate outputs charged to `budget`.
    let mut out_tensors: Vec<Tensor> = Vec::with_capacity(graph.outputs.len());
    let mut reduce_all_acc: Vec<Option<f64>> = Vec::with_capacity(graph.outputs.len());
    let mut reduce_axis_acc: Vec<Option<Vec<f64>>> = Vec::with_capacity(graph.outputs.len());

    for out_spec in &graph.outputs {
        let out_shape = out_spec.shape(&graph.out_shape);
        let t = Tensor::zeros(&out_shape, out_spec.dtype(), budget)?;
        out_tensors.push(t);
        match *out_spec {
            IrOutput::Elementwise { .. } => {
                reduce_all_acc.push(None);
                reduce_axis_acc.push(None);
            }
            IrOutput::ReduceAll { op: rop, .. } => {
                let init = match rop {
                    IrReduceOp::Sum | IrReduceOp::Mean => 0.0f64,
                    IrReduceOp::Max => f64::NEG_INFINITY,
                    IrReduceOp::Min => f64::INFINITY,
                };
                reduce_all_acc.push(Some(init));
                reduce_axis_acc.push(None);
            }
            IrOutput::ReduceAxis { op: rop, .. } => {
                let out_n = shape_product(&out_shape)?;
                let init = match rop {
                    IrReduceOp::Sum | IrReduceOp::Mean => 0.0f64,
                    IrReduceOp::Max => f64::NEG_INFINITY,
                    IrReduceOp::Min => f64::INFINITY,
                };
                reduce_all_acc.push(None);
                reduce_axis_acc.push(Some(vec![init; out_n]));
            }
        }
    }

    let mut reg = vec![0.0f64; graph.nodes.len()];

    // Evaluate in fixed ascending flat index order for Numerics::Exact bit-identity.
    for flat in 0..total_elems {
        for (i, node) in graph.nodes.iter().enumerate() {
            let val = match *node {
                IrNode::Input(inp_idx) => {
                    let elem_idx = graph.inputs[inp_idx].elem_index_for_flat(flat);
                    let v = inputs[inp_idx].read_host_f64_at_elem(op, elem_idx)?;
                    if inputs[inp_idx].dtype().is_float() && !v.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    v
                }
                IrNode::ConstF32(c) => f64::from(c),
                IrNode::ConstF64(c) => c,
                IrNode::ConstI64(c) => c as f64,
                IrNode::ConstU32(c) => f64::from(c),
                IrNode::ConstBool(c) => {
                    if c {
                        1.0
                    } else {
                        0.0
                    }
                }
                IrNode::Unary { op: uop, x } => eval_unary(uop, reg[x.0]),
                IrNode::Binary { op: bop, a, b } => eval_binary(bop, reg[a.0], reg[b.0]),
                IrNode::Select { cond, t, f } => {
                    if reg[cond.0] != 0.0 {
                        reg[t.0]
                    } else {
                        reg[f.0]
                    }
                }
                IrNode::Cast { x, to } => cast_f64_to_dtype_val(op, reg[x.0], to)?,
                IrNode::DropoutMask { .. } => {
                    let (base, p, scale) = dropout_params[i].expect("precomputed dropout");
                    if p == 0.0 {
                        1.0
                    } else {
                        let word = splitmix64_counter(base, flat as u64);
                        let u = (word >> 40) as f32 / (1u64 << 24) as f32;
                        if u >= p {
                            scale
                        } else {
                            0.0
                        }
                    }
                }
                IrNode::HuberElem { diff, delta } => {
                    let a = reg[diff.0].abs();
                    let dd = f64::from(delta);
                    if a <= dd {
                        0.5 * a * a
                    } else {
                        dd * (a - 0.5 * dd)
                    }
                }
                IrNode::HuberGrad { diff, delta, inv_n } => {
                    let d = reg[diff.0];
                    let dd = f64::from(delta);
                    let inv = f64::from(inv_n);
                    if d.abs() <= dd {
                        d * inv
                    } else if d > 0.0 {
                        dd * inv
                    } else {
                        -dd * inv
                    }
                }
            };
            reg[i] = val;
        }

        for (out_idx, out_spec) in graph.outputs.iter().enumerate() {
            let v = reg[out_spec.node().0];
            match *out_spec {
                IrOutput::Elementwise { dtype, .. } => {
                    if !is_finite_for_dtype(v, dtype) {
                        return Err(OjasError::NonFinite { op });
                    }
                    out_tensors[out_idx].write_host_f64_at_elem(op, flat, v)?;
                }
                IrOutput::ReduceAll { op: rop, .. } => {
                    if !v.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    let acc = reduce_all_acc[out_idx].as_mut().expect("reduce_all acc");
                    *acc = combine_reduce(rop, *acc, v);
                }
                IrOutput::ReduceAxis { axis, op: rop, .. } => {
                    if !v.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    let out_flat = reduce_axis_out_flat(&graph.out_shape, axis, flat);
                    let accs = reduce_axis_acc[out_idx].as_mut().expect("reduce_axis acc");
                    accs[out_flat] = combine_reduce(rop, accs[out_flat], v);
                }
            }
        }
    }

    // Finalize reductions.
    for (out_idx, out_spec) in graph.outputs.iter().enumerate() {
        match *out_spec {
            IrOutput::Elementwise { .. } => {}
            IrOutput::ReduceAll { op: rop, dtype, .. } => {
                let mut val = reduce_all_acc[out_idx].expect("reduce_all acc");
                if rop == IrReduceOp::Mean {
                    val /= total_elems as f64;
                }
                if !is_finite_for_dtype(val, dtype) {
                    return Err(OjasError::NonFinite { op });
                }
                out_tensors[out_idx].write_host_f64_at_elem(op, 0, val)?;
            }
            IrOutput::ReduceAxis {
                axis,
                op: rop,
                dtype,
                ..
            } => {
                let axis_len = graph.out_shape[axis] as f64;
                let accs = reduce_axis_acc[out_idx].as_ref().expect("reduce_axis acc");
                for (j, &raw) in accs.iter().enumerate() {
                    let val = if rop == IrReduceOp::Mean {
                        raw / axis_len
                    } else {
                        raw
                    };
                    if !is_finite_for_dtype(val, dtype) {
                        return Err(OjasError::NonFinite { op });
                    }
                    out_tensors[out_idx].write_host_f64_at_elem(op, j, val)?;
                }
            }
        }
    }

    Ok(out_tensors)
}

#[inline]
fn eval_unary(op: IrUnaryOp, x: f64) -> f64 {
    match op {
        IrUnaryOp::Identity => x,
        IrUnaryOp::Neg => -x,
        IrUnaryOp::Abs => x.abs(),
        IrUnaryOp::Sqrt => {
            if x < 0.0 {
                f64::NAN
            } else {
                x.sqrt()
            }
        }
        IrUnaryOp::Exp => f64::from(exp_exact(x as f32)),
        IrUnaryOp::Log => f64::from(ln_exact(x as f32)),
        IrUnaryOp::Tanh => f64::from(tanh_exact(x as f32)),
        IrUnaryOp::Erf => f64::from(erf_exact(x as f32)),
        IrUnaryOp::Relu => {
            if !x.is_finite() || x > 0.0 {
                x
            } else {
                0.0
            }
        }
        IrUnaryOp::Sigmoid => 1.0 / (1.0 + f64::from(exp_exact(-(x as f32)))),
        IrUnaryOp::Silu => x / (1.0 + f64::from(exp_exact(-(x as f32)))),
        IrUnaryOp::GeluErf => f64::from(gelu_erf_exact(x as f32)),
        IrUnaryOp::GeluTanh => f64::from(gelu_tanh_exact(x as f32)),
        IrUnaryOp::Sign => {
            if !x.is_finite() {
                x
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        IrUnaryOp::PowConst(e) => f64::from(pow_exact(x as f32, e)),
        IrUnaryOp::ScaleConst(s) => x * f64::from(s),
    }
}

#[inline]
fn eval_binary(op: IrBinaryOp, a: f64, b: f64) -> f64 {
    match op {
        IrBinaryOp::Add => a + b,
        IrBinaryOp::Sub => a - b,
        IrBinaryOp::Mul => a * b,
        IrBinaryOp::Div => {
            if b == 0.0 {
                f64::NAN
            } else {
                a / b
            }
        }
        IrBinaryOp::Pow => f64::from(pow_exact(a as f32, b as f32)),
        IrBinaryOp::Max => {
            if !a.is_finite() {
                a
            } else if !b.is_finite() {
                b
            } else {
                a.max(b)
            }
        }
        IrBinaryOp::Min => {
            if !a.is_finite() {
                a
            } else if !b.is_finite() {
                b
            } else {
                a.min(b)
            }
        }
        IrBinaryOp::Eq => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        IrBinaryOp::Lt => {
            if a < b {
                1.0
            } else {
                0.0
            }
        }
        IrBinaryOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
        IrBinaryOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        IrBinaryOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline]
fn combine_reduce(op: IrReduceOp, acc: f64, v: f64) -> f64 {
    match op {
        IrReduceOp::Sum | IrReduceOp::Mean => acc + v,
        IrReduceOp::Max => {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                acc.max(v)
            }
        }
        IrReduceOp::Min => {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                acc.min(v)
            }
        }
    }
}

#[inline]
fn reduce_axis_out_flat(shape: &[usize], axis: usize, mut flat: usize) -> usize {
    let mut out_flat = 0usize;
    let mut out_stride = 1usize;
    for (dim_idx, &dim) in shape.iter().enumerate().rev() {
        let coord = flat % dim;
        flat /= dim;
        if dim_idx != axis {
            out_flat += coord * out_stride;
            out_stride *= dim;
        }
    }
    out_flat
}

#[inline]
fn is_finite_for_dtype(v: f64, dtype: DType) -> bool {
    match dtype {
        DType::F64 => v.is_finite(),
        DType::F32 => (v as f32).is_finite(),
        DType::Bf16 => ojas_core::round_f32_to_bf16(v as f32).is_finite(),
        DType::F16 => ojas_core::round_f32_to_f16(v as f32).is_finite(),
        DType::Fp8E4M3 => v.is_finite(),
        DType::Fp8E5M2 => {
            ojas_core::fp8_e5m2_to_f32(ojas_core::f32_to_fp8_e5m2(v as f32)).is_finite()
        }
        _ => v.is_finite(),
    }
}

/// `v` rounded to `dtype`'s value set, as an IR `Cast` produces it. A dtype
/// added to the non-exhaustive [`DType`] after this match fails closed with
/// [`OjasError::Unsupported`] rather than passing `v` through unrounded.
#[inline]
fn cast_f64_to_dtype_val(op: &'static str, v: f64, dtype: DType) -> Result<f64, OjasError> {
    Ok(match dtype {
        DType::F64 => v,
        DType::F32 => f64::from(v as f32),
        DType::Bf16 => f64::from(ojas_core::round_f32_to_bf16(v as f32)),
        DType::F16 => f64::from(ojas_core::round_f32_to_f16(v as f32)),
        DType::Fp8E4M3 => f64::from(ojas_core::fp8_e4m3_to_f32(ojas_core::f32_to_fp8_e4m3(
            v as f32,
        ))),
        DType::Fp8E5M2 => f64::from(ojas_core::fp8_e5m2_to_f32(ojas_core::f32_to_fp8_e5m2(
            v as f32,
        ))),
        DType::I8 => f64::from(v as i8),
        DType::I16 => f64::from(v as i16),
        DType::I32 => f64::from(v as i32),
        DType::I64 => (v as i64) as f64,
        DType::U8 => f64::from(v as u8),
        DType::U32 => f64::from(v as u32),
        DType::Bool => {
            if v != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(OjasError::Unsupported {
                op,
                detail: format!("execute_ir cannot cast to dtype {other:?}"),
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combine_reduce_propagates_nan_for_max_and_min() {
        for op in [IrReduceOp::Max, IrReduceOp::Min] {
            assert!(combine_reduce(op, f64::NAN, 1.0).is_nan());
            assert!(combine_reduce(op, 1.0, f64::NAN).is_nan());
            assert!(combine_reduce(op, f64::NEG_INFINITY, f64::NAN).is_nan());
            assert!(combine_reduce(op, f64::INFINITY, f64::NAN).is_nan());
        }
        assert_eq!(
            combine_reduce(IrReduceOp::Max, f64::NEG_INFINITY, -3.5),
            -3.5
        );
        assert_eq!(combine_reduce(IrReduceOp::Min, f64::INFINITY, 4.25), 4.25);
    }

    #[test]
    fn eval_unary_and_binary_propagate_nonfinite() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!eval_unary(IrUnaryOp::Relu, bad).is_finite());
            assert!(!eval_unary(IrUnaryOp::Sign, bad).is_finite());
            assert!(!eval_binary(IrBinaryOp::Max, bad, 1.0).is_finite());
            assert!(!eval_binary(IrBinaryOp::Max, 1.0, bad).is_finite());
            assert!(!eval_binary(IrBinaryOp::Min, bad, 1.0).is_finite());
            assert!(!eval_binary(IrBinaryOp::Min, 1.0, bad).is_finite());
        }
        assert_eq!(eval_unary(IrUnaryOp::Relu, -2.5), 0.0);
        assert_eq!(eval_unary(IrUnaryOp::Relu, 2.5), 2.5);
        assert_eq!(eval_unary(IrUnaryOp::Sign, -2.5), -1.0);
        assert_eq!(eval_unary(IrUnaryOp::Sign, 0.0), 0.0);
        assert_eq!(eval_unary(IrUnaryOp::Sign, 2.5), 1.0);
        assert_eq!(eval_binary(IrBinaryOp::Max, -1.0, 2.0), 2.0);
        assert_eq!(eval_binary(IrBinaryOp::Min, -1.0, 2.0), -1.0);
    }

    #[test]
    fn is_finite_for_dtype_rejects_nonfinite_for_integers() {
        for dtype in [
            DType::I32,
            DType::U32,
            DType::I64,
            DType::I8,
            DType::U8,
            DType::Bool,
        ] {
            assert!(!is_finite_for_dtype(f64::NAN, dtype));
            assert!(!is_finite_for_dtype(f64::INFINITY, dtype));
            assert!(!is_finite_for_dtype(f64::NEG_INFINITY, dtype));
            assert!(is_finite_for_dtype(42.0, dtype));
        }
    }
}
