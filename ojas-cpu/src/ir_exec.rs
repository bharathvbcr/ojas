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
                    if !d.is_finite() {
                        d
                    } else {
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
        DType::I8 => {
            if !v.is_finite() {
                v
            } else {
                f64::from(v as i8)
            }
        }
        DType::I16 => {
            if !v.is_finite() {
                v
            } else {
                f64::from(v as i16)
            }
        }
        DType::I32 => {
            if !v.is_finite() {
                v
            } else {
                f64::from(v as i32)
            }
        }
        DType::I64 => {
            if !v.is_finite() {
                v
            } else {
                (v as i64) as f64
            }
        }
        DType::U8 => {
            if !v.is_finite() {
                v
            } else {
                f64::from(v as u8)
            }
        }
        DType::U32 => {
            if !v.is_finite() {
                v
            } else {
                f64::from(v as u32)
            }
        }
        DType::Bool => {
            if !v.is_finite() {
                v
            } else if v != 0.0 {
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

    #[test]
    fn cast_f64_to_dtype_val_propagates_nonfinite_and_preserves_finite() {
        for dtype in [
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::U32,
            DType::Bool,
        ] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let out = cast_f64_to_dtype_val("test_cast", bad, dtype).unwrap();
                assert!(
                    !out.is_finite(),
                    "expected non-finite for dtype={dtype:?}, bad={bad}, got {out}"
                );
            }
        }

        assert_eq!(
            cast_f64_to_dtype_val("test_cast", -3.9, DType::I8).unwrap(),
            -3.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", 1234.7, DType::I16).unwrap(),
            1234.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", -42.8, DType::I32).unwrap(),
            -42.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", 1_000_000.5, DType::I64).unwrap(),
            1_000_000.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", 200.9, DType::U8).unwrap(),
            200.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", -5.0, DType::U32).unwrap(),
            0.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", 0.0, DType::Bool).unwrap(),
            0.0
        );
        assert_eq!(
            cast_f64_to_dtype_val("test_cast", -2.5, DType::Bool).unwrap(),
            1.0
        );
    }

    #[test]
    fn execute_ir_cpu_nonfinite_cast_and_huber_grad_and_finite_regressions() {
        use ojas_core::IrBuilder;

        let budget = Budget::new(1 << 20);
        let hx = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], &budget).unwrap();

        // Intermediate Cast to I8, I16, I64, U8, Bool propagates NaN, +Inf, -Inf to OjasError::NonFinite.
        for cast_dtype in [DType::I8, DType::I16, DType::I64, DType::U8, DType::Bool] {
            for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
                let mut bld = IrBuilder::from_tensors("cpu_cast_nf", &[&hx]).unwrap();
                let x = bld.input(0);
                let faulted = match fault_kind {
                    "nan_sqrt" => bld.unary(IrUnaryOp::Sqrt, x),
                    "pos_inf" => bld.unary(IrUnaryOp::Exp, x),
                    "neg_inf" => {
                        let ex = bld.unary(IrUnaryOp::Exp, x);
                        bld.unary(IrUnaryOp::Neg, ex)
                    }
                    _ => unreachable!(),
                };
                let casted = bld.cast(faulted, cast_dtype);
                bld.output_elementwise(casted, DType::F32);
                let graph = bld.build("cpu_cast_nf").unwrap();

                let res = execute_ir_cpu("cpu_cast_nf", &budget, &graph, &[&hx]);
                assert!(
                    matches!(res, Err(OjasError::NonFinite { .. })),
                    "cast_dtype={cast_dtype:?} fault_kind={fault_kind}: expected NonFinite, got {res:?}"
                );
            }
        }

        // Unselected Select branch containing a non-finite Cast must NOT fail eagerly.
        {
            let mut bld = IrBuilder::from_tensors("cpu_select_cast_lazy", &[&hx]).unwrap();
            let x = bld.input(0);
            let faulted = bld.unary(IrUnaryOp::Sqrt, x);
            let casted = bld.cast(faulted, DType::I8);
            let zero = bld.const_f32(0.0);
            let safe_val = bld.const_f32(7.0);
            let selected = bld.select(zero, casted, safe_val);
            bld.output_elementwise(selected, DType::F32);
            let graph = bld.build("cpu_select_cast_lazy").unwrap();

            let outs = execute_ir_cpu("cpu_select_cast_lazy", &budget, &graph, &[&hx]).unwrap();
            for i in 0..4 {
                assert_eq!(
                    outs[0]
                        .read_host_f64_at_elem("cpu_select_cast_lazy", i)
                        .unwrap(),
                    7.0
                );
            }
        }

        // HuberGrad propagates NaN, +Inf, and -Inf diff to OjasError::NonFinite.
        for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
            let mut bld = IrBuilder::from_tensors("cpu_huber_nf", &[&hx]).unwrap();
            let x = bld.input(0);
            let faulted = match fault_kind {
                "nan_sqrt" => bld.unary(IrUnaryOp::Sqrt, x),
                "pos_inf" => bld.unary(IrUnaryOp::Exp, x),
                "neg_inf" => {
                    let ex = bld.unary(IrUnaryOp::Exp, x);
                    bld.unary(IrUnaryOp::Neg, ex)
                }
                _ => unreachable!(),
            };
            let hg = bld.push(IrNode::HuberGrad {
                diff: faulted,
                delta: 1.5,
                inv_n: 0.25,
            });
            bld.output_elementwise(hg, DType::F32);
            let graph = bld.build("cpu_huber_nf").unwrap();

            let res = execute_ir_cpu("cpu_huber_nf", &budget, &graph, &[&hx]);
            assert!(
                matches!(res, Err(OjasError::NonFinite { .. })),
                "huber_grad fault_kind={fault_kind}: expected NonFinite, got {res:?}"
            );
        }

        // Finite regressions for PowConst, Pow, HuberGrad, and Cast.
        {
            let ha = Tensor::from_f32(&[-2.0, -0.5, 0.5, 3.0], &[4], &budget).unwrap();
            let hb = Tensor::from_f32(&[3.0, 0.0, 2.0, 2.0], &[4], &budget).unwrap();
            let read_all = |t: &Tensor| -> Vec<f64> {
                (0..4)
                    .map(|i| t.read_host_f64_at_elem("cpu_finite_reg", i).unwrap())
                    .collect()
            };

            let mut bld = IrBuilder::from_tensors("cpu_finite_reg", &[&ha, &hb]).unwrap();
            let a = bld.input(0);
            let b = bld.input(1);
            let p0 = bld.unary(IrUnaryOp::PowConst(0.0), a);
            let pb = bld.binary(IrBinaryOp::Pow, a, b);
            let hg = bld.push(IrNode::HuberGrad {
                diff: a,
                delta: 1.0,
                inv_n: 0.5,
            });
            bld.output_elementwise(p0, DType::F32);
            bld.output_elementwise(pb, DType::F32);
            bld.output_elementwise(hg, DType::F32);
            let graph = bld.build("cpu_finite_reg").unwrap();

            let outs = execute_ir_cpu("cpu_finite_reg", &budget, &graph, &[&ha, &hb]).unwrap();
            assert_eq!(read_all(&outs[0]), vec![1.0, 1.0, 1.0, 1.0]);
            assert_eq!(read_all(&outs[1]), vec![-8.0, 1.0, 0.25, 9.0]);
            assert_eq!(read_all(&outs[2]), vec![-0.5, -0.25, 0.25, 0.5]);

            let mut bld = IrBuilder::from_tensors("cpu_finite_cast_reg", &[&ha, &hb]).unwrap();
            let a = bld.input(0);
            let b = bld.input(1);
            let c_i8 = bld.cast(a, DType::I8);
            let c_bool = bld.cast(b, DType::Bool);
            bld.output_elementwise(c_i8, DType::F32);
            bld.output_elementwise(c_bool, DType::F32);
            let graph = bld.build("cpu_finite_cast_reg").unwrap();

            let outs = execute_ir_cpu("cpu_finite_cast_reg", &budget, &graph, &[&ha, &hb]).unwrap();
            assert_eq!(read_all(&outs[0]), vec![-2.0, 0.0, 0.0, 3.0]);
            assert_eq!(read_all(&outs[1]), vec![1.0, 0.0, 1.0, 1.0]);
        }
    }
}
