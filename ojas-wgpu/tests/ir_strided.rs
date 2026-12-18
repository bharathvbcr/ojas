//! Strided, broadcasted IR execution, F16 compute, fail-closed dtype capability
//! checks, and bounded shader cache tests on `WgpuBackend`.

mod common;

use std::time::Duration;

use common::*;
use ojas_core::{
    ir, BackendCore, BackendFloat, Budget, DType, IrBinaryOp, IrBuilder, IrReduceOp, IrUnaryOp,
    OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

#[test]
fn strided_broadcasted_ir_matches_cpu() {
    let g = gpu();
    let c = cpu();

    // Non-contiguous transposed 2D view [3, 4] (from [4, 3]) + broadcasted [1, 4]
    let ha_base = Tensor::from_f32(
        &(1..=12).map(|v| v as f32 * 0.25).collect::<Vec<_>>(),
        &[4, 3],
        host_budget(),
    )
    .unwrap();
    let hb_host = Tensor::from_f32(&[0.5, 1.0, 1.5, 2.0], &[1, 4], host_budget()).unwrap();

    let ga_base = up(&ha_base);
    let gb_dev = up(&hb_host);

    let ha_t = ha_base.view(&[3, 4], &[1, 3], 0).unwrap();
    let ga_t = ga_base.view(&[3, 4], &[1, 3], 0).unwrap();
    assert!(!ga_t.is_contiguous().unwrap());

    // Strided + broadcasted sub_forward via execute_ir
    let graph = ir::ops::sub_forward(&ga_t, &gb_dev).unwrap();
    let c_out = c
        .execute_ir("sub_forward", &graph, &[&ha_t, &hb_host])
        .unwrap();
    let g_out = g
        .execute_ir("sub_forward", &graph, &[&ga_t, &gb_dev])
        .unwrap();
    close("strided_broadcast_sub", &g_out[0], &c_out[0]);

    // Strided + broadcasted div_forward via execute_ir
    let graph_div = ir::ops::div_forward(&ga_t, &gb_dev).unwrap();
    let c_div = c
        .execute_ir("div_forward", &graph_div, &[&ha_t, &hb_host])
        .unwrap();
    let g_div = g
        .execute_ir("div_forward", &graph_div, &[&ga_t, &gb_dev])
        .unwrap();
    close("strided_broadcast_div", &g_div[0], &c_div[0]);

    // Strided ReduceAxis(Mean) over axis 1
    let mut bld = IrBuilder::from_tensors("strided_reduce_axis", &[&ga_t, &gb_dev]).unwrap();
    let x = bld.input(0);
    let y = bld.input(1);
    let prod = bld.binary(IrBinaryOp::Mul, x, y);
    let exp_p = bld.unary(IrUnaryOp::Exp, prod);
    bld.output_reduce_axis(exp_p, 1, IrReduceOp::Mean, DType::F32);
    let graph_red = bld.build("strided_reduce_axis").unwrap();
    let c_red = c
        .execute_ir("strided_reduce_axis", &graph_red, &[&ha_t, &hb_host])
        .unwrap();
    let g_red = g
        .execute_ir("strided_reduce_axis", &graph_red, &[&ga_t, &gb_dev])
        .unwrap();
    close("strided_reduce_axis_mean", &g_red[0], &c_red[0]);

    // Strided ReduceAll(Mean) (huber_loss_forward)
    let graph_huber = ir::ops::huber_loss_forward(&ga_t, &gb_dev, 0.75).unwrap();
    let c_hub = c
        .execute_ir("huber_loss_forward", &graph_huber, &[&ha_t, &hb_host])
        .unwrap();
    let g_hub = g
        .execute_ir("huber_loss_forward", &graph_huber, &[&ga_t, &gb_dev])
        .unwrap();
    close("strided_huber_loss", &g_hub[0], &c_hub[0]);
}

#[test]
fn f16_fill_and_ir_compute_and_fail_closed_dtypes() {
    let g = gpu();
    let c = cpu();

    // F16 fill on wgpu matches CPU
    let gf = g.fill(&[3, 5], DType::F16, 1.5).unwrap();
    let cf = c.fill(&[3, 5], DType::F16, 1.5).unwrap();
    let gf_host = g.download(&gf).unwrap();
    assert_eq!(gf_host.dtype(), DType::F16);
    for i in 0..15 {
        assert_eq!(
            gf_host.read_host_f64_at_elem("f16_fill", i).unwrap(),
            cf.read_host_f64_at_elem("f16_fill", i).unwrap()
        );
    }

    // F16 IR execution on wgpu (odd element count tests 2-element packed tail)
    let make_f16 = |vals: &[f32]| -> Tensor {
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| ojas_core::f32_to_f16(v).to_le_bytes())
            .collect();
        Tensor::from_le_reader(&[vals.len()], DType::F16, host_budget(), |offset, dst| {
            let off = offset as usize;
            dst.copy_from_slice(&bytes[off..off + dst.len()]);
            Ok::<_, OjasError>(())
        })
        .unwrap()
    };
    let ha = make_f16(&[1.0, 2.0, 3.0, 4.0, 5.0]);
    let hb = make_f16(&[0.5, 1.0, 1.5, 2.0, 2.5]);
    let ga = up(&ha);
    let gb = up(&hb);
    let graph = ir::ops::sub_forward(&ga, &gb).unwrap();
    let c_out = c.execute_ir("sub_forward", &graph, &[&ha, &hb]).unwrap();
    let g_out = g.execute_ir("sub_forward", &graph, &[&ga, &gb]).unwrap();
    let g_out_host = g.download(&g_out[0]).unwrap();
    assert_eq!(g_out_host.dtype(), DType::F16);
    for i in 0..5 {
        assert_eq!(
            g_out_host.read_host_f64_at_elem("f16_sub", i).unwrap(),
            c_out[0].read_host_f64_at_elem("f16_sub", i).unwrap()
        );
    }

    // Unsupported dtypes on wgpu fail closed with OjasError::Dtype (zero silent CPU fallback)
    let f64_t = Tensor::from_f64(&[1.0, 2.0], &[2], host_budget()).unwrap();
    let f64_dev = g.upload(&f64_t).unwrap();
    let graph_f64 = ir::ops::exp_forward(&f64_dev).unwrap();
    let err = g
        .execute_ir("exp_forward", &graph_f64, &[&f64_dev])
        .unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::Dtype {
                got: DType::F64,
                ..
            }
        ),
        "expected fail-closed Dtype error for F64 on wgpu, got {err:?}"
    );
}

#[test]
fn bounded_ir_shader_cache_enforces_budget_and_reuses_across_shapes() {
    let base = gpu();
    let budget = Budget::new(64 << 20);
    let backend = WgpuBackend::with_context(base.context().clone(), budget.clone())
        .with_ir_cache_bounds(2, 256 * 1024, Some(Duration::from_secs(10)))
        .unwrap();

    // Repeated strided shapes for the same IR graph hit the cache with 0 recompiles.
    for shape in [&[2usize, 4][..], &[3, 5][..], &[4, 4][..]] {
        let h1 = host(10, shape);
        let h2 = host(11, shape);
        let d1 = backend.upload(&h1).unwrap();
        let d2 = backend.upload(&h2).unwrap();
        let g_sub = ir::ops::sub_forward(&d1, &d2).unwrap();
        let _ = backend
            .execute_ir("sub_forward", &g_sub, &[&d1, &d2])
            .unwrap();
    }
    let stats = backend.ir_cache_stats();
    assert_eq!(
        stats.misses, 1,
        "expected 1 compile across 3 distinct shapes"
    );
    assert_eq!(
        stats.hits, 2,
        "expected 2 cache hits across distinct shapes"
    );
    assert_eq!(stats.live_entries, 1);

    // Inserting more distinct graphs than max_entries=2 evicts LRU cleanly.
    let h = host(20, &[2, 4]);
    let d = backend.upload(&h).unwrap();
    let g_exp = ir::ops::exp_forward(&d).unwrap();
    let _ = backend.execute_ir("exp_forward", &g_exp, &[&d]).unwrap();
    let g_pow2 = ir::ops::pow_forward(&d, 2.0).unwrap();
    let _ = backend.execute_ir("pow_forward", &g_pow2, &[&d]).unwrap();
    let g_pow3 = ir::ops::pow_forward(&d, 3.0).unwrap();
    let _ = backend.execute_ir("pow_forward", &g_pow3, &[&d]).unwrap();
    let stats2 = backend.ir_cache_stats();
    assert!(
        stats2.live_entries <= 2,
        "cache entries {} exceeded max_entries 2",
        stats2.live_entries
    );
    assert!(stats2.evictions >= 2, "expected LRU evictions: {stats2:?}");

    // Zero compile deadline fails closed on cache miss.
    let tight = WgpuBackend::with_context(base.context().clone(), Budget::new(64 << 20))
        .with_ir_cache_bounds(4, 256 * 1024, Some(Duration::from_nanos(0)))
        .unwrap();
    let d_tight = tight.upload(&h).unwrap();
    let g_tight = ir::ops::exp_forward(&d_tight).unwrap();
    let err = tight
        .execute_ir("exp_forward", &g_tight, &[&d_tight])
        .unwrap_err();
    assert!(
        matches!(err, OjasError::Unsupported { .. }),
        "expected deadline failure, got {err:?}"
    );
}

fn assert_ir_nonfinite(g: &WgpuBackend, res: Result<Vec<Tensor>, OjasError>, label: &'static str) {
    match res {
        Err(OjasError::NonFinite { .. }) => {}
        Ok(outs) => {
            let sync_res = g.sync();
            if sync_res.is_ok() {
                let host_out = g.download(&outs[0]).ok();
                let val = host_out
                    .as_ref()
                    .and_then(|t| t.read_host_f64_at_elem(label, 0).ok());
                panic!(
                    "{label}: expected OjasError::NonFinite on sync, got Ok(()) (out[0][0]={val:?})"
                );
            }
            assert!(
                matches!(sync_res, Err(OjasError::NonFinite { .. })),
                "{label}: expected OjasError::NonFinite on sync, got {sync_res:?}"
            );
        }
        Err(other) => panic!("{label}: expected OjasError::NonFinite, got {other:?}"),
    }
}

#[test]
fn execute_ir_propagates_nonfinite_faults_and_f16_overflow() {
    // 1. NaN via division by zero in F32 Elementwise1.
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], host_budget()).unwrap())
            .unwrap();
        let b = g
            .upload(&Tensor::from_f32(&[1.0, 0.0, 1.0], &[3], host_budget()).unwrap())
            .unwrap();
        let graph = ir::ops::div_forward(&a, &b).unwrap();
        let res = g.execute_ir("div_forward", &graph, &[&a, &b]);
        assert_ir_nonfinite(&g, res, "f32_div_zero_nan");
    }

    // 2. Inf via exp(100.0) in F32 Elementwise1.
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[0.0, 100.0, 1.0], &[3], host_budget()).unwrap())
            .unwrap();
        let graph = ir::ops::exp_forward(&a).unwrap();
        let res = g.execute_ir("exp_forward", &graph, &[&a]);
        assert_ir_nonfinite(&g, res, "f32_exp_inf");
    }

    // 3. F16 Elementwise2 overflow above 65504.0 (including odd tail element).
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[1.0, 2.0, 40000.0], &[3], host_budget()).unwrap())
            .unwrap();
        let b = g
            .upload(&Tensor::from_f32(&[1.0, 2.0, 40000.0], &[3], host_budget()).unwrap())
            .unwrap();
        let mut bld = IrBuilder::from_tensors("f16_elem_overflow", &[&a, &b]).unwrap();
        let x = bld.input(0);
        let y = bld.input(1);
        let sum = bld.binary(IrBinaryOp::Add, x, y);
        bld.output_elementwise(sum, DType::F16);
        let graph = bld.build("f16_elem_overflow").unwrap();
        let res = g.execute_ir("f16_elem_overflow", &graph, &[&a, &b]);
        assert_ir_nonfinite(&g, res, "f16_elementwise2_overflow");
    }

    // 4. F16 ReduceAll overflow above 65504.0.
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[40000.0, 40000.0], &[2], host_budget()).unwrap())
            .unwrap();
        let mut bld = IrBuilder::from_tensors("f16_reduce_all_overflow", &[&a]).unwrap();
        let x = bld.input(0);
        bld.output_reduce_all(x, IrReduceOp::Sum, DType::F16);
        let graph = bld.build("f16_reduce_all_overflow").unwrap();
        let res = g.execute_ir("f16_reduce_all_overflow", &graph, &[&a]);
        assert_ir_nonfinite(&g, res, "f16_reduce_all_overflow");
    }

    // 5. F16 ReduceAxis overflow above 65504.0 (staged f32 -> narrow_f16).
    {
        let g = fresh();
        let a = g
            .upload(
                &Tensor::from_f32(
                    &[1.0, 2.0, 3.0, 4.0, 40000.0, 40000.0],
                    &[3, 2],
                    host_budget(),
                )
                .unwrap(),
            )
            .unwrap();
        let mut bld = IrBuilder::from_tensors("f16_reduce_axis_overflow", &[&a]).unwrap();
        let x = bld.input(0);
        bld.output_reduce_axis(x, 1, IrReduceOp::Sum, DType::F16);
        let graph = bld.build("f16_reduce_axis_overflow").unwrap();
        let res = g.execute_ir("f16_reduce_axis_overflow", &graph, &[&a]);
        assert_ir_nonfinite(&g, res, "f16_reduce_axis_overflow");
    }

    // 6. Bf16 ReduceAxis NonFinite via exp overflow (staged f32 -> narrow_bf16).
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[0.0, 1.0, 100.0, 0.0], &[2, 2], host_budget()).unwrap())
            .unwrap();
        let mut bld = IrBuilder::from_tensors("bf16_reduce_axis_inf", &[&a]).unwrap();
        let x = bld.input(0);
        let ex = bld.unary(IrUnaryOp::Exp, x);
        bld.output_reduce_axis(ex, 1, IrReduceOp::Sum, DType::Bf16);
        let graph = bld.build("bf16_reduce_axis_inf").unwrap();
        let res = g.execute_ir("bf16_reduce_axis_inf", &graph, &[&a]);
        assert_ir_nonfinite(&g, res, "bf16_reduce_axis_inf");
    }

    // 7. Boundary check: exact max finite F16 (65504.0) succeeds without faulting.
    {
        let g = fresh();
        let a = g
            .upload(&Tensor::from_f32(&[32752.0, 32752.0], &[1, 2], host_budget()).unwrap())
            .unwrap();
        let mut bld = IrBuilder::from_tensors("f16_reduce_axis_max_finite", &[&a]).unwrap();
        let x = bld.input(0);
        bld.output_reduce_axis(x, 1, IrReduceOp::Sum, DType::F16);
        let graph = bld.build("f16_reduce_axis_max_finite").unwrap();
        let out = g
            .execute_ir("f16_reduce_axis_max_finite", &graph, &[&a])
            .unwrap();
        let host_out = g.download(&out[0]).unwrap();
        assert_eq!(host_out.dtype(), DType::F16);
        assert_eq!(
            host_out
                .read_host_f64_at_elem("f16_reduce_axis_max_finite", 0)
                .unwrap(),
            65504.0
        );
    }
}

fn assert_cpu_nonfinite(res: Result<Vec<Tensor>, OjasError>, label: &str) {
    assert!(
        matches!(res, Err(OjasError::NonFinite { .. })),
        "{label}: expected CPU OjasError::NonFinite, got {res:?}"
    );
}

#[test]
fn execute_ir_nonfinite_parity_cpu_and_wgpu() {
    let c = cpu();

    // 1. ReduceAll and ReduceAxis across all 4 reduction ops (Sum, Mean, Max, Min)
    //    and both float (F32, F16, Bf16) and integer (I32, U32) output dtypes,
    //    for both intermediate NaN (sqrt(-1)) and +Inf (exp(100)).
    for (fault_kind, vals) in [
        ("nan_sqrt", vec![1.0f32, -1.0, 2.0, 3.0]),
        ("inf_exp", vec![0.0f32, 100.0, 1.0, 2.0]),
    ] {
        let h_in = Tensor::from_f32(&vals, &[2, 2], host_budget()).unwrap();
        for rop in [
            IrReduceOp::Sum,
            IrReduceOp::Mean,
            IrReduceOp::Max,
            IrReduceOp::Min,
        ] {
            for out_dtype in [DType::F32, DType::F16, DType::Bf16, DType::I32, DType::U32] {
                // ReduceAll
                {
                    let g = fresh();
                    let g_in = g.upload(&h_in).unwrap();
                    let mut bld = IrBuilder::from_tensors("reduce_all_nf", &[&g_in]).unwrap();
                    let x = bld.input(0);
                    let faulted = if fault_kind == "nan_sqrt" {
                        bld.unary(IrUnaryOp::Sqrt, x)
                    } else {
                        bld.unary(IrUnaryOp::Exp, x)
                    };
                    bld.output_reduce_all(faulted, rop, out_dtype);
                    let graph = bld.build("reduce_all_nf").unwrap();

                    let label = format!("reduce_all_{fault_kind}_{rop:?}_{out_dtype:?}");
                    assert_cpu_nonfinite(c.execute_ir("reduce_all_nf", &graph, &[&h_in]), &label);
                    let g_res = g.execute_ir("reduce_all_nf", &graph, &[&g_in]);
                    assert_ir_nonfinite(&g, g_res, "reduce_all_nf");
                }

                // ReduceAxis
                {
                    let g = fresh();
                    let g_in = g.upload(&h_in).unwrap();
                    let mut bld = IrBuilder::from_tensors("reduce_axis_nf", &[&g_in]).unwrap();
                    let x = bld.input(0);
                    let faulted = if fault_kind == "nan_sqrt" {
                        bld.unary(IrUnaryOp::Sqrt, x)
                    } else {
                        bld.unary(IrUnaryOp::Exp, x)
                    };
                    bld.output_reduce_axis(faulted, 1, rop, out_dtype);
                    let graph = bld.build("reduce_axis_nf").unwrap();

                    let label = format!("reduce_axis_{fault_kind}_{rop:?}_{out_dtype:?}");
                    assert_cpu_nonfinite(c.execute_ir("reduce_axis_nf", &graph, &[&h_in]), &label);
                    let g_res = g.execute_ir("reduce_axis_nf", &graph, &[&g_in]);
                    assert_ir_nonfinite(&g, g_res, "reduce_axis_nf");
                }
            }
        }
    }

    // 2. Elementwise Unary Relu and Sign with intermediate NaN, +Inf, and -Inf
    //    into F32, I32, and U32 outputs.
    for uop in [IrUnaryOp::Relu, IrUnaryOp::Sign] {
        for out_dtype in [DType::F32, DType::I32, DType::U32] {
            for fault_kind in ["nan_sqrt", "nan_div0", "pos_inf", "neg_inf"] {
                let g = fresh();
                let ha = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
                let hb = Tensor::from_f32(&[1.0, 0.0, 1.0, 1.0], &[4], host_budget()).unwrap();
                let ga = g.upload(&ha).unwrap();
                let gb = g.upload(&hb).unwrap();

                let mut bld = IrBuilder::from_tensors("unary_nf", &[&ga, &gb]).unwrap();
                let x = bld.input(0);
                let y = bld.input(1);
                let faulted = match fault_kind {
                    "nan_sqrt" => bld.unary(IrUnaryOp::Sqrt, x),
                    "nan_div0" => bld.binary(IrBinaryOp::Div, x, y),
                    "pos_inf" => bld.unary(IrUnaryOp::Exp, x),
                    "neg_inf" => {
                        let ex = bld.unary(IrUnaryOp::Exp, x);
                        bld.unary(IrUnaryOp::Neg, ex)
                    }
                    _ => unreachable!(),
                };
                let out = bld.unary(uop, faulted);
                bld.output_elementwise(out, out_dtype);
                let graph = bld.build("unary_nf").unwrap();

                let label = format!("elem_{uop:?}_{fault_kind}_{out_dtype:?}");
                assert_cpu_nonfinite(c.execute_ir("unary_nf", &graph, &[&ha, &hb]), &label);
                let g_res = g.execute_ir("unary_nf", &graph, &[&ga, &gb]);
                assert_ir_nonfinite(&g, g_res, "unary_nf");
            }
        }
    }

    // 3. Elementwise Binary Max and Min with NaN / +Inf / -Inf on either side,
    //    into F32, I32, and U32 outputs.
    for bop in [IrBinaryOp::Max, IrBinaryOp::Min] {
        for out_dtype in [DType::F32, DType::I32, DType::U32] {
            for swap_sides in [false, true] {
                for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
                    let g = fresh();
                    let ha =
                        Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
                    let hb = Tensor::from_f32(&[5.0, 5.0, 5.0, 5.0], &[4], host_budget()).unwrap();
                    let ga = g.upload(&ha).unwrap();
                    let gb = g.upload(&hb).unwrap();

                    let mut bld = IrBuilder::from_tensors("binary_nf", &[&ga, &gb]).unwrap();
                    let x = bld.input(0);
                    let y = bld.input(1);
                    let faulted = match fault_kind {
                        "nan_sqrt" => bld.unary(IrUnaryOp::Sqrt, x),
                        "pos_inf" => bld.unary(IrUnaryOp::Exp, x),
                        "neg_inf" => {
                            let ex = bld.unary(IrUnaryOp::Exp, x);
                            bld.unary(IrUnaryOp::Neg, ex)
                        }
                        _ => unreachable!(),
                    };
                    let out = if swap_sides {
                        bld.binary(bop, y, faulted)
                    } else {
                        bld.binary(bop, faulted, y)
                    };
                    bld.output_elementwise(out, out_dtype);
                    let graph = bld.build("binary_nf").unwrap();

                    let label = format!("elem_{bop:?}_{fault_kind}_swap{swap_sides}_{out_dtype:?}");
                    assert_cpu_nonfinite(c.execute_ir("binary_nf", &graph, &[&ha, &hb]), &label);
                    let g_res = g.execute_ir("binary_nf", &graph, &[&ga, &gb]);
                    assert_ir_nonfinite(&g, g_res, "binary_nf");
                }
            }
        }
    }

    // 4. Chained DAG: Sqrt(-1) -> Relu -> Sign -> Max(_, 10.0) -> ReduceAxis(Min) -> I32/U32/F32.
    for out_dtype in [DType::F32, DType::I32, DType::U32] {
        let g = fresh();
        let ha = Tensor::from_f32(&[4.0, -1.0, 9.0, 16.0], &[2, 2], host_budget()).unwrap();
        let hb = Tensor::from_f32(&[10.0, 10.0, 10.0, 10.0], &[2, 2], host_budget()).unwrap();
        let ga = g.upload(&ha).unwrap();
        let gb = g.upload(&hb).unwrap();

        let mut bld = IrBuilder::from_tensors("chained_nan_dag", &[&ga, &gb]).unwrap();
        let x = bld.input(0);
        let y = bld.input(1);
        let sq = bld.unary(IrUnaryOp::Sqrt, x);
        let rl = bld.unary(IrUnaryOp::Relu, sq);
        let sg = bld.unary(IrUnaryOp::Sign, rl);
        let mx = bld.binary(IrBinaryOp::Max, sg, y);
        bld.output_reduce_axis(mx, 1, IrReduceOp::Min, out_dtype);
        let graph = bld.build("chained_nan_dag").unwrap();

        assert_cpu_nonfinite(
            c.execute_ir("chained_nan_dag", &graph, &[&ha, &hb]),
            &format!("chained_nan_{out_dtype:?}"),
        );
        let g_res = g.execute_ir("chained_nan_dag", &graph, &[&ga, &gb]);
        assert_ir_nonfinite(&g, g_res, "chained_nan_dag");
    }

    // 5. PowConst(0.0) and Pow with non-finite base or exponent must report OjasError::NonFinite
    //    on both CPU and wgpu.
    for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
        // PowConst(0.0) on non-finite base
        {
            let g = fresh();
            let ha = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
            let ga = g.upload(&ha).unwrap();

            let mut bld = IrBuilder::from_tensors("pow_const0_nf", &[&ga]).unwrap();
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
            let out = bld.unary(IrUnaryOp::PowConst(0.0), faulted);
            bld.output_elementwise(out, DType::F32);
            let graph = bld.build("pow_const0_nf").unwrap();

            let label = format!("pow_const0_{fault_kind}");
            assert_cpu_nonfinite(c.execute_ir("pow_const0_nf", &graph, &[&ha]), &label);
            let g_res = g.execute_ir("pow_const0_nf", &graph, &[&ga]);
            assert_ir_nonfinite(&g, g_res, "pow_const0_nf");
        }

        // Binary Pow with non-finite base (exponent 0.0) and non-finite exponent
        // (both positive and negative bases).
        for (case_label, base_vals, swap_fault_to_exp) in [
            ("nf_base_exp0", [0.0f32, 0.0, 0.0, 0.0], false),
            ("pos_base_nf_exp", [2.0f32, 2.0, 2.0, 2.0], true),
            ("neg_base_nf_exp", [-2.0f32, -2.0, -2.0, -2.0], true),
        ] {
            let g = fresh();
            let ha = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
            let hb = Tensor::from_f32(&base_vals, &[4], host_budget()).unwrap();
            let ga = g.upload(&ha).unwrap();
            let gb = g.upload(&hb).unwrap();

            let mut bld = IrBuilder::from_tensors("pow_bin_nf", &[&ga, &gb]).unwrap();
            let x = bld.input(0);
            let y = bld.input(1);
            let faulted = match fault_kind {
                "nan_sqrt" => bld.unary(IrUnaryOp::Sqrt, x),
                "pos_inf" => bld.unary(IrUnaryOp::Exp, x),
                "neg_inf" => {
                    let ex = bld.unary(IrUnaryOp::Exp, x);
                    bld.unary(IrUnaryOp::Neg, ex)
                }
                _ => unreachable!(),
            };
            let out = if swap_fault_to_exp {
                bld.binary(IrBinaryOp::Pow, y, faulted)
            } else {
                bld.binary(IrBinaryOp::Pow, faulted, y)
            };
            bld.output_elementwise(out, DType::F32);
            let graph = bld.build("pow_bin_nf").unwrap();

            let label = format!("pow_bin_{case_label}_{fault_kind}");
            assert_cpu_nonfinite(c.execute_ir("pow_bin_nf", &graph, &[&ha, &hb]), &label);
            let g_res = g.execute_ir("pow_bin_nf", &graph, &[&ga, &gb]);
            assert_ir_nonfinite(&g, g_res, "pow_bin_nf");
        }
    }

    // 6. HuberGrad with NaN, +Inf, and -Inf diff must report OjasError::NonFinite on both CPU and wgpu.
    for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
        let g = fresh();
        let ha = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
        let ga = g.upload(&ha).unwrap();

        let mut bld = IrBuilder::from_tensors("huber_grad_nf", &[&ga]).unwrap();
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
        let out = bld.push(ojas_core::IrNode::HuberGrad {
            diff: faulted,
            delta: 1.0,
            inv_n: 0.25,
        });
        bld.output_elementwise(out, DType::F32);
        let graph = bld.build("huber_grad_nf").unwrap();

        let label = format!("huber_grad_{fault_kind}");
        assert_cpu_nonfinite(c.execute_ir("huber_grad_nf", &graph, &[&ha]), &label);
        let g_res = g.execute_ir("huber_grad_nf", &graph, &[&ga]);
        assert_ir_nonfinite(&g, g_res, "huber_grad_nf");
    }

    // 7. Intermediate Cast to I32 and U32 must preserve non-finite intermediates into outputs.
    for cast_dtype in [DType::I32, DType::U32] {
        for out_dtype in [DType::F32, DType::I32, DType::U32] {
            for fault_kind in ["nan_sqrt", "pos_inf", "neg_inf"] {
                let g = fresh();
                let ha = Tensor::from_f32(&[1.0, -4.0, 2.0, 100.0], &[4], host_budget()).unwrap();
                let ga = g.upload(&ha).unwrap();

                let mut bld = IrBuilder::from_tensors("cast_nf", &[&ga]).unwrap();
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
                bld.output_elementwise(casted, out_dtype);
                let graph = bld.build("cast_nf").unwrap();

                let label = format!("cast_{cast_dtype:?}_{fault_kind}_{out_dtype:?}");
                assert_cpu_nonfinite(c.execute_ir("cast_nf", &graph, &[&ha]), &label);
                let g_res = g.execute_ir("cast_nf", &graph, &[&ga]);
                assert_ir_nonfinite(&g, g_res, "cast_nf");
            }
        }
    }

    // 8. Finite parity check: Relu, Sign, Max, Min into F32, I32, and U32 outputs match CPU.
    {
        let g = gpu();
        let ha = Tensor::from_f32(&[-3.0, -0.0, 0.0, 2.0, 5.0], &[5], host_budget()).unwrap();
        let hb = Tensor::from_f32(&[-1.0, 1.0, -2.0, 4.0, 3.0], &[5], host_budget()).unwrap();
        let ga = up(&ha);
        let gb = up(&hb);

        let mut bld = IrBuilder::from_tensors("finite_extrema_parity", &[&ga, &gb]).unwrap();
        let x = bld.input(0);
        let y = bld.input(1);
        let rl = bld.unary(IrUnaryOp::Relu, x);
        let sg = bld.unary(IrUnaryOp::Sign, x);
        let mx = bld.binary(IrBinaryOp::Max, x, y);
        let mn = bld.binary(IrBinaryOp::Min, x, y);
        bld.output_elementwise(rl, DType::F32);
        bld.output_elementwise(sg, DType::I32);
        bld.output_elementwise(mx, DType::U32);
        bld.output_elementwise(mn, DType::F32);
        let graph = bld.build("finite_extrema_parity").unwrap();

        let c_outs = c
            .execute_ir("finite_extrema_parity", &graph, &[&ha, &hb])
            .unwrap();
        let g_outs = g
            .execute_ir("finite_extrema_parity", &graph, &[&ga, &gb])
            .unwrap();
        for (out_idx, (co, go)) in c_outs.iter().zip(&g_outs).enumerate() {
            let gh = g.download(go).unwrap();
            assert_eq!(gh.dtype(), co.dtype());
            for i in 0..5 {
                assert_eq!(
                    gh.read_host_f64_at_elem("finite_extrema_parity", i)
                        .unwrap(),
                    co.read_host_f64_at_elem("finite_extrema_parity", i)
                        .unwrap(),
                    "output {out_idx} elem {i}"
                );
            }
        }
    }

    // 9. Finite parity check: PowConst, Pow, HuberGrad, and intermediate I32/U32 Cast match CPU.
    {
        let g = gpu();
        let ha = Tensor::from_f32(&[-3.0, -0.5, 0.0, 2.0, 5.0], &[5], host_budget()).unwrap();
        let hb = Tensor::from_f32(&[3.0, 0.0, 2.0, 4.0, 2.0], &[5], host_budget()).unwrap();
        let ga = up(&ha);
        let gb = up(&hb);

        // PowConst, Pow, HuberGrad (3 outputs)
        {
            let mut bld = IrBuilder::from_tensors("finite_pow_huber_parity", &[&ga, &gb]).unwrap();
            let x = bld.input(0);
            let y = bld.input(1);
            let p0 = bld.unary(IrUnaryOp::PowConst(0.0), x);
            let pb = bld.binary(IrBinaryOp::Pow, x, y);
            let hg = bld.push(ojas_core::IrNode::HuberGrad {
                diff: x,
                delta: 1.5,
                inv_n: 0.2,
            });
            bld.output_elementwise(p0, DType::F32);
            bld.output_elementwise(pb, DType::F32);
            bld.output_elementwise(hg, DType::F32);
            let graph = bld.build("finite_pow_huber_parity").unwrap();

            let c_outs = c
                .execute_ir("finite_pow_huber_parity", &graph, &[&ha, &hb])
                .unwrap();
            let g_outs = g
                .execute_ir("finite_pow_huber_parity", &graph, &[&ga, &gb])
                .unwrap();
            for (out_idx, (co, go)) in c_outs.iter().zip(&g_outs).enumerate() {
                let gh = g.download(go).unwrap();
                assert_eq!(gh.dtype(), co.dtype());
                for i in 0..5 {
                    let got = gh
                        .read_host_f64_at_elem("finite_pow_huber_parity", i)
                        .unwrap();
                    let want = co
                        .read_host_f64_at_elem("finite_pow_huber_parity", i)
                        .unwrap();
                    assert!(
                        (got - want).abs() <= 1e-5,
                        "pow_huber output {out_idx} elem {i}: got={got} want={want}"
                    );
                }
            }
        }

        // Intermediate Cast to I32 and U32 (2 outputs)
        {
            let mut bld = IrBuilder::from_tensors("finite_cast_parity", &[&ga]).unwrap();
            let x = bld.input(0);
            let ci = bld.cast(x, DType::I32);
            let cu = bld.cast(x, DType::U32);
            bld.output_elementwise(ci, DType::F32);
            bld.output_elementwise(cu, DType::F32);
            let graph = bld.build("finite_cast_parity").unwrap();

            let c_outs = c.execute_ir("finite_cast_parity", &graph, &[&ha]).unwrap();
            let g_outs = g.execute_ir("finite_cast_parity", &graph, &[&ga]).unwrap();
            for (out_idx, (co, go)) in c_outs.iter().zip(&g_outs).enumerate() {
                let gh = g.download(go).unwrap();
                assert_eq!(gh.dtype(), co.dtype());
                for i in 0..5 {
                    assert_eq!(
                        gh.read_host_f64_at_elem("finite_cast_parity", i).unwrap(),
                        co.read_host_f64_at_elem("finite_cast_parity", i).unwrap(),
                        "cast output {out_idx} elem {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn reduce_axis_16bit_bf16_and_f16_parity_even_and_odd() {
    let g = gpu();
    let c = cpu();

    for out_dtype in [DType::Bf16, DType::F16] {
        // Even (4) and odd (5) output lengths over contiguous inputs.
        for (rows, cols, op) in [
            (4usize, 7usize, IrReduceOp::Sum),
            (5usize, 6usize, IrReduceOp::Sum),
            (6usize, 5usize, IrReduceOp::Mean),
            (3usize, 8usize, IrReduceOp::Max),
        ] {
            let vals: Vec<f32> = (0..(rows * cols))
                .map(|i| ((i as f32) - 10.0) * 0.25)
                .collect();
            let hx = Tensor::from_f32(&vals, &[rows, cols], host_budget()).unwrap();
            let gx = up(&hx);

            let mut bld = IrBuilder::from_tensors("reduce_axis_16bit", &[&gx]).unwrap();
            let x = bld.input(0);
            bld.output_reduce_axis(x, 1, op, out_dtype);
            let graph = bld.build("reduce_axis_16bit").unwrap();

            let c_out = c.execute_ir("reduce_axis_16bit", &graph, &[&hx]).unwrap();
            let g_out = g.execute_ir("reduce_axis_16bit", &graph, &[&gx]).unwrap();
            let g_host = g.download(&g_out[0]).unwrap();

            assert_eq!(g_host.dtype(), out_dtype);
            assert_eq!(g_host.shape(), &[rows]);
            for i in 0..rows {
                let got = g_host
                    .read_host_f64_at_elem("reduce_axis_16bit", i)
                    .unwrap();
                let want = c_out[0]
                    .read_host_f64_at_elem("reduce_axis_16bit", i)
                    .unwrap();
                assert!(
                    (got - want).abs() <= 1e-2,
                    "dtype={out_dtype:?} rows={rows} cols={cols} op={op:?} elem {i}: got={got} want={want}"
                );
            }
        }

        // Strided (transposed) input with odd output length [5].
        let base_vals: Vec<f32> = (0..20).map(|i| (i as f32 + 1.0) * 0.5).collect();
        let h_base = Tensor::from_f32(&base_vals, &[4, 5], host_budget()).unwrap();
        let g_base = up(&h_base);
        let h_t = h_base.view(&[5, 4], &[1, 5], 0).unwrap();
        let g_t = g_base.view(&[5, 4], &[1, 5], 0).unwrap();
        assert!(!g_t.is_contiguous().unwrap());

        let mut bld = IrBuilder::from_tensors("strided_reduce_axis_16bit", &[&g_t]).unwrap();
        let x = bld.input(0);
        bld.output_reduce_axis(x, 1, IrReduceOp::Sum, out_dtype);
        let graph = bld.build("strided_reduce_axis_16bit").unwrap();

        let c_out = c
            .execute_ir("strided_reduce_axis_16bit", &graph, &[&h_t])
            .unwrap();
        let g_out = g
            .execute_ir("strided_reduce_axis_16bit", &graph, &[&g_t])
            .unwrap();
        let g_host = g.download(&g_out[0]).unwrap();
        assert_eq!(g_host.dtype(), out_dtype);
        assert_eq!(g_host.shape(), &[5]);
        for i in 0..5 {
            assert_eq!(
                g_host
                    .read_host_f64_at_elem("strided_reduce_axis_16bit", i)
                    .unwrap(),
                c_out[0]
                    .read_host_f64_at_elem("strided_reduce_axis_16bit", i)
                    .unwrap(),
                "strided dtype={out_dtype:?} elem {i}"
            );
        }
    }
}

#[test]
fn reduce_axis_16bit_staging_buffer_budget_accounting() {
    let base = gpu();
    let cap = 1 << 20; // 1 MiB
    let budget = Budget::new(cap);
    let backend = WgpuBackend::with_context(base.context().clone(), budget.clone());

    let out_elems = 1024usize;
    let hx = host(77, &[out_elems, 4]);
    let gx = backend.upload(&hx).unwrap();

    let mut bld = IrBuilder::from_tensors("staged_budget_test", &[&gx]).unwrap();
    let x = bld.input(0);
    bld.output_reduce_axis(x, 1, IrReduceOp::Sum, DType::F16);
    let graph = bld.build("staged_budget_test").unwrap();

    // Warm up once so the IR shader is cached in `backend.ir_cache`.
    let out = backend
        .execute_ir("staged_budget_test", &graph, &[&gx])
        .unwrap();
    backend.sync().unwrap();

    // After sync, only the persistent tensors and IR cache entry remain charged;
    // the 4096-byte f32 staging buffer has been released.
    let used_with_out = budget.live_bytes().unwrap();
    drop(out);
    let base_used = budget.live_bytes().unwrap();
    let out_bytes = (out_elems * DType::F16.size()) as u64; // 2048 bytes
    assert_eq!(
        used_with_out - base_used,
        out_bytes,
        "only the packed 16-bit output should remain charged after sync"
    );

    // Reserve enough of the budget so that the 2048-byte packed output + small
    // metadata buffer fit, but the 4096-byte f32 staging buffer does not.
    let staging_bytes = (out_elems * 4) as u64; // 4096 bytes
    let remaining_for_call = out_bytes + 1024; // < out_bytes + staging_bytes
    assert!(remaining_for_call < out_bytes + staging_bytes);
    let filler_bytes = cap - base_used - remaining_for_call;
    let _filler = budget.try_reserve(filler_bytes).unwrap();

    let err = backend
        .execute_ir("staged_budget_test", &graph, &[&gx])
        .unwrap_err();
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded when f32 staging buffer exceeds budget, got {err:?}"
    );

    // Releasing the filler allows the staged 16-bit ReduceAxis to succeed again
    // and releases the staging buffer on sync.
    drop(_filler);
    let out2 = backend
        .execute_ir("staged_budget_test", &graph, &[&gx])
        .unwrap();
    backend.sync().unwrap();
    assert_eq!(budget.live_bytes().unwrap(), base_used + out_bytes);
    drop(out2);
    assert_eq!(budget.live_bytes().unwrap(), base_used);
}
