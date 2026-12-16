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
        let _ = backend.sub_forward(&d1, &d2).unwrap();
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
    let _ = backend.exp_forward(&d).unwrap();
    let _ = backend.pow_forward(&d, 2.0).unwrap();
    let _ = backend.pow_forward(&d, 3.0).unwrap();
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
    let err = tight.exp_forward(&d_tight).unwrap_err();
    assert!(
        matches!(err, OjasError::Unsupported { .. }),
        "expected deadline failure, got {err:?}"
    );
}
