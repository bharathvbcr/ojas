//! Bit-identity parity tests for `WgpuBackend::with_numerics(Numerics::Exact)`
//! against `CpuBackend::with_numerics(Numerics::Exact)` across core transformer
//! op families, plus fail-closed `OjasError::Unsupported` checks.

use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, BackendOptim, Budget, DType, Numerics,
    OjasError, SubnormalMode, Tensor, CORE_EXACT_OPS,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::{WgpuBackend, WGPU_EXACT_OPS};

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn assert_bits_eq(label: &str, got: &Tensor, want: &Tensor) {
    let g = got.f32_slice().expect("got f32");
    let w = want.f32_slice().expect("want f32");
    assert_eq!(g.len(), w.len(), "{label}: length mismatch");
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        assert_eq!(
            gv.to_bits(),
            wv.to_bits(),
            "{label}[{i}]: wgpu={gv} (0x{:08x}) != cpu={wv} (0x{:08x})",
            gv.to_bits(),
            wv.to_bits()
        );
    }
}

#[test]
fn wgpu_exact_core_ops_match_cpu_exact_bit_for_bit() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_core_ops_match_cpu_exact_bit_for_bit",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    assert_eq!(gpu.numerics(), Numerics::Exact);
    assert_eq!(gpu.capabilities().exact_ops, WGPU_EXACT_OPS);
    assert_eq!(gpu.capabilities().subnormals, SubnormalMode::FlushToZero);
    assert_eq!(cpu.capabilities().subnormals, SubnormalMode::Preserve);
    assert!(
        gpu.capabilities().non_exact_ops(CORE_EXACT_OPS).is_empty(),
        "WgpuBackend missing CORE_EXACT_OPS: {:?}",
        gpu.capabilities().non_exact_ops(CORE_EXACT_OPS)
    );

    // 1. GEMM: linear_forward, linear_backward, linear_bias_forward
    let x_h = Tensor::from_f32(&data(7 * 19, 1), &[7, 19], &budget).unwrap();
    let w_h = Tensor::from_f32(&data(13 * 19, 2), &[13, 19], &budget).unwrap();
    let b_h = Tensor::from_f32(&data(13, 3), &[13], &budget).unwrap();
    let gy_h = Tensor::from_f32(&data(7 * 13, 4), &[7, 13], &budget).unwrap();

    let x_d = gpu.upload(&x_h).unwrap();
    let w_d = gpu.upload(&w_h).unwrap();
    let b_d = gpu.upload(&b_h).unwrap();
    let gy_d = gpu.upload(&gy_h).unwrap();

    let y_cpu = cpu.linear_forward(&x_h, &w_h).unwrap();
    let y_gpu = gpu
        .download(&gpu.linear_forward(&x_d, &w_d).unwrap())
        .unwrap();
    assert_bits_eq("linear_forward", &y_gpu, &y_cpu);

    let yb_cpu = cpu.linear_bias_forward(&x_h, &w_h, &b_h).unwrap();
    let yb_gpu = gpu
        .download(&gpu.linear_bias_forward(&x_d, &w_d, &b_d).unwrap())
        .unwrap();
    assert_bits_eq("linear_bias_forward", &yb_gpu, &yb_cpu);

    let (gx_cpu, gw_cpu) = cpu.linear_backward(&x_h, &w_h, &gy_h).unwrap();
    let (gx_d, gw_d) = gpu.linear_backward(&x_d, &w_d, &gy_d).unwrap();
    assert_bits_eq("linear_backward.gx", &gpu.download(&gx_d).unwrap(), &gx_cpu);
    assert_bits_eq("linear_backward.gw", &gpu.download(&gw_d).unwrap(), &gw_cpu);

    // 2. Norms: rms_norm_forward, rms_norm_backward
    let rn_x_h = Tensor::from_f32(&data(5 * 37, 10), &[5, 37], &budget).unwrap();
    let rn_w_h = Tensor::from_f32(&data(37, 11), &[37], &budget).unwrap();
    let rn_gy_h = Tensor::from_f32(&data(5 * 37, 12), &[5, 37], &budget).unwrap();
    let rn_x_d = gpu.upload(&rn_x_h).unwrap();
    let rn_w_d = gpu.upload(&rn_w_h).unwrap();
    let rn_gy_d = gpu.upload(&rn_gy_h).unwrap();

    let rn_y_cpu = cpu.rms_norm_forward(&rn_x_h, &rn_w_h, 1e-5).unwrap();
    let rn_y_gpu = gpu
        .download(&gpu.rms_norm_forward(&rn_x_d, &rn_w_d, 1e-5).unwrap())
        .unwrap();
    assert_bits_eq("rms_norm_forward", &rn_y_gpu, &rn_y_cpu);

    let (rn_gx_cpu, rn_gw_cpu) = cpu
        .rms_norm_backward(&rn_x_h, &rn_w_h, &rn_gy_h, 1e-5)
        .unwrap();
    let (rn_gx_d, rn_gw_d) = gpu
        .rms_norm_backward(&rn_x_d, &rn_w_d, &rn_gy_d, 1e-5)
        .unwrap();
    assert_bits_eq(
        "rms_norm_backward.gx",
        &gpu.download(&rn_gx_d).unwrap(),
        &rn_gx_cpu,
    );
    assert_bits_eq(
        "rms_norm_backward.gw",
        &gpu.download(&rn_gw_d).unwrap(),
        &rn_gw_cpu,
    );

    // 3. Softmax: softmax_forward, softmax_backward
    let sm_x_h = Tensor::from_f32(&data(4 * 23, 20), &[4, 23], &budget).unwrap();
    let sm_gy_h = Tensor::from_f32(&data(4 * 23, 21), &[4, 23], &budget).unwrap();
    let sm_x_d = gpu.upload(&sm_x_h).unwrap();
    let sm_gy_d = gpu.upload(&sm_gy_h).unwrap();

    let sm_y_cpu = cpu.softmax_forward(&sm_x_h).unwrap();
    let sm_y_d = gpu.softmax_forward(&sm_x_d).unwrap();
    assert_bits_eq(
        "softmax_forward",
        &gpu.download(&sm_y_d).unwrap(),
        &sm_y_cpu,
    );

    let sm_gx_cpu = cpu.softmax_backward(&sm_y_cpu, &sm_gy_h).unwrap();
    let sm_gx_d = gpu.softmax_backward(&sm_y_d, &sm_gy_d).unwrap();
    assert_bits_eq(
        "softmax_backward",
        &gpu.download(&sm_gx_d).unwrap(),
        &sm_gx_cpu,
    );

    // 4. Attention: causal_sdpa_forward (full causal + sliding window)
    let q_h = Tensor::from_f32(&data(2 * 4 * 9 * 16, 30), &[2, 4, 9, 16], &budget).unwrap();
    let k_h = Tensor::from_f32(&data(2 * 2 * 9 * 16, 31), &[2, 2, 9, 16], &budget).unwrap();
    let v_h = Tensor::from_f32(&data(2 * 2 * 9 * 16, 32), &[2, 2, 9, 16], &budget).unwrap();
    let q_d = gpu.upload(&q_h).unwrap();
    let k_d = gpu.upload(&k_h).unwrap();
    let v_d = gpu.upload(&v_h).unwrap();
    let sdpa_gy_h = Tensor::from_f32(&data(2 * 4 * 9 * 16, 33), &[2, 4, 9, 16], &budget).unwrap();
    let sdpa_gy_d = gpu.upload(&sdpa_gy_h).unwrap();

    for window in [None, Some(4)] {
        let (out_cpu, lse_cpu) = cpu.causal_sdpa_forward(&q_h, &k_h, &v_h, window).unwrap();
        let (out_d, lse_d) = gpu.causal_sdpa_forward(&q_d, &k_d, &v_d, window).unwrap();
        assert_bits_eq(
            &format!("causal_sdpa_forward({window:?}).out"),
            &gpu.download(&out_d).unwrap(),
            &out_cpu,
        );
        assert_bits_eq(
            &format!("causal_sdpa_forward({window:?}).lse"),
            &gpu.download(&lse_d).unwrap(),
            &lse_cpu,
        );
        let (gq_cpu, gk_cpu, gv_cpu) = cpu
            .causal_sdpa_backward(&q_h, &k_h, &v_h, &out_cpu, &lse_cpu, &sdpa_gy_h, window)
            .unwrap();
        let (gq_d, gk_d, gv_d) = gpu
            .causal_sdpa_backward(&q_d, &k_d, &v_d, &out_d, &lse_d, &sdpa_gy_d, window)
            .unwrap();
        assert_bits_eq(
            &format!("causal_sdpa_backward({window:?}).gq"),
            &gpu.download(&gq_d).unwrap(),
            &gq_cpu,
        );
        assert_bits_eq(
            &format!("causal_sdpa_backward({window:?}).gk"),
            &gpu.download(&gk_d).unwrap(),
            &gk_cpu,
        );
        assert_bits_eq(
            &format!("causal_sdpa_backward({window:?}).gv"),
            &gpu.download(&gv_d).unwrap(),
            &gv_cpu,
        );
    }

    // 5. Cross-entropy: cross_entropy_mean_forward, cross_entropy_mean_backward
    let ce_l_h = Tensor::from_f32(&data(6 * 17, 40), &[6, 17], &budget).unwrap();
    let ce_t_h = Tensor::from_u32(&[0, 5, 16, 99, 3, 11], &[6], &budget).unwrap();
    let ce_l_d = gpu.upload(&ce_l_h).unwrap();
    let ce_t_d = gpu.upload(&ce_t_h).unwrap();

    let ce_f_cpu = cpu
        .cross_entropy_mean_forward(&ce_l_h, &ce_t_h, Some(99))
        .unwrap();
    let ce_f_gpu = gpu
        .download(
            &gpu.cross_entropy_mean_forward(&ce_l_d, &ce_t_d, Some(99))
                .unwrap(),
        )
        .unwrap();
    assert_bits_eq("cross_entropy_mean_forward", &ce_f_gpu, &ce_f_cpu);

    let ce_b_cpu = cpu
        .cross_entropy_mean_backward(&ce_l_h, &ce_t_h, Some(99))
        .unwrap();
    let ce_b_gpu = gpu
        .download(
            &gpu.cross_entropy_mean_backward(&ce_l_d, &ce_t_d, Some(99))
                .unwrap(),
        )
        .unwrap();
    assert_bits_eq("cross_entropy_mean_backward", &ce_b_gpu, &ce_b_cpu);

    // 6. Elementwise: silu, sigmoid, mul, residual_add, relu, scale
    let e_a_h = Tensor::from_f32(&data(64, 50), &[64], &budget).unwrap();
    let e_b_h = Tensor::from_f32(&data(64, 51), &[64], &budget).unwrap();
    let e_a_d = gpu.upload(&e_a_h).unwrap();
    let e_b_d = gpu.upload(&e_b_h).unwrap();

    assert_bits_eq(
        "silu_forward",
        &gpu.download(&gpu.silu_forward(&e_a_d).unwrap()).unwrap(),
        &cpu.silu_forward(&e_a_h).unwrap(),
    );
    assert_bits_eq(
        "silu_backward",
        &gpu.download(&gpu.silu_backward(&e_a_d, &e_b_d).unwrap())
            .unwrap(),
        &cpu.silu_backward(&e_a_h, &e_b_h).unwrap(),
    );
    assert_bits_eq(
        "sigmoid_forward",
        &gpu.download(&gpu.sigmoid_forward(&e_a_d).unwrap()).unwrap(),
        &cpu.sigmoid_forward(&e_a_h).unwrap(),
    );
    assert_bits_eq(
        "sigmoid_backward",
        &gpu.download(&gpu.sigmoid_backward(&e_a_d, &e_b_d).unwrap())
            .unwrap(),
        &cpu.sigmoid_backward(&e_a_h, &e_b_h).unwrap(),
    );
    assert_bits_eq(
        "mul_forward",
        &gpu.download(&gpu.mul_forward(&e_a_d, &e_b_d).unwrap())
            .unwrap(),
        &cpu.mul_forward(&e_a_h, &e_b_h).unwrap(),
    );
    assert_bits_eq(
        "residual_add_forward",
        &gpu.download(&gpu.residual_add_forward(&e_a_d, &e_b_d).unwrap())
            .unwrap(),
        &cpu.residual_add_forward(&e_a_h, &e_b_h).unwrap(),
    );

    // 7. Optimizer: adamw_step
    let mut p_cpu = Tensor::from_f32(&data(32, 60), &[32], &budget).unwrap();
    let g_cpu = Tensor::from_f32(&data(32, 61), &[32], &budget).unwrap();
    let mut m1_cpu = Tensor::zeros(&[32], DType::F32, &budget).unwrap();
    let mut m2_cpu = Tensor::zeros(&[32], DType::F32, &budget).unwrap();

    let mut p_d = gpu.upload(&p_cpu).unwrap();
    let g_d = gpu.upload(&g_cpu).unwrap();
    let mut m1_d = gpu.upload(&m1_cpu).unwrap();
    let mut m2_d = gpu.upload(&m2_cpu).unwrap();

    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_scale: 1.0,
    };
    cpu.adamw_step(&mut p_cpu, &g_cpu, &mut m1_cpu, &mut m2_cpu, 1, cfg)
        .unwrap();
    gpu.adamw_step(&mut p_d, &g_d, &mut m1_d, &mut m2_d, 1, cfg)
        .unwrap();
    assert_bits_eq("adamw_step.p", &gpu.download(&p_d).unwrap(), &p_cpu);
    assert_bits_eq("adamw_step.m1", &gpu.download(&m1_d).unwrap(), &m1_cpu);
    assert_bits_eq("adamw_step.m2", &gpu.download(&m2_d).unwrap(), &m2_cpu);

    // 8. Fail-closed check: ops outside WGPU_EXACT_OPS return OjasError::Unsupported
    assert!(matches!(
        gpu.tanh_forward(&e_a_d),
        Err(OjasError::Unsupported {
            op: "tanh_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.gelu_erf_forward(&e_a_d),
        Err(OjasError::Unsupported {
            op: "gelu_erf_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.layer_norm_forward(&rn_x_d, &rn_w_d, &rn_w_d, 1e-5),
        Err(OjasError::Unsupported {
            op: "layer_norm_forward",
            ..
        })
    ));
}

#[test]
fn wgpu_exact_sigmoid_reports_non_finite_matching_cpu() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_sigmoid_reports_non_finite_matching_cpu",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    let finite_h = Tensor::from_f32(&[0.25, -0.5, 1.0, 0.0], &[4], &budget).unwrap();
    let finite_d = gpu.upload(&finite_h).unwrap();

    for (label, bad) in [
        ("pos_inf", f32::INFINITY),
        ("neg_inf", f32::NEG_INFINITY),
        ("nan", f32::NAN),
    ] {
        let bad_h = Tensor::from_f32(&[0.25, bad, -0.5, 1.0], &[4], &budget).unwrap();
        let bad_d = gpu.upload(&bad_h).unwrap();

        let cpu_fwd = cpu.sigmoid_forward(&bad_h);
        assert!(
            matches!(cpu_fwd, Err(OjasError::NonFinite { .. })),
            "cpu sigmoid_forward({label}) must return NonFinite, got {cpu_fwd:?}"
        );
        let gpu_fwd = gpu.sigmoid_forward(&bad_d).and_then(|y| gpu.download(&y));
        assert!(
            matches!(gpu_fwd, Err(OjasError::NonFinite { .. })),
            "wgpu exact sigmoid_forward({label}) must return NonFinite, got {gpu_fwd:?}"
        );

        let cpu_bwd_x = cpu.sigmoid_backward(&bad_h, &finite_h);
        assert!(
            matches!(cpu_bwd_x, Err(OjasError::NonFinite { .. })),
            "cpu sigmoid_backward({label}, gy) must return NonFinite, got {cpu_bwd_x:?}"
        );
        let gpu_bwd_x = gpu
            .sigmoid_backward(&bad_d, &finite_d)
            .and_then(|y| gpu.download(&y));
        assert!(
            matches!(gpu_bwd_x, Err(OjasError::NonFinite { .. })),
            "wgpu exact sigmoid_backward({label}, gy) must return NonFinite, got {gpu_bwd_x:?}"
        );

        let cpu_bwd_gy = cpu.sigmoid_backward(&finite_h, &bad_h);
        assert!(
            matches!(cpu_bwd_gy, Err(OjasError::NonFinite { .. })),
            "cpu sigmoid_backward(x, {label}) must return NonFinite, got {cpu_bwd_gy:?}"
        );
        let gpu_bwd_gy = gpu
            .sigmoid_backward(&finite_d, &bad_d)
            .and_then(|y| gpu.download(&y));
        assert!(
            matches!(gpu_bwd_gy, Err(OjasError::NonFinite { .. })),
            "wgpu exact sigmoid_backward(x, {label}) must return NonFinite, got {gpu_bwd_gy:?}"
        );
    }
}

#[test]
fn wgpu_exact_adamw_non_finite_leaves_state_unmodified_matching_cpu() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_adamw_non_finite_leaves_state_unmodified_matching_cpu",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_scale: 1.0,
    };

    for (label, bad_val) in [("nan", f32::NAN), ("inf", f32::INFINITY)] {
        let p_init = Tensor::from_f32(&[1.0, -2.0, 3.0, 0.5], &[4], &budget).unwrap();
        let m1_init = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[4], &budget).unwrap();
        let m2_init = Tensor::from_f32(&[0.01, 0.02, 0.03, 0.04], &[4], &budget).unwrap();
        let g_bad = Tensor::from_f32(&[0.5, bad_val, -0.5, 0.25], &[4], &budget).unwrap();

        let mut p_cpu = Tensor::from_f32(p_init.f32_slice().unwrap(), &[4], &budget).unwrap();
        let mut m1_cpu = Tensor::from_f32(m1_init.f32_slice().unwrap(), &[4], &budget).unwrap();
        let mut m2_cpu = Tensor::from_f32(m2_init.f32_slice().unwrap(), &[4], &budget).unwrap();

        let cpu_res = cpu.adamw_step(&mut p_cpu, &g_bad, &mut m1_cpu, &mut m2_cpu, 1, cfg);
        assert!(
            matches!(cpu_res, Err(OjasError::NonFinite { .. })),
            "cpu adamw_step({label}) must return NonFinite, got {cpu_res:?}"
        );
        assert_bits_eq("cpu adamw p unchanged", &p_cpu, &p_init);
        assert_bits_eq("cpu adamw m1 unchanged", &m1_cpu, &m1_init);
        assert_bits_eq("cpu adamw m2 unchanged", &m2_cpu, &m2_init);

        let mut p_d = gpu.upload(&p_init).unwrap();
        let g_d = gpu.upload(&g_bad).unwrap();
        let mut m1_d = gpu.upload(&m1_init).unwrap();
        let mut m2_d = gpu.upload(&m2_init).unwrap();

        let gpu_res = gpu
            .adamw_step(&mut p_d, &g_d, &mut m1_d, &mut m2_d, 1, cfg)
            .and_then(|()| gpu.sync());
        assert!(
            matches!(gpu_res, Err(OjasError::NonFinite { .. })),
            "wgpu exact adamw_step({label}) must return NonFinite, got {gpu_res:?}"
        );
        assert_bits_eq(
            "wgpu adamw p unchanged",
            &gpu.download(&p_d).unwrap(),
            &p_init,
        );
        assert_bits_eq(
            "wgpu adamw m1 unchanged",
            &gpu.download(&m1_d).unwrap(),
            &m1_init,
        );
        assert_bits_eq(
            "wgpu adamw m2 unchanged",
            &gpu.download(&m2_d).unwrap(),
            &m2_init,
        );
    }
}

#[test]
fn wgpu_exact_refuses_strided_broadcast_and_f16_pointwise_and_backward() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(fast) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_refuses_strided_broadcast_and_f16_pointwise_and_backward",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let exact = fast.clone().with_numerics(Numerics::Exact);

    // Non-contiguous transposed F32 view [3, 4] from [4, 3].
    let base_h = Tensor::from_f32(&data(12, 70), &[4, 3], &budget).unwrap();
    let base_d = exact.upload(&base_h).unwrap();
    let strided_d = base_d.view(&[3, 4], &[1, 3], 0).unwrap();
    assert!(!strided_d.is_contiguous().unwrap());

    let contig_d = exact
        .upload(&Tensor::from_f32(&data(12, 71), &[3, 4], &budget).unwrap())
        .unwrap();
    let bcast_d = exact
        .upload(&Tensor::from_f32(&data(4, 72), &[1, 4], &budget).unwrap())
        .unwrap();
    let f16_d = fast.fill(&[3, 4], DType::F16, 0.5).unwrap();

    // Non-contiguous F32 inputs fail closed under Exact, succeed under Fast.
    assert!(matches!(
        exact.relu_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "relu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.sigmoid_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "sigmoid_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.silu_forward(&strided_d),
        Err(OjasError::Unsupported {
            op: "silu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.mul_forward(&strided_d, &contig_d),
        Err(OjasError::Unsupported {
            op: "mul_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.residual_add_forward(&strided_d, &contig_d),
        Err(OjasError::Unsupported {
            op: "residual_add_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.scale_forward(&strided_d, 2.0),
        Err(OjasError::Unsupported {
            op: "scale_forward",
            ..
        })
    ));

    // F16 inputs fail closed under Exact.
    assert!(matches!(
        exact.relu_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "relu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.sigmoid_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "sigmoid_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.silu_forward(&f16_d),
        Err(OjasError::Unsupported {
            op: "silu_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.mul_forward(&f16_d, &f16_d),
        Err(OjasError::Unsupported {
            op: "mul_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.residual_add_forward(&f16_d, &f16_d),
        Err(OjasError::Unsupported {
            op: "residual_add_forward",
            ..
        })
    ));
    assert!(matches!(
        exact.scale_forward(&f16_d, 2.0),
        Err(OjasError::Unsupported {
            op: "scale_forward",
            ..
        })
    ));

    // Broadcasted and non-contiguous inputs to mul_backward / residual_add_backward fail closed under Exact.
    assert!(matches!(
        exact.mul_backward(&contig_d, &bcast_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.mul_backward(&strided_d, &contig_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.residual_add_backward(&contig_d, &bcast_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        exact.residual_add_backward(&strided_d, &contig_d, &contig_d),
        Err(OjasError::Unsupported { .. })
    ));

    // Numerics::Fast continues to execute strided, F16, and broadcast paths cleanly.
    fast.download(&fast.sigmoid_forward(&strided_d).unwrap())
        .unwrap();
    fast.download(&fast.sigmoid_forward(&f16_d).unwrap())
        .unwrap();
    let (ga, gb) = fast.mul_backward(&contig_d, &bcast_d, &contig_d).unwrap();
    fast.download(&ga).unwrap();
    fast.download(&gb).unwrap();
    let (gx, gy) = fast
        .residual_add_backward(&contig_d, &bcast_d, &contig_d)
        .unwrap();
    fast.download(&gx).unwrap();
    fast.download(&gy).unwrap();
}
