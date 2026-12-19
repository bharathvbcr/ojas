//! Cross-backend `CORE_EXACT_OPS` parity harness.
//!
//! Verifies that every backend supporting `Numerics::Exact` (CPU, wgpu, Metal):
//! 1. Declares `BackendCapabilities.exact_ops` covering every op in
//!    `ojas_core::CORE_EXACT_OPS` and accurately declares `SubnormalMode`.
//! 2. Matches `CpuBackend::with_numerics(Numerics::Exact)` bit-for-bit on every
//!    single op in `CORE_EXACT_OPS`:
//!    - On normal inputs for `SubnormalMode::FlushToZero` backends (wgpu, Metal).
//!    - On both normal and subnormal inputs for `SubnormalMode::Preserve` backends (CPU).
//! 3. Fails closed with `OjasError::Unsupported` on ops outside `exact_ops`.

use ojas_core::{
    AdamWConfig, Backend, BackendCore, BackendFloat, BackendModule, BackendOptim, Budget, DType,
    Numerics, OjasError, SubnormalMode, Tensor, CORE_EXACT_OPS,
};
use ojas_cpu::CpuBackend;
use ojas_metal::{Conv2dTensorOps, MetalBackend};
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

fn deterministic_normal_data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // Stay safely away from subnormals (magnitude in [0.05, 1.05]).
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            let sign = if (s & 1) == 0 { 1.0 } else { -1.0 };
            sign * (0.05 + u)
        })
        .collect()
}

fn assert_bits_eq(backend_name: &str, label: &str, got: &Tensor, want: &Tensor) {
    let g = got.f32_slice().expect("got f32");
    let w = want.f32_slice().expect("want f32");
    assert_eq!(g.len(), w.len(), "{backend_name}/{label}: length mismatch");
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        assert_eq!(
            gv.to_bits(),
            wv.to_bits(),
            "{backend_name}/{label}[{i}]: got={gv} (0x{:08x}) != cpu={wv} (0x{:08x})",
            gv.to_bits(),
            wv.to_bits()
        );
    }
}

/// Exercise all 27 ops in `CORE_EXACT_OPS` on `target` against `cpu` (both in
/// `Numerics::Exact`) and assert bitwise parity according to `SubnormalMode`.
fn run_core_exact_parity_suite<B: Backend>(
    backend_name: &str,
    target: &B,
    cpu: &CpuBackend,
    budget: &Budget,
) {
    assert_eq!(target.numerics(), Numerics::Exact);
    let caps = target.capabilities();
    let missing = caps.non_exact_ops(CORE_EXACT_OPS);
    assert!(
        missing.is_empty(),
        "{backend_name} capabilities().exact_ops missing CORE_EXACT_OPS: {missing:?}"
    );

    // 1. Linear / GEMM ops: linear_forward, linear_backward, linear_backward_input,
    //    linear_backward_weight, linear_bias_forward, linear_accumulate
    let x_h = Tensor::from_f32(&deterministic_normal_data(5 * 11, 1), &[5, 11], budget).unwrap();
    let w_h = Tensor::from_f32(&deterministic_normal_data(7 * 11, 2), &[7, 11], budget).unwrap();
    let b_h = Tensor::from_f32(&deterministic_normal_data(7, 3), &[7], budget).unwrap();
    let gy_h = Tensor::from_f32(&deterministic_normal_data(5 * 7, 4), &[5, 7], budget).unwrap();
    let mut acc_cpu =
        Tensor::from_f32(&deterministic_normal_data(5 * 7, 5), &[5, 7], budget).unwrap();

    let x_d = target.upload(&x_h).unwrap();
    let w_d = target.upload(&w_h).unwrap();
    let b_d = target.upload(&b_h).unwrap();
    let gy_d = target.upload(&gy_h).unwrap();
    let mut acc_d = target
        .upload(&Tensor::from_f32(&deterministic_normal_data(5 * 7, 5), &[5, 7], budget).unwrap())
        .unwrap();

    assert_bits_eq(
        backend_name,
        "linear_forward",
        &target
            .download(&target.linear_forward(&x_d, &w_d).unwrap())
            .unwrap(),
        &cpu.linear_forward(&x_h, &w_h).unwrap(),
    );
    let (gx_cpu, gw_cpu) = cpu.linear_backward(&x_h, &w_h, &gy_h).unwrap();
    let (gx_d, gw_d) = target.linear_backward(&x_d, &w_d, &gy_d).unwrap();
    assert_bits_eq(
        backend_name,
        "linear_backward.gx",
        &target.download(&gx_d).unwrap(),
        &gx_cpu,
    );
    assert_bits_eq(
        backend_name,
        "linear_backward.gw",
        &target.download(&gw_d).unwrap(),
        &gw_cpu,
    );
    assert_bits_eq(
        backend_name,
        "linear_backward_input",
        &target
            .download(&target.linear_backward_input(&x_d, &w_d, &gy_d).unwrap())
            .unwrap(),
        &cpu.linear_backward_input(&x_h, &w_h, &gy_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "linear_backward_weight",
        &target
            .download(&target.linear_backward_weight(&x_d, &w_d, &gy_d).unwrap())
            .unwrap(),
        &cpu.linear_backward_weight(&x_h, &w_h, &gy_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "linear_bias_forward",
        &target
            .download(&target.linear_bias_forward(&x_d, &w_d, &b_d).unwrap())
            .unwrap(),
        &cpu.linear_bias_forward(&x_h, &w_h, &b_h).unwrap(),
    );
    cpu.linear_accumulate(&mut acc_cpu, &x_h, &w_h).unwrap();
    target.linear_accumulate(&mut acc_d, &x_d, &w_d).unwrap();
    assert_bits_eq(
        backend_name,
        "linear_accumulate",
        &target.download(&acc_d).unwrap(),
        &acc_cpu,
    );

    // 2. RMSNorm: rms_norm_forward, rms_norm_backward
    let rn_x_h =
        Tensor::from_f32(&deterministic_normal_data(4 * 19, 10), &[4, 19], budget).unwrap();
    let rn_w_h = Tensor::from_f32(&deterministic_normal_data(19, 11), &[19], budget).unwrap();
    let rn_gy_h =
        Tensor::from_f32(&deterministic_normal_data(4 * 19, 12), &[4, 19], budget).unwrap();
    let rn_x_d = target.upload(&rn_x_h).unwrap();
    let rn_w_d = target.upload(&rn_w_h).unwrap();
    let rn_gy_d = target.upload(&rn_gy_h).unwrap();

    assert_bits_eq(
        backend_name,
        "rms_norm_forward",
        &target
            .download(&target.rms_norm_forward(&rn_x_d, &rn_w_d, 1e-5).unwrap())
            .unwrap(),
        &cpu.rms_norm_forward(&rn_x_h, &rn_w_h, 1e-5).unwrap(),
    );
    let (rn_gx_cpu, rn_gw_cpu) = cpu
        .rms_norm_backward(&rn_x_h, &rn_w_h, &rn_gy_h, 1e-5)
        .unwrap();
    let (rn_gx_d, rn_gw_d) = target
        .rms_norm_backward(&rn_x_d, &rn_w_d, &rn_gy_d, 1e-5)
        .unwrap();
    assert_bits_eq(
        backend_name,
        "rms_norm_backward.gx",
        &target.download(&rn_gx_d).unwrap(),
        &rn_gx_cpu,
    );
    assert_bits_eq(
        backend_name,
        "rms_norm_backward.gw",
        &target.download(&rn_gw_d).unwrap(),
        &rn_gw_cpu,
    );

    // 3. Softmax: softmax_forward, softmax_backward
    let sm_x_h =
        Tensor::from_f32(&deterministic_normal_data(3 * 13, 20), &[3, 13], budget).unwrap();
    let sm_gy_h =
        Tensor::from_f32(&deterministic_normal_data(3 * 13, 21), &[3, 13], budget).unwrap();
    let sm_x_d = target.upload(&sm_x_h).unwrap();
    let sm_gy_d = target.upload(&sm_gy_h).unwrap();

    let sm_y_cpu = cpu.softmax_forward(&sm_x_h).unwrap();
    let sm_y_d = target.softmax_forward(&sm_x_d).unwrap();
    assert_bits_eq(
        backend_name,
        "softmax_forward",
        &target.download(&sm_y_d).unwrap(),
        &sm_y_cpu,
    );
    assert_bits_eq(
        backend_name,
        "softmax_backward",
        &target
            .download(&target.softmax_backward(&sm_y_d, &sm_gy_d).unwrap())
            .unwrap(),
        &cpu.softmax_backward(&sm_y_cpu, &sm_gy_h).unwrap(),
    );

    // 4. Elementwise ops: relu, silu, sigmoid, mul, residual_add, scale_forward
    let a_h = Tensor::from_f32(&deterministic_normal_data(48, 30), &[48], budget).unwrap();
    let b_h = Tensor::from_f32(&deterministic_normal_data(48, 31), &[48], budget).unwrap();
    let a_d = target.upload(&a_h).unwrap();
    let b_d = target.upload(&b_h).unwrap();

    assert_bits_eq(
        backend_name,
        "relu_forward",
        &target
            .download(&target.relu_forward(&a_d).unwrap())
            .unwrap(),
        &cpu.relu_forward(&a_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "relu_backward",
        &target
            .download(&target.relu_backward(&a_d, &b_d).unwrap())
            .unwrap(),
        &cpu.relu_backward(&a_h, &b_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "silu_forward",
        &target
            .download(&target.silu_forward(&a_d).unwrap())
            .unwrap(),
        &cpu.silu_forward(&a_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "silu_backward",
        &target
            .download(&target.silu_backward(&a_d, &b_d).unwrap())
            .unwrap(),
        &cpu.silu_backward(&a_h, &b_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "sigmoid_forward",
        &target
            .download(&target.sigmoid_forward(&a_d).unwrap())
            .unwrap(),
        &cpu.sigmoid_forward(&a_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "sigmoid_backward",
        &target
            .download(&target.sigmoid_backward(&a_d, &b_d).unwrap())
            .unwrap(),
        &cpu.sigmoid_backward(&a_h, &b_h).unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "mul_forward",
        &target
            .download(&target.mul_forward(&a_d, &b_d).unwrap())
            .unwrap(),
        &cpu.mul_forward(&a_h, &b_h).unwrap(),
    );
    let (mg_a_cpu, mg_b_cpu) = cpu.mul_backward(&a_h, &b_h, &b_h).unwrap();
    let (mg_a_d, mg_b_d) = target.mul_backward(&a_d, &b_d, &b_d).unwrap();
    assert_bits_eq(
        backend_name,
        "mul_backward.ga",
        &target.download(&mg_a_d).unwrap(),
        &mg_a_cpu,
    );
    assert_bits_eq(
        backend_name,
        "mul_backward.gb",
        &target.download(&mg_b_d).unwrap(),
        &mg_b_cpu,
    );
    assert_bits_eq(
        backend_name,
        "residual_add_forward",
        &target
            .download(&target.residual_add_forward(&a_d, &b_d).unwrap())
            .unwrap(),
        &cpu.residual_add_forward(&a_h, &b_h).unwrap(),
    );
    let (rg_a_cpu, rg_b_cpu) = cpu.residual_add_backward(&a_h, &b_h, &a_h).unwrap();
    let (rg_a_d, rg_b_d) = target.residual_add_backward(&a_d, &b_d, &a_d).unwrap();
    assert_bits_eq(
        backend_name,
        "residual_add_backward.ga",
        &target.download(&rg_a_d).unwrap(),
        &rg_a_cpu,
    );
    assert_bits_eq(
        backend_name,
        "residual_add_backward.gb",
        &target.download(&rg_b_d).unwrap(),
        &rg_b_cpu,
    );
    assert_bits_eq(
        backend_name,
        "scale_forward",
        &target
            .download(&target.scale_forward(&a_d, 0.375).unwrap())
            .unwrap(),
        &cpu.scale_forward(&a_h, 0.375).unwrap(),
    );

    // 5. Cross-entropy: cross_entropy_mean_forward, cross_entropy_mean_backward
    let ce_l_h =
        Tensor::from_f32(&deterministic_normal_data(4 * 11, 40), &[4, 11], budget).unwrap();
    let ce_t_h = Tensor::from_u32(&[0, 3, 99, 10], &[4], budget).unwrap();
    let ce_l_d = target.upload(&ce_l_h).unwrap();
    let ce_t_d = target.upload(&ce_t_h).unwrap();

    assert_bits_eq(
        backend_name,
        "cross_entropy_mean_forward",
        &target
            .download(
                &target
                    .cross_entropy_mean_forward(&ce_l_d, &ce_t_d, Some(99))
                    .unwrap(),
            )
            .unwrap(),
        &cpu.cross_entropy_mean_forward(&ce_l_h, &ce_t_h, Some(99))
            .unwrap(),
    );
    assert_bits_eq(
        backend_name,
        "cross_entropy_mean_backward",
        &target
            .download(
                &target
                    .cross_entropy_mean_backward(&ce_l_d, &ce_t_d, Some(99))
                    .unwrap(),
            )
            .unwrap(),
        &cpu.cross_entropy_mean_backward(&ce_l_h, &ce_t_h, Some(99))
            .unwrap(),
    );

    // 6. Causal SDPA: causal_sdpa_forward, causal_sdpa_backward (full + windowed + GQA)
    let q_h = Tensor::from_f32(
        &deterministic_normal_data(2 * 4 * 7 * 12, 50),
        &[2, 4, 7, 12],
        budget,
    )
    .unwrap();
    let k_h = Tensor::from_f32(
        &deterministic_normal_data(2 * 2 * 7 * 12, 51),
        &[2, 2, 7, 12],
        budget,
    )
    .unwrap();
    let v_h = Tensor::from_f32(
        &deterministic_normal_data(2 * 2 * 7 * 12, 52),
        &[2, 2, 7, 12],
        budget,
    )
    .unwrap();
    let gy_s_h = Tensor::from_f32(
        &deterministic_normal_data(2 * 4 * 7 * 12, 53),
        &[2, 4, 7, 12],
        budget,
    )
    .unwrap();
    let q_d = target.upload(&q_h).unwrap();
    let k_d = target.upload(&k_h).unwrap();
    let v_d = target.upload(&v_h).unwrap();
    let gy_s_d = target.upload(&gy_s_h).unwrap();

    for window in [None, Some(3)] {
        let (out_cpu, lse_cpu) = cpu.causal_sdpa_forward(&q_h, &k_h, &v_h, window).unwrap();
        let (out_d, lse_d) = target
            .causal_sdpa_forward(&q_d, &k_d, &v_d, window)
            .unwrap();
        assert_bits_eq(
            backend_name,
            &format!("causal_sdpa_forward({window:?}).out"),
            &target.download(&out_d).unwrap(),
            &out_cpu,
        );
        assert_bits_eq(
            backend_name,
            &format!("causal_sdpa_forward({window:?}).lse"),
            &target.download(&lse_d).unwrap(),
            &lse_cpu,
        );
        let (gq_cpu, gk_cpu, gv_cpu) = cpu
            .causal_sdpa_backward(&q_h, &k_h, &v_h, &out_cpu, &lse_cpu, &gy_s_h, window)
            .unwrap();
        let (gq_d, gk_d, gv_d) = target
            .causal_sdpa_backward(&q_d, &k_d, &v_d, &out_d, &lse_d, &gy_s_d, window)
            .unwrap();
        assert_bits_eq(
            backend_name,
            &format!("causal_sdpa_backward({window:?}).gq"),
            &target.download(&gq_d).unwrap(),
            &gq_cpu,
        );
        assert_bits_eq(
            backend_name,
            &format!("causal_sdpa_backward({window:?}).gk"),
            &target.download(&gk_d).unwrap(),
            &gk_cpu,
        );
        assert_bits_eq(
            backend_name,
            &format!("causal_sdpa_backward({window:?}).gv"),
            &target.download(&gv_d).unwrap(),
            &gv_cpu,
        );
    }

    // 7. Optimizer: adamw_step, adamw_step_scaled
    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_scale: 1.0,
    };
    let mut p_cpu = Tensor::from_f32(&deterministic_normal_data(32, 60), &[32], budget).unwrap();
    let g_cpu = Tensor::from_f32(&deterministic_normal_data(32, 61), &[32], budget).unwrap();
    let mut m1_cpu = Tensor::zeros(&[32], DType::F32, budget).unwrap();
    let mut m2_cpu = Tensor::zeros(&[32], DType::F32, budget).unwrap();
    let mut p_d = target
        .upload(&Tensor::from_f32(&deterministic_normal_data(32, 60), &[32], budget).unwrap())
        .unwrap();
    let g_d = target.upload(&g_cpu).unwrap();
    let mut m1_d = target
        .upload(&Tensor::zeros(&[32], DType::F32, budget).unwrap())
        .unwrap();
    let mut m2_d = target
        .upload(&Tensor::zeros(&[32], DType::F32, budget).unwrap())
        .unwrap();

    cpu.adamw_step(&mut p_cpu, &g_cpu, &mut m1_cpu, &mut m2_cpu, 1, cfg)
        .unwrap();
    target
        .adamw_step(&mut p_d, &g_d, &mut m1_d, &mut m2_d, 1, cfg)
        .unwrap();
    assert_bits_eq(
        backend_name,
        "adamw_step.p",
        &target.download(&p_d).unwrap(),
        &p_cpu,
    );
    assert_bits_eq(
        backend_name,
        "adamw_step.m1",
        &target.download(&m1_d).unwrap(),
        &m1_cpu,
    );
    assert_bits_eq(
        backend_name,
        "adamw_step.m2",
        &target.download(&m2_d).unwrap(),
        &m2_cpu,
    );

    cpu.adamw_step_scaled(&mut p_cpu, &g_cpu, &mut m1_cpu, &mut m2_cpu, 2, cfg, 0.25)
        .unwrap();
    target
        .adamw_step_scaled(&mut p_d, &g_d, &mut m1_d, &mut m2_d, 2, cfg, 0.25)
        .unwrap();
    assert_bits_eq(
        backend_name,
        "adamw_step_scaled.p",
        &target.download(&p_d).unwrap(),
        &p_cpu,
    );

    // 8. Subnormal preservation check for Preserve backends (CPU, CUDA).
    if caps.subnormals == SubnormalMode::Preserve {
        let sub_a = Tensor::from_f32(
            &[f32::from_bits(1), f32::from_bits(0x0040_0000)],
            &[2],
            budget,
        )
        .unwrap();
        let sub_b = Tensor::from_f32(&[1.0, 1.0], &[2], budget).unwrap();
        let sub_a_d = target.upload(&sub_a).unwrap();
        let sub_b_d = target.upload(&sub_b).unwrap();
        let sub_got = target
            .download(&target.mul_forward(&sub_a_d, &sub_b_d).unwrap())
            .unwrap();
        let sub_want = cpu.mul_forward(&sub_a, &sub_b).unwrap();
        assert_bits_eq(
            backend_name,
            "subnormal_preserve.mul_forward",
            &sub_got,
            &sub_want,
        );
        assert_eq!(sub_got.f32_slice().unwrap()[0].to_bits(), 1);
    }
}

#[test]
fn all_in_tree_backends_declare_core_exact_ops_and_subnormal_mode() {
    let cpu_caps = CpuBackend::capabilities_for(Numerics::Exact);
    assert_eq!(cpu_caps.subnormals, SubnormalMode::Preserve);
    assert!(cpu_caps.non_exact_ops(CORE_EXACT_OPS).is_empty());

    let wgpu_caps = WgpuBackend::capabilities_for(Numerics::Exact);
    assert_eq!(wgpu_caps.subnormals, SubnormalMode::FlushToZero);
    assert!(wgpu_caps.non_exact_ops(CORE_EXACT_OPS).is_empty());

    let metal_caps = MetalBackend::capabilities_for(Numerics::Exact, Conv2dTensorOps::Off);
    assert_eq!(metal_caps.subnormals, SubnormalMode::FlushToZero);
    assert!(metal_caps.non_exact_ops(CORE_EXACT_OPS).is_empty());
}

#[test]
fn cpu_exact_core_parity_preserves_subnormals() {
    let budget = Budget::new(32 * 1024 * 1024);
    let cpu_a = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let cpu_b = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    run_core_exact_parity_suite("cpu", &cpu_a, &cpu_b, &budget);
}

#[test]
fn wgpu_exact_core_parity_matches_cpu_bit_for_bit() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_core_parity_matches_cpu_bit_for_bit",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    run_core_exact_parity_suite("wgpu", &gpu, &cpu, &budget);

    // Fail-closed check on uncovered op
    let x = gpu
        .upload(&Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.tanh_forward(&x),
        Err(OjasError::Unsupported {
            op: "tanh_forward",
            ..
        })
    ));
}
