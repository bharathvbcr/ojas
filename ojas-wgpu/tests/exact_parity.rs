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

fn to_f16_tensor(vals: &[f32], shape: &[usize], budget: &Budget) -> Tensor {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| ojas_core::f32_to_f16(v).to_le_bytes())
        .collect();
    Tensor::from_le_reader(shape, DType::F16, budget, |offset, dst| {
        let off = offset as usize;
        dst.copy_from_slice(&bytes[off..off + dst.len()]);
        Ok::<_, OjasError>(())
    })
    .unwrap()
}

fn transpose_2d(t: &Tensor) -> Tensor {
    let s = t.shape();
    assert_eq!(s.len(), 2);
    t.view(&[s[1], s[0]], &[1, s[1]], 0).unwrap()
}

fn materialize_2d_transposed_f32(
    vals: &[f32],
    rows: usize,
    cols: usize,
    is_f16: bool,
    budget: &Budget,
) -> Tensor {
    let mut out = Vec::with_capacity(rows * cols);
    for c in 0..cols {
        for r in 0..rows {
            let v = vals[r * cols + c];
            let v = if is_f16 {
                ojas_core::f16_to_f32(ojas_core::f32_to_f16(v))
            } else {
                v
            };
            out.push(v);
        }
    }
    Tensor::from_f32(&out, &[cols, rows], budget).unwrap()
}

#[test]
fn wgpu_exact_strided_and_f16_ops_match_cpu_exact() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_strided_and_f16_ops_match_cpu_exact",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    // Non-contiguous transposed F32 inputs: [5, 7] -> transpose -> [7, 5].
    let a_vals = data(35, 101);
    let b_vals = data(35, 102);
    let a_base_h = Tensor::from_f32(&a_vals, &[5, 7], &budget).unwrap();
    let b_base_h = Tensor::from_f32(&b_vals, &[5, 7], &budget).unwrap();
    let a_t_h = transpose_2d(&a_base_h);
    let b_t_h = transpose_2d(&b_base_h);
    assert!(!a_t_h.is_contiguous().unwrap());

    let a_t_d = transpose_2d(&gpu.upload(&a_base_h).unwrap());
    let b_t_d = transpose_2d(&gpu.upload(&b_base_h).unwrap());
    assert!(!a_t_d.is_contiguous().unwrap());

    // Materialized contiguous F32 copy for bit-exact comparison against CPU contiguous exact_sigmoid.
    let a_t_mat = materialize_2d_transposed_f32(&a_vals, 5, 7, false, &budget);

    assert_bits_eq(
        "strided relu_forward",
        &gpu.download(&gpu.relu_forward(&a_t_d).unwrap()).unwrap(),
        &cpu.relu_forward(&a_t_h).unwrap(),
    );
    assert_bits_eq(
        "strided sigmoid_forward",
        &gpu.download(&gpu.sigmoid_forward(&a_t_d).unwrap()).unwrap(),
        &cpu.sigmoid_forward(&a_t_mat).unwrap(),
    );
    assert_bits_eq(
        "strided silu_forward",
        &gpu.download(&gpu.silu_forward(&a_t_d).unwrap()).unwrap(),
        &cpu.silu_forward(&a_t_mat).unwrap(),
    );
    assert_bits_eq(
        "strided scale_forward",
        &gpu.download(&gpu.scale_forward(&a_t_d, 1.375).unwrap())
            .unwrap(),
        &cpu.scale_forward(&a_t_h, 1.375).unwrap(),
    );
    assert_bits_eq(
        "strided mul_forward",
        &gpu.download(&gpu.mul_forward(&a_t_d, &b_t_d).unwrap())
            .unwrap(),
        &cpu.mul_forward(&a_t_h, &b_t_h).unwrap(),
    );
    assert_bits_eq(
        "strided residual_add_forward",
        &gpu.download(&gpu.residual_add_forward(&a_t_d, &b_t_d).unwrap())
            .unwrap(),
        &cpu.residual_add_forward(&a_t_h, &b_t_h).unwrap(),
    );

    // Broadcasted F32 binary: [4, 5] op [1, 5] and [4, 1] op [1, 5].
    let bc_a_h = Tensor::from_f32(&data(20, 103), &[4, 5], &budget).unwrap();
    let bc_row_h = Tensor::from_f32(&data(5, 104), &[1, 5], &budget).unwrap();
    let bc_col_h = Tensor::from_f32(&data(4, 105), &[4, 1], &budget).unwrap();
    let bc_a_d = gpu.upload(&bc_a_h).unwrap();
    let bc_row_d = gpu.upload(&bc_row_h).unwrap();
    let bc_col_d = gpu.upload(&bc_col_h).unwrap();

    assert_bits_eq(
        "broadcast residual_add_forward",
        &gpu.download(&gpu.residual_add_forward(&bc_a_d, &bc_row_d).unwrap())
            .unwrap(),
        &cpu.residual_add_forward(&bc_a_h, &bc_row_h).unwrap(),
    );
    assert_bits_eq(
        "broadcast mul_forward",
        &gpu.download(&gpu.mul_forward(&bc_col_d, &bc_row_d).unwrap())
            .unwrap(),
        &cpu.mul_forward(&bc_col_h, &bc_row_h).unwrap(),
    );

    // F16 inputs (contiguous, transposed, and binary).
    let f16_a_vals = data(30, 106);
    let f16_b_vals = data(30, 107);
    let f16_a_h = to_f16_tensor(&f16_a_vals, &[5, 6], &budget);
    let f16_b_h = to_f16_tensor(&f16_b_vals, &[5, 6], &budget);
    let f16_a_t_h = transpose_2d(&f16_a_h);
    let f16_a_t_mat = materialize_2d_transposed_f32(&f16_a_vals, 5, 6, true, &budget);
    let f16_a_d = gpu.upload(&f16_a_h).unwrap();
    let f16_b_d = gpu.upload(&f16_b_h).unwrap();
    let f16_a_t_d = transpose_2d(&f16_a_d);

    assert_bits_eq(
        "f16 transposed relu_forward",
        &gpu.download(&gpu.relu_forward(&f16_a_t_d).unwrap())
            .unwrap(),
        &cpu.relu_forward(&f16_a_t_h).unwrap(),
    );
    assert_bits_eq(
        "f16 transposed sigmoid_forward",
        &gpu.download(&gpu.sigmoid_forward(&f16_a_t_d).unwrap())
            .unwrap(),
        &cpu.sigmoid_forward(&f16_a_t_mat).unwrap(),
    );
    assert_bits_eq(
        "f16 transposed silu_forward",
        &gpu.download(&gpu.silu_forward(&f16_a_t_d).unwrap())
            .unwrap(),
        &cpu.silu_forward(&f16_a_t_mat).unwrap(),
    );
    assert_bits_eq(
        "f16 transposed scale_forward",
        &gpu.download(&gpu.scale_forward(&f16_a_t_d, -0.5).unwrap())
            .unwrap(),
        &cpu.scale_forward(&f16_a_t_h, -0.5).unwrap(),
    );
    assert_bits_eq(
        "f16 mul_forward",
        &gpu.download(&gpu.mul_forward(&f16_a_d, &f16_b_d).unwrap())
            .unwrap(),
        &cpu.mul_forward(&f16_a_h, &f16_b_h).unwrap(),
    );
    assert_bits_eq(
        "f16 residual_add_forward",
        &gpu.download(&gpu.residual_add_forward(&f16_a_d, &f16_b_d).unwrap())
            .unwrap(),
        &cpu.residual_add_forward(&f16_a_h, &f16_b_h).unwrap(),
    );
}

#[test]
fn wgpu_exact_strided_and_sigmoid_non_finite_faults() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_strided_and_sigmoid_non_finite_faults",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);

    let finite_d = gpu
        .upload(&Tensor::from_f32(&[0.5, -0.5, 1.0, -1.0], &[2, 2], &budget).unwrap())
        .unwrap();

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Contiguous sigmoid_forward and sigmoid_backward must report NonFinite on NaN/+Inf/-Inf.
        let bad_contig = gpu
            .upload(&Tensor::from_f32(&[0.25, bad, -0.25, 0.5], &[2, 2], &budget).unwrap())
            .unwrap();
        let err = gpu
            .sigmoid_forward(&bad_contig)
            .and_then(|t| gpu.download(&t))
            .unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "sigmoid_forward"
                }
            ),
            "expected NonFinite for contiguous sigmoid_forward({bad}), got {err:?}"
        );

        let err = gpu
            .sigmoid_backward(&bad_contig, &finite_d)
            .and_then(|t| gpu.download(&t))
            .unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "sigmoid_backward"
                }
            ),
            "expected NonFinite for contiguous sigmoid_backward(x={bad}), got {err:?}"
        );

        let err = gpu
            .sigmoid_backward(&finite_d, &bad_contig)
            .and_then(|t| gpu.download(&t))
            .unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "sigmoid_backward"
                }
            ),
            "expected NonFinite for contiguous sigmoid_backward(gy={bad}), got {err:?}"
        );

        // Non-contiguous (transposed) F32 strided unary & binary ops.
        let bad_t = transpose_2d(&bad_contig);
        let fin_t = transpose_2d(&finite_d);

        for (name, res) in [
            (
                "relu_forward",
                gpu.relu_forward(&bad_t).and_then(|t| gpu.download(&t)),
            ),
            (
                "sigmoid_forward",
                gpu.sigmoid_forward(&bad_t).and_then(|t| gpu.download(&t)),
            ),
            (
                "silu_forward",
                gpu.silu_forward(&bad_t).and_then(|t| gpu.download(&t)),
            ),
            (
                "scale_forward",
                gpu.scale_forward(&bad_t, 2.0)
                    .and_then(|t| gpu.download(&t)),
            ),
            (
                "mul_forward",
                gpu.mul_forward(&bad_t, &fin_t)
                    .and_then(|t| gpu.download(&t)),
            ),
            (
                "residual_add_forward",
                gpu.residual_add_forward(&bad_t, &fin_t)
                    .and_then(|t| gpu.download(&t)),
            ),
        ] {
            let err = res.unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { op } if op == name),
                "expected NonFinite for strided {name}({bad}), got {err:?}"
            );
        }

        // F16 strided unary & binary ops.
        let bad_f16 = gpu
            .upload(&to_f16_tensor(&[0.25, bad, -0.25, 0.5], &[2, 2], &budget))
            .unwrap();
        let fin_f16 = gpu
            .upload(&to_f16_tensor(&[0.5, -0.5, 1.0, -1.0], &[2, 2], &budget))
            .unwrap();
        let err = gpu
            .sigmoid_forward(&bad_f16)
            .and_then(|t| gpu.download(&t))
            .unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "sigmoid_forward"
                }
            ),
            "expected NonFinite for f16 sigmoid_forward({bad}), got {err:?}"
        );
        let err = gpu
            .mul_forward(&bad_f16, &fin_f16)
            .and_then(|t| gpu.download(&t))
            .unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { op: "mul_forward" }),
            "expected NonFinite for f16 mul_forward({bad}), got {err:?}"
        );
    }

    // Output overflow on strided scale_forward and residual_add_forward.
    let big_t = transpose_2d(
        &gpu.upload(&Tensor::from_f32(&[f32::MAX, 1.0, 2.0, 3.0], &[2, 2], &budget).unwrap())
            .unwrap(),
    );
    let err = gpu
        .scale_forward(&big_t, 2.0)
        .and_then(|t| gpu.download(&t))
        .unwrap_err();
    assert!(matches!(
        err,
        OjasError::NonFinite {
            op: "scale_forward"
        }
    ));
    let err = gpu
        .residual_add_forward(&big_t, &big_t)
        .and_then(|t| gpu.download(&t))
        .unwrap_err();
    assert!(matches!(
        err,
        OjasError::NonFinite {
            op: "residual_add_forward"
        }
    ));
}

#[test]
fn wgpu_exact_strided_non_exact_and_broadcast_backward_fail_closed() {
    let budget = Budget::new(64 * 1024 * 1024);
    let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "wgpu_exact_strided_non_exact_and_broadcast_backward_fail_closed",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };
    let gpu = gpu.with_numerics(Numerics::Exact);

    let a_d = gpu
        .upload(&Tensor::from_f32(&data(12, 201), &[3, 4], &budget).unwrap())
        .unwrap();
    let b_d = gpu
        .upload(&Tensor::from_f32(&data(12, 202), &[3, 4], &budget).unwrap())
        .unwrap();
    let a_t = transpose_2d(&a_d);
    let b_t = transpose_2d(&b_d);

    // Non-exact strided unary modes fail closed.
    assert!(matches!(
        gpu.tanh_forward(&a_t),
        Err(OjasError::Unsupported {
            op: "tanh_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.gelu_erf_forward(&a_t),
        Err(OjasError::Unsupported {
            op: "gelu_erf_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.gelu_tanh_forward(&a_t),
        Err(OjasError::Unsupported {
            op: "gelu_tanh_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.pow_forward(&a_t, 2.0),
        Err(OjasError::Unsupported {
            op: "pow_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.exp_forward(&a_t),
        Err(OjasError::Unsupported {
            op: "exp_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.sub_forward(&a_t, &b_t),
        Err(OjasError::Unsupported {
            op: "sub_forward",
            ..
        })
    ));
    assert!(matches!(
        gpu.div_forward(&a_t, &b_t),
        Err(OjasError::Unsupported {
            op: "div_forward",
            ..
        })
    ));

    // Broadcasted backward reductions are out of scope and must fail closed under Numerics::Exact.
    let row_d = gpu
        .upload(&Tensor::from_f32(&data(4, 203), &[1, 4], &budget).unwrap())
        .unwrap();
    let gy_d = gpu
        .upload(&Tensor::from_f32(&data(12, 204), &[3, 4], &budget).unwrap())
        .unwrap();
    assert!(matches!(
        gpu.residual_add_backward(&a_d, &row_d, &gy_d),
        Err(OjasError::Unsupported {
            op: "broadcast_add_backward",
            ..
        })
    ));
    assert!(matches!(
        gpu.mul_backward(&a_d, &row_d, &gy_d),
        Err(OjasError::Unsupported {
            op: "broadcast_mul_backward",
            ..
        })
    ));
    assert!(matches!(
        gpu.broadcast_add_backward(&a_d, &row_d, &gy_d),
        Err(OjasError::Unsupported {
            op: "broadcast_add_backward",
            ..
        })
    ));
    assert!(matches!(
        gpu.broadcast_mul_backward(&a_d, &row_d, &gy_d),
        Err(OjasError::Unsupported {
            op: "broadcast_mul_backward",
            ..
        })
    ));
}
