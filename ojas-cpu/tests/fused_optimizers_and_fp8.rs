//! Tests for backend-fused Adam, RMSprop, Adagrad, GradScaler unscale/check,
//! F16/FP8 casts, and AutocastMode::F16 / AutocastMode::Fp8 delayed scaling on CPU.

use ojas_core::{
    AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, Autocast, AutocastMode,
    BackendCore, BackendModule, Budget, DType, Fp8DelayedScalingConfig, Numerics, OjasError,
    RMSpropBatchEntry, RMSpropConfig, Tensor,
};
use ojas_cpu::CpuBackend;

fn cpu_with(budget: Budget, numerics: Numerics, threads: usize) -> CpuBackend {
    CpuBackend::with_threads(budget, threads)
        .unwrap()
        .with_numerics(numerics)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn adam_exact_matches_f64_reference_and_batch_and_threads() {
    let budget = Budget::new(1 << 24);
    let cpu1 = cpu_with(budget.clone(), Numerics::Exact, 1);
    let cpu4 = cpu_with(budget.clone(), Numerics::Exact, 4);
    let cpu_fast = cpu_with(budget.clone(), Numerics::Fast, 2);

    let n = 64usize;
    let p0: Vec<f32> = (0..n).map(|i| (i as f32 - 31.5) * 0.05).collect();
    let g0: Vec<f32> = (0..n)
        .map(|i| ((i * 7) % 19) as f32 * 0.03 - 0.25)
        .collect();
    let m0 = vec![0.0f32; n];
    let v0 = vec![0.0f32; n];
    let cfg = AdamConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let mut p1 = Tensor::from_f32(&p0, &[8, 8], &budget).unwrap();
    let mut m1 = Tensor::from_f32(&m0, &[8, 8], &budget).unwrap();
    let mut v1 = Tensor::from_f32(&v0, &[8, 8], &budget).unwrap();
    let g = Tensor::from_f32(&g0, &[8, 8], &budget).unwrap();

    let mut p4 = Tensor::from_f32(&p0, &[8, 8], &budget).unwrap();
    let mut m4 = Tensor::from_f32(&m0, &[8, 8], &budget).unwrap();
    let mut v4 = Tensor::from_f32(&v0, &[8, 8], &budget).unwrap();

    let mut pf = Tensor::from_f32(&p0, &[8, 8], &budget).unwrap();
    let mut mf = Tensor::from_f32(&m0, &[8, 8], &budget).unwrap();
    let mut vf = Tensor::from_f32(&v0, &[8, 8], &budget).unwrap();

    let mut pb = Tensor::from_f32(&p0, &[8, 8], &budget).unwrap();
    let mut mb = Tensor::from_f32(&m0, &[8, 8], &budget).unwrap();
    let mut vb = Tensor::from_f32(&v0, &[8, 8], &budget).unwrap();

    // Independent f64 reference for 3 steps.
    let mut ref_p = p0.clone();
    let mut ref_m = m0.clone();
    let mut ref_v = v0.clone();
    for step in 0..3u64 {
        cpu1.adam_step(&mut p1, &g, &mut m1, &mut v1, step, cfg)
            .unwrap();
        cpu4.adam_step(&mut p4, &g, &mut m4, &mut v4, step, cfg)
            .unwrap();
        cpu_fast
            .adam_step(&mut pf, &g, &mut mf, &mut vf, step, cfg)
            .unwrap();
        let mut entries = [AdamBatchEntry {
            param: &mut pb,
            grad: &g,
            moment1: &mut mb,
            moment2: &mut vb,
            config: cfg,
        }];
        cpu1.adam_step_batch(&mut entries, step, 1.0).unwrap();

        let bc1 = 1.0 - cfg.beta1.powi((step + 1) as i32);
        let bc2_sqrt = (1.0 - cfg.beta2.powi((step + 1) as i32)).sqrt();
        let ss = cfg.lr / bc1;
        for i in 0..n {
            let pf64 = f64::from(ref_p[i]);
            let gf = f64::from(g0[i]) + cfg.weight_decay * pf64;
            let nm = cfg.beta1 * f64::from(ref_m[i]) + (1.0 - cfg.beta1) * gf;
            let nv = cfg.beta2 * f64::from(ref_v[i]) + (1.0 - cfg.beta2) * gf * gf;
            let denom = nv.sqrt() / bc2_sqrt + cfg.eps;
            ref_p[i] = (pf64 - ss * nm / denom) as f32;
            ref_m[i] = nm as f32;
            ref_v[i] = nv as f32;
        }
    }

    assert_eq!(bits(&p1), bits(&p4), "1 vs 4 thread bit identity");
    assert_eq!(bits(&p1), bits(&pb), "batch vs single bit identity");
    let got_p = p1.to_f32_vec().unwrap();
    let got_pf = pf.to_f32_vec().unwrap();
    for i in 0..n {
        assert!((got_p[i] - ref_p[i]).abs() <= 1e-6, "exact mismatch at {i}");
        assert!((got_pf[i] - ref_p[i]).abs() <= 1e-5, "fast mismatch at {i}");
    }

    // All-or-nothing non-finite refusal.
    let before = bits(&p1);
    let mut bad_g = g0.clone();
    bad_g[17] = f32::NAN;
    let bad = Tensor::from_f32(&bad_g, &[8, 8], &budget).unwrap();
    let err = cpu1
        .adam_step(&mut p1, &bad, &mut m1, &mut v1, 3, cfg)
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }));
    assert_eq!(
        bits(&p1),
        before,
        "non-finite refusal must not mutate param"
    );
}

#[test]
fn rmsprop_variants_match_f64_reference_and_batch_and_threads() {
    let budget = Budget::new(1 << 24);
    let cpu1 = cpu_with(budget.clone(), Numerics::Exact, 1);
    let cpu4 = cpu_with(budget.clone(), Numerics::Exact, 4);

    let n = 32usize;
    let p0: Vec<f32> = (0..n).map(|i| (i as f32 - 15.0) * 0.1).collect();
    let g0: Vec<f32> = (0..n).map(|i| ((i * 3) % 11) as f32 * 0.04 - 0.2).collect();
    let g = Tensor::from_f32(&g0, &[4, 8], &budget).unwrap();

    for &(centered, momentum) in &[(false, 0.0), (true, 0.0), (false, 0.9), (true, 0.9)] {
        let cfg = RMSpropConfig {
            lr: 1e-2,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.01,
            momentum,
            centered,
        };
        let mut p1 = Tensor::from_f32(&p0, &[4, 8], &budget).unwrap();
        let mut sq1 = Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap();
        let mut mb1 =
            (momentum > 0.0).then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());
        let mut ga1 = centered.then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());

        let mut p4 = Tensor::from_f32(&p0, &[4, 8], &budget).unwrap();
        let mut sq4 = Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap();
        let mut mb4 =
            (momentum > 0.0).then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());
        let mut ga4 = centered.then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());

        let mut pb = Tensor::from_f32(&p0, &[4, 8], &budget).unwrap();
        let mut sqb = Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap();
        let mut mbb =
            (momentum > 0.0).then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());
        let mut gab = centered.then(|| Tensor::zeros(&[4, 8], DType::F32, &budget).unwrap());

        let mut ref_p = p0.clone();
        let mut ref_sq = vec![0.0f32; n];
        let mut ref_mb = vec![0.0f32; n];
        let mut ref_ga = vec![0.0f32; n];

        for _ in 0..3 {
            cpu1.rmsprop_step(&mut p1, &g, &mut sq1, mb1.as_mut(), ga1.as_mut(), cfg)
                .unwrap();
            cpu4.rmsprop_step(&mut p4, &g, &mut sq4, mb4.as_mut(), ga4.as_mut(), cfg)
                .unwrap();
            let mut entries = [RMSpropBatchEntry {
                param: &mut pb,
                grad: &g,
                square_avg: &mut sqb,
                momentum_buf: mbb.as_mut(),
                grad_avg: gab.as_mut(),
                config: cfg,
            }];
            cpu1.rmsprop_step_batch(&mut entries, 1.0).unwrap();

            for i in 0..n {
                let pf = f64::from(ref_p[i]);
                let gf = f64::from(g0[i]) + cfg.weight_decay * pf;
                let nsq = cfg.alpha * f64::from(ref_sq[i]) + (1.0 - cfg.alpha) * gf * gf;
                let avg = if centered {
                    let nga = cfg.alpha * f64::from(ref_ga[i]) + (1.0 - cfg.alpha) * gf;
                    ref_ga[i] = nga as f32;
                    (nsq - nga * nga).max(0.0).sqrt() + cfg.eps
                } else {
                    nsq.sqrt() + cfg.eps
                };
                let delta = if momentum > 0.0 {
                    let nbuf = momentum * f64::from(ref_mb[i]) + gf / avg;
                    ref_mb[i] = nbuf as f32;
                    -cfg.lr * nbuf
                } else {
                    -cfg.lr * (gf / avg)
                };
                ref_p[i] = (pf + delta) as f32;
                ref_sq[i] = nsq as f32;
            }
        }

        assert_eq!(bits(&p1), bits(&p4));
        assert_eq!(bits(&p1), bits(&pb));
        let got_p = p1.to_f32_vec().unwrap();
        for i in 0..n {
            assert!((got_p[i] - ref_p[i]).abs() <= 1e-6);
        }
    }
}

#[test]
fn adagrad_matches_f64_reference_and_batch_and_threads() {
    let budget = Budget::new(1 << 24);
    let cpu1 = cpu_with(budget.clone(), Numerics::Exact, 1);
    let cpu4 = cpu_with(budget.clone(), Numerics::Exact, 4);

    let n = 48usize;
    let p0: Vec<f32> = (0..n).map(|i| (i as f32 - 20.0) * 0.05).collect();
    let g0: Vec<f32> = (0..n).map(|i| ((i * 5) % 13) as f32 * 0.05 - 0.3).collect();
    let g = Tensor::from_f32(&g0, &[6, 8], &budget).unwrap();
    let cfg = AdagradConfig {
        lr: 0.05,
        lr_decay: 0.1,
        weight_decay: 0.01,
        eps: 1e-10,
    };

    let mut p1 = Tensor::from_f32(&p0, &[6, 8], &budget).unwrap();
    let mut s1 = Tensor::zeros(&[6, 8], DType::F32, &budget).unwrap();
    let mut p4 = Tensor::from_f32(&p0, &[6, 8], &budget).unwrap();
    let mut s4 = Tensor::zeros(&[6, 8], DType::F32, &budget).unwrap();
    let mut pb = Tensor::from_f32(&p0, &[6, 8], &budget).unwrap();
    let mut sb = Tensor::zeros(&[6, 8], DType::F32, &budget).unwrap();

    let mut ref_p = p0.clone();
    let mut ref_s = vec![0.0f32; n];

    for step in 0..4u64 {
        cpu1.adagrad_step(&mut p1, &g, &mut s1, step, cfg).unwrap();
        cpu4.adagrad_step(&mut p4, &g, &mut s4, step, cfg).unwrap();
        let mut entries = [AdagradBatchEntry {
            param: &mut pb,
            grad: &g,
            state_sum: &mut sb,
            config: cfg,
        }];
        cpu1.adagrad_step_batch(&mut entries, step, 1.0).unwrap();

        let clr = cfg.lr / (1.0 + (step as f64) * cfg.lr_decay);
        for i in 0..n {
            let pf = f64::from(ref_p[i]);
            let gf = f64::from(g0[i]) + cfg.weight_decay * pf;
            let ns = f64::from(ref_s[i]) + gf * gf;
            ref_p[i] = (pf - clr * gf / (ns.sqrt() + cfg.eps)) as f32;
            ref_s[i] = ns as f32;
        }
    }

    assert_eq!(bits(&p1), bits(&p4));
    assert_eq!(bits(&p1), bits(&pb));
    let got_p = p1.to_f32_vec().unwrap();
    for i in 0..n {
        assert!((got_p[i] - ref_p[i]).abs() <= 1e-6);
    }
}

#[test]
fn grad_scaler_unscale_check_unscales_and_detects_nonfinite() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());

    let mut grads = vec![
        Tensor::from_f32(&[2.0, -4.0, 6.0, 8.0], &[4], &budget).unwrap(),
        Tensor::from_f32(&[10.0, -12.0], &[2], &budget).unwrap(),
    ];
    let ok = cpu.grad_scaler_unscale_check(&mut grads, 0.5).unwrap();
    assert!(ok);
    assert_eq!(grads[0].to_f32_vec().unwrap(), vec![1.0, -2.0, 3.0, 4.0]);
    assert_eq!(grads[1].to_f32_vec().unwrap(), vec![5.0, -6.0]);

    let mut grads_inf = vec![
        Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap(),
        Tensor::from_f32(&[f32::INFINITY, 3.0], &[2], &budget).unwrap(),
    ];
    let ok_inf = cpu.grad_scaler_unscale_check(&mut grads_inf, 0.5).unwrap();
    assert!(!ok_inf);

    let mut grads_nan = vec![Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap()];
    let ok_nan = cpu.grad_scaler_unscale_check(&mut grads_nan, 0.5).unwrap();
    assert!(!ok_nan);
}

#[test]
fn fp8_casts_and_f16_fp8_autocast_delayed_scaling() {
    let budget = Budget::new(1 << 22);
    let cpu = CpuBackend::new(budget.clone());

    let vals = vec![-3.5f32, -0.25, 0.0, 0.5, 1.75, 12.0];
    let t = Tensor::from_f32(&vals, &[2, 3], &budget).unwrap();

    let e4m3 = cpu.to_fp8_e4m3(&t).unwrap();
    assert_eq!(e4m3.dtype(), DType::Fp8E4M3);
    let back_e4m3 = cpu.to_f32(&e4m3).unwrap();
    assert_eq!(back_e4m3.to_f32_vec().unwrap(), vals);

    let e5m2 = cpu.to_fp8_e5m2(&t).unwrap();
    assert_eq!(e5m2.dtype(), DType::Fp8E5M2);
    let back_e5m2 = cpu.to_f32(&e5m2).unwrap();
    assert_eq!(back_e5m2.dtype(), DType::F32);
    for (a, b) in back_e5m2.to_f32_vec().unwrap().iter().zip(&vals) {
        assert!((a - b).abs() <= 0.5);
    }

    // AutocastMode::F16 and AutocastMode::Fp8 linear_forward execution.
    // linear_forward computes input @ weight^T:
    // [[1, 2], [3, 4]] @ [[0.5, -1.0], [1.5, 2.0]]^T = [[-1.5, 5.5], [-2.5, 12.5]]
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
    let b = Tensor::from_f32(&[0.5, -1.0, 1.5, 2.0], &[2, 2], &budget).unwrap();

    let ac_f16 = Autocast::new(cpu.clone());
    let out_f16 = {
        let _guard = ac_f16.autocast_region(AutocastMode::F16).unwrap();
        ac_f16.linear_forward(&a, &b).unwrap()
    };
    assert_eq!(out_f16.dtype(), DType::F32);
    assert_eq!(out_f16.to_f32_vec().unwrap(), vec![-1.5, 5.5, -2.5, 12.5]);

    let ac_fp8 = Autocast::with_fp8_scaling(
        cpu,
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 1,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();
    let out_fp8 = {
        let _guard = ac_fp8.autocast_region(AutocastMode::Fp8).unwrap();
        ac_fp8.linear_forward(&a, &b).unwrap()
    };
    assert_eq!(out_fp8.dtype(), DType::F32);
    // Scaled FP8 GEMM quantizes operands in OCP E4M3FN, accumulates in F32,
    // and returns an unscaled F32 output without re-quantizing to FP8.
    assert!(!out_fp8.fp8_exact());
    assert_eq!(out_fp8.to_f32_vec().unwrap(), vec![-1.5, 5.5, -2.5, 12.5]);

    // Verify delayed per-tensor scaling history updates scale deterministically.
    ac_fp8.record_fp8_amax("linear.w", 4.0).unwrap();
    ac_fp8.step_fp8_scaling().unwrap();
    let s1 = ac_fp8.fp8_scale_for("linear.w").unwrap();
    assert!(s1 > 1.0 && s1.is_finite());

    ac_fp8.record_fp8_amax("linear.w", 64.0).unwrap();
    ac_fp8.step_fp8_scaling().unwrap();
    let s2 = ac_fp8.fp8_scale_for("linear.w").unwrap();
    assert!(s2 < s1, "larger amax must decrease scale: {s2} < {s1}");
}

#[test]
fn fp8_scaled_gemm_preserves_large_values_and_tiny_gradients() {
    let budget = Budget::new(1 << 22);
    let cpu = CpuBackend::new(budget.clone());
    let ac = Autocast::with_fp8_scaling(
        cpu.clone(),
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 0,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();

    // Values well above FP8_E4M3_MAX (448.0) would saturate to 448.0 unscaled.
    let big_x = Tensor::from_f32(&[1000.0, 2000.0, 3000.0, 4000.0], &[2, 2], &budget).unwrap();
    let big_w = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
    // Gradients well below 2^-10 (~9.77e-4) would flush to 0.0 unscaled.
    let tiny_g = Tensor::from_f32(&[1e-5, -2e-5, 3e-5, -4e-5], &[2, 2], &budget).unwrap();

    // Step 1: records amax for linear.input, linear.weight, linear.grad_output,
    // matmul.a, matmul.b, matmul.grad_output.
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let _ = ac.linear_forward(&big_x, &big_w).unwrap();
        let _ = ac.linear_backward(&big_x, &big_w, &tiny_g).unwrap();
        let _ = ac.matmul_forward(&big_x, &big_w).unwrap();
        let _ = ac.matmul_backward(&big_x, &big_w, &tiny_g).unwrap();
    }

    // Advance delayed scaling through the BackendCore trait hook.
    BackendCore::step_fp8_scaling(&ac).unwrap();
    assert!(ac.fp8_scale_for("linear.input").unwrap() < 1.0);
    assert!(ac.fp8_scale_for("linear.grad_output").unwrap() > 1.0);
    assert!(ac.fp8_scale_for("matmul.a").unwrap() < 1.0);
    assert!(ac.fp8_scale_for("matmul.grad_output").unwrap() > 1.0);

    // Step 2: delayed scales bring >448.0 and <2^-10 operands into E4M3FN range.
    let (lin_out, (lin_gx, lin_gw), mm_out, (mm_ga, mm_gb)) = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let lin_out = ac.linear_forward(&big_x, &big_w).unwrap();
        let lin_bwd = ac.linear_backward(&big_x, &big_w, &tiny_g).unwrap();
        let mm_out = ac.matmul_forward(&big_x, &big_w).unwrap();
        let mm_bwd = ac.matmul_backward(&big_x, &big_w, &tiny_g).unwrap();
        (lin_out, lin_bwd, mm_out, mm_bwd)
    };

    // Outputs are F32 and not tagged COMPUTE_FP8_E4M3.
    assert_eq!(lin_out.dtype(), DType::F32);
    assert!(!lin_out.fp8_exact());
    assert_eq!(mm_out.dtype(), DType::F32);
    assert!(!mm_out.fp8_exact());

    // Large values (>448.0) are preserved instead of saturating to 448.0.
    let lin_vals = lin_out.to_f32_vec().unwrap();
    let mm_vals = mm_out.to_f32_vec().unwrap();
    let expected_big = [1000.0f32, 2000.0, 3000.0, 4000.0];
    for (got, &exp) in lin_vals.iter().zip(&expected_big) {
        assert!(
            (*got - exp).abs() <= exp * 0.1,
            "linear_forward scaled FP8 saturated: got {got}, expected ~{exp}"
        );
    }
    for (got, &exp) in mm_vals.iter().zip(&expected_big) {
        assert!(
            (*got - exp).abs() <= exp * 0.1,
            "matmul_forward scaled FP8 saturated: got {got}, expected ~{exp}"
        );
    }

    // Tiny gradients (<2^-10) are preserved instead of flushing to 0.0.
    let expected_tiny = [1e-5f32, -2e-5, 3e-5, -4e-5];
    for (got, &exp) in lin_gx.to_f32_vec().unwrap().iter().zip(&expected_tiny) {
        assert!(
            (*got - exp).abs() <= exp.abs() * 0.15 && *got != 0.0,
            "linear_backward grad_input flushed: got {got}, expected ~{exp}"
        );
    }
    for (got, &exp) in mm_ga.to_f32_vec().unwrap().iter().zip(&expected_tiny) {
        assert!(
            (*got - exp).abs() <= exp.abs() * 0.15 && *got != 0.0,
            "matmul_backward grad_a flushed: got {got}, expected ~{exp}"
        );
    }
    assert!(lin_gw
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite() && *v != 0.0));
    assert!(mm_gb
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite() && *v != 0.0));
}

#[test]
fn fp8_pointwise_ops_stay_f32_and_unsupported_paths_fail_closed() {
    use ojas_core::{Backend, BackendCapabilities, BackendFloat, BackendId, BackendInt, OjasError};

    let budget = Budget::new(1 << 22);
    let cpu = CpuBackend::new(budget.clone());
    let ac = Autocast::new(cpu.clone());

    // Pointwise ops following linear_forward under AutocastMode::Fp8 stay in F32
    // without re-quantizing through cast_fp8_e4m3.
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
    let b = Tensor::from_f32(&[0.5, -1.0, 1.5, 2.0], &[2, 2], &budget).unwrap();
    let bias =
        Tensor::from_f32(&[0.123456, 0.234567, 0.345678, 0.456789], &[2, 2], &budget).unwrap();

    let (lin_out, added) = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let y = ac.linear_forward(&a, &b).unwrap();
        let z = ac.residual_add_forward(&y, &bias).unwrap();
        (y, z)
    };
    let expected_added = cpu.residual_add_forward(&lin_out, &bias).unwrap();
    assert!(!lin_out.fp8_exact());
    assert!(!added.fp8_exact());
    assert_eq!(
        added.to_f32_vec().unwrap(),
        expected_added.to_f32_vec().unwrap(),
        "pointwise op after FP8 linear_forward must stay exact F32"
    );

    // Unimplemented FP8 matmul-class ops fail closed with OjasError::Unsupported.
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let q = Tensor::from_f32(&[1.0; 16], &[1, 2, 2, 4], &budget).unwrap();
        let err = ac.causal_sdpa_forward(&q, &q, &q, None).unwrap_err();
        assert!(
            matches!(err, OjasError::Unsupported { .. }),
            "expected Unsupported for causal_sdpa_forward under Fp8, got {err:?}"
        );
    }

    // A backend without scaled FP8 GEMM support fails closed with OjasError::Unsupported.
    struct NoFp8Backend(Budget);
    impl BackendCore for NoFp8Backend {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }
        fn budget(&self) -> &Budget {
            &self.0
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::empty()
        }
    }
    impl BackendFloat for NoFp8Backend {
        fn silu_forward(&self, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "silu_forward",
                detail: String::new(),
            })
        }
        fn silu_backward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "silu_backward",
                detail: String::new(),
            })
        }
        fn mul_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "mul_forward",
                detail: String::new(),
            })
        }
        fn mul_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "mul_backward",
                detail: String::new(),
            })
        }
        fn residual_add_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "residual_add_forward",
                detail: String::new(),
            })
        }
        fn residual_add_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "residual_add_backward",
                detail: String::new(),
            })
        }
        fn clip_grad_norm(&self, _: &mut [Tensor], _: f32) -> Result<f32, OjasError> {
            Err(OjasError::Unsupported {
                op: "clip_grad_norm",
                detail: String::new(),
            })
        }
    }
    impl BackendInt for NoFp8Backend {}
    impl BackendModule for NoFp8Backend {
        fn rms_qk_norm_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "rms_qk_norm_forward",
                detail: String::new(),
            })
        }
        fn rms_qk_norm_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "rms_qk_norm_backward",
                detail: String::new(),
            })
        }
        fn per_head_sigmoid_gate_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "per_head_sigmoid_gate_forward",
                detail: String::new(),
            })
        }
        fn per_head_sigmoid_gate_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<ojas_core::PerHeadGateGrad, OjasError> {
            Err(OjasError::Unsupported {
                op: "per_head_sigmoid_gate_backward",
                detail: String::new(),
            })
        }
        fn value_residual_blend_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "value_residual_blend_forward",
                detail: String::new(),
            })
        }
        fn value_residual_blend_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<ojas_core::ValueResidualGrad, OjasError> {
            Err(OjasError::Unsupported {
                op: "value_residual_blend_backward",
                detail: String::new(),
            })
        }
        fn embedding_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "embedding_forward",
                detail: String::new(),
            })
        }
        fn embedding_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "embedding_backward",
                detail: String::new(),
            })
        }
        fn linear_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
            panic!("unscaled linear_forward must not be called under AutocastMode::Fp8");
        }
        fn linear_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            panic!("unscaled linear_backward must not be called under AutocastMode::Fp8");
        }
        fn rms_norm_forward(&self, _: &Tensor, _: &Tensor, _: f32) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "rms_norm_forward",
                detail: String::new(),
            })
        }
        fn rms_norm_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "rms_norm_backward",
                detail: String::new(),
            })
        }
        fn rope_half_split_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "rope_half_split_forward",
                detail: String::new(),
            })
        }
        fn rope_half_split_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "rope_half_split_backward",
                detail: String::new(),
            })
        }
        fn causal_sdpa_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "causal_sdpa_forward",
                detail: String::new(),
            })
        }
        fn causal_sdpa_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            Err(OjasError::Unsupported {
                op: "causal_sdpa_backward",
                detail: String::new(),
            })
        }
        fn cross_entropy_mean_forward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "cross_entropy_mean_forward",
                detail: String::new(),
            })
        }
        fn cross_entropy_mean_backward(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            Err(OjasError::Unsupported {
                op: "cross_entropy_mean_backward",
                detail: String::new(),
            })
        }
        fn adamw_step(
            &self,
            _: &mut Tensor,
            _: &Tensor,
            _: &mut Tensor,
            _: &mut Tensor,
            _: u64,
            _: ojas_core::AdamWConfig,
        ) -> Result<(), OjasError> {
            Err(OjasError::Unsupported {
                op: "adamw_step",
                detail: String::new(),
            })
        }
        fn muon_ns5_step(
            &self,
            _: &mut Tensor,
            _: &Tensor,
            _: &mut Tensor,
            _: ojas_core::MuonNs5Config,
        ) -> Result<(), OjasError> {
            Err(OjasError::Unsupported {
                op: "muon_ns5_step",
                detail: String::new(),
            })
        }
    }
    let _assert_backend: &dyn Backend = &NoFp8Backend(budget.clone());
    let no_fp8 = Autocast::new(NoFp8Backend(budget.clone()));
    let _guard = no_fp8.autocast_region(AutocastMode::Fp8).unwrap();
    let lin_err = no_fp8.linear_forward(&a, &b).unwrap_err();
    assert!(
        matches!(
            lin_err,
            OjasError::Unsupported {
                op: "linear_forward_fp8_scaled",
                ..
            }
        ),
        "expected Unsupported(linear_forward_fp8_scaled), got {lin_err:?}"
    );
    let mm_err = no_fp8.matmul_forward(&a, &b).unwrap_err();
    assert!(
        matches!(
            mm_err,
            OjasError::Unsupported {
                op: "matmul_forward_fp8_scaled",
                ..
            }
        ),
        "expected Unsupported(matmul_forward_fp8_scaled), got {mm_err:?}"
    );
}
