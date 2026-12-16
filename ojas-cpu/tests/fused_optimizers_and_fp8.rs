//! Tests for backend-fused Adam, RMSprop, Adagrad, GradScaler unscale/check,
//! F16/FP8 casts, and AutocastMode::F16 / AutocastMode::Fp8 delayed scaling on CPU.

use ojas_core::{
    AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, AttentionOpts, Autocast,
    AutocastMode, BackendCore, BackendModule, BackendOptim, Budget, Conv2dParams, DType,
    Fp8DelayedScalingConfig, Numerics, OjasError, RMSpropBatchEntry, RMSpropConfig, Tensor,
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
    // In OCP FP8 E4M3 (3 mantissa bits), 12.5 rounds to even 12.0.
    assert_eq!(out_fp8.to_f32_vec().unwrap(), vec![-1.5, 5.5, -2.5, 12.0]);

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
fn fp8_delayed_scaling_preserves_large_activations_and_small_gradients() {
    let budget = Budget::new(1 << 24);
    let cpu = CpuBackend::new(budget.clone());

    // 1) linear_forward with inputs around 1000.0 (above FP8_E4M3_MAX = 448.0) and identity weight.
    let x_large = Tensor::from_f32(&[1000.0, -1000.0, 1000.0, 1000.0], &[2, 2], &budget).unwrap();
    let w_id = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
    let ac = Autocast::with_fp8_scaling(
        cpu.clone(),
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 0,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();

    // Step 1 (initial scale = 1.0): unscaled FP8 saturates 1000.0 -> 448.0.
    let out_step1 = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        ac.linear_forward(&x_large, &w_id).unwrap()
    };
    assert_eq!(
        out_step1.to_f32_vec().unwrap(),
        vec![448.0, -448.0, 448.0, 448.0]
    );

    // Delayed scaling step 1: linear_forward.input updates to 448/1000 = 0.448.
    // On the next forward, input is un-saturated (1000.0) so linear_forward.output
    // observes amax = 1000.0; after step 2, output scale also updates to 0.448.
    ac.step_fp8_scaling().unwrap();
    let input_scale = ac.fp8_scale_for("linear_forward.input").unwrap();
    assert!((input_scale - 0.448).abs() < 1e-4, "got {input_scale}");
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let _ = ac.linear_forward(&x_large, &w_id).unwrap();
    }
    ac.step_fp8_scaling().unwrap();
    let output_scale = ac.fp8_scale_for("linear_forward.output").unwrap();
    assert!((output_scale - 0.448).abs() < 1e-4, "got {output_scale}");

    // Scaled FP8 now preserves values near ±1000.0 instead of saturating to ±448.0.
    let out_scaled = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        ac.linear_forward(&x_large, &w_id).unwrap()
    };
    for (got, want) in out_scaled
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip([1000.0f32, -1000.0, 1000.0, 1000.0])
    {
        assert!(
            (got - want).abs() <= 32.0,
            "scaled linear_forward should preserve ~{want}, got {got}"
        );
    }

    // Also verify seeding record_fp8_amax + step_fp8_scaling directly preserves ~1000.0 on the first call.
    let ac_seeded = Autocast::with_fp8_scaling(
        cpu.clone(),
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 0,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();
    ac_seeded
        .record_fp8_amax("linear_forward.input", 1000.0)
        .unwrap();
    ac_seeded
        .record_fp8_amax("linear_forward.output", 1000.0)
        .unwrap();
    ac_seeded.step_fp8_scaling().unwrap();
    let out_seeded = {
        let _guard = ac_seeded.autocast_region(AutocastMode::Fp8).unwrap();
        ac_seeded.linear_forward(&x_large, &w_id).unwrap()
    };
    for (got, want) in out_seeded
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip([1000.0f32, -1000.0, 1000.0, 1000.0])
    {
        assert!(
            (got - want).abs() <= 32.0,
            "seeded linear_forward should preserve ~{want}, got {got}"
        );
    }

    // 2) linear_backward with gradients around 1e-4 (below 2^-10 = 9.765625e-4).
    let x_unit = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
    let grad_small = Tensor::from_f32(&[1e-4, -1e-4, 1e-4, 1e-4], &[2, 2], &budget).unwrap();
    let ac_bwd = Autocast::with_fp8_scaling(
        cpu,
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 0,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();

    // Step 1 (scale = 1.0): unscaled FP8 flushes 1e-4 to 0.0.
    let (gi1, gw1) = {
        let _guard = ac_bwd.autocast_region(AutocastMode::Fp8).unwrap();
        ac_bwd.linear_backward(&x_unit, &w_id, &grad_small).unwrap()
    };
    assert_eq!(gi1.to_f32_vec().unwrap(), vec![0.0, 0.0, 0.0, 0.0]);
    assert_eq!(gw1.to_f32_vec().unwrap(), vec![0.0, 0.0, 0.0, 0.0]);

    // Step 2 after delayed scaling update: grad_output scale increases to max_scale (65536.0),
    // so grad_weight (kept in F32) is immediately non-zero; after another step, grad_input
    // output scale also adapts and stays non-zero.
    ac_bwd.step_fp8_scaling().unwrap();
    let grad_out_scale = ac_bwd.fp8_scale_for("linear_backward.grad_output").unwrap();
    assert!(
        grad_out_scale > 1.0,
        "expected scale > 1, got {grad_out_scale}"
    );

    let (_gi2, gw2) = {
        let _guard = ac_bwd.autocast_region(AutocastMode::Fp8).unwrap();
        ac_bwd.linear_backward(&x_unit, &w_id, &grad_small).unwrap()
    };
    assert!(
        gw2.to_f32_vec().unwrap().iter().any(|v| v.abs() > 1e-5),
        "scaled linear_backward grad_weight must stay non-zero: {:?}",
        gw2.to_f32_vec().unwrap()
    );

    ac_bwd.step_fp8_scaling().unwrap();
    let (gi3, _) = {
        let _guard = ac_bwd.autocast_region(AutocastMode::Fp8).unwrap();
        ac_bwd.linear_backward(&x_unit, &w_id, &grad_small).unwrap()
    };
    for (got, want) in gi3
        .to_f32_vec()
        .unwrap()
        .iter()
        .zip([1e-4f32, -1e-4, 1e-4, 1e-4])
    {
        assert!(
            got.abs() > 0.0 && (got - want).abs() < 2e-5,
            "scaled linear_backward grad_input must stay near {want}, got {got}"
        );
    }
}

#[test]
fn fp8_delayed_scaling_covers_matmul_attention_sdpa_and_conv2d() {
    let budget = Budget::new(1 << 24);
    let cpu = CpuBackend::new(budget.clone());
    let ac = Autocast::with_fp8_scaling(
        cpu,
        Fp8DelayedScalingConfig {
            history_len: 4,
            margin: 0,
            ..Fp8DelayedScalingConfig::default()
        },
    )
    .unwrap();

    // matmul_forward & matmul_backward
    let a = Tensor::from_f32(&[1000.0, 0.0, 0.0, 1000.0], &[2, 2], &budget).unwrap();
    let b = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
    let g = Tensor::from_f32(&[1e-4, 1e-4, 1e-4, 1e-4], &[2, 2], &budget).unwrap();
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let out1 = ac.matmul_forward(&a, &b).unwrap();
        assert_eq!(out1.to_f32_vec().unwrap(), vec![448.0, 0.0, 0.0, 448.0]);
        let _ = ac.matmul_backward(&a, &b, &g).unwrap();
    }
    ac.step_fp8_scaling().unwrap();
    assert!((ac.fp8_scale_for("matmul_forward.a").unwrap() - 0.448).abs() < 1e-4);
    assert!(ac.fp8_scale_for("matmul_backward.grad_output").unwrap() > 1.0);
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let _ = ac.matmul_forward(&a, &b).unwrap();
    }
    ac.step_fp8_scaling().unwrap();
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let out3 = ac.matmul_forward(&a, &b).unwrap();
        let v = out3.to_f32_vec().unwrap();
        assert!(
            (v[0] - 1000.0).abs() <= 32.0,
            "matmul_forward scaled: {v:?}"
        );
    }

    // attention_forward, attention_forward_saving, and attention_backward on FP8-tagged output
    // outside an active region (must stay in scaled FP8 mode, not BF16).
    let q = Tensor::from_f32(
        &[2.0, -1.0, 0.5, 1.5, -0.5, 2.0, 1.0, -1.5],
        &[1, 1, 2, 4],
        &budget,
    )
    .unwrap();
    let k = q.clone();
    let v = Tensor::from_f32(
        &[800.0, -800.0, 400.0, 200.0, -400.0, 800.0, 200.0, -200.0],
        &[1, 1, 2, 4],
        &budget,
    )
    .unwrap();
    let opts = AttentionOpts::default();
    let (attn_out, lse) = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let _ = ac.attention_forward(&q, &k, &v, opts).unwrap();
        ac.attention_forward_saving(&q, &k, &v, opts).unwrap()
    };
    ac.step_fp8_scaling().unwrap();
    assert!((ac.fp8_scale_for("attention_forward.v").unwrap() - (448.0 / 800.0)).abs() < 1e-3);
    assert!(
        (ac.fp8_scale_for("attention_forward_saving.v").unwrap() - (448.0 / 800.0)).abs() < 1e-3
    );

    // Run attention_backward OUTSIDE any autocast region using the FP8-tagged saved output:
    // it must stay in FP8 mode (flushing 1e-4 at scale 1.0, unlike BF16, and recording
    // attention_backward.grad_output amax so subsequent steps preserve non-zero gradients).
    let grad_out = Tensor::from_f32(&[1e-4; 8], &[1, 1, 2, 4], &budget).unwrap();
    let grads_unscaled = ac
        .attention_backward(&q, &k, &v, &attn_out, &lse, &grad_out, opts, false)
        .unwrap();
    assert!(
        grads_unscaled
            .v
            .to_f32_vec()
            .unwrap()
            .iter()
            .all(|&x| x == 0.0),
        "unscaled FP8 attention_backward must flush 1e-4 grad_output to zero (not BF16)"
    );
    ac.step_fp8_scaling().unwrap();
    assert!(
        ac.fp8_scale_for("attention_backward.grad_output").unwrap() > 1.0,
        "attention_backward on FP8-tagged output must record and update FP8 scaling"
    );

    // causal_sdpa_forward & causal_sdpa_backward
    let (sdpa_out, sdpa_lse) = {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        ac.causal_sdpa_forward(&q, &k, &v, None).unwrap()
    };
    let (_, _, gv_unscaled) = ac
        .causal_sdpa_backward(&q, &k, &v, &sdpa_out, &sdpa_lse, &grad_out, None)
        .unwrap();
    assert!(
        gv_unscaled.to_f32_vec().unwrap().iter().all(|&x| x == 0.0),
        "unscaled FP8 causal_sdpa_backward must flush 1e-4 grad_output to zero"
    );
    ac.step_fp8_scaling().unwrap();
    assert!((ac.fp8_scale_for("causal_sdpa_forward.v").unwrap() - (448.0 / 800.0)).abs() < 1e-3);
    assert!(
        ac.fp8_scale_for("causal_sdpa_backward.grad_output")
            .unwrap()
            > 1.0
    );

    // conv2d_forward & conv2d_backward
    let conv_in = Tensor::from_f32(&[1000.0, 0.0, 0.0, 1000.0], &[1, 1, 2, 2], &budget).unwrap();
    let conv_w = Tensor::from_f32(&[0.25], &[1, 1, 1, 1], &budget).unwrap();
    let conv_params = Conv2dParams {
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    };
    let conv_g = Tensor::from_f32(&[1e-4; 4], &[1, 1, 2, 2], &budget).unwrap();
    {
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let _ = ac
            .conv2d_forward(&conv_in, &conv_w, None, conv_params)
            .unwrap();
        let _ = ac
            .conv2d_backward(&conv_in, &conv_w, None, &conv_g, conv_params)
            .unwrap();
    }
    ac.step_fp8_scaling().unwrap();
    assert!((ac.fp8_scale_for("conv2d_forward.input").unwrap() - 0.448).abs() < 1e-4);
    assert!(ac.fp8_scale_for("conv2d_backward.grad_output").unwrap() > 1.0);
}
