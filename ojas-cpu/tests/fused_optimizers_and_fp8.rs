//! Tests for backend-fused Adam, RMSprop, Adagrad, GradScaler unscale/check,
//! F16/FP8 casts, and AutocastMode::F16 / AutocastMode::Fp8 delayed scaling on CPU.

use ojas_core::{
    AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, Autocast, AutocastMode,
    BackendCore, BackendModule, BackendOptim, Budget, DType, Fp8DelayedScalingConfig, Numerics,
    OjasError, RMSpropBatchEntry, RMSpropConfig, Tensor,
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
