//! Oracle and transactional tests for standard optimizers (`sgd_step`, `adam_step`, `rmsprop_step`)
//! on `CpuBackend` (`Numerics::Exact` and `Numerics::Fast`).

use ojas_core::{
    AdamConfig, AdamWConfig, BackendOptim, Budget, Numerics, OjasError, RmspropConfig, SgdConfig,
    Tensor,
};
use ojas_cpu::CpuBackend;

fn cpu(numerics: Numerics) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(32 << 20), 1)
        .unwrap()
        .with_numerics(numerics)
}

fn tensor(vals: &[f32], shape: &[usize], b: &CpuBackend) -> Tensor {
    Tensor::from_f32(vals, shape, b.budget()).unwrap()
}

fn assert_close(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let diff = (g - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: got={g}, expected={e}, diff={diff} > tol={tol}"
        );
    }
}

/// PyTorch `torch.optim.SGD` f64 reference for multi-step trajectories.
fn pytorch_sgd_ref(
    p: &mut [f64],
    g: &[f64],
    buf: &mut Option<Vec<f64>>,
    cfg: SgdConfig,
    step: u64,
) {
    for i in 0..p.len() {
        let mut d_p = g[i];
        if cfg.weight_decay != 0.0 {
            d_p += cfg.weight_decay * p[i];
        }
        if cfg.momentum != 0.0 {
            let b_slice = buf.as_mut().unwrap();
            if step == 1 {
                b_slice[i] = d_p;
            } else {
                b_slice[i] = b_slice[i] * cfg.momentum + (1.0 - cfg.dampening) * d_p;
            }
            if cfg.nesterov {
                d_p += cfg.momentum * b_slice[i];
            } else {
                d_p = b_slice[i];
            }
        }
        p[i] -= cfg.lr * d_p;
    }
}

#[test]
fn sgd_step_matches_pytorch_reference_across_variants() {
    let init_p = [1.0f32, -2.0, 0.5, 3.25, -0.75, 0.0];
    let grads = [
        [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6],
        [-0.25, 0.15, -0.05, 0.35, -0.45, 0.2],
        [0.4, 0.1, -0.3, 0.2, -0.1, 0.5],
    ];

    let configs = [
        ("vanilla", SgdConfig::new(0.1), false),
        (
            "wd",
            SgdConfig {
                weight_decay: 0.05,
                ..SgdConfig::new(0.1)
            },
            false,
        ),
        (
            "momentum",
            SgdConfig {
                momentum: 0.9,
                ..SgdConfig::new(0.05)
            },
            true,
        ),
        (
            "momentum_dampening",
            SgdConfig {
                momentum: 0.9,
                dampening: 0.2,
                ..SgdConfig::new(0.05)
            },
            true,
        ),
        (
            "nesterov_wd",
            SgdConfig {
                momentum: 0.9,
                nesterov: true,
                weight_decay: 0.01,
                ..SgdConfig::new(0.05)
            },
            true,
        ),
    ];

    for (name, cfg, has_buf) in configs {
        for numerics in [Numerics::Exact, Numerics::Fast] {
            let b = cpu(numerics);
            let mut p = tensor(&init_p, &[2, 3], &b);
            let mut buf = if has_buf {
                Some(tensor(&[0.0; 6], &[2, 3], &b))
            } else {
                None
            };

            let mut ref_p: Vec<f64> = init_p.iter().map(|&v| f64::from(v)).collect();
            let mut ref_buf: Option<Vec<f64>> = if has_buf { Some(vec![0.0; 6]) } else { None };

            for (step_idx, g_arr) in grads.iter().enumerate() {
                let step_before = step_idx as u64;
                let g = tensor(g_arr, &[2, 3], &b);
                b.sgd_step(&mut p, &g, buf.as_mut(), step_before, cfg)
                    .unwrap();

                let ref_g: Vec<f64> = g_arr.iter().map(|&v| f64::from(v)).collect();
                pytorch_sgd_ref(&mut ref_p, &ref_g, &mut ref_buf, cfg, step_before + 1);
            }

            let expected: Vec<f32> = ref_p.iter().map(|&v| v as f32).collect();
            let tol = if numerics == Numerics::Exact {
                1e-6
            } else {
                1e-5
            };
            assert_close(
                &p.to_f32_vec().unwrap(),
                &expected,
                tol,
                &format!("sgd/{name}/{numerics:?}"),
            );
        }
    }
}

#[test]
fn adam_step_coupled_l2_matches_pytorch_and_differs_from_adamw() {
    let init_p = [1.5f32, -0.75, 0.25, 2.0];
    let g1 = [0.2f32, -0.4, 0.1, 0.3];
    let g2 = [-0.1f32, 0.3, -0.2, 0.5];
    let lr = 1e-2f64;
    let wd = 0.1f64;
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    // PyTorch `torch.optim.Adam` reference (coupled L2 weight decay: g_eff = g + wd * p)
    let mut ref_p: Vec<f64> = init_p.iter().map(|&v| f64::from(v)).collect();
    let mut ref_m = [0.0f64; 4];
    let mut ref_v = [0.0f64; 4];
    for (step, g_arr) in [(1u64, &g1), (2u64, &g2)] {
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..4 {
            let g_eff = f64::from(g_arr[i]) + wd * ref_p[i];
            ref_m[i] = beta1 * ref_m[i] + (1.0 - beta1) * g_eff;
            ref_v[i] = beta2 * ref_v[i] + (1.0 - beta2) * g_eff * g_eff;
            let m_hat = ref_m[i] / bc1;
            let v_hat = ref_v[i] / bc2;
            ref_p[i] -= lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
    let expected: Vec<f32> = ref_p.iter().map(|&v| v as f32).collect();

    for numerics in [Numerics::Exact, Numerics::Fast] {
        let b = cpu(numerics);
        let mut p = tensor(&init_p, &[4], &b);
        let mut m1 = tensor(&[0.0; 4], &[4], &b);
        let mut m2 = tensor(&[0.0; 4], &[4], &b);
        let cfg = AdamConfig {
            weight_decay: wd,
            ..AdamConfig::new(lr)
        };

        b.adam_step(&mut p, &tensor(&g1, &[4], &b), &mut m1, &mut m2, 0, cfg)
            .unwrap();
        b.adam_step(&mut p, &tensor(&g2, &[4], &b), &mut m1, &mut m2, 1, cfg)
            .unwrap();

        let tol = if numerics == Numerics::Exact {
            1e-6
        } else {
            1e-5
        };
        assert_close(
            &p.to_f32_vec().unwrap(),
            &expected,
            tol,
            &format!("adam/{numerics:?}"),
        );

        // Compare with AdamW (decoupled weight decay) — must differ when wd > 0.
        let mut pw = tensor(&init_p, &[4], &b);
        let mut mw1 = tensor(&[0.0; 4], &[4], &b);
        let mut mw2 = tensor(&[0.0; 4], &[4], &b);
        let wcfg = AdamWConfig {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay: wd,
            grad_scale: 1.0,
        };
        b.adamw_step(&mut pw, &tensor(&g1, &[4], &b), &mut mw1, &mut mw2, 0, wcfg)
            .unwrap();
        b.adamw_step(&mut pw, &tensor(&g2, &[4], &b), &mut mw1, &mut mw2, 1, wcfg)
            .unwrap();
        assert_ne!(p.to_f32_vec().unwrap(), pw.to_f32_vec().unwrap());
    }
}

#[test]
fn rmsprop_step_matches_pytorch_reference_across_variants() {
    let init_p = [1.0f32, -1.5, 0.5, 2.0];
    let grads = [[0.2f32, -0.3, 0.4, -0.1], [-0.15, 0.25, -0.05, 0.35]];

    let configs = [
        ("basic", RmspropConfig::new(0.01), false, false),
        (
            "centered",
            RmspropConfig {
                centered: true,
                ..RmspropConfig::new(0.01)
            },
            false,
            true,
        ),
        (
            "momentum",
            RmspropConfig {
                momentum: 0.9,
                ..RmspropConfig::new(0.01)
            },
            true,
            false,
        ),
        (
            "centered_momentum_wd",
            RmspropConfig {
                lr: 0.01,
                alpha: 0.95,
                eps: 1e-6,
                weight_decay: 0.02,
                momentum: 0.8,
                centered: true,
            },
            true,
            true,
        ),
    ];

    for (name, cfg, has_mom, has_gavg) in configs {
        // PyTorch `torch.optim.RMSprop` f64 reference
        let mut ref_p: Vec<f64> = init_p.iter().map(|&v| f64::from(v)).collect();
        let mut ref_v = [0.0f64; 4];
        let mut ref_gavg = [0.0f64; 4];
        let mut ref_buf = [0.0f64; 4];

        for g_arr in &grads {
            for i in 0..4 {
                let g = f64::from(g_arr[i]) + cfg.weight_decay * ref_p[i];
                let a = cfg.alpha;
                ref_v[i] = a * ref_v[i] + (1.0 - a) * g * g;
                let avg = if cfg.centered {
                    ref_gavg[i] = a * ref_gavg[i] + (1.0 - a) * g;
                    (ref_v[i] - ref_gavg[i] * ref_gavg[i]).max(0.0)
                } else {
                    ref_v[i]
                };
                let denom = avg.sqrt() + cfg.eps;
                if cfg.momentum > 0.0 {
                    ref_buf[i] = cfg.momentum * ref_buf[i] + g / denom;
                    ref_p[i] -= cfg.lr * ref_buf[i];
                } else {
                    ref_p[i] -= cfg.lr * g / denom;
                }
            }
        }
        let expected: Vec<f32> = ref_p.iter().map(|&v| v as f32).collect();

        for numerics in [Numerics::Exact, Numerics::Fast] {
            let b = cpu(numerics);
            let mut p = tensor(&init_p, &[4], &b);
            let mut sq = tensor(&[0.0; 4], &[4], &b);
            let mut mom = if has_mom {
                Some(tensor(&[0.0; 4], &[4], &b))
            } else {
                None
            };
            let mut gavg = if has_gavg {
                Some(tensor(&[0.0; 4], &[4], &b))
            } else {
                None
            };

            for g_arr in &grads {
                let g = tensor(g_arr, &[4], &b);
                b.rmsprop_step(&mut p, &g, &mut sq, mom.as_mut(), gavg.as_mut(), cfg)
                    .unwrap();
            }

            let tol = if numerics == Numerics::Exact {
                1e-6
            } else {
                1e-5
            };
            assert_close(
                &p.to_f32_vec().unwrap(),
                &expected,
                tol,
                &format!("rmsprop/{name}/{numerics:?}"),
            );
        }
    }
}

#[test]
fn standard_optimizers_are_transactional_on_non_finite_input() {
    let b = cpu(Numerics::Exact);
    let init = [1.0f32, 2.0, 3.0, 4.0];
    let bad_g = tensor(&[0.1, f32::NAN, 0.2, 0.3], &[4], &b);

    // SGD
    let mut p = tensor(&init, &[4], &b);
    let mut buf = tensor(&[0.5; 4], &[4], &b);
    let err = b
        .sgd_step(
            &mut p,
            &bad_g,
            Some(&mut buf),
            1,
            SgdConfig {
                momentum: 0.9,
                ..SgdConfig::new(0.1)
            },
        )
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }), "got {err:?}");
    assert_eq!(p.to_f32_vec().unwrap(), init);
    assert_eq!(buf.to_f32_vec().unwrap(), vec![0.5; 4]);

    // Adam
    let mut p = tensor(&init, &[4], &b);
    let mut m1 = tensor(&[0.1; 4], &[4], &b);
    let mut m2 = tensor(&[0.2; 4], &[4], &b);
    let err = b
        .adam_step(&mut p, &bad_g, &mut m1, &mut m2, 1, AdamConfig::new(1e-3))
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }), "got {err:?}");
    assert_eq!(p.to_f32_vec().unwrap(), init);
    assert_eq!(m1.to_f32_vec().unwrap(), vec![0.1; 4]);
    assert_eq!(m2.to_f32_vec().unwrap(), vec![0.2; 4]);

    // RMSprop
    let mut p = tensor(&init, &[4], &b);
    let mut sq = tensor(&[0.3; 4], &[4], &b);
    let mut mom = tensor(&[0.2; 4], &[4], &b);
    let mut gavg = tensor(&[0.1; 4], &[4], &b);
    let err = b
        .rmsprop_step(
            &mut p,
            &bad_g,
            &mut sq,
            Some(&mut mom),
            Some(&mut gavg),
            RmspropConfig {
                centered: true,
                momentum: 0.9,
                ..RmspropConfig::new(1e-2)
            },
        )
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }), "got {err:?}");
    assert_eq!(p.to_f32_vec().unwrap(), init);
    assert_eq!(sq.to_f32_vec().unwrap(), vec![0.3; 4]);
    assert_eq!(mom.to_f32_vec().unwrap(), vec![0.2; 4]);
    assert_eq!(gavg.to_f32_vec().unwrap(), vec![0.1; 4]);
}
