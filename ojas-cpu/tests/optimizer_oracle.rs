//! Oracle and transactional-refusal tests for `sgd_step`, `adam_step`, and
//! `rmsprop_step` on `CpuBackend` against the PyTorch `torch.optim.{SGD, Adam,
//! RMSprop}` step equations.

use ojas_core::{
    AdamConfig, AdamWConfig, BackendModule, Budget, OjasError, RmspropConfig, SgdConfig, Tensor,
};
use ojas_cpu::CpuBackend;

fn tensor(data: &[f32], budget: &Budget) -> Tensor {
    Tensor::from_f32(data, &[data.len()], budget).unwrap()
}

fn assert_close(actual: &[f32], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (f64::from(a) - e).abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a} expected={e} diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn sgd_matches_pytorch_equations_across_modes() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let p0 = [1.5f32, -0.75, 0.25, 2.0];
    let g0 = [0.2f32, -0.5, 0.1, -0.3];
    let g1 = [-0.1f32, 0.4, -0.2, 0.6];

    // 1. Plain SGD with weight decay (no momentum buffer).
    {
        let cfg = SgdConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.05,
            nesterov: false,
            first_step: true,
        };
        let mut p = tensor(&p0, &budget);
        let grad0 = tensor(&g0, &budget);
        cpu.sgd_step(&mut p, &grad0, None, cfg).unwrap();

        let expected: Vec<f64> = p0
            .iter()
            .zip(&g0)
            .map(|(&p, &g)| {
                let p = f64::from(p);
                let d = f64::from(g) + cfg.weight_decay * p;
                p - cfg.lr * d
            })
            .collect();
        assert_close(&p.to_f32_vec().unwrap(), &expected, 1e-6, "sgd plain");
    }

    // 2. SGD with momentum, dampening, and weight decay over 2 steps.
    {
        let base_cfg = SgdConfig {
            lr: 0.05,
            momentum: 0.9,
            dampening: 0.2,
            weight_decay: 0.01,
            nesterov: false,
            first_step: true,
        };
        let mut p = tensor(&p0, &budget);
        let mut b = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut exp_p: Vec<f64> = p0.iter().map(|&x| f64::from(x)).collect();
        let mut exp_b = vec![0.0f64; p0.len()];

        for (step_idx, g) in [g0, g1].iter().enumerate() {
            let cfg = SgdConfig {
                first_step: step_idx == 0,
                ..base_cfg
            };
            let grad = tensor(g, &budget);
            cpu.sgd_step(&mut p, &grad, Some(&mut b), cfg).unwrap();
            for i in 0..p0.len() {
                let d = f64::from(g[i]) + cfg.weight_decay * exp_p[i];
                if cfg.first_step {
                    exp_b[i] = d;
                } else {
                    exp_b[i] = cfg.momentum * exp_b[i] + (1.0 - cfg.dampening) * d;
                }
                exp_p[i] -= cfg.lr * exp_b[i];
            }
            assert_close(
                &p.to_f32_vec().unwrap(),
                &exp_p,
                1e-6,
                &format!("sgd momentum step {step_idx} param"),
            );
            assert_close(
                &b.to_f32_vec().unwrap(),
                &exp_b,
                1e-6,
                &format!("sgd momentum step {step_idx} buf"),
            );
        }
    }

    // 3. SGD with Nesterov momentum (dampening == 0).
    {
        let base_cfg = SgdConfig {
            lr: 0.05,
            momentum: 0.85,
            dampening: 0.0,
            weight_decay: 0.02,
            nesterov: true,
            first_step: true,
        };
        let mut p = tensor(&p0, &budget);
        let mut b = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut exp_p: Vec<f64> = p0.iter().map(|&x| f64::from(x)).collect();
        let mut exp_b = vec![0.0f64; p0.len()];

        for (step_idx, g) in [g0, g1].iter().enumerate() {
            let cfg = SgdConfig {
                first_step: step_idx == 0,
                ..base_cfg
            };
            let grad = tensor(g, &budget);
            cpu.sgd_step(&mut p, &grad, Some(&mut b), cfg).unwrap();
            for i in 0..p0.len() {
                let d = f64::from(g[i]) + cfg.weight_decay * exp_p[i];
                if cfg.first_step {
                    exp_b[i] = d;
                } else {
                    exp_b[i] = cfg.momentum * exp_b[i] + d;
                }
                let upd = d + cfg.momentum * exp_b[i];
                exp_p[i] -= cfg.lr * upd;
            }
        }
        assert_close(&p.to_f32_vec().unwrap(), &exp_p, 1e-6, "sgd nesterov param");
        assert_close(&b.to_f32_vec().unwrap(), &exp_b, 1e-6, "sgd nesterov buf");
    }
}

#[test]
fn adam_matches_pytorch_and_differs_from_adamw_on_weight_decay() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let p0 = [1.0f32, -2.0, 0.5, -0.25];
    let grads = [
        [0.3f32, -0.1, 0.4, -0.2],
        [-0.2f32, 0.5, -0.1, 0.3],
        [0.1f32, 0.2, -0.3, -0.4],
    ];
    let cfg = AdamConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.1,
    };

    let mut p = tensor(&p0, &budget);
    let mut m1 = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
    let mut m2 = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
    let mut exp_p: Vec<f64> = p0.iter().map(|&x| f64::from(x)).collect();
    let mut exp_m = vec![0.0f64; p0.len()];
    let mut exp_v = vec![0.0f64; p0.len()];

    for (step, g) in grads.iter().enumerate() {
        let grad = tensor(g, &budget);
        cpu.adam_step(&mut p, &grad, &mut m1, &mut m2, step as u64, cfg)
            .unwrap();
        let t = (step + 1) as i32;
        let bc1 = 1.0 - cfg.beta1.powi(t);
        let bc2 = 1.0 - cfg.beta2.powi(t);
        for i in 0..p0.len() {
            // Coupled L2 weight decay: g_eff = g + wd * p
            let ge = f64::from(g[i]) + cfg.weight_decay * exp_p[i];
            exp_m[i] = cfg.beta1 * exp_m[i] + (1.0 - cfg.beta1) * ge;
            exp_v[i] = cfg.beta2 * exp_v[i] + (1.0 - cfg.beta2) * ge * ge;
            let m_hat = exp_m[i] / bc1;
            let v_hat = exp_v[i] / bc2;
            exp_p[i] -= cfg.lr * m_hat / (v_hat.sqrt() + cfg.eps);
        }
        assert_close(
            &p.to_f32_vec().unwrap(),
            &exp_p,
            1e-6,
            &format!("adam step {step} param"),
        );
        assert_close(
            &m1.to_f32_vec().unwrap(),
            &exp_m,
            1e-6,
            &format!("adam step {step} m1"),
        );
        assert_close(
            &m2.to_f32_vec().unwrap(),
            &exp_v,
            1e-6,
            &format!("adam step {step} m2"),
        );
    }

    // Verify coupled L2 (Adam) != decoupled weight decay (AdamW) when wd > 0.
    let mut p_aw = tensor(&p0, &budget);
    let mut m1_aw = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
    let mut m2_aw = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
    let aw_cfg = AdamWConfig {
        lr: cfg.lr,
        beta1: cfg.beta1,
        beta2: cfg.beta2,
        eps: cfg.eps,
        weight_decay: cfg.weight_decay,
    };
    for (step, g) in grads.iter().enumerate() {
        let grad = tensor(g, &budget);
        cpu.adamw_step(
            &mut p_aw,
            &grad,
            &mut m1_aw,
            &mut m2_aw,
            step as u64,
            aw_cfg,
        )
        .unwrap();
    }
    assert_ne!(p.to_f32_vec().unwrap(), p_aw.to_f32_vec().unwrap());
}

#[test]
fn rmsprop_matches_pytorch_plain_momentum_and_centered() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let p0 = [1.2f32, -0.8, 0.4, -1.5];
    let grads = [[0.25f32, -0.4, 0.15, -0.35], [-0.15f32, 0.3, -0.25, 0.2]];

    // 1. Plain RMSprop with weight decay.
    {
        let cfg = RmspropConfig {
            lr: 0.01,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.02,
            momentum: 0.0,
            centered: false,
        };
        let mut p = tensor(&p0, &budget);
        let mut sq = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut exp_p: Vec<f64> = p0.iter().map(|&x| f64::from(x)).collect();
        let mut exp_sq = vec![0.0f64; p0.len()];

        for g in grads {
            let grad = tensor(&g, &budget);
            cpu.rmsprop_step(&mut p, &grad, &mut sq, None, None, cfg)
                .unwrap();
            for i in 0..p0.len() {
                let ge = f64::from(g[i]) + cfg.weight_decay * exp_p[i];
                exp_sq[i] = cfg.alpha * exp_sq[i] + (1.0 - cfg.alpha) * ge * ge;
                exp_p[i] -= cfg.lr * ge / (exp_sq[i].sqrt() + cfg.eps);
            }
        }
        assert_close(&p.to_f32_vec().unwrap(), &exp_p, 1e-6, "rmsprop plain p");
        assert_close(&sq.to_f32_vec().unwrap(), &exp_sq, 1e-6, "rmsprop plain sq");
    }

    // 2. Centered RMSprop with momentum and weight decay.
    {
        let cfg = RmspropConfig {
            lr: 0.01,
            alpha: 0.9,
            eps: 1e-6,
            weight_decay: 0.01,
            momentum: 0.8,
            centered: true,
        };
        let mut p = tensor(&p0, &budget);
        let mut sq = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut mb = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut ga = Tensor::zeros(&[p0.len()], ojas_core::DType::F32, &budget).unwrap();
        let mut exp_p: Vec<f64> = p0.iter().map(|&x| f64::from(x)).collect();
        let mut exp_sq = vec![0.0f64; p0.len()];
        let mut exp_mb = vec![0.0f64; p0.len()];
        let mut exp_ga = vec![0.0f64; p0.len()];

        for g in grads {
            let grad = tensor(&g, &budget);
            cpu.rmsprop_step(&mut p, &grad, &mut sq, Some(&mut mb), Some(&mut ga), cfg)
                .unwrap();
            for i in 0..p0.len() {
                let ge = f64::from(g[i]) + cfg.weight_decay * exp_p[i];
                exp_sq[i] = cfg.alpha * exp_sq[i] + (1.0 - cfg.alpha) * ge * ge;
                exp_ga[i] = cfg.alpha * exp_ga[i] + (1.0 - cfg.alpha) * ge;
                let var = (exp_sq[i] - exp_ga[i] * exp_ga[i]).max(0.0);
                let avg = var.sqrt() + cfg.eps;
                exp_mb[i] = cfg.momentum * exp_mb[i] + ge / avg;
                exp_p[i] -= cfg.lr * exp_mb[i];
            }
        }
        assert_close(&p.to_f32_vec().unwrap(), &exp_p, 1e-6, "rmsprop centered p");
        assert_close(
            &sq.to_f32_vec().unwrap(),
            &exp_sq,
            1e-6,
            "rmsprop centered sq",
        );
        assert_close(
            &mb.to_f32_vec().unwrap(),
            &exp_mb,
            1e-6,
            "rmsprop centered mb",
        );
        assert_close(
            &ga.to_f32_vec().unwrap(),
            &exp_ga,
            1e-6,
            "rmsprop centered ga",
        );
    }
}

#[test]
fn non_finite_inputs_refuse_and_leave_all_optimizer_state_untouched() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let p_init = [1.0f32, 2.0, 3.0, 4.0];
    let bad_g = [0.1f32, f32::NAN, 0.2, 0.3];

    // SGD refusal
    {
        let mut p = tensor(&p_init, &budget);
        let mut b = tensor(&[0.5, 0.5, 0.5, 0.5], &budget);
        let g = tensor(&bad_g, &budget);
        let cfg = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            first_step: false,
        };
        let err = cpu.sgd_step(&mut p, &g, Some(&mut b), cfg).unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { op: "sgd_step" }));
        assert_eq!(p.to_f32_vec().unwrap(), p_init);
        assert_eq!(b.to_f32_vec().unwrap(), vec![0.5; 4]);
    }

    // Adam refusal
    {
        let mut p = tensor(&p_init, &budget);
        let mut m1 = tensor(&[0.1, 0.2, 0.3, 0.4], &budget);
        let mut m2 = tensor(&[0.01, 0.02, 0.03, 0.04], &budget);
        let g = tensor(&bad_g, &budget);
        let err = cpu
            .adam_step(&mut p, &g, &mut m1, &mut m2, 0, AdamConfig::new(1e-3))
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { op: "adam_step" }));
        assert_eq!(p.to_f32_vec().unwrap(), p_init);
        assert_eq!(m1.to_f32_vec().unwrap(), vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(m2.to_f32_vec().unwrap(), vec![0.01, 0.02, 0.03, 0.04]);
    }

    // RMSprop refusal
    {
        let mut p = tensor(&p_init, &budget);
        let mut sq = tensor(&[0.1, 0.2, 0.3, 0.4], &budget);
        let mut mb = tensor(&[0.05, 0.05, 0.05, 0.05], &budget);
        let mut ga = tensor(&[0.02, 0.02, 0.02, 0.02], &budget);
        let g = tensor(&bad_g, &budget);
        let cfg = RmspropConfig {
            lr: 0.01,
            alpha: 0.99,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.9,
            centered: true,
        };
        let err = cpu
            .rmsprop_step(&mut p, &g, &mut sq, Some(&mut mb), Some(&mut ga), cfg)
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { op: "rmsprop_step" }));
        assert_eq!(p.to_f32_vec().unwrap(), p_init);
        assert_eq!(sq.to_f32_vec().unwrap(), vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(mb.to_f32_vec().unwrap(), vec![0.05; 4]);
        assert_eq!(ga.to_f32_vec().unwrap(), vec![0.02; 4]);
    }
}
