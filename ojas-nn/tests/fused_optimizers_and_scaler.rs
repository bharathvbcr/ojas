//! Tests for ojas-nn Adam, RMSprop, Adagrad, GradScaler, and Trainer F16/FP8 autocast integration.

use ojas_core::{
    AdagradConfig, AdamConfig, Autocast, AutocastMode, BackendCore, Budget, RMSpropConfig, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    Adagrad, Adam, AnyModule, GradScaler, GradScalerConfig, Linear, Optimizer, ParamStore, RMSprop,
    Trainer, TrainerConfig,
};

#[test]
fn adam_rmsprop_and_adagrad_converge_on_linear_regression() {
    let budget = Budget::new(1 << 24);
    let backend = CpuBackend::new(budget.clone());
    let x = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5], &[4, 2], &budget).unwrap();
    let y = Tensor::from_f32(&[2.0, -1.0, 1.0, -2.5], &[4, 1], &budget).unwrap();

    // Adam
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 42, &budget, &mut store).unwrap();
        let opt = Adam::new(&backend, store.trainable(), AdamConfig::new(0.1), &budget).unwrap();
        let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(0.1)).unwrap();
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for i in 0..30 {
            let r = trainer
                .step(&[(&x, &y)], |tape, (bx, by)| {
                    let vx = tape.frozen_leaf((*bx).clone())?;
                    let vy = tape.frozen_leaf((*by).clone())?;
                    let pred = linear.forward_tape(tape, vx)?;
                    tape.mse_loss(pred, vy)
                })
                .unwrap();
            if i == 0 {
                first_loss = r.loss;
            }
            last_loss = r.loss;
        }
        assert!(
            last_loss < first_loss * 0.1,
            "Adam did not converge: {first_loss} -> {last_loss}"
        );
    }

    // RMSprop (centered + momentum)
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 42, &budget, &mut store).unwrap();
        let cfg = RMSpropConfig {
            lr: 0.05,
            alpha: 0.9,
            eps: 1e-8,
            weight_decay: 0.0,
            momentum: 0.5,
            centered: true,
        };
        let opt = RMSprop::new(&backend, store.trainable(), cfg, &budget).unwrap();
        let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(0.05)).unwrap();
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for i in 0..30 {
            let r = trainer
                .step(&[(&x, &y)], |tape, (bx, by)| {
                    let vx = tape.frozen_leaf((*bx).clone())?;
                    let vy = tape.frozen_leaf((*by).clone())?;
                    let pred = linear.forward_tape(tape, vx)?;
                    tape.mse_loss(pred, vy)
                })
                .unwrap();
            if i == 0 {
                first_loss = r.loss;
            }
            last_loss = r.loss;
        }
        assert!(
            last_loss < first_loss * 0.1,
            "RMSprop did not converge: {first_loss} -> {last_loss}"
        );
    }

    // Adagrad
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 42, &budget, &mut store).unwrap();
        let cfg = AdagradConfig {
            lr: 0.5,
            lr_decay: 0.01,
            weight_decay: 0.0,
            eps: 1e-8,
        };
        let opt = Adagrad::new(&backend, store.trainable(), cfg, &budget).unwrap();
        let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(0.5)).unwrap();
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for i in 0..30 {
            let r = trainer
                .step(&[(&x, &y)], |tape, (bx, by)| {
                    let vx = tape.frozen_leaf((*bx).clone())?;
                    let vy = tape.frozen_leaf((*by).clone())?;
                    let pred = linear.forward_tape(tape, vx)?;
                    tape.mse_loss(pred, vy)
                })
                .unwrap();
            if i == 0 {
                first_loss = r.loss;
            }
            last_loss = r.loss;
        }
        assert!(
            last_loss < first_loss * 0.2,
            "Adagrad did not converge: {first_loss} -> {last_loss}"
        );
    }
}

#[test]
fn grad_scaler_grows_backs_off_and_skips_overflow_steps() {
    let budget = Budget::new(1 << 22);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let _linear = Linear::new("lin", 2, 1, false, 7, &budget, &mut store).unwrap();
    let params = store.trainable();
    let mut opt = Adam::new(&backend, params.clone(), AdamConfig::new(0.1), &budget).unwrap();

    let mut scaler = GradScaler::new(GradScalerConfig {
        init_scale: 128.0,
        growth_factor: 2.0,
        backoff_factor: 0.5,
        growth_interval: 2,
        min_scale: 1.0,
        max_scale: 1024.0,
    })
    .unwrap();

    // Two finite steps trigger scale growth: 128 -> 256.
    for _ in 0..2 {
        let mut grads = vec![Some(
            Tensor::from_f32(&[12.8, -25.6], &[1, 2], &budget).unwrap(),
        )];
        assert!(scaler
            .step_optimizer(&backend, &mut opt, &mut grads)
            .unwrap());
    }
    assert_eq!(opt.step_count(), 2);
    assert_eq!(scaler.scale(), 256.0);

    // An Inf gradient skips the optimizer step and backs off: 256 -> 128.
    let w_before = params[0].with_tensor(|t| t.to_f32_vec()).unwrap();
    let mut bad_grads = vec![Some(
        Tensor::from_f32(&[f32::INFINITY, 1.0], &[1, 2], &budget).unwrap(),
    )];
    assert!(!scaler
        .step_optimizer(&backend, &mut opt, &mut bad_grads)
        .unwrap());
    assert_eq!(opt.step_count(), 2);
    assert_eq!(scaler.scale(), 128.0);
    assert_eq!(scaler.skipped_steps(), 1);
    let w_after = params[0].with_tensor(|t| t.to_f32_vec()).unwrap();
    assert_eq!(w_before, w_after, "skipped step must not mutate weights");
}

#[test]
fn trainer_runs_with_f16_and_fp8_autocast_and_grad_scaler() {
    let budget = Budget::new(1 << 24);
    let cpu = CpuBackend::new(budget.clone());
    let x = Tensor::from_f32(&[1.0, 0.5, -0.5, 1.0], &[2, 2], &budget).unwrap();
    let y = Tensor::from_f32(&[1.5, 0.5], &[2, 1], &budget).unwrap();

    for mode in [AutocastMode::F16, AutocastMode::Fp8] {
        let backend = Autocast::new(cpu.clone());
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 11, &budget, &mut store).unwrap();
        let opt = Adam::new(&backend, store.trainable(), AdamConfig::new(0.05), &budget).unwrap();
        let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(0.05))
            .unwrap()
            .with_autocast(mode)
            .with_grad_scaler(GradScalerConfig {
                init_scale: 64.0,
                growth_interval: 3,
                ..GradScalerConfig::default()
            })
            .unwrap();

        let mut losses = Vec::new();
        for _ in 0..5 {
            let r = trainer
                .step(&[(&x, &y)], |tape, (bx, by)| {
                    assert_eq!(tape.backend().autocast_mode()?, mode);
                    let vx = tape.frozen_leaf((*bx).clone())?;
                    let vy = tape.frozen_leaf((*by).clone())?;
                    let pred = linear.forward_tape(tape, vx)?;
                    tape.mse_loss(pred, vy)
                })
                .unwrap();
            assert!(!trainer.last_step_skipped());
            losses.push(r.loss);
        }
        assert!(losses.last().unwrap() < losses.first().unwrap());
        assert_eq!(trainer.grad_scaler().unwrap().scale(), 128.0);
    }
}
