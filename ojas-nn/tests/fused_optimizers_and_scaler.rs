//! Tests for ojas-nn Adam, RMSprop, Adagrad, GradScaler, and Trainer F16/FP8 autocast integration.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ojas_autograd::Tape;
use ojas_core::{
    AdagradConfig, AdamConfig, AdamWConfig, Autocast, AutocastMode, BackendCore, Budget, DType,
    MuonNs5Config, OjasError, RMSpropConfig, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    Adagrad, Adam, AdamW, AnyModule, GradScaler, GradScalerConfig, Linear, MultiOptimizer, Muon,
    Optimizer, ParamStore, RMSprop, Sgd, SgdConfig, Trainer, TrainerConfig, GRAD_ABS_LIMIT,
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

fn param_bits(param: &ojas_nn::Parameter) -> Vec<u32> {
    param
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn assert_staged_tape_lifecycle<O: Optimizer<CpuBackend>>(
    name: &str,
    backend: &CpuBackend,
    linear: &Linear,
    opt: &mut O,
    budget: &Budget,
) {
    let x = Tensor::from_f32(&[1.0, -0.5, 0.25, 1.5], &[2, 2], budget).unwrap();
    let y = Tensor::from_f32(&[0.5, -1.0], &[2, 1], budget).unwrap();

    // 1. Successful step commits staged closures on the tape.
    let committed = Arc::new(AtomicBool::new(false));
    let committed_flag = Arc::clone(&committed);
    let mut tape = Tape::new(backend.clone());
    let vx = tape.frozen_leaf(x.clone()).unwrap();
    let vy = tape.frozen_leaf(y.clone()).unwrap();
    let pred = linear.forward_tape(&mut tape, vx).unwrap();
    let loss = tape.mse_loss(pred, vy).unwrap();
    tape.stage_commit(move || committed_flag.store(true, Ordering::SeqCst));
    tape.backward(loss).unwrap();

    opt.step(&mut tape).unwrap();
    assert!(
        committed.load(Ordering::SeqCst),
        "{name}: expected staged commit to run on successful step"
    );
    assert_eq!(opt.step_count(), 1);

    // 2. Failed step (gradient exceeding GRAD_ABS_LIMIT) discards staged closures and leaves
    //    weights and step counter untouched.
    let weights_before: Vec<Vec<u32>> = opt.params().iter().map(param_bits).collect();
    let discarded = Arc::new(AtomicBool::new(false));
    let discarded_flag = Arc::clone(&discarded);
    let huge_y = Tensor::from_f32(&[1e22, -1e22], &[2, 1], budget).unwrap();
    let vx = tape.frozen_leaf(x).unwrap();
    let vy = tape.frozen_leaf(huge_y).unwrap();
    let pred = linear.forward_tape(&mut tape, vx).unwrap();
    let scaled = tape.scale(pred, 1e20).unwrap();
    let loss = tape.l1_loss(scaled, vy).unwrap();
    tape.stage_commit(move || discarded_flag.store(true, Ordering::SeqCst));
    tape.backward(loss).unwrap();

    let err = opt.step(&mut tape).unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { .. }),
        "{name}: expected NonFinite on huge gradient, got {err:?}"
    );
    assert!(
        !discarded.load(Ordering::SeqCst),
        "{name}: staged commit must not run on failed step"
    );
    // Explicitly calling commit_staged afterward must still be a no-op because step discarded it.
    tape.commit_staged();
    assert!(
        !discarded.load(Ordering::SeqCst),
        "{name}: failed step must discard staged commits from the tape"
    );
    assert_eq!(opt.step_count(), 1);
    let weights_after: Vec<Vec<u32>> = opt.params().iter().map(param_bits).collect();
    assert_eq!(weights_before, weights_after);
}

#[test]
fn adam_rmsprop_and_adagrad_commit_and_discard_staged_tape_commits() {
    let budget = Budget::new(1 << 23);
    let backend = CpuBackend::new(budget.clone());

    // Adam
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 101, &budget, &mut store).unwrap();
        let mut opt =
            Adam::new(&backend, store.trainable(), AdamConfig::new(0.05), &budget).unwrap();
        assert_staged_tape_lifecycle("Adam", &backend, &linear, &mut opt, &budget);
    }

    // RMSprop
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 102, &budget, &mut store).unwrap();
        let mut opt = RMSprop::new(
            &backend,
            store.trainable(),
            RMSpropConfig::new(0.05),
            &budget,
        )
        .unwrap();
        assert_staged_tape_lifecycle("RMSprop", &backend, &linear, &mut opt, &budget);
    }

    // Adagrad
    {
        let mut store = ParamStore::new();
        let linear = Linear::new("lin", 2, 1, true, 103, &budget, &mut store).unwrap();
        let mut opt = Adagrad::new(
            &backend,
            store.trainable(),
            AdagradConfig::new(0.05),
            &budget,
        )
        .unwrap();
        assert_staged_tape_lifecycle("Adagrad", &backend, &linear, &mut opt, &budget);
    }
}

#[test]
fn adam_rmsprop_and_adagrad_reject_non_finite_and_oversized_gradients() {
    let budget = Budget::new(1 << 22);
    let backend = CpuBackend::new(budget.clone());

    let mut store = ParamStore::new();
    let _l1 = Linear::new("a", 2, 1, false, 1, &budget, &mut store).unwrap();
    let _l2 = Linear::new("r", 2, 1, false, 2, &budget, &mut store).unwrap();
    let _l3 = Linear::new("g", 2, 1, false, 3, &budget, &mut store).unwrap();
    let params = store.trainable();

    let mut optimizers: Vec<(&str, Box<dyn Optimizer<CpuBackend>>)> = vec![
        (
            "Adam",
            Box::new(
                Adam::new(
                    &backend,
                    vec![params[0].clone()],
                    AdamConfig::new(0.05),
                    &budget,
                )
                .unwrap(),
            ),
        ),
        (
            "RMSprop",
            Box::new(
                RMSprop::new(
                    &backend,
                    vec![params[1].clone()],
                    RMSpropConfig::new(0.05),
                    &budget,
                )
                .unwrap(),
            ),
        ),
        (
            "Adagrad",
            Box::new(
                Adagrad::new(
                    &backend,
                    vec![params[2].clone()],
                    AdagradConfig::new(0.05),
                    &budget,
                )
                .unwrap(),
            ),
        ),
    ];

    for (name, opt) in &mut optimizers {
        let before = param_bits(&opt.params()[0]);
        for poison in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            GRAD_ABS_LIMIT * 2.0,
        ] {
            let grads = vec![Some(
                Tensor::from_f32(&[poison, 0.5], &[1, 2], &budget).unwrap(),
            )];
            let err = opt.validate_step(&backend, &grads).unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { .. }),
                "{name}: validate_step expected NonFinite for {poison}, got {err:?}"
            );
            let err = opt.step_with_grads(&backend, &grads).unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { .. }),
                "{name}: step_with_grads expected NonFinite for {poison}, got {err:?}"
            );
            assert_eq!(opt.step_count(), 0);
            assert_eq!(param_bits(&opt.params()[0]), before);
        }
    }
}

#[test]
fn multi_optimizer_pass1_rollback_across_all_six_built_in_optimizers() {
    let budget = Budget::new(1 << 23);
    let backend = CpuBackend::new(budget.clone());

    let mut store = ParamStore::new();
    let _m_lin = Linear::new("muon", 2, 2, false, 10, &budget, &mut store).unwrap();
    let _aw_lin = Linear::new("adamw", 2, 2, false, 11, &budget, &mut store).unwrap();
    let _s_lin = Linear::new("sgd", 2, 2, false, 12, &budget, &mut store).unwrap();
    let _a_lin = Linear::new("adam", 2, 2, false, 13, &budget, &mut store).unwrap();
    let _r_lin = Linear::new("rmsprop", 2, 2, false, 14, &budget, &mut store).unwrap();
    let _g_lin = Linear::new("adagrad", 2, 2, false, 15, &budget, &mut store).unwrap();
    let params = store.trainable();
    assert_eq!(params.len(), 6);

    let children: Vec<Box<dyn Optimizer<CpuBackend>>> = vec![
        Box::new(
            Muon::new(
                &backend,
                vec![params[0].clone()],
                MuonNs5Config::nanolab_default(),
                &budget,
            )
            .unwrap(),
        ),
        Box::new(
            AdamW::new(
                &backend,
                vec![params[1].clone()],
                AdamWConfig::nanolab(0.05, 0.0),
                &budget,
            )
            .unwrap(),
        ),
        Box::new(
            Sgd::new(
                &backend,
                vec![params[2].clone()],
                SgdConfig::new(0.05),
                &budget,
            )
            .unwrap(),
        ),
        Box::new(
            Adam::new(
                &backend,
                vec![params[3].clone()],
                AdamConfig::new(0.05),
                &budget,
            )
            .unwrap(),
        ),
        Box::new(
            RMSprop::new(
                &backend,
                vec![params[4].clone()],
                RMSpropConfig::new(0.05),
                &budget,
            )
            .unwrap(),
        ),
        Box::new(
            Adagrad::new(
                &backend,
                vec![params[5].clone()],
                AdagradConfig::new(0.05),
                &budget,
            )
            .unwrap(),
        ),
    ];
    let mut multi = MultiOptimizer::new(children).unwrap();

    // A valid step updates all 6 child optimizers.
    let good_grads: Vec<Option<Tensor>> = params
        .iter()
        .map(|p| Some(Tensor::ones(&p.shape(), DType::F32, &budget).unwrap()))
        .collect();
    multi.step_with_grads(&backend, &good_grads).unwrap();
    assert_eq!(multi.step_count(), 1);
    for child in multi.optimizers() {
        assert_eq!(child.step_count(), 1);
    }

    // Snapshot all parameters bit-for-bit.
    let snapshot: Vec<Vec<u32>> = params.iter().map(param_bits).collect();

    // Poison each of Adam (idx 3), RMSprop (idx 4), and Adagrad (idx 5) with NaN, Inf, and
    // oversized gradients; Pass 1 must fail before any earlier child mutates state.
    for poison_idx in [3usize, 4, 5] {
        for poison in [f32::NAN, f32::INFINITY, GRAD_ABS_LIMIT * 2.0] {
            let mut grads: Vec<Option<Tensor>> = params
                .iter()
                .map(|p| Some(Tensor::ones(&p.shape(), DType::F32, &budget).unwrap()))
                .collect();
            grads[poison_idx] =
                Some(Tensor::from_f32(&[poison, 1.0, 1.0, 1.0], &[2, 2], &budget).unwrap());

            let err = multi.step_with_grads(&backend, &grads).unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { .. }),
                "idx={poison_idx} poison={poison}: expected NonFinite, got {err:?}"
            );
            assert_eq!(multi.step_count(), 1);
            for child in multi.optimizers() {
                assert_eq!(child.step_count(), 1);
            }
            for (p, expected) in params.iter().zip(&snapshot) {
                assert_eq!(&param_bits(p), expected);
            }
        }

        // Shape mismatch on Adam/RMSprop/Adagrad must also be caught in Pass 1 before any mutation.
        let mut bad_shape_grads: Vec<Option<Tensor>> = params
            .iter()
            .map(|p| Some(Tensor::ones(&p.shape(), DType::F32, &budget).unwrap()))
            .collect();
        bad_shape_grads[poison_idx] = Some(Tensor::ones(&[4], DType::F32, &budget).unwrap());
        let err = multi
            .step_with_checked_grads(&backend, &bad_shape_grads, 1.0)
            .unwrap_err();
        assert!(
            matches!(err, OjasError::Shape { .. }),
            "idx={poison_idx}: expected Shape error in Pass 1, got {err:?}"
        );
        assert_eq!(multi.step_count(), 1);
        for (p, expected) in params.iter().zip(&snapshot) {
            assert_eq!(&param_bits(p), expected);
        }
    }
}

fn assert_checkpoint_roundtrip<O, F>(
    tag: &str,
    expected_count_label: &str,
    backend: &CpuBackend,
    budget: &Budget,
    make_opt: F,
) where
    O: Optimizer<CpuBackend>,
    F: Fn(&CpuBackend, Vec<ojas_nn::Parameter>, &Budget) -> O,
{
    let mut store_orig = ParamStore::new();
    let _l_orig = Linear::new("w", 2, 2, false, 77, budget, &mut store_orig).unwrap();
    let params_orig = store_orig.trainable();
    let mut opt_orig = make_opt(backend, params_orig.clone(), budget);

    let g1 = vec![Some(
        Tensor::from_f32(&[0.5, -0.25, 1.0, 0.75], &[2, 2], budget).unwrap(),
    )];
    let g2 = vec![Some(
        Tensor::from_f32(&[-0.2, 0.4, -0.6, 0.8], &[2, 2], budget).unwrap(),
    )];
    opt_orig.step_with_grads(backend, &g1).unwrap();
    opt_orig.step_with_grads(backend, &g2).unwrap();
    assert_eq!(opt_orig.step_count(), 2);

    let path = std::env::temp_dir().join(format!(
        "ojas_nn_optim_roundtrip_{tag}_{}.safetensors",
        std::process::id()
    ));
    opt_orig.save_state(backend, &path).unwrap();

    // Reload into a fresh optimizer with matching parameter values and verify identical next step.
    let mut store_reload = ParamStore::new();
    let _l_reload = Linear::new("w", 2, 2, false, 77, budget, &mut store_reload).unwrap();
    let params_reload = store_reload.trainable();
    // Sync parameter values to match post-step-2 weights with an independent allocation.
    let w2 = params_orig[0].tensor();
    let w2_copy = Tensor::from_f32(&w2.to_f32_vec().unwrap(), w2.shape(), budget).unwrap();
    drop(w2);
    params_reload[0].with_tensor_mut(|pt| *pt = w2_copy);

    let mut opt_reload = make_opt(backend, params_reload.clone(), budget);
    opt_reload.load_state(backend, &path, budget).unwrap();
    assert_eq!(opt_reload.step_count(), 2);

    let g3 = vec![Some(
        Tensor::from_f32(&[0.1, -0.3, 0.2, -0.5], &[2, 2], budget).unwrap(),
    )];
    opt_orig.step_with_grads(backend, &g3).unwrap();
    opt_reload.step_with_grads(backend, &g3).unwrap();
    assert_eq!(param_bits(&params_orig[0]), param_bits(&params_reload[0]));
    assert_eq!(opt_reload.step_count(), 3);

    // Count mismatch error must preserve the exact per-optimizer label.
    let mut store_two = ParamStore::new();
    let _l_a = Linear::new("w", 2, 2, false, 77, budget, &mut store_two).unwrap();
    let _l_b = Linear::new("w2", 2, 2, false, 78, budget, &mut store_two).unwrap();
    let mut opt_two = make_opt(backend, store_two.trainable(), budget);
    let err = opt_two.load_state(backend, &path, budget).unwrap_err();
    match err {
        OjasError::Shape { detail, .. } => {
            assert!(
                detail.contains(expected_count_label),
                "{tag}: expected count label '{expected_count_label}' in '{detail}'"
            );
        }
        other => panic!("{tag}: expected Shape error on count mismatch, got {other:?}"),
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn fixed_slot_optimizer_checkpoint_roundtrips() {
    let budget = Budget::new(1 << 23);
    let backend = CpuBackend::new(budget.clone());

    assert_checkpoint_roundtrip("adamw", "moment tensors", &backend, &budget, |b, p, bdg| {
        AdamW::new(b, p, AdamWConfig::nanolab(0.05, 0.01), bdg).unwrap()
    });
    assert_checkpoint_roundtrip("adam", "moment tensors", &backend, &budget, |b, p, bdg| {
        Adam::new(b, p, AdamConfig::new(0.05), bdg).unwrap()
    });
    assert_checkpoint_roundtrip(
        "muon",
        "momentum tensors",
        &backend,
        &budget,
        |b, p, bdg| Muon::new(b, p, MuonNs5Config::nanolab_default(), bdg).unwrap(),
    );
    assert_checkpoint_roundtrip(
        "adagrad",
        "state tensors",
        &backend,
        &budget,
        |b, p, bdg| Adagrad::new(b, p, AdagradConfig::new(0.05), bdg).unwrap(),
    );
}
