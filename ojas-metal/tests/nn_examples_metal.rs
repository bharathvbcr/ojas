//! End-to-end `ojas-nn` examples and newly-implemented native Metal ops:
//! - `group_norm_backward` parity against `CpuBackend`
//! - 20 shared math, dropout, and regression loss ops parity against `CpuBackend`
//! - `regression_mlp` (Linear + ReLU + Dropout + MSE) training and eval on `MetalBackend`
//! - `image_classifier` (Conv2d + ReLU + MaxPool2d + Linear + CrossEntropy) on `MetalBackend`

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, Budget, Conv2dParams, Tensor,
};
use ojas_metal::MetalBackend;
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Dropout, Eval, Flatten, Gelu, GroupNorm, LayerNorm, Linear,
    LrSchedule, ParamStore, Relu, RmsNorm, Sequential, Silu, Trainer, TrainerConfig,
};

#[test]
fn group_norm_backward_matches_cpu() {
    let m = metal();
    let c = cpu();
    for &(n, ch, h, w, groups) in &[
        (2usize, 6usize, 5usize, 7usize, 3usize),
        (1, 8, 3, 3, 1),
        (1, 8, 3, 3, 8),
    ] {
        let x = rand(&[n, ch, h, w], 11, 2.0);
        let weight = rand(&[ch], 13, 1.5);
        let bias = rand(&[ch], 17, 1.0);
        let gy = rand(&[n, ch, h, w], 19, 1.0);
        let eps = 1e-5;

        let want = ok(
            "cpu gn_bwd",
            c.group_norm_backward(&x, &weight, &bias, &gy, groups, eps),
        );
        let got = ok(
            "metal gn_bwd",
            m.group_norm_backward(
                &up(&m, &x),
                &up(&m, &weight),
                &up(&m, &bias),
                &up(&m, &gy),
                groups,
                eps,
            ),
        );
        ok("sync", m.sync());
        same_tensor("gn dx", &got.input, &want.input, 2e-4, 2e-4);
        same_tensor("gn dw", &got.weight, &want.weight, 2e-4, 2e-4);
        same_tensor("gn db", &got.bias, &want.bias, 2e-4, 2e-4);
    }
}

#[test]
fn math_dropout_and_regression_loss_ops_match_cpu() {
    let m = metal();
    let c = cpu();
    let a = host(&[0.5, 1.2, 2.3, 0.8, 1.7, 3.1, 0.4, 2.0], &[2, 4]);
    let b = host(&[1.1, 0.7, 1.5, 2.2, 0.9, 1.3, 2.5, 0.6], &[2, 4]);
    let gy = host(&[0.3, -0.4, 0.8, 0.2, -0.5, 0.6, 0.1, -0.7], &[2, 4]);
    let (da, db, dgy) = (up(&m, &a), up(&m, &b), up(&m, &gy));

    same_tensor(
        "sub_fwd",
        &ok("sub_fwd", m.sub_forward(&da, &db)),
        &ok("cpu", c.sub_forward(&a, &b)),
        1e-6,
        1e-6,
    );
    let (ga, gb) = ok("sub_bwd", m.sub_backward(&da, &db, &dgy));
    let (wga, wgb) = ok("cpu", c.sub_backward(&a, &b, &gy));
    same_tensor("sub_bwd_a", &ga, &wga, 1e-6, 1e-6);
    same_tensor("sub_bwd_b", &gb, &wgb, 1e-6, 1e-6);

    same_tensor(
        "div_fwd",
        &ok("div_fwd", m.div_forward(&da, &db)),
        &ok("cpu", c.div_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    let (ga, gb) = ok("div_bwd", m.div_backward(&da, &db, &dgy));
    let (wga, wgb) = ok("cpu", c.div_backward(&a, &b, &gy));
    same_tensor("div_bwd_a", &ga, &wga, 1e-5, 1e-5);
    same_tensor("div_bwd_b", &gb, &wgb, 1e-5, 1e-5);

    same_tensor(
        "pow_fwd",
        &ok("pow_fwd", m.pow_forward(&da, 2.5)),
        &ok("cpu", c.pow_forward(&a, 2.5)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "pow_bwd",
        &ok("pow_bwd", m.pow_backward(&da, &dgy, 2.5)),
        &ok("cpu", c.pow_backward(&a, &gy, 2.5)),
        1e-5,
        1e-5,
    );

    let sq = ok("sqrt_fwd", m.sqrt_forward(&da));
    let wsq = ok("cpu", c.sqrt_forward(&a));
    same_tensor("sqrt_fwd", &sq, &wsq, 1e-5, 1e-5);
    same_tensor(
        "sqrt_bwd",
        &ok("sqrt_bwd", m.sqrt_backward(&sq, &dgy)),
        &ok("cpu", c.sqrt_backward(&wsq, &gy)),
        1e-5,
        1e-5,
    );

    let ex = ok("exp_fwd", m.exp_forward(&da));
    let wex = ok("cpu", c.exp_forward(&a));
    same_tensor("exp_fwd", &ex, &wex, 1e-5, 1e-5);
    same_tensor(
        "exp_bwd",
        &ok("exp_bwd", m.exp_backward(&ex, &dgy)),
        &ok("cpu", c.exp_backward(&wex, &gy)),
        1e-5,
        1e-5,
    );

    same_tensor(
        "log_fwd",
        &ok("log_fwd", m.log_forward(&da)),
        &ok("cpu", c.log_forward(&a)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "log_bwd",
        &ok("log_bwd", m.log_backward(&da, &dgy)),
        &ok("cpu", c.log_backward(&a, &gy)),
        1e-5,
        1e-5,
    );

    let (dy, dmask) = ok("drop_fwd", m.dropout_forward(&da, 0.3, 42, 7));
    let (wy, wmask) = ok("cpu", c.dropout_forward(&a, 0.3, 42, 7));
    same_tensor("drop_fwd", &dy, &wy, 1e-6, 1e-6);
    same_tensor("drop_mask", &dmask, &wmask, 1e-6, 1e-6);
    same_tensor(
        "drop_bwd",
        &ok("drop_bwd", m.dropout_backward(&dmask, &dgy)),
        &ok("cpu", c.dropout_backward(&wmask, &gy)),
        1e-6,
        1e-6,
    );

    same_tensor(
        "mse_fwd",
        &ok("mse_fwd", m.mse_loss_forward(&da, &db)),
        &ok("cpu", c.mse_loss_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "mse_bwd",
        &ok("mse_bwd", m.mse_loss_backward(&da, &db)),
        &ok("cpu", c.mse_loss_backward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "l1_fwd",
        &ok("l1_fwd", m.l1_loss_forward(&da, &db)),
        &ok("cpu", c.l1_loss_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "l1_bwd",
        &ok("l1_bwd", m.l1_loss_backward(&da, &db)),
        &ok("cpu", c.l1_loss_backward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "huber_fwd",
        &ok("huber_fwd", m.huber_loss_forward(&da, &db, 0.5)),
        &ok("cpu", c.huber_loss_forward(&a, &b, 0.5)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "huber_bwd",
        &ok("huber_bwd", m.huber_loss_backward(&da, &db, 0.5)),
        &ok("cpu", c.huber_loss_backward(&a, &b, 0.5)),
        1e-5,
        1e-5,
    );
    ok("sync", m.sync());
}

#[test]
fn regression_mlp_converges_on_metal() {
    let budget = Budget::new(256 << 20);
    let backend = MetalBackend::new(budget.clone()).expect("open MetalBackend");
    const BATCH: usize = 32;
    const IN_DIM: usize = 6;
    const OUT_DIM: usize = 2;

    let mut store = ParamStore::new();
    let model = Sequential::<MetalBackend>::new()
        .push(Linear::new("fc1", IN_DIM, 32, true, 10, &budget, &mut store).unwrap())
        .push(LayerNorm::new("ln1", 32, 1e-5, &budget, &mut store).unwrap())
        .push(Gelu)
        .push(Dropout::new(0.1, 77, 0).unwrap())
        .push(Linear::new("fc2", 32, 16, true, 11, &budget, &mut store).unwrap())
        .push(RmsNorm::new("rms2", 16, 1e-5, &budget, &mut store).unwrap())
        .push(Silu)
        .push(Linear::new("out", 16, OUT_DIM, true, 12, &budget, &mut store).unwrap());
    store.to_device(&backend).unwrap();

    let x_host = Tensor::randn_seeded(&[BATCH, IN_DIM], 123, 0, &budget).unwrap();
    let x_vals = x_host.to_f32_vec().unwrap();
    let mut y_vals = Vec::with_capacity(BATCH * OUT_DIM);
    for row in x_vals.as_chunks::<IN_DIM>().0 {
        y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
        y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
    }
    let y_host = Tensor::from_f32(&y_vals, &[BATCH, OUT_DIM], &budget).unwrap();
    let x = backend.upload(&x_host).unwrap();
    let y = backend.upload(&y_host).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 1e-4),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::LinearWarmupCosine {
            base_lr: 5e-2,
            min_lr: 5e-3,
            warmup_steps: 5,
            total_steps: 50,
        },
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
    for step in 0..50 {
        let report = trainer
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let x_var = tape.frozen_leaf((*bx).clone())?;
                let y_var = tape.frozen_leaf((*by).clone())?;
                let pred = model.forward_tape(tape, x_var)?;
                tape.mse_loss(pred, y_var)
            })
            .unwrap();
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss * 0.35,
        "expected MSE loss to drop significantly on MetalBackend: start={first_loss:.4}, end={last_loss:.4}"
    );

    // Also exercise L1Loss and HuberLoss forward/backward through autograd.
    let _ = trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let x_var = tape.frozen_leaf((*bx).clone())?;
            let y_var = tape.frozen_leaf((*by).clone())?;
            let pred = model.forward_tape(tape, x_var)?;
            tape.l1_loss(pred, y_var)
        })
        .unwrap();
    let _ = trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let x_var = tape.frozen_leaf((*bx).clone())?;
            let y_var = tape.frozen_leaf((*by).clone())?;
            let pred = model.forward_tape(tape, x_var)?;
            tape.huber_loss(pred, y_var, 0.5)
        })
        .unwrap();

    let eval_backend = MetalBackend::new(budget).expect("eval MetalBackend");
    let mut eval = Eval::new(eval_backend);
    let preds = model.forward_eval(&mut eval, x).unwrap();
    assert_eq!(preds.shape(), &[BATCH, OUT_DIM]);
}

#[test]
fn image_classifier_converges_on_metal() {
    let b = Budget::new(256 << 20);
    let backend = MetalBackend::new(b.clone()).expect("open MetalBackend");
    const NUM_CLASSES: usize = 300;
    const BATCH: usize = 8;

    let mut s = ParamStore::new();
    let cp = Conv2dParams {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let c1 = Conv2d::new("conv1", 3, 8, [3, 3], cp, true, 1, &b, &mut s).unwrap();
    let bn1 = BatchNorm2d::new("bn1", 8, 0.1, 1e-5, &b, &mut s).unwrap();
    let c2 = Conv2d::new("conv2", 8, 16, [3, 3], cp, true, 2, &b, &mut s).unwrap();
    let gn2 = GroupNorm::new("gn2", 4, 16, 1e-5, &b, &mut s).unwrap();
    let fc1 = Linear::new("fc1", 16 * 2 * 2, 64, true, 3, &b, &mut s).unwrap();
    let head = Linear::new("head", 64, NUM_CLASSES, true, 4, &b, &mut s).unwrap();
    let model = Sequential::<MetalBackend>::new()
        .push(c1)
        .push(bn1)
        .push(Relu)
        .push(c2)
        .push(gn2)
        .push(Relu)
        .push(Flatten { start_dim: 1 })
        .push(fc1)
        .push(Relu)
        .push(head);
    s.to_device(&backend).unwrap();

    let images_host = Tensor::randn_seeded(&[BATCH, 3, 8, 8], 42, 0, &b).unwrap();
    let targets_host =
        Tensor::from_u32(&[0, 37, 99, 145, 201, 256, 277, 299], &[BATCH], &b).unwrap();
    let images = backend.upload(&images_host).unwrap();
    let targets = backend.upload(&targets_host).unwrap();

    let opt = AdamW::new(&backend, s.trainable(), AdamWConfig::nanolab(5e-2, 0.0), &b).unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::Constant(5e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
    for step in 0..20 {
        let report = trainer
            .step(&[(&images, &targets)], |tape, (x, y)| {
                let x_var = tape.frozen_leaf((*x).clone())?;
                let logits = model.forward_tape(tape, x_var)?;
                tape.cross_entropy(logits, (*y).clone(), None)
            })
            .unwrap();
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }

    let eval_backend = MetalBackend::new(b).expect("eval MetalBackend");
    let mut eval = Eval::new(eval_backend);
    let logits = model.forward_eval(&mut eval, images).unwrap();
    assert_eq!(logits.shape(), &[BATCH, NUM_CLASSES]);
    assert!(
        last_loss < first_loss * 0.5,
        "expected CE loss to drop significantly on MetalBackend: start={first_loss:.4}, end={last_loss:.4}"
    );
}
