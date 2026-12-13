//! End-to-end `ojas-nn` training tests on `WgpuBackend` mirroring
//! `ojas-nn/examples/regression_mlp.rs` and `ojas-nn/examples/image_classifier.rs`.

use ojas_core::{AdamWConfig, BackendCore, Budget, Conv2dParams, Tensor};
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Dropout, Eval, Flatten, Gelu, GroupNorm, LayerNorm, Linear,
    LrSchedule, ParamStore, Relu, RmsNorm, Sequential, Silu, Trainer, TrainerConfig,
};
use ojas_wgpu::WgpuBackend;

fn wgpu_backend(bytes: u64) -> Option<WgpuBackend> {
    let budget = Budget::new(bytes);
    match WgpuBackend::open(budget) {
        Ok(b) => Some(b),
        Err(e) if std::env::var_os("OJAS_ALLOW_NO_GPU").is_some() => {
            eprintln!("skipping wgpu e2e test (OJAS_ALLOW_NO_GPU): {e}");
            None
        }
        Err(e) => panic!("WgpuBackend::open failed: {e}"),
    }
}

#[test]
fn regression_mlp_converges_on_wgpu() {
    let Some(backend) = wgpu_backend(64 * 1024 * 1024) else {
        return;
    };
    let budget = backend.budget().clone();
    const BATCH: usize = 32;
    const IN_DIM: usize = 6;
    const OUT_DIM: usize = 2;

    let mut store = ParamStore::new();
    let model = Sequential::<WgpuBackend>::new()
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

    let mut eval = Eval::new(WgpuBackend::with_context(
        trainer.backend().context().clone(),
        budget.clone(),
    ));
    let preds = model.forward_eval(&mut eval, x).unwrap();
    assert_eq!(preds.shape(), &[BATCH, OUT_DIM]);
    assert!(
        last_loss < first_loss * 0.35,
        "expected MSE loss to drop significantly on WgpuBackend: start={first_loss:.4}, end={last_loss:.4}"
    );
}

#[test]
fn image_classifier_converges_on_wgpu() {
    let Some(backend) = wgpu_backend(128 * 1024 * 1024) else {
        return;
    };
    let b = backend.budget().clone();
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
    let model = Sequential::<WgpuBackend>::new()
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

    let mut eval = Eval::new(WgpuBackend::with_context(
        trainer.backend().context().clone(),
        b.clone(),
    ));
    let logits = model.forward_eval(&mut eval, images).unwrap();
    assert_eq!(logits.shape(), &[BATCH, NUM_CLASSES]);
    assert!(
        last_loss < first_loss * 0.5,
        "expected CE loss to drop significantly on WgpuBackend: start={first_loss:.4}, end={last_loss:.4}"
    );
}
