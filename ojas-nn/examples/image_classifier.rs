//! Multi-layer CNN image classifier with >256 classes (300 classes) trained on
//! `CpuBackend` using `ojas-nn` modules, `AdamW`, and `Trainer`.

use ojas_core::{AdamWConfig, BackendCore, Budget, Conv2dParams, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Flatten, GroupNorm, Linear, LrSchedule, ParamStore, Relu,
    Sequential, Trainer, TrainerConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const NUM_CLASSES: usize = 300;
    const BATCH: usize = 8;
    let b = Budget::new(128 * 1024 * 1024);
    let backend = CpuBackend::new(b.clone());
    let mut s = ParamStore::new();

    let cp = Conv2dParams {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let c1 = Conv2d::new("conv1", 3, 8, [3, 3], cp, true, 1, &b, &mut s)?;
    let bn1 = BatchNorm2d::new("bn1", 8, 0.1, 1e-5, &b, &mut s)?;
    let c2 = Conv2d::new("conv2", 8, 16, [3, 3], cp, true, 2, &b, &mut s)?;
    let gn2 = GroupNorm::new("gn2", 4, 16, 1e-5, &b, &mut s)?;
    let fc1 = Linear::new("fc1", 16 * 2 * 2, 64, true, 3, &b, &mut s)?;
    let head = Linear::new("head", 64, NUM_CLASSES, true, 4, &b, &mut s)?;
    let model = Sequential::<CpuBackend>::new()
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

    let images = Tensor::randn_seeded(&[BATCH, 3, 8, 8], 42, 0, &b)?;
    let targets = Tensor::from_u32(&[0, 37, 99, 145, 201, 256, 277, 299], &[BATCH], &b)?;

    let opt = AdamW::new(&backend, s.trainable(), AdamWConfig::nanolab(5e-2, 0.0), &b)?;
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::Constant(5e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg)?;

    let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
    for step in 0..25 {
        let report = trainer.step(&[(&images, &targets)], |tape, (x, y)| {
            let x_var = tape.frozen_leaf((*x).clone())?;
            let logits = model.forward_tape(tape, x_var)?;
            tape.cross_entropy(logits, (*y).clone(), None)
        })?;
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }

    let (logits_shape, preds) = trainer.eval(|tape| {
        let x_var = tape.frozen_leaf(images.clone())?;
        let logits = model.forward_tape(tape, x_var)?;
        let preds = tape.argmax(logits)?;
        Ok((
            tape.value(logits)?.shape().to_vec(),
            tape.backend().download(tape.value(preds)?)?,
        ))
    })?;
    assert_eq!(logits_shape, vec![BATCH, NUM_CLASSES]);
    assert_eq!(preds.shape(), &[BATCH]);
    assert!(last_loss < first_loss * 0.5);
    println!("image_classifier ({NUM_CLASSES} classes): loss {first_loss:.4} -> {last_loss:.4}");
    Ok(())
}
