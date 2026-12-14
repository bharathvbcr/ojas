//! Multi-layer CNN image classifier with >256 classes (300 classes) trained on
//! `CpuBackend` using `ojas-nn` modules, `DataLoader`, `AdamW`, and `Trainer`.

use ojas_core::{AdamWConfig, BackendCore, Budget, Conv2dParams, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::{DataLoader, DataLoaderConfig, TensorDataset};
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Flatten, GroupNorm, Linear, LrSchedule, ParamStore, Relu,
    Sequential, Trainer, TrainerConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const NUM_CLASSES: usize = 300;
    const NUM_SAMPLES: usize = 32;
    const BATCH: usize = 8;
    const EPOCHS: usize = 10;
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

    let images = Tensor::randn_seeded(&[NUM_SAMPLES, 3, 8, 8], 42, 0, &b)?;
    let label_vals: Vec<u32> = (0..NUM_SAMPLES)
        .map(|i| ((i * 9) % NUM_CLASSES) as u32)
        .collect();
    let targets = Tensor::from_u32(&label_vals, &[NUM_SAMPLES], &b)?;
    let dataset = TensorDataset::from_pair(images.clone(), targets)?;
    let mut loader = DataLoader::new(
        &dataset,
        DataLoaderConfig::new(BATCH)
            .with_shuffle(true)
            .with_seed(42),
        b.clone(),
    )?;

    let opt = AdamW::new(&backend, s.trainable(), AdamWConfig::nanolab(5e-2, 0.0), &b)?;
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::Constant(5e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg)?;

    let (mut first_epoch_loss, mut last_epoch_loss) = (0.0f32, 0.0f32);
    for epoch in 0..EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut batches = 0usize;
        for batch in &mut loader {
            let (x, y) = batch?;
            let report = trainer.step(&[(x, y)], |tape, (x, y)| {
                let x_var = tape.frozen_leaf(x.clone())?;
                let logits = model.forward_tape(tape, x_var)?;
                tape.cross_entropy(logits, y.clone(), None)
            })?;
            loss_sum += report.loss;
            batches += 1;
        }
        let mean_loss = loss_sum / batches as f32;
        if epoch == 0 {
            first_epoch_loss = mean_loss;
        }
        last_epoch_loss = mean_loss;
        loader.next_epoch()?;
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
    assert_eq!(logits_shape, vec![NUM_SAMPLES, NUM_CLASSES]);
    assert_eq!(preds.shape(), &[NUM_SAMPLES]);
    assert!(
        last_epoch_loss < first_epoch_loss * 0.5,
        "expected cross-entropy loss to drop significantly: start={first_epoch_loss:.4}, end={last_epoch_loss:.4}"
    );
    println!(
        "image_classifier ({NUM_CLASSES} classes): loss {first_epoch_loss:.4} -> {last_epoch_loss:.4}"
    );
    Ok(())
}
