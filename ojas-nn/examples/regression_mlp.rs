//! Continuous regression MLP trained with `mse_loss`, `AdamW`, `DataLoader`,
//! and `Trainer` on `CpuBackend`.

use ojas_core::{AdamWConfig, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::{DataLoader, DataLoaderConfig, TensorDataset};
use ojas_nn::{
    AdamW, Gelu, LayerNorm, Linear, LrSchedule, ParamStore, RmsNorm, Sequential, Silu, Trainer,
    TrainerConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const NUM_SAMPLES: usize = 128;
    const BATCH: usize = 32;
    const EPOCHS: usize = 15;
    const IN_DIM: usize = 6;
    const OUT_DIM: usize = 2;
    let budget = Budget::new(32 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();

    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new(
            "fc1", IN_DIM, 32, true, 10, &budget, &mut store,
        )?)
        .push(LayerNorm::new("ln1", 32, 1e-5, &budget, &mut store)?)
        .push(Gelu)
        .push(Linear::new("fc2", 32, 16, true, 11, &budget, &mut store)?)
        .push(RmsNorm::new("rms2", 16, 1e-5, &budget, &mut store)?)
        .push(Silu)
        .push(Linear::new(
            "out", 16, OUT_DIM, true, 12, &budget, &mut store,
        )?);

    let x = Tensor::randn_seeded(&[NUM_SAMPLES, IN_DIM], 123, 0, &budget)?;
    let x_vals = x.to_f32_vec()?;
    let mut y_vals = Vec::with_capacity(NUM_SAMPLES * OUT_DIM);
    for row in x_vals.as_chunks::<IN_DIM>().0 {
        y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
        y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
    }
    let y = Tensor::from_f32(&y_vals, &[NUM_SAMPLES, OUT_DIM], &budget)?;
    let dataset = TensorDataset::from_pair(x.clone(), y)?;
    let mut loader = DataLoader::new(
        &dataset,
        DataLoaderConfig::new(BATCH)
            .with_shuffle(true)
            .with_seed(123),
        budget.clone(),
    )?;
    let total_steps = (EPOCHS * loader.batches_per_epoch()) as u64;

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 1e-4),
        &budget,
    )?;
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::LinearWarmupCosine {
            base_lr: 5e-2,
            min_lr: 5e-3,
            warmup_steps: 5,
            total_steps,
        },
    };
    let mut trainer = Trainer::new(backend, opt, cfg)?;

    let mut first_epoch_loss = 0.0f32;
    let mut last_epoch_loss = 0.0f32;
    for epoch in 0..EPOCHS {
        let mut loss_sum = 0.0f32;
        let mut batches = 0usize;
        for batch in &mut loader {
            let (bx, by) = batch?;
            let report = trainer.step(&[(bx, by)], |tape, (bx, by)| {
                let x_var = tape.frozen_leaf(bx.clone())?;
                let y_var = tape.frozen_leaf(by.clone())?;
                let pred = model.forward_tape(tape, x_var)?;
                tape.mse_loss(pred, y_var)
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

    let preds_shape = trainer.eval(|tape| {
        let x_var = tape.frozen_leaf(x.clone())?;
        let preds = model.forward_tape(tape, x_var)?;
        Ok(tape.value(preds)?.shape().to_vec())
    })?;
    assert_eq!(preds_shape, vec![NUM_SAMPLES, OUT_DIM]);
    assert!(
        last_epoch_loss < first_epoch_loss * 0.25,
        "expected MSE loss to drop significantly: start={first_epoch_loss:.4}, end={last_epoch_loss:.4}"
    );
    println!("regression_mlp: MSE {first_epoch_loss:.4} -> {last_epoch_loss:.4} (OK)");
    Ok(())
}
