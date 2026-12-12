//! Continuous regression MLP trained with `mse_loss`, `AdamW`, and `Trainer`
//! on `CpuBackend`.

use ojas_core::{AdamWConfig, BackendCore, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, Eval, Gelu, LayerNorm, Linear, LrSchedule, ParamStore, RmsNorm, Sequential, Silu,
    Trainer, TrainerConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const BATCH: usize = 32;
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
    store.to_device(&backend)?;

    let x_host = Tensor::randn_seeded(&[BATCH, IN_DIM], 123, 0, &budget)?;
    let x_vals = x_host.to_f32_vec()?;
    let mut y_vals = Vec::with_capacity(BATCH * OUT_DIM);
    for row in x_vals.as_chunks::<IN_DIM>().0 {
        y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
        y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
    }
    let y_host = Tensor::from_f32(&y_vals, &[BATCH, OUT_DIM], &budget)?;
    let x = backend.upload(&x_host)?;
    let y = backend.upload(&y_host)?;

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
            total_steps: 50,
        },
    };
    let mut trainer = Trainer::new(backend, opt, cfg)?;

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..50 {
        let report = trainer.step(&[(&x, &y)], |tape, (bx, by)| {
            let x_var = tape.frozen_leaf((*bx).clone())?;
            let y_var = tape.frozen_leaf((*by).clone())?;
            let pred = model.forward_tape(tape, x_var)?;
            tape.mse_loss(pred, y_var)
        })?;
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }

    let mut eval = Eval::new(trainer.backend().clone());
    let preds = model.forward_eval(&mut eval, x)?;
    assert_eq!(preds.shape(), &[BATCH, OUT_DIM]);
    assert!(
        last_loss < first_loss * 0.25,
        "expected MSE loss to drop significantly: start={first_loss:.4}, end={last_loss:.4}"
    );
    println!("regression_mlp: MSE {first_loss:.4} -> {last_loss:.4} (OK)");
    Ok(())
}
