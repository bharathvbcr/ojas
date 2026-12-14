# ojas-nn

`ojas-nn` provides composable PyTorch-style neural network modules, seeded parameter initialization, stateful device-resident optimizers, and a lightweight generic `Trainer` for the **ojas** framework.

Every module implements `Module` once and executes identically on `ojas_autograd::Tape` (training) and `Eval` (inference). Every parameter, buffer, and optimizer moment is charged to an explicit `ojas_core::Budget`.

---

## Core Components

| Area | Symbols | Purpose |
| :--- | :--- | :--- |
| **Modules & Execution** | `Module`, `AnyModule`, `Executor`, `Eval`, `Sequential` | Write `forward<E: Executor>` once; run on `Tape<B>` for training or `Eval<B>` for inference without graph overhead |
| **Layers** | `Linear`, `Conv2d`, `Embedding`, `LayerNorm`, `RmsNorm`, `GroupNorm`, `BatchNorm2d`, `Dropout`, `Flatten`, `Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh` | Built-in composable layers with deterministic `(seed, name)` initialization |
| **Parameters** | `Parameter`, `ParamStore` | Named parameter registry (`Arc<Mutex<...>>` handles), frozen buffers, and safetensors save/load |
| **Optimizers** | `Optimizer`, `AdamW`, `Sgd`, `SgdConfig`, `Muon`, `extract_grads_and_clear` | Stateful, budget-charged, lifecycle-safe optimizers with all-or-nothing finite gradient checks |
| **Training** | `Trainer`, `TrainerConfig`, `LrSchedule`, `StepReport` | Generic training loop with gradient accumulation, global L2 gradient clipping, and LR schedules |

---

## Quick Example

```rust
use ojas_core::{AdamWConfig, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, Eval, Linear, LrSchedule, ParamStore, Relu, Sequential, Trainer, TrainerConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = Budget::new(16 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();

    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store)?)
        .push(Relu)
        .push(Linear::new("fc2", 8, 2, true, 2, &budget, &mut store)?);

    let x = Tensor::randn_seeded(&[4, 4], 42, 0, &budget)?;
    let y = Tensor::randn_seeded(&[4, 2], 43, 0, &budget)?;

    let opt = AdamW::new(&backend, store.trainable(), AdamWConfig::nanolab(1e-2, 0.0), &budget)?;
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(1.0),
        lr_schedule: LrSchedule::Constant(1e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg)?;
    let report = trainer.step(&[(&x, &y)], |tape, (bx, by)| {
        let x_var = tape.frozen_leaf((*bx).clone())?;
        let y_var = tape.frozen_leaf((*by).clone())?;
        let pred = model.forward_tape(tape, x_var)?;
        tape.mse_loss(pred, y_var)
    })?;
    assert!(report.loss.is_finite());

    let mut eval = Eval::new(trainer.backend().clone());
    let out = model.forward_eval(&mut eval, x)?;
    assert_eq!(out.shape(), &[4, 2]);
    Ok(())
}
```

---

## Runnable Examples

Both examples run on CPU with zero GPU requirements and are executed in CI:

```bash
# Continuous regression MLP with LayerNorm, RmsNorm, GELU/SiLU, MSE loss, and cosine warmup
cargo run --release -p ojas-nn --example regression_mlp

# 300-class CNN image classifier with Conv2d, BatchNorm2d, GroupNorm, and cross-entropy loss
cargo run --release -p ojas-nn --example image_classifier
```

Source files:
- [`examples/regression_mlp.rs`](examples/regression_mlp.rs)
- [`examples/image_classifier.rs`](examples/image_classifier.rs)

## Tests

```bash
cargo test -p ojas-nn --release
cargo test -p ojas-nn --doc
```
