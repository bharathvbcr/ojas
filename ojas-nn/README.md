# ojas-nn

`ojas-nn` provides composable neural network layers, named parameter storage with safetensors checkpointing, stateful device-resident optimizers, and a lightweight generic `Trainer` for the **ojas** framework.

Every module implements [`Module`](src/module.rs) once against [`Executor`](src/exec.rs) and runs identically on [`ojas_autograd::Tape`](../ojas-autograd/README.md) (training) and [`Eval`](src/exec.rs) (inference). Under `Numerics::Exact`, forward outputs match bit for bit between training and evaluation modes. All parameter buffers, running statistics, and optimizer moments are charged to an explicit [`ojas_core::Budget`](../ojas-core/README.md). The crate enforces `#![forbid(unsafe_code)]`.

---

## Modules and Layers

| Category | Types | Notes |
| :--- | :--- | :--- |
| **Core traits & containers** | `Module`, `AnyModule`, `Sequential`, `Executor`, `Eval` | Write `Module::forward<E: Executor>` once; `Sequential` composes heterogeneous layers |
| **Linear & spatial** | `Linear`, `Conv2d`, `Embedding`, `Flatten` | Seeded deterministic initialization registered in a `ParamStore` |
| **Normalization & regularization** | `LayerNorm`, `RmsNorm`, `BatchNorm2d`, `GroupNorm`, `Dropout` | `BatchNorm2d` tracks non-trainable running stats; `Dropout` is active on `Tape` and identity on `Eval` |
| **Activations** | `Relu`, `Gelu`, `Silu`, `Sigmoid`, `Tanh` | Stateless `Module` implementations |
| **Parameters** | `Parameter`, `ParamStore` | Named handles with `requires_grad` control and safetensors save/load |
| **Optimizers** | `Optimizer`, `AdamW`, `Sgd`, `SgdConfig`, `Muon`, `extract_grads_and_clear` | Extracts gradients via `Tape::take_grad`, clears the tape before in-place updates, and enforces all-or-nothing finite checks (`GRAD_ABS_LIMIT`) |
| **Training loop** | `Trainer`, `TrainerConfig`, `LrSchedule`, `StepReport` | Micro-batch gradient accumulation, optional global L2 norm clipping, and `Constant` / `LinearWarmupCosine` / `StepDecay` schedules |

---

## Quick Example

```rust
use ojas_core::{AdamWConfig, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, Eval, Gelu, Linear, LrSchedule, ParamStore, Sequential, Trainer, TrainerConfig,
};

let budget = Budget::new(16 * 1024 * 1024);
let backend = CpuBackend::new(budget.clone());
let mut store = ParamStore::new();

let model = Sequential::<CpuBackend>::new()
    .push(Linear::new("fc1", 4, 16, true, 1, &budget, &mut store)?)
    .push(Gelu)
    .push(Linear::new("fc2", 16, 2, true, 2, &budget, &mut store)?);

let x = Tensor::randn_seeded(&[8, 4], 7, 0, &budget)?;
let y = Tensor::randn_seeded(&[8, 2], 8, 0, &budget)?;

let opt = AdamW::new(&backend, store.trainable(), AdamWConfig::nanolab(1e-2, 0.0), &budget)?;
let cfg = TrainerConfig {
    grad_accum_steps: 1,
    max_grad_norm: Some(5.0),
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
let preds = model.forward_eval(&mut eval, x)?;
assert_eq!(preds.shape(), &[8, 2]);
```

---

## Runnable Examples

Both standalone examples run on `CpuBackend` without GPU hardware:

```bash
# Continuous regression MLP (Linear, LayerNorm, Gelu, RmsNorm, Silu, mse_loss, AdamW, Trainer)
cargo run --release -p ojas-nn --example regression_mlp

# 300-class CNN image classifier (Conv2d, BatchNorm2d, GroupNorm, Relu, Flatten, Linear, cross_entropy)
cargo run --release -p ojas-nn --example image_classifier
```

Run the crate's unit tests and rustdoc examples:

```bash
cargo test -p ojas-nn
cargo test -p ojas-nn --doc
```
