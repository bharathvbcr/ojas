# ojas-nn

Composable neural-network modules, stateful device-resident optimizers, and
generic training helpers for `ojas`.

## Key Concepts

- **`Module` & `Executor`**: Write a module once and run it identically on
  `ojas_autograd::Tape` (training) or `Eval` (inference).
- **Layers**: `Linear`, `Conv2d`, `Embedding`, `RmsNorm`, `LayerNorm`,
  `GroupNorm`, `BatchNorm2d`, `Dropout`, `Flatten`, `Relu`, `Silu`, `Gelu`,
  `Sigmoid`, `Tanh`, and `Sequential`.
- **Parameters & Optimizers**: `ParamStore` and `Parameter` charge all weights,
  running statistics, and optimizer moments (`AdamW`, `Muon`, `Sgd`) to an
  explicit `ojas_core::Budget`.
- **Training Loop**: `Trainer`, `TrainerConfig`, `LrSchedule`, and
  `extract_grads_and_clear` coordinate forward, backward, gradient extraction,
  and optimizer steps without hidden allocations or readbacks.

## Verification

```bash
cargo test -p ojas-nn --release
cargo test -p ojas-nn --doc
```
