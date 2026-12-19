# ojas

`ojas` is the curated umbrella facade crate for the **ojas** deep learning framework.

Import `ojas::prelude::*` to bring backend traits, tensors, budgets, CPU execution, device probing, autograd, unified model training (`Trainer`, `TrainConfig`, `LrSchedule`, `GptStepProvider`, `StepProvider`), inference, data loading, and IO into scope in one line. Composable neural-network layers, stateful optimizers, and generic training helpers are re-exported under `ojas::nn`.

Heavy GPU backends are opt-in via Cargo features (`wgpu`, `metal`, `hip`) so lightweight callers do not pull in GPU dependencies by default.

## Quick Example

Run the facade quickstart example on CPU:

```bash
cargo run -p ojas-ml --example quickstart
```

Source: [`examples/quickstart.rs`](examples/quickstart.rs).

## Tests

```bash
cargo test -p ojas-ml --release
cargo test -p ojas-ml --doc
```
