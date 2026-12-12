# ojas-train

`ojas-train` provides the generic training loop, learning-rate schedules, optimizer recipes, and artifact digest helpers (`sha256`, re-exported from `ojas-io`) for the **ojas** workspace.

It hosts Lappi's `qd-train` modules (`step`, `trainer`, `schedule`, `recipe`, `adamw`, `mock`, `run_control`, and `pyjson`) under `ojas_train::lappi`, driving any `ojas_core::step::StepProvider` (including `ojas-model`'s `TapeStepProvider`).

This crate depends on `ojas-core` and `ojas-io` only and builds on every platform.

## Key Modules

- `ojas_train::lappi::schedule`: warmup and decay learning-rate schedules (`LrSchedule`, `Decay`)
- `ojas_train::lappi::trainer`: generic `StepProvider`-driven training loop (`train`, `TrainConfig`, `CheckpointPolicy`)
- `ojas_train::lappi::recipe`: per-parameter-group optimizer recipes (`OptimizerRecipe`, `EntryHyper`)
- `ojas_train::sha256`: FIPS 180-4 SHA-256 digests for checkpoints and artifacts

## Tests

```bash
cargo test -p ojas-train --release
cargo test -p ojas-train --doc
```
