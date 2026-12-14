# ojas-train

Training loops, learning-rate schedules, recipes, and run-control utilities
for `ojas`.

## Key Components

- **`ojas_train::lappi`**: Generic training loop (`train`,
  `train_with_after_step`, `train_epochs`), learning-rate schedules
  (`LrSchedule`), checkpoint policies (`CheckpointPolicy`, `ResumeState`),
  deterministic run control (`MonotonicClock`), and LM window objectives
  (`NextToken`, `WindowBatch`) that drive any `ojas_core::StepProvider`
  (including `ojas_model::qwen35::TapeStepProvider`).
- **`ojas_train::sha256`**: Re-export of `ojas_io::sha256` for pinning
  checkpoint and dataset digests.

## Verification

```bash
cargo test -p ojas-train --release
```

See [docs/handbook/using-ojas.md](../docs/handbook/using-ojas.md) (section 5)
for end-to-end `TapeStepProvider` and `ojas_train::lappi::trainer::train`
usage.
