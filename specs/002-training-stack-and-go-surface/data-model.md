# Data Model

## 1. Entities & Types

| Entity | Defined in | Notes |
| :--- | :--- | :--- |
| `Tape<B: Backend>` | `ojas-autograd/src/tape.rs` | Reverse-mode tape over any backend; `backward_seeded` seeds a loss with a weight (the trainer's per-micro-batch share). |
| nanolab model spec, names, init, block | `ojas-model/src/spec.rs`, `ojas-model/src/names.rs`, `ojas-model/src/init.rs`, `ojas-model/src/block.rs` | One definition, recorded on the `Tape` for training and run eagerly for decoding. |
| `Trainer`, `TrainState` | `ojas-model/src/trainer.rs` | Owns parameters, optimizer moments, step counter, schedule, token bin and sampler cursor. A step error before the update changes nothing; an error during the update sets `TrainState::Poisoned`. |
| Checkpoint directory | `ojas-model/src/checkpoint.rs`, `ojas-core/src/checkpoint.rs`, `docs/checkpoint-v1.md` | Written through an atomic directory replace (`ojas-io/src/replace.rs`); resume restores parameters, moments, step and cursor. |
| `StepProvider`, `SequenceJob`, `BankMode`, `RowTargets`, `HiddenGrad`, `AdamWHyper`, `ParamSpec` | `ojas-core/src/step.rs` | The model-generic step contract. Implementors: `TapeStepProvider` (`ojas-model/src/qwen35/step_provider.rs`), `ImageMlpProvider` (`ojas-model/src/image_mlp.rs`), `ToyProvider` (`ojas-train/src/lappi/mock.rs`). |
| `LrSchedule`, `Decay` | `ojas-train/src/lappi/schedule.rs` | Learning-rate schedules moved in from Lappi. |
| Qwen3.5 config, names, groups, state | `ojas-qwen35/src/config.rs`, `ojas-qwen35/src/names.rs`, `ojas-qwen35/src/groups.rs`, `ojas-qwen35/src/state.rs` | Host-neutral; a state directory is fully checked before anything is written. |
| Token bin and sampler | `ojas-data/src/tokens.rs`, `ojas-data/src/sampler.rs`, `ojas-data/src/rng.rs` | `u16`/`u32` token files; a counter-based RNG makes the cursor resumable. |
| BPE tokenizer | `ojas-data/src/bpe.rs` | GPT-2 BPE with pre-token caching, output capping, byte and lossy decoding. |
| Decoders | `ojas-infer/src/gpt.rs` (`CpuGpt`), `ojas-infer/src/device.rs` (`DeviceDecoder`), `ojas-infer/src/sample.rs`, `ojas-infer/src/cache.rs` | Greedy or sampled decoding with a sliding-window KV cache. |
| Session | `ojas-capi/src/session.rs` | One model on one device, at most 64 sessions; a call holds the session lock (a second call on the same id is busy). |
| Wire records | `ojas-capi/src/wire.rs` | Little-endian fixed fields plus tagged option records; see `contracts/service.yaml`. |
| Go types | `go/api.go`, `go/profile.go` | `LoadOptions`, `ModelInfo`, `ModelSpec`, `TrainConfig`, `Schedule`, `StepResult`, `SampleOptions`, `Profile`, the device constants and the error sentinels. |

## 2. Invariants

- A training step is all or nothing up to the optimizer update; after a failed update the trainer refuses every step until resumed.
- A `StepProvider` never substitutes its own optimizer defaults, refuses a step count that disagrees with its own, and refuses a per-entry learning-rate scale it cannot honour (`ojas-core/src/step.rs` items 5-7).
- The Go error kind is chosen from the typed Rust error, never from message text.
- A Go session is created only on the device requested; CUDA is refused.
- A checkpoint save replaces only an empty directory or an earlier checkpoint (`ErrTarget` otherwise).

## 3. Serialization

- Safetensors and checkpoint files: `ojas-io/src/safetensors.rs`, `ojas-io/src/checkpoint.rs`, `docs/checkpoint-v1.md`, `docs/data-formats.md`.
- Digests: `ojas-io/src/sha256.rs`, a hand-rolled SHA-256 (the workspace has no `sha2` dependency).
- Engine payloads: `contracts/service.yaml`.
