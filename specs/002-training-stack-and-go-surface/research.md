# Technical Research & Alternatives

## 1. Options Evaluated

These are the choices the repository records; this spec did not re-decide them.

- **In-process engine versus a Python or IPC service.** Go drives the Rust engine in the same process through gusset's worker pool, with a panic firewall at the boundary, instead of a Python runtime or a socket protocol (`README.md` "Key Architectural Guarantees"; `ojas-capi/src/lib.rs`). gusset is a sibling repository (`../../devtools/gusset`).
- **Error kinds chosen at production, not parsed from text.** Messages carry user paths and tensor names, so `ojas-capi` attaches the `ojas:E_*` kind where a typed `OjasError` is produced and Go matches only a leading prefix (`go/api.go`, `ojas-capi/src/lib.rs`).
- **All-or-poisoned steps.** The nanolab `Trainer` orders a step so that everything before the optimizer update is undoable and a failure during the update poisons the trainer, rather than attempting partial rollback of device state (`ojas-model/src/trainer.rs`).
- **One step-provider contract in the core crate.** `StepProvider` lives in `ojas-core` so backend and model crates can implement it without depending on the trainer; `ojas-train` re-exports it under its old Lappi paths (`ojas-core/src/step.rs`).
- **Qwen3.5 through the Tape only.** The tessl whole-step provider was retired (decision D5 in `ojas-qwen35/src/lib.rs`); Qwen3.5 trains through `TapeStepProvider` on CPU and Metal.
- **Hand-rolled SHA-256.** The workspace has no `sha2` dependency; `ojas-io/src/sha256.rs` is the one implementation (`ojas-train/src/lib.rs` header).

## 2. Evidence Gathered While Writing This Spec

- Read in this session at `4a0d65b`: the opcode table in `ojas-capi/src/engine.rs`, the module header and `ErrorKind` in `ojas-capi/src/lib.rs`, the device constants, error-kind comment, `TrainConfig` and `StepResult` in `go/api.go`, the Go functions and the opcode each calls, the module docs of `ojas-core/src/step.rs` and `ojas-model/src/trainer.rs`, and the header of `ojas-train/src/lib.rs`.
- Test names cited in `spec.md` were confirmed with `rg` in `ojas-model/tests/*.rs`, `go/api_test.go` and `go/model_test.go`. `#![forbid(unsafe_code)]` was confirmed in the `lib.rs` of `ojas-model`, `ojas-train`, `ojas-capi`, `ojas-autograd`, `ojas-infer`, `ojas-data` and `ojas-io`; `ojas-gusset-engine/src/lib.rs` contains `unsafe`.
- Open work comes from the front matter of `tasks/gp-*.md` (status `ready`, `backlog`, `review` or `in_progress`). For `tasks/gp-capi-go-surface.md`, the decode-session and eval-loss opcodes were confirmed absent from the opcode table, and `OP_PANIC` confirmed still registered.
- DevMap (`devmap search TrainStep`, `devmap search StepProvider`) located `go/api.go` and `ojas-core/src/step.rs`; the store was fresh at `4a0d65b` and partial only for non-Rust/Go languages.

## 3. Conflicts Found

- **`tasks/gp-ft-trainer-loop.md` status versus code.** The task is `ready`, but `ojas-train/src/lappi/` already holds Lappi's step, trainer, schedule, recipe, AdamW, mock and run-control modules and `TapeStepProvider` exists. The code wins: those parts are `[x]` in `tasks.md`. The criterion left open is folding or retiring the nanolab `Trainer` (T-026).
- **Uncommitted contract text.** The working tree adds a paragraph to item 5 of `ojas-core/src/step.rs` ("the bank is never clipped where a reader can see it"). It is not at `HEAD`, so this spec does not state it as shipped.
- **`tasks/gp-wgpu-hybrid-ops.md`** is `ready`, while merge `9001d7a`, the parent of `HEAD` (`4a0d65b`), landed wgpu kernels for all 12 Qwen3.5 hybrid-layer ops; `tasks.md` lists the wgpu hybrid-layer parity test as shipped and does not cite that task.

## 4. Unverified

- No Rust build, Rust test or Go test was run while writing this spec (host memory pressure). Every `[x]` task rests on the code and named tests existing.
- Whether the Metal and wgpu tests named in US1 and US3 pass on this machine; several return early or skip without a device.
- Whether every unchecked acceptance criterion in the cited `tasks/gp-*.md` files is still open; only the ones named above were checked against code.
