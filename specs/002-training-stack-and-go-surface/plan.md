# Implementation Plan: 002 - Training Stack, Checkpoints and the In-Process Go Surface

## 1. Technical Context

- **Languages**: Rust for the engine crates; Go for the client package in `go/` (`go/go.mod`), linked through cgo against the static library built from `ojas-gusset-engine` (`go/gusset.pc`).
- **Autograd**: `ojas-autograd/src/tape.rs` holds the reverse-mode `Tape<B: Backend>`; the gradcheck helpers are in `ojas-autograd/src/lib.rs`.
- **Models and trainers**: `ojas-model` (nanolab GPT spec, names, init, block, `Trainer`, checkpoint, LoRA, the Qwen3.5 Tape route under `src/qwen35/`, the toy `ImageMlpProvider`); `ojas-train` (Lappi's former `qd-train` modules under `src/lappi/`: step, trainer, schedule, recipe, host AdamW, mock, run control); the `StepProvider` contract itself is in `ojas-core/src/step.rs`.
- **Optimizers**: Muon NS5 and AdamW with constants formed once in `ojas-cpu/src/optim.rs` and `ojas-cpu/src/train.rs`, applied by every backend's optimizer ops.
- **Data and IO**: `ojas-data` (token bins, sampler, counter-based RNG, GPT-2 BPE), `ojas-io` (safetensors, checkpoint read, atomic directory replace, hand-rolled SHA-256, JSON).
- **Decoding**: `ojas-infer` (`CpuGpt`, `DeviceDecoder`, sampling, KV cache).
- **Go surface**: `ojas-capi` (opcode handlers in `src/engine.rs`, sessions, wire format, error kinds), `ojas-gusset-engine` (the C ABI, the only crate here with `unsafe`), `go/api.go`, `go/ffi.go`, `go/profile.go`.
- **Persistence**: checkpoint directories (`docs/checkpoint-v1.md`) and Qwen3.5 state directories (`ojas-qwen35/src/state.rs`); no database.
- **Gates**: the Go suite and the workspace tests run in `scripts/ci_local.sh` and `.github/workflows/test.yml`; the spec gate is a step in `scripts/ci_local.sh`.

## 2. Constitution Check & Complexity Tracking

Judged against DevCouncil's `constitution.md` as in `specs/001-backend-contract-and-exact-numerics/plan.md`; no repo-local constitution exists or was created.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | Trainers, providers, IO and decoding are library crates; the Go package is a library over the C ABI. There is no daemon. |
| **II: CLI as First-Class Consumer** | N/A | The consumer surfaces are the Rust crates and the Go API, not a CLI. |
| **III: Test-First** | PASSED | `AGENTS.md` requires a Tape op to ship with a test that its gradients equal the hand-chained backward calls, and a correctness claim to carry a failing-without-the-change test. Order of writing not re-verified. |
| **IV: Fail-Closed Gates** | PASSED | A failed step is untouched or poisoned, never half-applied; the Go surface refuses CUDA and an unopenable device; providers refuse an unsupported `lr_scale` instead of folding it (`ojas-core/src/step.rs` items 6-7). |
| **V: Single Source of Truth** | PASSED | One `StepProvider` definition in `ojas-core`, re-exported by `ojas-train`; one model definition run two ways; error kinds chosen once at the point of production in `ojas-capi`. |
| **VI: Memory & Allocator Symmetry** | PASSED | Sessions run under a `Budget` and a process memory ceiling (`SetMemoryCeiling`, `OP_SET_MEMORY_CEILING`); gusset owns the buffer boundary. Fallible allocation on payload decode is still open (`tasks/gp-capi-go-surface.md`). |
| **VII: Simplicity Limit (<= 3 modules)** | PARTIAL | Nine crates plus the Go module are in this spec's scope; each is a separate dependency boundary (for example `ojas-train` depends only on `ojas-core` and `ojas-io`). |
| **VIII: Anti-Abstraction** | PASSED | The wire format is a fixed opcode table with option records (`ojas-capi/src/wire.rs`), not an RPC framework. |
| **IX: Observability & Auditability** | PARTIAL | No ledger. Every step returns loss, grad norm, both learning rates, step and tokens (`StepResult`); `SystemProfile` and `DeviceProfile` report device readings. |

## 3. Complexity Tracking

| Item | Why it is here |
| :--- | :--- |
| Two trainers (`ojas-model` `Trainer` and `ojas-train` `lappi` loop) | Lappi's loop was moved in with its history; folding or retiring the nanolab `Trainer` is an open follow-up in `tasks/gp-ft-trainer-loop.md`. |
| Test-only `OP_PANIC` registered in the production engine | Used by the panic-firewall tests; removing it from production is an open criterion in `tasks/gp-capi-go-surface.md`. |
