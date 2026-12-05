# Feature: 002 - Training Stack, Checkpoints and the In-Process Go Surface

**Status**: Active Specification | **Canonical Owner**: ojas (`github.com/bharathvbcr/ojas`) crates `ojas-autograd`, `ojas-model`, `ojas-train`, `ojas-infer`, `ojas-data`, `ojas-io`, `ojas-qwen35`, `ojas-capi`, `ojas-gusset-engine` and the Go module `go/` | **Implementation State**: Shipped for the nanolab GPT on CPU, Metal and wgpu, the Qwen3.5 Tape route on CPU and Metal, and the Go API on CPU, Metal and wgpu; CUDA is refused at the Go surface. Open work is listed in Phase 6 of `tasks.md`.

## 1. Problem Statement & Motivation

ojas is training-first: the point of the backend contract in `specs/001-backend-contract-and-exact-numerics` is to run training steps whose result does not depend on which device or how many threads ran them, and to make every failure an explicit error. This specification covers the layer above that contract: the reverse-mode `Tape`, the model definitions and their trainers, the model-generic step-provider contract, checkpoints and their IO, token data and decoding, and the C ABI plus Go package that drive a model in process through gusset.

Failure modes this specification prevents (each is stated in the code it cites):

- A gradient recorded on the `Tape` that differs from the backward calls chained by hand or from f64 finite differences (`AGENTS.md` "Adding a Backend method", step 6).
- A training step that half-applies: an error before the optimizer leaves parameters, moments, step and data cursor untouched; an error during the update marks the trainer poisoned and refuses every later step (`ojas-model/src/trainer.rs` module docs).
- A resumed run that diverges from an uninterrupted one (`ojas-model/tests/qwen35_step_provider.rs`, `ojas-model/tests/lm_trainer_resume.rs`).
- A provider that silently substitutes its own optimizer defaults, applies a bias correction at the wrong step count, or folds a per-entry learning rate into one rate (`ojas-core/src/step.rs` module docs, items 5-7).
- A checkpoint save that leaves a half-written directory or overwrites something that is not a checkpoint (`ojas-io/src/replace.rs`; Go `TestSaveCheckpointReplacesOnlyCheckpointDirectories`).
- A Go caller that gets a CPU session after asking for Metal, wgpu or CUDA, or that has to parse message text to learn what kind of error it got (`go/api.go` device and error-kind comments; `ojas-capi/src/lib.rs` `ErrorKind`).

This specification describes the repository at commit `4a0d65b` on `main`. Seventeen files in its scope carry uncommitted edits from other sessions: eight crate READMEs, the sources `ojas-core/src/step.rs`, `ojas-model/src/image_mlp.rs`, `ojas-model/src/qwen35/step_provider.rs`, `ojas-qwen35/src/lib.rs` and `ojas-train/src/lappi/mock.rs`, and the tests `ojas-model/tests/image_mlp_adversarial.rs`, `ojas-model/tests/qwen35_step_provider.rs`, `ojas-qwen35/tests/gpu_tape_provider.rs` and `ojas-train/tests/step_contract_home.rs`. Nothing here depends on those edits; the cited tests exist at `HEAD` (confirmed with `git show HEAD:<path>` for the two named in US4).

## 2. User Stories & Acceptance Scenarios

### US1: Train the nanolab GPT on any backend and resume it exactly (Priority: P1)

As a researcher, I define the nanolab GPT once and train it with Muon and AdamW on the CPU, Metal or wgpu, save a checkpoint, and resume from it.

**Acceptance Scenarios**:
- **Scenario 1: One definition, two execution modes**
  - **Given** the model spec, `state_dict` names, order-independent init and block in `ojas-model`
  - **When** the model runs recorded on the `Tape` for training and eagerly for decoding
  - **Then** both use the same definition (`ojas-model/src/spec.rs`, `ojas-model/src/names.rs`, `ojas-model/src/init.rs`, `ojas-model/src/block.rs`).
- **Scenario 2: The trainer matches PyTorch on every GPU it runs on**
  - **Given** the tiny torch fixtures
  - **When** the trainer runs on the CPU, Metal and wgpu
  - **Then** loss and logits match the fixtures (`oracle_forward_loss_and_logits`, `metal_trainer_matches_torch_on_the_tiny_fixtures` and `wgpu_trainer_matches_torch_on_the_tiny_fixtures` in `ojas-model/tests/oracle_parity.rs`).
- **Scenario 3: A failed step is either untouched or poisoned**
  - **Given** a `Trainer` step that fails
  - **When** the error comes before the optimizer update
  - **Then** parameters, moments, step counter and cursor are unchanged; when it comes during the update the trainer is `TrainState::Poisoned` and later steps return `OjasError::Poisoned` (`ojas-model/src/trainer.rs`; `ojas-model/tests/trainer.rs`).
- **Scenario 4: Save and resume**
  - **Given** a trained model
  - **When** it is saved and resumed
  - **Then** the checkpoint directory is written by replacing it atomically and the resumed trainer continues from the saved step and cursor (`ojas-model/src/checkpoint.rs`, `ojas-io/src/replace.rs`, `docs/checkpoint-v1.md`; `ojas-model/tests/checkpoint.rs`, `ojas-model/tests/lm_trainer_resume.rs`).

### US2: Tape gradients are proven, not assumed (Priority: P1)

As a model author, I get gradients from the reverse-mode `Tape` that equal the hand-chained backward calls and f64 finite differences.

**Acceptance Scenarios**:
- **Scenario 1: Gradcheck**
  - **Given** the helpers `central_diff` and `gradients_match` in `ojas-autograd`
  - **When** the gradcheck suites run, including a multi-head attention block
  - **Then** analytic and numeric gradients agree (`ojas-autograd/src/lib.rs`; `ojas-autograd/tests/gradcheck.rs`, `ojas-autograd/tests/gradcheck_random.rs`, `ojas-autograd/tests/multihead.rs`).
- **Scenario 2: The Tape runs on device backends**
  - **Given** a `Tape` over Metal or wgpu
  - **When** the device tape tests run
  - **Then** they match the CPU tape within tolerance (`ojas-autograd/tests/device_tape.rs`, `ojas-autograd/tests/metal_tape.rs`, `ojas-autograd/tests/wgpu_tape.rs`).

### US3: A Go program trains and samples in process and fails closed (Priority: P1)

As a Go developer, I load or create a model, train it, save and resume it, tokenize and sample from it, without a Python runtime or IPC, and every failure arrives as a typed error.

**Acceptance Scenarios**:
- **Scenario 1: Round trip on each supported device**
  - **Given** the Go package `go/` linked against the static library built from `ojas-gusset-engine`
  - **When** a program trains, saves, resumes and generates on the CPU, Metal or wgpu
  - **Then** the round trip completes (`TestTrainSaveResumeGenerateRoundTripCPU`, `...Metal`, `...Wgpu` in `go/model_test.go`), and a Metal or wgpu session matches the CPU (`TestMetalSessionMatchesCPU`, `TestWgpuSessionMatchesCPU` in `go/api_test.go`).
- **Scenario 2: No device substitution**
  - **Given** `DeviceCUDA`, or Metal or wgpu on a host where no device opens
  - **When** `LoadModel`, `NewModel` or `Resume` is called
  - **Then** an error is returned and no session is created (`go/api.go` comment on the device constants; `TestDeviceCUDAIsRefusedUntilItsProviderLands` in `go/model_test.go`).
- **Scenario 3: Typed error kinds and poisoning**
  - **Given** an engine error
  - **When** it reaches Go
  - **Then** its `ojas:E_*` prefix is chosen from the typed Rust error at the point of production, never from message text, and maps to a sentinel usable with `errors.Is`; a poisoned session is dropped and two calls on one id are busy or serialised (`ojas-capi/src/lib.rs`, `go/ffi.go`; `TestPoisonDropsSession` in `go/api_test.go`, `TestTwoCallsOnOneIDAreBusyOrSerialized` in `go/model_test.go`).

### US4: Any model trains through one step-provider contract (Priority: P2)

As an integrator, I plug a model into the training loop through the model-generic `StepProvider` contract and get torch's single-tensor AdamW semantics with per-entry learning rates from my recipe, and refusal instead of substitution.

**Acceptance Scenarios**:
- **Scenario 1: One contract below every extension**
  - **Given** `StepProvider` in `ojas-core`
  - **When** the Qwen3.5 `TapeStepProvider`, the `ImageMlpProvider` and the `ToyProvider` mock implement it
  - **Then** each satisfies the contract's seven items (`ojas-core/src/step.rs`; `ojas-model/src/qwen35/step_provider.rs`, `ojas-model/src/image_mlp.rs`, `ojas-train/src/lappi/mock.rs`; `ojas-model/tests/step_contract_home.rs`, `ojas-train/tests/step_contract_home.rs`).
- **Scenario 2: Resume is exact for Qwen3.5 on the CPU**
  - **Given** a `TapeStepProvider<CpuBackend>`
  - **When** six straight steps are compared with three steps, a checkpoint, a fresh provider and three more
  - **Then** they are equal (`six_straight_steps_equal_three_then_a_checkpoint_a_fresh_provider_and_three_more` in `ojas-model/tests/qwen35_step_provider.rs`).
- **Scenario 3: Host-neutral Qwen3.5 pieces**
  - **Given** a Qwen3.5 config and state directory (the crate builds on macOS only)
  - **When** `ojas-qwen35` loads a state directory
  - **Then** every file of every kind is checked before anything is written, so a malformed directory is refused with the provider untouched; config, tensor names and optimizer groups have their own readers (`ojas-qwen35/src/config.rs`, `ojas-qwen35/src/names.rs`, `ojas-qwen35/src/groups.rs`, `ojas-qwen35/src/state.rs`; `ojas-qwen35/tests/cpu_state_prevalidation.rs`).

### US5: Token data, tokenizer and decoding are bounded and resumable (Priority: P2)

As a researcher, I stream token files, tokenize with GPT-2 BPE and decode greedily or by sampling, with resumable cursors and bounded outputs.

**Acceptance Scenarios**:
- **Scenario 1: Resumable sampling**
  - **Given** a `u16` or `u32` token bin
  - **When** the sampler draws batches with its counter-based RNG
  - **Then** a resumed cursor continues the same sequence (`ojas-data/src/tokens.rs`, `ojas-data/src/sampler.rs`, `ojas-data/src/rng.rs`; `ojas-data/tests/sampler.rs`, `ojas-data/tests/u32_tokens.rs`).
- **Scenario 2: Tokenizer under hostile input**
  - **Given** adversarial pre-token input
  - **When** the BPE tokenizer encodes and decodes it
  - **Then** output is capped and lossy decoding is explicit (`ojas-data/src/bpe.rs`; `ojas-data/tests/pre_tokenizer_adversarial.rs`).
- **Scenario 3: Decoding on any backend**
  - **Given** a nanolab model
  - **When** it decodes with `CpuGpt` on the CPU or `DeviceDecoder` on a `Backend`
  - **Then** greedy and sampled decoding (top-k, temperature, top-p) use a sliding-window KV cache and match the reference (`ojas-infer/src/gpt.rs`, `ojas-infer/src/device.rs`, `ojas-infer/src/sample.rs`, `ojas-infer/src/cache.rs`; `ojas-infer/tests/parity.rs`, `ojas-infer/tests/sampler_golden.rs`).

## 3. Success Metrics & Testability Criteria

- **SC-001**: The tests named in US1-US5 exist in the files cited (each name was confirmed with `rg` while writing this spec). None was run during authoring, because the host was under memory pressure; no pass count is claimed.
- **SC-002**: The engine registers exactly the opcodes in the table at the top of `ojas-capi/src/engine.rs` (1 and 3 to 16; opcode 2 is retired and not registered), and `contracts/service.yaml` mirrors that table.
- **SC-003**: The Go suite is run by `scripts/ci_local.sh` (once, with a 20-minute timeout, on the local OS) and by `.github/workflows/test.yml` on Linux and macOS (`AGENTS.md` "Commands"). Its current pass state was not checked for this spec.
- **SC-004**: `ojas-train`, `ojas-capi` and `ojas-model` set `#![forbid(unsafe_code)]`; `ojas-gusset-engine` is the C ABI crate that contains `unsafe` (`AGENTS.md` "Safe Rust").
- **SC-005**: No throughput number is a requirement of this specification; a performance claim needs a committed benchmark under `bench/results/` (`AGENTS.md` "Claims and evidence").

## 4. Edge Cases & Exclusions

- **Exclusion**: CUDA training. `DeviceCUDA` is refused by the Go surface. A private CUDA extension exists outside this repository, and ojas never depends on it.
- **Exclusion**: Mac inference engines (prefill, decode kernels, ICB, quantization) are tessl's product; ojas decodes for sampling and evaluation only.
- **Exclusion**: The tessl whole-step Qwen3.5 provider was retired (decision D5 in `ojas-qwen35/src/lib.rs`); Qwen3.5 trains through the `Tape` only.
- **Edge case**: On Metal and wgpu a non-finite or device-lost fault is detected at the next sync point, so a Go error may come from an earlier op of the same call, never from an earlier call (`go/api.go`).
- **Edge case**: `ErrTimeout` means the device wait ran out of budget and the work is queued, not faulted; the trainer commits a step whose closing sync timed out after every update applied (`ojas-model/src/trainer.rs`).
- **Edge case**: Training semantics that differ from PyTorch or nanolab (uneven micro-batch weighting, warmup 0, infinite max_norm, all-ignored batches, AdamW beta1 below 0.5 on Metal) are recorded as open in `tasks/gp-training-semantics-parity.md`, not specified as intended behaviour.
