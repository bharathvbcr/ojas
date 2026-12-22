# Changelog

All notable changes to the `ojas` workspace are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this workspace follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`ojas-nn` composable module & optimizer crate** (`ojas-nn/`, PR `#67`):
  Introduced `Module`, `Executor`, `Eval`, standard layers (`Linear`, `Conv2d`,
  `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `BatchNorm2d`, `Dropout`,
  `Flatten`, `Relu`, `Silu`, `Gelu`, `Sigmoid`, `Tanh`, `Sequential`),
  `ParamStore`, and stateful optimizers (`AdamW`, `Muon`, `Sgd`, `Trainer`).
- **`BackendCore::capabilities` introspection** (`ojas-core`, `ojas-cpu`,
  `ojas-metal`, `ojas-wgpu`, PR `#39`): Added `BackendCapabilities` and
  `BackendCore::capabilities(&self)` so callers can query backend feature
  support explicitly without probing via error paths.
- **Crate READMEs and `#![deny(missing_docs)]` enforcement** (`ojas/README.md`,
  `ojas-nn/README.md`, `ojas-train/README.md`, all 22 library crates): Enabled
  `#![deny(missing_docs)]` workspace-wide and wired `RUSTDOCFLAGS="-D warnings"
  cargo doc --workspace --no-deps` into CI.
- **Automated documentation parity & compiled snippet gates**
  (`xtask/src/main.rs`, `.github/workflows/test.yml`,
  `.github/workflows/deploy-pages.yml`): Added workspace member count checks,
  `docs/op-coverage.md` drift verification against `BACKEND_METHODS`, and
  compiled snippet verification for `site/index.html` and
  `docs/handbook/using-ojas.md`.

### Changed

- **Checkpoint v3 and mandatory `Objective::shard_digest`** (`ojas-core`,
  `ojas-io`, `ojas-train`, `ojas-model`, PR `#307`): Added `CHECKPOINT_VERSION_V3`,
  `prefix_bytes_v3()`, and `CheckpointV1::shard_digest: Option<String>`, removed
  the default `None` implementation of `Objective::shard_digest`, and enforced
  constant-time `shard_digest` verification on `Trainer::resume_from`. See
  [`MIGRATION.md`](MIGRATION.md).
- **`#[non_exhaustive]` on `BaseIdentity` and `OpenConfig`** (`ojas-model`,
  PR `#300`): Marked `BaseIdentity` and `OpenConfig` as `#[non_exhaustive]`;
  external callers must use constructors (`BaseIdentity::single` /
  `BaseIdentity::sharded`, `OpenConfig::new`) and builder methods. See
  [`MIGRATION.md`](MIGRATION.md).
- **`StepProvider` generalization with `BatchStepProvider` and `TapeModelAdapter`**
  (`ojas-core`, `ojas-train`, PR `#81`): Generalized the step-provider contract
  with `BatchStepProvider<B: ?Sized>`, `SequenceProviderAdapter<P>`,
  `ModelStep`, `TapeModelAdapter`, and `DeviceAdamW` for non-LM models. See
  [`MIGRATION.md`](MIGRATION.md).
- **FP8 autocast pointwise precision and keyed matmul scaling** (`ojas-core`,
  PR `#260`): `AutocastMode::Fp8` now keeps pointwise outputs in `f32` and
  routes all 13 matmul-class ops through keyed delayed per-tensor scaling. See
  [`MIGRATION.md`](MIGRATION.md).
- **Unified built-in optimizer lifecycle and fixed-slot checkpoint codec**
  (`ojas-nn`, PR `#243`): Unified `AdamW`, `Adam`, `Sgd`, `RMSprop`, `Adagrad`,
  and `Muon` onto a shared lifecycle macro and fixed-slot `state_dict` codec.
  See [`MIGRATION.md`](MIGRATION.md).
- **`ojas_core::DType` expanded and marked `#[non_exhaustive]`** (`ojas-core`,
  PR `#111`, PR `#237`): Added 9 `DType` variants (`F64`, `I8`, `I16`, `I32`,
  `I64`, `U8`, `Bool`, `Fp8E4M3`, `Fp8E5M2`) and annotated `DType` with
  `#[non_exhaustive]`. See [`MIGRATION.md`](MIGRATION.md).
- **Backend-fused optimizers, `F16`/`Fp8` autocast, v2 checkpoints, and `ojas-dist`**
  (`ojas-core`, `ojas-io`, `ojas-dist`, PR `#227`): Added fused optimizer ops
  and `grad_scaler_unscale_check` to `BackendModule`, `AutocastMode::{F16, Fp8}`,
  `CHECKPOINT_VERSION_V2`, and the `ojas-dist` crate. See
  [`MIGRATION.md`](MIGRATION.md).
- **`TapeStepProvider` defaults to `RowBatch::Auto`** (`ojas-model`, PR `#224`):
  Changed default row-batching from `RowBatch::Off` to `RowBatch::Auto`. See
  [`MIGRATION.md`](MIGRATION.md).
- **Consolidated `ojas` umbrella facade and `ojas::train::lappi`** (`ojas`,
  `ojas-train`, `ojas-model`, PR `#161`): Consolidated training stacks onto
  `Trainer<P>`, `TrainConfig`, and `LrSchedule` in `ojas-train`, adding
  `on_nonfinite`, `tokenizer_hash`, `git_sha`, and `matrix_lr` fields. See
  [`MIGRATION.md`](MIGRATION.md).
- **Typed `Tape::grad` / `Tape::take_grad` and scalar-root `Tape::backward`**
  (`ojas-autograd`, PR `#61`): `Tape::grad` and `Tape::take_grad` now return
  `Result<Grad<&Tensor>, OjasError>` / `Result<Grad<Tensor>, OjasError>`,
  distinguishing `Present`, `Frozen`, `Taken`, and `NotComputed`, and
  `Tape::backward` requires a scalar root tensor. See [`MIGRATION.md`](MIGRATION.md).
- **Documentation & landing page repairs** (`site/index.html`, `README.md`,
  `docs/handbook/using-ojas.md`, `docs/op-coverage.md`, `docs/status.md`):
  Repaired autograd quickstarts and `OpenConfig` examples, removed stale
  `relu_backward` and GQA refusal claims, documented all 23 workspace members
  including `ojas-nn`, and added `capabilities` and `adamw_step_batch` to
  `docs/op-coverage.md`.

### Fixed

- **CPU Fast attention on targets with a fused multiply-add** (`ojas-cpu/src/exp.rs`,
  `ojas-cpu/src/attn/flash.rs`). The softmax formed each exponent as
  `fma(x, log2 e, -(max * log2 e))`, which keeps the rounding error of the second
  product. A row's largest score did not map to exactly 1, and scores near `1e38`
  overflowed, so finite inputs were refused with `OjasError::NonFinite`. It now
  computes `(x - max) * log2 e`. x86-64 builds without FMA were not affected.
- **wgpu `Numerics::Exact` on Metal** (`ojas-kernels/src/wgsl/exact.wgsl`). The kernels
  relied on writing a multiply and an add as two statements, which WGSL lets an
  implementation fuse anyway, and Apple GPUs did. Every f32 operation now goes through
  an `ex_*` helper; division and square root run in the shader's integer binary64
  arithmetic. `ojas-wgpu/tests/exact_shader_arithmetic.rs` refuses a raw f32 operation.
- **The wgpu bf16 training curve has its own late tolerance, 3e-3**
  (`ojas-model/tests/oracle_parity.rs`). GitHub's hosted macOS GPU measures 2.08e-3
  against torch. Every other curve keeps 2e-3.
- **The macOS CI job installs `llvm-tools`**, which gusset's `exports_match` test needs
  to read the release archive.

## [0.1.0] — 2026-12-13

Initial versioned release baseline for the `ojas` workspace (24 crates moving in
lockstep under `[workspace.package] version`) and its Go/C FFI surface.

### Added

- **Lockstep workspace versioning (`Cargo.toml`)**: Consolidated crate versions
  under `[workspace.package] version` with `version.workspace = true` across all
  24 workspace members.
- **C-ABI version handshake (`ojas-capi`, `ojas-gusset-engine`, `go/`)**: Added
  `pub const OJAS_ABI_VERSION: u32 = 1` in `ojas-capi`, exported panic-free,
  allocation-free `ojas_abi_version() -> u32` from `ojas-gusset-engine`, and
  enforced a startup `ojasABIVersion` check in `go/ffi.go` before engine
  initialization or opcode dispatch.
- **Core framework baseline**: `ojas-core` (`Tensor`, `OjasError`, `Budget`,
  `Backend` trait, shape validators, autocast, checkpoint schema), `ojas-cpu`
  (`Numerics::Exact` reference backend), `ojas-simd` (NEON/AVX2+FMA GEMM
  micro-kernels), `ojas-autograd` (reverse-mode `Tape` and gradcheck helpers),
  `ojas-nn`, `ojas-model`, `ojas-train`, `ojas-infer`, `ojas-io`, `ojas-data`,
  `ojas-device`, `ojas-kernelgen`, `ojas-kernels`, `ojas-oracle`, `ojas-metal`,
  `ojas-wgpu`, `ojas-hip`, `ojas-qwen35`, `ojas-cluster`, `ojas-capi`, and
  `ojas-gusset-engine`.
- **Release governance**: Added `CHANGELOG.md`, `SECURITY.md`, fail-closed
  release-readiness gate (`scripts/check_release_ready.sh`), green-CI gate
  (`scripts/require_green_ci.sh`), and tag-driven GitHub Release workflow
  (`.github/workflows/release.yml`).

[Unreleased]: https://github.com/bharathvbcr/ojas/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/bharathvbcr/ojas/releases/tag/v0.1.0
