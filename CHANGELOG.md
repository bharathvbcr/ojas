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
