# Changelog

All notable changes to `ojas` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this workspace
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-12-13

Initial versioned release baseline for the `ojas` workspace (23 crates moving in
lockstep under `[workspace.package] version`) and its Go/C FFI surface.

### Added

- **Lockstep workspace versioning (`Cargo.toml`)**: Consolidated crate versions
  under `[workspace.package] version` with `version.workspace = true` across all
  23 workspace members.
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
  `ojas-device`, `ojas-kernels`, `ojas-oracle`, `ojas-metal`, `ojas-wgpu`,
  `ojas-hip`, `ojas-qwen35`, `ojas-cluster`, `ojas-capi`, and
  `ojas-gusset-engine`.
- **Release governance**: Added `CHANGELOG.md`, `SECURITY.md`, fail-closed
  release-readiness gate (`scripts/check_release_ready.sh`), green-CI gate
  (`scripts/require_green_ci.sh`), and tag-driven GitHub Release workflow
  (`.github/workflows/release.yml`).

[Unreleased]: https://github.com/bharathvbcr/ojas/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/bharathvbcr/ojas/releases/tag/v0.1.0
