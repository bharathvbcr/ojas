# Implementation Plan: 001 - Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices

## 1. Technical Context

- **Language**: Rust only for this spec. The workspace is listed in `Cargo.toml` (`rust-version = "1.100"`); release builds keep `overflow-checks = true` and `panic = "unwind"`.
- **Contract owner**: `ojas-core` holds `Tensor`, `OjasError`, `Budget`, the `Backend` trait and its `with_backend_methods!` list (`ojas-core/src/backend.rs`), the pure shape validators (`ojas-core/src/shapes.rs`, `ojas-core/src/spatial.rs`), autocast (`ojas-core/src/autocast.rs`) and the libm-independent exact functions (`exp_exact.rs`, `tanh_exact.rs`, `erf_exact.rs`, `gelu_tanh.rs`).
- **Backends**: `ojas-cpu` (the `Numerics::Exact` reference), `ojas-simd` (Fast-tier GEMM micro-kernels), `ojas-metal` (adapter over the sibling tessl checkout), `ojas-wgpu` (WGSL), `ojas-hip` (copy probe, not a `Backend`), and `ojas-device` (explicit selection).
- **Evidence crates**: `ojas-kernels` (launch geometry, kernel sources, parity harness), `ojas-oracle` (f64 rows and torch goldens), `ojas-test-support` (the one reader of `OJAS_ALLOW_NO_GPU`).
- **Sibling checkouts**: `../tessl` and `../../devtools/gusset` are required on every OS; `scripts/check_siblings.sh` checks the layout.
- **Persistence**: none in this spec. Checkpoints and IO are in `specs/002-training-stack-and-go-surface`.
- **Gates**: `.github/workflows/test.yml` (CI) and `scripts/ci_local.sh` (local approximation, with its own self-test `scripts/ci_local_test.sh`). `AGENTS.md` "Commands" lists which steps each runs. The spec gate is a step in `scripts/ci_local.sh`.
- **Code intelligence**: DevMap store `.devcouncil/codeintel/devmap.sqlite`, fresh at `4a0d65b` when this spec was written and marked partial for non-Rust/Go languages (see `research.md`).

## 2. Constitution Check & Complexity Tracking

Judged against the nine articles of DevCouncil's `constitution.md`, which is DevCouncil-specific. ojas has no repo-local constitution; its equivalent rules are `AGENTS.md` "Invariants a change must keep" and "Claims and evidence", so none was created.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | Every capability in this spec is a library crate; there is no daemon. The only binaries are tools under `scripts/` and `tools/`. |
| **II: CLI as First-Class Consumer** | N/A | ojas exposes a Rust API (and, in spec 002, a Go API), not a capability CLI. Its scriptable surfaces are the `scripts/*.sh` gates. |
| **III: Test-First** | PASSED | `AGENTS.md` requires a correctness claim to carry a test that fails without the change, and a new op to be checked against an f64 or torch reference and across thread counts. Order of writing was not re-verified. |
| **IV: Fail-Closed Gates** | PASSED | Unsupported ops refuse by trait default, device selection never falls back to the CPU, budgets refuse rather than clamp, and `scripts/ci_local.sh` ends `ci:local INCOMPLETE` (exit 3) when an optional toolchain is missing. |
| **V: Single Source of Truth** | PASSED | The `Backend` method list is one macro list checked against the trait; validators live once in `ojas-core`; `AGENTS.md` forbids duplicate kernels in extensions. Test counts are sourced from `docs/data/test-runs.json`. |
| **VI: Memory & Allocator Symmetry** | PASSED | Device memory is charged to a `Budget` before allocation (`ojas-core/src/budget.rs`). Most crates `forbid(unsafe_code)`; the exceptions are named in `AGENTS.md`. |
| **VII: Simplicity Limit (<= 3 modules)** | PARTIAL | The workspace has 20 crates (`Cargo.toml` members) plus the Go module. The split is deliberate (one crate per backend so device toolchains stay optional), but it is far over the article's limit. |
| **VIII: Anti-Abstraction** | PASSED | One `Backend` trait with refusing defaults; no plugin registry. Backend extensions only map ops onto a device (`AGENTS.md`). |
| **IX: Observability & Auditability** | N/A | ojas has no ledger. Its audit trail is committed benchmark results under `bench/results/` and run data in `docs/data/test-runs.json`. |

## 3. Complexity Tracking

| Item | Why it is here |
| :--- | :--- |
| 20 crates | Device toolchains (Metal, HIP, wgpu) stay behind their own crates and features so the core builds on Linux and macOS without them. |
| Sibling path dependencies | tessl and gusset are separate repositories by design (`README.md` "Modularity Rationale"); the cost is that ojas cannot build from a git worktree. |
| CI and local gate differ | `AGENTS.md` "Commands" lists the steps each runs; the difference is recorded, not hidden. |
