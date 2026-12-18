# Implementation Plan: 001 - Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder

## 1. Technical Context

- **Languages**: Rust 2021 (`rust-version = "1.100"`, `Cargo.toml`) for the runtime and host code; Metal Shading Language in `kernels/` (`*.metal` plus shared `*.h`), compiled ahead of time by `build.rs` with `xcrun metal` and embedded in the binary, so `GpuRuntime::new()` needs no file on disk (`tests/embedded_metallib.rs`). Python appears only as reference oracles and fixture generators (`tools/msl_emu`, `scripts/gen_*.py`, `bench/*.py`) and as the `tessl_torch` ctypes binding, which is specified in `specs/002-inference-engine-and-bindings`. Go appears only in `go/` (also spec 002).
- **Crate**: `tessl` 0.2.0, `crate-type = ["rlib", "cdylib"]`. Dependencies: `objc2`, `objc2-foundation`, `objc2-metal` (Metal 4 `MTL4*` features only), and the mandatory path dependencies `ojas-core` and `ojas-io` at `../ojas`. Features: default none; `quant-prep` enables the host `MTLTensor` helpers in `src/mtl_tensor.rs`. A `numcheck` path crate lives in `numcheck/`.
- **Core modules** (`src/lib.rs` lists them): `runtime.rs` (`GpuRuntime`: one device, one Metal 4 queue, encoder lease, shared events, residency set, pipeline cache; allocator pools), `shared_buf.rs` (`SharedBuf`, implements `ojas_core::MappedBuffer`), `pool_ledger.rs` (`PoolLedger`, `OjasBudgetLedger`), `tensor.rs`, `dispatch.rs`, `gemm.rs` (GEMM family and tile selection), `nn.rs` (typed, validate-before-encode kernel library), `i8_pipeline.rs`, `dequant.rs`, `mtl_tensor.rs`.
- **Verification layers** (`docs/WORKFLOWS.md`, `docs/verification.md`): tier 0 `scripts/dev_fast_check.sh`; tier 1 `cargo check` and clippy; tier 2 `scripts/hosted_tests.sh` with manifest `scripts/hosted_tests.txt`; tier 3 `scripts/check_kernel_ir.sh` and `src/bin/dialect_lint.rs`; tier 4 `tools/msl_emu/check_qwen35.py`; tier 5 serialized GPU tests via `scripts/ci_local.sh`. Fault injection and guard perturbation: `scripts/fault_inject.sh`, `scripts/guard_break_it.sh`.
- **CI**: `.github/workflows/ci.yml` jobs `fmt`, `kernel-emulator`, `check`, `go`, `gpu`, `msrv`, `bench`; `metal-compile.yml`; `release.yml`. `gpu` and `bench` are gated on `vars.HAS_METAL_RUNNER` and no runner is registered.
- **Persistence**: none at runtime. Committed evidence is `bench/results/` (186 entries counted with `ls | wc -l` on 2026-11-28, with `bench/results/PROVENANCE.md`) and the kernel coverage allowlist `bench/kernel_coverage_allowlist.txt`.
- **Navigation**: `.devmap/codeintel/devmap.sqlite` was fresh at authoring (Waylode insights: generation 1658, 944 files, 14159 symbols). `docs/limitations-and-known-issues.md` warns that the DevMap Metal parse is degraded (46 files with ERROR/MISSING regions at its reading), so an empty caller list for a `.metal` symbol means unknown.

## 2. Constitution Check & Complexity Tracking

Judged against the nine articles of DevCouncil's `constitution.md`. That document is DevCouncil-specific; tessl has no repo-local constitution, and its equivalent rules are the invariants in `AGENTS.md` and `docs/architecture.md`, so none was created.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | A Rust library with a C ABI; binaries under `src/bin/` are benchmarks, probes and checkers. |
| **II: CLI as First-Class Consumer** | PASSED | The scriptable surfaces are the `src/bin/*` tools, `scripts/*` and the `kernel_coverage --check` exit status; benchmark and check tools report through exit codes and files. |
| **III: Test-First** | PASSED | `docs/verification.md` records that each verification layer was shown to fail on an injected fault, and `tests/audit_gemm_tiles.rs` builds perturbed trees to prove the audit can fail. Not re-verified commit by commit. |
| **IV: Fail-Closed Gates** | PASSED | `validate_gemm` and `nn::require` refuse before encoding; `hosted_tests.sh` fails on a filter that ran zero tests; `ci_local.sh` never ends in a clean OK after a skip. |
| **V: Single Source of Truth** | PASSED | `Cargo.toml` owns the MSRV; `scripts/check_release_ready.sh` guards the version triad. Documented counts live in test manifests, not prose. |
| **VI: Memory & Allocator Symmetry** | PASSED | `SharedBuf` over pooled `StorageModeShared` storage, leases against GPU completion stamps, and a pool ledger charged to `ojas_core::Budget`. The C ABI frees only what tessl allocated (spec 002). |
| **VII: Simplicity Limit (<= 3 modules)** | N/A | Applies to new work; this specification adds no module. The crate is large by design and `AGENTS.md` lists what it must not grow. |
| **VIII: Anti-Abstraction** | PASSED | No portable-backend abstraction is allowed (`docs/architecture.md`); Metal 4 primitives are used directly. |
| **IX: Observability & Auditability** | PASSED | Benchmarks emit committed JSON/TXT with provenance; `infer_trace.rs` and `dispatch_stamps.rs` record dispatch timing. There is no ledger of its own. |

## 3. Complexity Tracking

*None for shipped work.* The open tasks in `tasks.md` add evidence and documentation corrections, plus a branch-triage item the reports record; none adds a module or a dependency.
