# Feature: 001 - Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder

**Status**: Active Specification | **Canonical Owner**: tessl (`github.com/bharathvbcr/tessl`, crate `tessl`) | **Implementation State**: Shipped. Device execution of the suite needs an Apple-silicon Metal 4 machine, so the unattended CI covers only the device-free layers; open work is listed in Phase 6 of `tasks.md`.

## 1. Problem Statement & Motivation

tessl is the Apple-silicon Metal 4 extension of ojas: it owns the GPU runtime, the unified-memory allocator and the compute kernels that `ojas-metal` drives, and it is also a Mac inference engine (`AGENTS.md`, "Role & Architecture"; the inference side is specified in `specs/002-inference-engine-and-bindings`). This specification covers the part that the rest stands on: the runtime, `SharedBuf`, the GEMM family, the `nn` kernel library, the quantized GEMM/GEMV kernels and the verification that keeps them honest.

Failure modes this specification prevents (each is recorded in `AGENTS.md`, `README.md` "Known Gaps" or `docs/verification.md`):

- A GEMM or `nn` entry point encoding work for a bad shape, dtype, alias or alignment, so a kernel leaves output tiles unwritten or corrupts GPU state, instead of returning a typed error before encoding.
- The Rust-side tile geometry drifting from the `SM`/`SN` constants compiled into a Metal kernel, which launches the wrong threadgroup count (the static tile audit exists for this).
- A silent CPU fallback making every "GPU" benchmark meaningless; there is none by decision, and without a Metal 4 device nothing runs.
- A host thread reading a shared buffer while the GPU writes it, which `SharedBuf` host leases synchronise against GPU completion stamps.
- A verification check that cannot fail still printing a pass: `docs/verification.md` records that each layer was shown to fail on an injected fault, and the CI helper scripts fail rather than skip silently.
- A benchmark number from a different tree being quoted as this tree's: `bench/results/PROVENANCE.md` labels the imported result files as unverified for this tree.

This specification describes the repository as it ships at commit `e599169` on `main` (worktree clean at authoring) plus open work recorded in `docs/limitations-and-known-issues.md` and `README.md` "Known Gaps". It does not specify training (ojas owns whole training steps) or file parsing (ojas-io owns safetensors, JSON and NPY).

## 2. User Stories & Acceptance Scenarios

### US1: Bad operands are refused before any encoding (Priority: P1)

As a caller of `gemm`, `gemm_bf16`, `gemm_nt_f32`, `gemm_epilogue` or an `nn` kernel, I get a descriptive error for a malformed request, and no command is encoded, so GPU state is never corrupted by caller input.

**Acceptance Scenarios**:
- **Scenario 1: GEMM operand validation**
  - **Given** operands that are not non-empty rank-2, exceed `i32::MAX` elements, start off a 16-byte boundary, belong to different runtimes, have the wrong dtype for the selected precision path, mismatch in inner dimension or output shape, or whose output overlaps an input
  - **When** any public GEMM path is called
  - **Then** `validate_gemm` returns an error before scratch allocation or encoding (`src/gemm.rs`; tests `tests/gemm_ragged_shapes.rs`, `tests/gemm_short_m_attack.rs`, `tests/public_api_errors.rs`).
- **Scenario 2: Hostile `nn` inputs**
  - **Given** overflowing dimensions, undersized buffers, aliased operands or non-finite scalars
  - **When** an `nn` kernel entry is called
  - **Then** `nn::require`-style validation refuses it with zero dispatches (`src/nn.rs`; `tests/nn_adversarial.rs`, `tests/nn_aliasing.rs`, `tests/softcap_finite_adversarial.rs`).

### US2: Rust tile geometry cannot drift from the shaders (Priority: P1)

As a kernel author, I get a failing device-free test when a Rust `TileGeom` and the matching Metal kernel constants disagree.

**Acceptance Scenarios**:
- **Scenario 1: The static tile audit**
  - **Given** the Rust tile selectors in `src/gemm.rs` and the `constexpr int SM/SN` and `*_KERNEL(...)` instantiations in `kernels/`
  - **When** `cargo test --release --test audit_gemm_tiles` runs
  - **Then** every entry point is cross-checked, the test fails if it examined nothing, and it needs no Metal device, so the hosted job runs it (`tests/audit_gemm_tiles.rs`, `docs/verification.md` section 1).
- **Scenario 2: The audit can fail**
  - **Given** an injected mismatch
  - **When** the audit runs on the perturbed tree
  - **Then** it fails; the test harness builds those perturbed trees itself (`inject_rs`, `inject_metal` in `tests/audit_gemm_tiles.rs`).

### US3: GEMM and kernel numerics are checked against oracles on a device (Priority: P1)

As a maintainer, I can run the GPU suite and see GEMM agree with its references across shape sweeps and seeded fuzz, deterministically where determinism is promised.

**Acceptance Scenarios**:
- **Scenario 1: Shape sweep, fuzz and parity**
  - **Given** an Apple-silicon Metal 4 machine
  - **When** `cargo test --release -- --test-threads=1` runs
  - **Then** the adversarial shape sweep (1e30-sentinel-seeded buffers, 1x1, primes, tile-edge shapes), the 160-case `gemm_fuzz_quick`, and the parity and determinism suites pass (`src/gemm.rs` `gemm_fuzz_quick`; `tests/gemm_correctness.rs`, `tests/gemm_parity.rs`, `tests/gemm_determinism.rs`, `tests/gemm_fixed_order.rs`). The 2500-case `gemm_fuzz_deep` is `#[ignore]`d and runs on demand.
- **Scenario 2: Promoted-kernel goldens**
  - **Given** the kernels promoted into the library
  - **When** the numeric suites run
  - **Then** each is checked for exact values against CPU references (`tests/promoted_numeric.rs`, `tests/promoted_kernels.rs`, `tests/quantized_gemv.rs`, `tests/gemm_q4_mlx_tensorops.rs`, `tests/gemm_q8_tensorops.rs`, `tests/gemm_i8.rs`).

### US4: Host access to unified memory is leased and synchronised (Priority: P2)

As an ojas-metal or application author, I get zero-copy host access to a `SharedBuf` only through leases that wait on GPU completion stamps, and I get an error rather than a block when the runtime is busy.

**Acceptance Scenarios**:
- **Scenario 1: Lease discipline**
  - **Given** a pooled `StorageModeShared` allocation with `last_use` and `last_write` stamps on the `Timeline`
  - **When** the host asks for a read or write lease while a conflicting GPU use is pending, or re-enters the runtime
  - **Then** access is synchronised or refused as typed errors (`src/shared_buf.rs`, `src/runtime.rs`; `tests/runtime_lease.rs`, `tests/host_access_fallible.rs`, `tests/host_access_ban.rs`, `tests/nn_runtime_ownership.rs`).
- **Scenario 2: Allocator accounting and recycling**
  - **Given** pooled allocations charged through `PoolLedger`
  - **When** buffers are freed and re-requested
  - **Then** the charge is released and recycled storage behaves (`src/pool_ledger.rs`; `tests/pool_recycle_at_alloc.rs`, `tests/stress_trim_concurrency.rs`).

### US5: Device-free checks run in CI and skipped checks cannot read as passed (Priority: P2)

As a reviewer, I can rely on the hosted CI layers (compile, clippy, rustdoc, device-free tests under a sandbox that hides the device, MSL dialect lint, kernel IR scan, emulator checks) and see an explicit "not run" for anything that needs a device.

**Acceptance Scenarios**:
- **Scenario 1: Hosted manifest with exact counts**
  - **Given** `scripts/hosted_tests.txt`
  - **When** `scripts/hosted_tests.sh` runs the device-free tests under a sandbox denying IOKit
  - **Then** each entry must run exactly its recorded test count, so a renamed or added test fails until the manifest is updated, and `--outside` checks that every device-free test is selected (`scripts/hosted_tests.sh`, `tests/hosted_completeness.rs`, `tests/hosted_selection.rs`, `tests/hosted_tests_script.rs`).
- **Scenario 2: Skips are named**
  - **Given** a `scripts/ci_local.sh` run without `MAC_HEAVY_LABEL`
  - **When** the GPU-dependent Python and Go stages are reached
  - **Then** each prints `SKIPPED` and the final line is `ci:local OK WITH SKIPS (not run: ...)` rather than a clean `ci:local OK` (`scripts/ci_local.sh`; `tests/ci_local_python_stage.rs`).

### US6: Benchmarks are paired, provenance-labelled and coverage-checked (Priority: P3)

As a maintainer choosing a kernel route, I measure with the paired harness and know which committed result files describe this tree.

**Acceptance Scenarios**:
- **Scenario 1: Paired measurement and kernel coverage**
  - **Given** the `bench_paired` harness and the `kernel_coverage` binary
  - **When** `kernel_coverage --check` runs
  - **Then** every kernel is either dispatched by a bench or listed in `bench/kernel_coverage_allowlist.txt` with a class and a caller path, and a stale allowlist entry fails the check (`src/bin/kernel_coverage.rs`, `tests/kernel_coverage.rs`, `docs/benchmarking.md` "kernel_coverage exit status").
- **Scenario 2: Imported results are labelled**
  - **Given** the 29 result files imported from a nested copy of the crate
  - **When** a reader looks for their provenance
  - **Then** `bench/results/PROVENANCE.md` lists them and states every number in them is unverified for this tree until the owning bench is rerun here.

## 3. Success Metrics & Testability Criteria

- **SC-001**: `scripts/check_siblings.sh` reports `siblings ok` (run during authoring on 2026-11-28; it checks that `../ojas` exists, which every cargo step needs).
- **SC-002**: `cargo test --release --test audit_gemm_tiles --test public_api_errors` passes on a machine with the Metal toolchain; see `verification.md` for whether it was run during authoring. Both are device-free.
- **SC-003**: `scripts/hosted_tests.sh` passes with every manifest entry running exactly its recorded count (counts live in `scripts/hosted_tests.txt`; this specification does not copy them because they move with every test change).
- **SC-004**: `scripts/ci_local.sh` ends in either `ci:local OK` or `ci:local OK WITH SKIPS (not run: ...)`, and never ends in a clean OK when a step was skipped.
- **SC-005**: Every `#[ignore]`d test is either a real-checkpoint or external-reference parity test, a soak, a timing run or a hosted-script entry (`docs/limitations-and-known-issues.md` section 4.6); a green `cargo test` without `--ignored` does not cover the real-checkpoint parity tests.
- **SC-006**: No performance number is a requirement of this specification. The committed result files under `bench/results/` are cited as evidence in `research.md` and carry the provenance caveat; none is restated.
- **SC-007**: `devcouncil spec validate --all --strict`, run from the repository root, exits zero (wired into `scripts/ci_local.sh`).

## 4. Edge Cases & Exclusions

- **Exclusion**: There is no CPU fallback and no Linux or Windows support; `objc2-metal` is an unconditional dependency and `build.rs` drives `xcrun metal`.
- **Exclusion**: Metal 4 only. The classic `MTLCommandQueue` path is deliberately absent.
- **Exclusion**: tessl does not grow generic training logic, a second autograd, a second `Tensor`/`Budget`/error model, or its own safetensors/JSON/NPY parsers (`docs/architecture.md` "What tessl should not grow").
- **Edge case**: `GpuRuntime` is `!Send` and `!Sync`; one runtime owns one device and one Metal 4 queue.
- **Edge case**: The first two consecutive wait timeouts do not poison the runtime; the third does (`src/runtime.rs`, recorded in `docs/limitations-and-known-issues.md` section 4.3).
- **Edge case**: `TESSL_HAZARD_BARRIERS=1` removes the always-on dispatch barrier and is documented as unsafe.
- **Edge case**: TensorOps kernels (`attn_prefill`, `encoder_attn_tiled_*`) have no off-device numeric check because `tools/msl_emu` cannot execute TensorOps.
- **Exclusion**: GPU tests are not run unattended in CI; the `gpu` and `bench` jobs are gated on `vars.HAS_METAL_RUNNER` and no runner is registered (`README.md` "Known Gaps").
