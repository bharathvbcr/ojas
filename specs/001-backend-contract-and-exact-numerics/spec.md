# Feature: 001 - Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices

**Status**: Active Specification | **Canonical Owner**: ojas (`github.com/bharathvbcr/ojas`) | **Implementation State**: Shipped for the CPU reference backend, the Metal extension adapter, wgpu and the explicit device layer; HIP is a copy probe; open work is listed in Phase 6 of `tasks.md`.

## 1. Problem Statement & Motivation

ojas is a deterministic, training-first framework in Rust whose compute substrates (a CPU reference backend, plus tessl's Metal 4 runtime, wgpu and HIP as extensions) plug in behind one `Backend` trait (`README.md`, `AGENTS.md` "Layout"). A private CUDA extension exists outside this repository, and ojas never depends on it. Mainstream frameworks hide three things that make training results unreproducible and failures undiagnosable: a silent CPU fallback when a device is missing, reductions whose order depends on thread count, and memory that is clamped or swapped instead of refused. This specification covers the contract that prevents each, owned once in `ojas-core` and enforced by every backend.

Failure modes this specification prevents (each is an invariant in `AGENTS.md`, "Invariants a change must keep"):

- A GPU backend that cannot run an op computing it on the host behind the caller's back; it must return `OjasError::Unsupported` or another explicit error.
- A reduction under `Numerics::Exact` whose bits depend on the thread count, the tiling or the machine.
- An allocation that is clamped or silently shrunk; going over a `Budget` is `OjasError::CapacityExceeded`.
- A malformed call that one backend accepts and another refuses with a different error: shapes and dtypes are checked by the pure `ojas_core::*_dims` validators before any backend reserves memory or dispatches.
- Non-finite operands propagating through the CPU reference instead of returning `OjasError::NonFinite`.
- A duplicated kernel or duplicated generic logic in an extension (`tessl`, `sparsl`) or backend crate drifting from the canonical one.

This specification describes the repository as it ships at commit `4a0d65b` on `main`. The working tree of `research/ojas` carries about 143 uncommitted files from other sessions (docs, site, crate READMEs); nothing here depends on them, and none was read as shipped behaviour. It does not specify training loops, the autograd tape or the Go surface; those are in `specs/002-training-stack-and-go-surface`.

## 2. User Stories & Acceptance Scenarios

### US1: A backend that cannot run something says so (Priority: P1)

As a caller selecting a device, I get an explicit error when the device cannot open or an op is unsupported, never a quiet CPU computation.

**Acceptance Scenarios**:
- **Scenario 1: Unsupported ops refuse by default**
  - **Given** a `Backend` method a backend does not override
  - **When** the method is called
  - **Then** the trait default returns `OjasError::Unsupported`, and the harness lists in `ojas-core/src/backend.rs` (`the_method_list_names_every_trait_method`, `every_call_reaches`, `default_framework_ops_refuse_and_sync_succeeds`) fail if the method list and the trait disagree.
- **Scenario 2: Device selection is explicit**
  - **Given** a request for Metal, wgpu or CUDA on a host where it cannot initialise
  - **When** the backend or `ojas-device` selection is constructed
  - **Then** an error is returned and no CPU backend is substituted (`ojas-device/src/lib.rs`; `ojas-metal/tests/backend_contract.rs`, `ojas-wgpu/tests/contract.rs`).

### US2: Exact numerics are bit-identical across thread counts (Priority: P1)

As a researcher, I get the same bits for the same inputs under `Numerics::Exact` regardless of thread count, scheduling or machine.

**Acceptance Scenarios**:
- **Scenario 1: Pinned goldens and thread-count independence**
  - **Given** the CPU reference backend
  - **When** its golden, determinism and stress tests run with different thread counts
  - **Then** the outputs match the pinned bits (`ojas-cpu/tests/exact_golden.rs`, `ojas-cpu/tests/numerics.rs`, `ojas-cpu/tests/numerical_invariants.rs`, `ojas-cpu/tests/pool_stress.rs`).
- **Scenario 2: Exact math functions are pinned**
  - **Given** the libm-independent exact functions in `ojas-core` (`exp_exact`, `tanh_exact`, `erf_exact`, `gelu_tanh`)
  - **When** their tests run
  - **Then** they match the committed pins (`ojas-core/src/exp_exact_pins.txt`, `ojas-core/src/exp_exact.rs`).
- **Scenario 3: Fast is a separate, bounded tier**
  - **Given** `Numerics::Fast`
  - **When** Fast kernels are compared with Exact
  - **Then** they agree within the documented tolerance rather than bit for bit (`ojas-cpu/tests/fast_fma.rs`, `ojas-cpu/tests/attention_fast.rs`).

### US3: Budgets refuse and boundaries validate (Priority: P1)

As an operator, I get `CapacityExceeded` rather than a clamp, and every backend rejects the same malformed call with the same variant and op name.

**Acceptance Scenarios**:
- **Scenario 1: Over-budget allocations refuse**
  - **Given** a `Budget` smaller than an op's outputs plus scratch
  - **When** the op is called on the CPU, Metal or wgpu backend
  - **Then** the call returns `OjasError::CapacityExceeded` before allocating (`ojas-core/src/budget.rs`, `ojas-cpu/tests/budget_inputs.rs`, `ojas-cpu/tests/budget_scratch.rs`, `ojas-cpu/tests/redteam_linear_budget.rs`).
- **Scenario 2: Shared pure validators**
  - **Given** a malformed shape or dtype
  - **When** any backend is called
  - **Then** the `ojas_core::*_dims` validator returns the same `OjasError` variant (`ojas-core/src/shapes.rs`; `ojas-cpu/tests/attention_dims.rs`, `ojas-metal/tests/attention_dims.rs`).
- **Scenario 3: Non-finite operands are refused on the CPU**
  - **Given** NaN or infinity in an operand
  - **When** a CPU op runs
  - **Then** it returns `OjasError::NonFinite` (`ojas-cpu/tests/softmax_collapse.rs`, `ojas-cpu/tests/attention_masked_nonfinite.rs`).

### US4: Backends are held to the CPU reference and to external oracles (Priority: P2)

As a backend author, I can prove a Metal, wgpu or SIMD kernel against the CPU reference and against f64 or PyTorch goldens.

**Acceptance Scenarios**:
- **Scenario 1: Parity harness and golden fixtures**
  - **Given** the shared harness in `ojas-kernels` and the fixtures in `ojas-oracle`
  - **When** the oracle and backend parity tests run
  - **Then** each backend matches the reference within its stated tolerance (`ojas-oracle/tests/golden.rs`, `ojas-oracle/tests/encoder_golden_cpu.rs`, `ojas-metal/tests/backend_parity.rs`, `ojas-kernels/src/harness.rs`).
- **Scenario 2: No duplicate kernels in extensions**
  - **Given** an op that tessl already implements
  - **When** `ojas-metal` maps it
  - **Then** it calls tessl's kernel rather than carrying its own `.metal` copy; where both repos carry the same op, convergence needs its own parity gate (`AGENTS.md`).

### US5: Verification gates fail loudly and name what was not run (Priority: P2)

As a maintainer, I can run one local gate whose verdict distinguishes a full pass from a pass with unrun steps.

**Acceptance Scenarios**:
- **Scenario 1: Verdict lines**
  - **Given** `scripts/ci_local.sh` with a missing optional toolchain (the gotip, dated nightly or MSRV toolchain)
  - **When** the script finishes
  - **Then** it prints `ci:local INCOMPLETE (...)` and exits 3 rather than `ci:local OK`, and a self-test proves this with stubbed tools (`scripts/ci_local.sh`, `scripts/ci_local_test.sh`).
- **Scenario 2: Ignore reasons and skip counts**
  - **Given** an `#[ignore]` without a reason, or a skip that is not on the allowlist
  - **When** `scripts/check_ignore_reasons.sh` or `scripts/check_skips.sh` runs
  - **Then** it fails (`scripts/check_ignore_reasons.sh`, `scripts/check_skips.sh`, `scripts/skip_counts.txt`, `ojas-test-support/src/skip.rs`).

## 3. Success Metrics & Testability Criteria

- **SC-001**: `scripts/ci_local_test.sh` passes against the real `ci_local.sh` in a stubbed fixture. Run during authoring on 2026-11-28 after the spec-gate step was added: 66 `ok:` lines and the final line `ci_local_test OK`.
- **SC-002**: `ojas-core/src/backend.rs` contains the tests `the_method_list_names_every_trait_method`, `every_call_reaches` and `default_framework_ops_refuse_and_sync_succeeds` (names read from `AGENTS.md` and confirmed by `rg` for the first).
- **SC-003**: `cargo test --workspace --release --no-fail-fast -- --test-threads=1` is the CI form of the workspace suite (`AGENTS.md` "Commands"). It was not run during authoring; this specification states no test count, because `docs/status.md` itself records that its recorded counts had no measured source.
- **SC-004**: `cargo clippy --workspace --all-targets -- -D warnings` and `scripts/fmt_check.sh` are gates in `scripts/ci_local.sh`; neither was run during authoring.
- **SC-005**: Library crates other than the documented exceptions set `#![forbid(unsafe_code)]`; `ojas-hip` lifts it only under a device feature, `ojas-simd` and `ojas-device` use `deny(unsafe_code)` with local allowances, `ojas-gusset-engine` contains `unsafe` (`AGENTS.md`).
- **SC-006**: A performance claim needs a committed benchmark under `bench/results/` against the strongest baseline with noise reported (`AGENTS.md` "Claims and evidence"). No performance number is a requirement of this specification.
- **SC-007**: `devcouncil spec validate --all --strict`, run from the repository root, exits zero (wired into `scripts/ci_local.sh`).

## 4. Edge Cases & Exclusions

- **Exclusion**: ojas builds only beside its sibling checkouts (`../tessl`, `../../devtools/gusset`) and cannot build from a git worktree; `scripts/check_siblings.sh` reports a missing layout before cargo fails with a manifest error.
- **Exclusion**: bf16 accumulation exists on Metal behind an opt-in; CPU and wgpu sum in f32 (`README.md` "What does not run yet").
- **Exclusion**: Mac inference engines (prefill and decode, ICB, quantization, KV caches) are tessl's product; ojas does sampling and evaluation only.
- **Exclusion**: `ojas-hip` is a copy probe and not a `Backend`.
- **Edge case**: A global process-wide readback counter was replaced by a `Budget`-scoped one (`Budget::device_readbacks()`) to remove cross-thread races in tests (`docs/status.md`).
- **Edge case**: Release builds keep `overflow-checks = true` and `panic = "unwind"` (`Cargo.toml`), so size arithmetic must be checked and refuse rather than panic.
- **Exclusion**: Windows is not built in CI; the only recorded check is an `ojas-device` `cargo check` (`README.md` modularity note).
