# Tasks: 001 - Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices

## Phase 1: One Backend Trait That Refuses by Default (Shipped)
- [x] [T-001] [US1] Define the Backend trait with refusing defaults and generate every forwarding wrapper from one method list, checked against the trait `ojas-core/src/backend.rs` tests: cargo test -p ojas-core --release
- [x] [T-002] [P] [US1] Select devices explicitly and return an error instead of substituting the CPU `ojas-device/src/lib.rs` `ojas-metal/tests/backend_contract.rs` `ojas-wgpu/tests/contract.rs`
- [x] [T-004] [P] [US1] Keep the HIP crate a copy probe rather than a Backend `ojas-hip/src/lib.rs`
- [x] [T-005] [P] [US1] Record one coverage row per Backend method `docs/op-coverage.md` `ojas-model/tests/reach/mod.rs`

## Phase 2: Exact Numerics (Shipped)
- [x] [T-006] [US2] Pin CPU reference outputs and prove thread-count independence `ojas-cpu/tests/exact_golden.rs` `ojas-cpu/tests/numerics.rs` `ojas-cpu/tests/numerical_invariants.rs` `ojas-cpu/tests/pool_stress.rs` tests: cargo test -p ojas-cpu --release
- [x] [T-007] [P] [US2] Implement libm-independent exact functions with committed pins `ojas-core/src/exp_exact.rs` `ojas-core/src/exp_exact_pins.txt` `ojas-core/src/tanh_exact.rs` `ojas-core/src/erf_exact.rs` `ojas-core/src/gelu_tanh.rs`
- [x] [T-008] [P] [US2] Keep the Fast tier separate and bounded by tolerance `ojas-simd/src/lib.rs` `ojas-cpu/tests/fast_fma.rs` `ojas-cpu/tests/attention_fast.rs`

## Phase 3: Budgets and Boundary Validation (Shipped)
- [x] [T-009] [US3] Charge outputs and scratch to a Budget before allocation and refuse with CapacityExceeded `ojas-core/src/budget.rs` `ojas-cpu/tests/budget_inputs.rs` `ojas-cpu/tests/budget_scratch.rs` `ojas-cpu/tests/redteam_linear_budget.rs`
- [x] [T-010] [P] [US3] Validate shapes and dtypes once in pure validators shared by every backend `ojas-core/src/shapes.rs` `ojas-core/src/spatial.rs` `ojas-cpu/tests/attention_dims.rs` `ojas-metal/tests/attention_dims.rs` `docs/shape-contract.md`
- [x] [T-011] [P] [US3] Refuse non-finite operands on the CPU reference `ojas-cpu/tests/softmax_collapse.rs` `ojas-cpu/tests/attention_masked_nonfinite.rs`
- [x] [T-012] [P] [US3] State the bf16 policy of each op in one autocast layer `ojas-core/src/autocast.rs` `docs/dtype-policy.md`

## Phase 4: Parity Against the Reference and External Oracles (Shipped)
- [x] [T-013] [US4] Provide a shared backend parity harness and kernel sources `ojas-kernels/src/harness.rs` `ojas-metal/tests/backend_parity.rs`
- [x] [T-014] [P] [US4] Hold backends to f64 rows and PyTorch golden fixtures `ojas-oracle/tests/golden.rs` `ojas-oracle/tests/encoder_golden_cpu.rs`

## Phase 5: Gates That Name What Did Not Run (Shipped)
- [x] [T-015] [US5] End the local gate "ci:local INCOMPLETE" (exit 3) when an optional toolchain is missing, and prove it with stubbed tools `scripts/ci_local.sh` `scripts/ci_local_test.sh` tests: ./scripts/ci_local_test.sh
- [x] [T-016] [P] [US5] Refuse a bare ignore attribute and an unlisted skip `scripts/check_ignore_reasons.sh` `scripts/check_skips.sh` `scripts/skip_counts.txt` `ojas-test-support/src/skip.rs`
- [x] [T-017] [P] [US5] Check the sibling layout, tracked targets and ojas-only formatting `scripts/check_siblings.sh` `scripts/check_tracked_targets.sh` `scripts/fmt_check.sh`
- [x] [T-018] [P] [US5] Check licenses, advisories, bans and sources `deny.toml` `.github/workflows/test.yml`
- [x] [T-019] [US5] Run the spec gate from the local entry point `scripts/ci_local.sh` `specs/README.md` tests: devcouncil spec validate --all --strict

## Phase 6: Open Work Recorded in tasks/
- [ ] [T-020] [US5] Make main CI green again (fmt, sitegen check, Linux tests), per `tasks/gp-ci-main-green.md` (status ready; current CI state not re-checked) `tasks/gp-ci-main-green.md` `.github/workflows/test.yml`
- [ ] [T-022] [P] [US1] Turn the HIP copy probe into a Backend `tasks/gp-hip-backend.md` `ojas-hip/src/lib.rs`
- [ ] [T-023] [P] [US2] Add bf16 accumulation on CPU and wgpu and state its divergence bound `tasks/gp-bf16-compute-tier.md` `docs/dtype-policy.md`
- [ ] [T-024] [P] [US3] Give out-of-memory its own error class `tasks/gp-oom-error-class.md` `ojas-core/src/error.rs`
- [ ] [T-025] [P] [US3] Close the soundness items on the SIMD safe API `tasks/gp-simd-safe-api-soundness.md` `ojas-simd/src/lib.rs`
- [ ] [T-026] [P] [US2] Close the exact-libm determinism items `tasks/gp-exact-libm-determinism-and-tape-capi-hardening.md` `ojas-core/src/exp_exact.rs`
- [ ] [T-027] [P] [US5] Close the test-suite integrity items `tasks/gp-test-suite-integrity.md` `scripts/check_skips.sh`
