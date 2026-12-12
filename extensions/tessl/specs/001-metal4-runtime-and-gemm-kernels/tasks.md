# Tasks: 001 - Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder

## Phase 1: Runtime and Memory (Shipped)
- [x] [T-001] [US4] Provide the Metal 4 runtime with one device, one queue, shared events, a residency set and pooled buffers by `BufferKind` `src/runtime.rs` `src/tensor.rs` tests: cargo test --release --test shared_runtime -- --test-threads=1
- [x] [T-002] [P] [US4] Provide `SharedBuf` with synchronised host leases and zero-copy adoption into ojas-metal `src/shared_buf.rs` `src/shared.rs` tests: cargo test --release --test runtime_lease -- --test-threads=1
- [x] [T-003] [P] [US4] Charge pool allocations to an ojas budget through `PoolLedger` and recycle storage `src/pool_ledger.rs` `tests/pool_recycle_at_alloc.rs` `tests/stress_trim_concurrency.rs`
- [x] [T-004] [P] [US4] Refuse host access instead of blocking when the runtime is busy or re-entered `tests/host_access_fallible.rs` `tests/host_access_ban.rs`
- [x] [T-005] [P] [US1] Compile shaders ahead of time and embed the metallib so no file is needed at run time `build.rs` `tests/embedded_metallib.rs` `tests/build_artifact_contract.rs`

## Phase 2: GEMM Family (Shipped)
- [x] [T-006] [US1] Validate every GEMM operand before encoding: rank, extent, 16-byte alignment, runtime, dtype, shape and overlap `src/gemm.rs` `tests/gemm_ragged_shapes.rs` `tests/public_api_errors.rs`
- [x] [T-007] [P] [US3] Provide exact f32 and bf16-operand GEMM in NN, TN and NT layouts with TensorOps and simdgroup backends `src/gemm.rs` `kernels/matmul_tensorops.metal` `kernels/matmul_simdgroup.metal` `tests/gemm_correctness.rs`
- [x] [T-008] [P] [US3] Provide accumulate, epilogue and batched variants with exact-f32 epilogue and overwrite tests `src/gemm.rs` `tests/gemm_epilogue.rs` `tests/gemm_exact_f32_epilogue.rs` `tests/gemm_batched.rs`
- [x] [T-009] [P] [US3] Hold GEMM deterministic and fixed-order where promised `tests/gemm_determinism.rs` `tests/gemm_fixed_order.rs` `kernels/matmul_fixed_order.metal`
- [x] [T-010] [P] [US3] Cover short-M, small-M and flag-path shapes adversarially `tests/gemm_short_m_attack.rs` `tests/gemm_small_m.rs` `tests/gemm_flag_paths.rs`
- [x] [T-011] [P] [US3] Provide int8 and int4-weight GEMM pipelines `src/i8_pipeline.rs` `kernels/i8_w8a8.metal` `kernels/w4a8_tensorops.metal` `tests/gemm_i8.rs` `tests/w4a8.rs`

## Phase 3: NN Kernel Library (Shipped)
- [x] [T-012] [US1] Provide the typed validate-before-encode `nn` surface for RMSNorm, gated MLP, softcap, flash attention and quantized GEMV/embedding lookups `src/nn.rs` `tests/nn_kernels.rs` `tests/nn_adversarial.rs`
- [x] [T-013] [P] [US1] Refuse aliased operands and non-finite scalars `tests/nn_aliasing.rs` `tests/softcap_finite_adversarial.rs`
- [x] [T-014] [P] [US3] Check promoted kernels for exact values against CPU references `tests/promoted_numeric.rs` `tests/promoted_kernels.rs` `tests/quantized_gemv.rs`
- [x] [T-015] [P] [US3] Provide MLX Q4 and Q8 TensorOps GEMM with parity tests `kernels/gemm_q4_mlx_tensorops.metal` `kernels/gemm_q8_tensorops.metal` `tests/gemm_q4_mlx_tensorops.rs` `tests/gemm_q8_tensorops.rs`
- [x] [T-016] [P] [US3] Provide flash and tiled attention kernels with decode, rows and prefill tests `kernels/flash_attn_decode.metal` `kernels/attn_fa2.h` `tests/attention.rs` `tests/gqa_decode.rs`

## Phase 4: Verification Ladder (Shipped)
- [x] [T-017] [US2] Cross-check Rust tile geometry against Metal constants in a device-free test that proves it can fail `tests/audit_gemm_tiles.rs` tests: cargo test --release --test audit_gemm_tiles
- [x] [T-018] [P] [US5] Run device-free tests under a sandbox with exact per-entry counts and a completeness check `scripts/hosted_tests.sh` `scripts/hosted_tests.txt` `tests/hosted_completeness.rs` `tests/hosted_selection.rs`
- [x] [T-019] [P] [US5] Lint the MSL dialect and scan compiled kernels for fast-math hazards `src/bin/dialect_lint.rs` `scripts/check_kernel_ir.sh` `tests/check_kernel_ir_planted.rs` `tests/kernel_fast_math.rs`
- [x] [T-020] [P] [US5] Check kernels off-device with the C++ emulator against a PyTorch oracle `tools/msl_emu/check_qwen35.py` `tools/msl_emu/harness.cpp`
- [x] [T-021] [P] [US5] Check sibling checkouts and make a local run name every skipped step `scripts/check_siblings.sh` `scripts/ci_local.sh` `tests/check_siblings_script.rs` `tests/ci_local_python_stage.rs`
- [x] [T-022] [P] [US5] Perturb guards and inject faults to show the checks can fail `scripts/guard_break_it.sh` `scripts/fault_inject.sh` `tests/fault_injection_script.rs`

## Phase 5: Benchmark Evidence (Shipped)
- [x] [T-023] [US6] Measure with paired rounds and a documented protocol `src/bin/bench_paired.rs` `docs/benchmarking.md` `tests/bench_paired_cli.rs`
- [x] [T-024] [P] [US6] Require every kernel to be benchmarked or allowlisted with a reason `src/bin/kernel_coverage.rs` `bench/kernel_coverage_allowlist.txt` `tests/kernel_coverage.rs`
- [x] [T-025] [P] [US6] Label result files imported from another tree as unverified for this tree `bench/results/PROVENANCE.md`

## Phase 6: Open Work Recorded in README.md and docs/limitations-and-known-issues.md
- [ ] [T-026] [US5] Register a self-hosted Metal runner so the `gpu` and `bench` CI jobs run unattended (owner action recorded as ft-2ffbdcd5) `.github/workflows/ci.yml`
- [ ] [T-027] [P] [US6] Rerun the benches behind the 29 imported result files on this tree and replace or relabel them `bench/results/PROVENANCE.md` `src/bin/bench_gemm_sweep.rs` `src/bin/gemm_parity.rs`
- [ ] [T-028] [P] [US3] Add an off-device numeric check for the TensorOps attention kernels `attn_prefill` and `encoder_attn_tiled_*`, which the emulator cannot execute `tools/msl_emu/README.md` `kernels/attn_tiled.h` `kernels/encoder_attn.metal`
- [ ] [T-029] [P] [US5] Fix the documentation drift recorded in `docs/limitations-and-known-issues.md` section 5, including the `AGENTS.md` description of `HostLease` and decode ICB `AGENTS.md` `docs/README.md` `docs/limitations-and-known-issues.md`
