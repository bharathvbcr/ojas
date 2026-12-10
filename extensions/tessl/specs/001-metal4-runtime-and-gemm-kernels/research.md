# Technical Research & Alternatives

## 1. Options Evaluated

Each decision is recorded in the repository; the source is cited so it can be re-read.

- **Metal 4 only versus keeping the classic command-queue path.** The classic `MTLCommandQueue` path was pruned from `Cargo.toml` features and from the code; encode uses `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` and `MTLResidencySet`. Faults arrive through `MTL4CommitFeedback` because `MTL4CommandBuffer` has no status (`Cargo.toml` comments; `AGENTS.md`).
- **No CPU fallback.** A silent CPU path would make every GPU benchmark meaningless; without a Metal 4 device nothing runs (`README.md` "Known Gaps").
- **Ownership split with ojas.** tessl owns the runtime, allocator pools, `SharedBuf`, GEMM and kernel library and per-op training kernels; ojas owns `Tensor`-level framework types, the autograd tape, optimizers, whole training steps, and IO parsers. The IO retirement (tessl's own safetensors, JSON and NPY parsers removed, re-exporting `ojas_io`) was an owner decision of 2026-11-01 completed 2026-11-02 (`docs/io-ownership.md`).
- **GEMM operand alignment of 16 bytes.** The cooperative, accumulate, epilogue and batched entries once demanded 64 bytes; the doc comment on `GEMM_VIEW_ALIGN` in `src/gemm.rs` records that this was not a hardware requirement and that 16 bytes is the documented contract, not a measured floor. The probe output is `bench/results/gemm_align_probe_m5pro.txt`.
- **Cooperative TensorOps `matmul2d` versus portable simdgroup GEMM.** `GemmBackend::TensorOps` selects the MPP kernel and `GemmBackend::Simdgroup` the portable one; TensorOps availability is gated at runtime by `GpuRuntime::has_tensorops()` (`src/gemm.rs`, `src/runtime.rs`).
- **Static audit instead of a convention for tile geometry.** The Rust `TileGeom` constants and the Metal `SM`/`SN` constants are cross-checked mechanically because the type system cannot express the relationship; a mismatch leaves output tiles unwritten (`docs/verification.md` section 1).
- **Retired check kept honest.** The audit's `BKC` half was retired once it could no longer fail; `docs/verification.md` section 1 records this as the reason a check that cannot fail is treated as broken.
- **Hosted CI cannot run shaders.** On `macos-26` runners the Metal Toolchain installs and every kernel compiles, but the device probe fails. The design response is the sandbox that hides the device (`scripts/hosted_tests.sh`) and a manifest with exact counts, rather than skipping the checks (`README.md` "Known Gaps").
- **Dependency policy.** The only dependencies are the objc2 trio and the two ojas path crates; no new dependency is proposed.

## 2. Benchmarks & Memory Impact

Committed evidence exists, with a provenance caveat. This specification states no performance number and sets no performance requirement; it cites the files so a reader can open them.

- `bench/results/` holds JSON, TXT and SVG results; GEMM-related files include `gemm_parity_grid_m5pro.json`, `gemm_speed_ladder_m5pro.json`, `gemm_speed_ladder_m5pro_b.json`, `gemm_speed_bf16_confirm_m5pro.json`, `gemm_sweep_m5pro_f32_bf16.json`, `gemm_speed_bf16_vs_torch215_m5pro_verdict.txt`, `gemm_align_probe_m5pro.txt` and `kernel_coverage_gemm_m5pro.txt`.
- `bench/results/PROVENANCE.md` states that 29 listed files were imported from a nested copy of the crate and describe that copy's code, not this tree; it tells readers to treat their numbers as unverified for this tree until the owning bench is rerun. Among the 29 are `gemm_parity_grid_m5pro.json`, `gemm_speed_ladder_m5pro.json`, `gemm_speed_ladder_m5pro_b.json`, `gemm_speed_bf16_confirm_m5pro.json` and `kernel_coverage_m5pro.json`. Files not in that list were not labelled imported, but this specification did not check each against the current kernels.
- Methodology (paired rounds, noise-floor pitfalls, stale-binary and traversal-order pitfalls, the dispatch floor) is in `docs/benchmarking.md`; the harness is `src/bin/bench_paired.rs`.
- `tasks/` briefs name the shapes where bf16 GEMM was below parity against an older PyTorch MPS; `docs/limitations-and-known-issues.md` section 4.4 says those numbers are dated 2026-09-01 and must not be quoted without a rerun.

## 3. Test Evidence Gathered While Authoring

- `scripts/check_siblings.sh` printed `siblings ok` on 2026-11-28.
- The device-free audit and API-error tests were started with `cargo test --release --test audit_gemm_tiles --test public_api_errors`; the outcome is recorded in `verification.md`.
- `scripts/hosted_tests.sh` was attempted from outside the repository root and failed because it does not change into the repository (`could not find Cargo.toml`); it was not rerun from the root because this session could not change directory. That is a limitation of the session, not evidence about the script.

## 4. Unverified

- Every device test: no GPU job, `scripts/ci_local.sh`, benchmark or model-parity test was run during authoring.
- The latest results of the CI jobs on GitHub were not queried.
- All numbers in `bench/results/`: none were reproduced; imported files are labelled unverified for this tree by the repository itself.
- `docs/developer-guide.md` and `docs/limitations-and-known-issues.md` were read at tessl `fba6fc0` plus a dirty tree; HEAD at authoring is `e599169`, with later merges (kernel-check and dequant fault-buffer test commits). Their line citations may have moved, so this specification cites files and symbols, not line numbers.
- Which kernels accept f16 operands was not enumerated in the source documents and was not checked here.
- `AUDIT_REPORT.md`, `BRANCH_REPORT.md`, `BUILD_REPORT.md` and `tasks/` are git-ignored working files on this checkout; they are not on GitHub, so tasks derived from them cannot be re-read from a fresh clone.
- Several tessl worktrees exist (`research-tfm3/tessl-bf16` on `gp/timesfm3-bf16` has uncommitted files, and a Claude agent worktree under `.claude/worktrees/`); their content was not read.
- `../ojas` has 143 uncommitted files from another session at authoring; tessl builds against that working tree, so a tessl test result is a result against whatever ojas holds at that moment.
