# Limitations and known issues

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page lists what ojas does not do, where it is restricted, and what is recorded as broken or open. It is a snapshot, not a status board. Every issue is dated by the document that recorded it, and the wording "as recorded in X on DATE; not re-run" means this page did not re-execute the check. Nothing here was built or tested while writing it. Sibling repositories: tessl at fba6fc0 (4 dirty files), sparsl at 27f0500 (clean).

Evidence labels: **verified** means read in code or in a dated report; **inferred** means deduced; **(unverified)** means not checked.

Related pages: [why-ojas](why-ojas.md), [getting-started](getting-started.md), [using-ojas](using-ojas.md), [specifications](specifications.md), [for-ai-agents](for-ai-agents.md), and the guide [README](README.md).

## 1. Backend coverage

The canonical per-method table is [op-coverage.md](../op-coverage.md) (<!--cap:backend.total-->175<!--/cap--> trait methods, one row each, verified from `docs/data/capabilities.json`). This section gives the shape of the gaps, not the cells.

| Backend | Compute | The main limits |
| :--- | :--- | :--- |
| CPU (`CpuBackend`) | <!--cap:backend.cpu.implemented-->159<!--/cap--> of <!--cap:backend.total-->175<!--/cap--> overrides (the remaining <!--cap:backend.cpu.defaults-->16<!--/cap--> are non-refusing trait defaults); every trait method computes (`ojas-cpu/src/backend.rs` has no `Unsupported`) | Slowest backend for GPU-sized work. bf16 accumulation is not available (README.md:69; see section 3) |
| Metal (macOS only) | <!--cap:backend.metal.implemented-->120<!--/cap--> of <!--cap:backend.total-->175<!--/cap--> overrides (`docs/data/capabilities.json`) | Causal forward head dim up to <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap-->, general/backward head dim up to <!--cap:attention.metal_general_max_head_dim-->256<!--/cap-->, refusing trait default (<!--cap:backend.metal.refusing_code_list-->`abs_backward`, `abs_forward`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `clamp_backward`, `clamp_forward`, `div_backward`, `div_forward`, `dropout_backward`, `dropout_forward`, `exp_backward`, `exp_forward`, `group_norm_backward`, `huber_loss_backward`, `huber_loss_forward`, `kl_div_backward`, `kl_div_forward`, `l1_loss_backward`, `l1_loss_forward`, `log_backward`, `log_forward`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `mse_loss_backward`, `mse_loss_forward`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `pow_backward`, `pow_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `sqrt_backward`, `sqrt_forward`, `sub_backward`, and `sub_forward`<!--/cap-->), several data-dependent refusals, macOS and Metal 4 only |
| wgpu | <!--cap:backend.wgpu.implemented-->114<!--/cap--> of <!--cap:backend.total-->175<!--/cap--> overrides: training and decode for the nanolab GPT; the Qwen3.5 hybrid ops (conv1d + SiLU, gated RMSNorm, partial RoPE, sigmoid, GDN log decay, chunked GDN) at a tolerance, not bits, with a Tape layer test; no SAM or encoder ops, no Qwen3.5 `TapeStepProvider` run on it | Refuses the ops listed below by name; head dim at most <!--cap:attention.wgpu_max_head_dim-->256<!--/cap-->; CPU adapters refused unless opted in |
| HIP | None. `ojas-hip` is a copy probe, not a `Backend` | Planned only |

### 1.1 CUDA

A private CUDA extension exists outside this repository and is not part of it; ojas never depends on it.

### 1.2 wgpu: no encoder or spatial ops (the hybrid ops are implemented)

- The 52 ops of `SAM_AUTOCAST_POLICY` (spatial ops, LayerNorm, erf GELU, linear bias, broadcast ops, softmax backward and so on) are the trait's refusing default and return `OjasError::Unsupported` under their own names (`ojas-wgpu/README.md:82`; `docs/op-coverage.md:137`). The test that pins this is `ojas-wgpu/tests/sam_ops_refused.rs` (`ojas-wgpu/README.md:121`). `MaxPool2d` is "Unsupported" for wgpu in the op table (docs/op-coverage.md:123).
- Qwen3.5 hybrid ops are implemented on wgpu (card ft-353fa922): `causal_conv1d_silu`, `gated_rms_norm`, `rope_partial`, `sigmoid`, `gdn_log_decay` and `chunked_gdn`, forward and backward, as WGSL (`ojas-kernels/src/wgsl/hybrid.wgsl`, `gdn.wgsl`, `pointwise.wgsl`). They match the CPU to a tolerance, not bit for bit (WGSL `exp`, tree sums, FMA contraction); the gated delta rule's bound is 2e-4 peak-relative. Limits: the gated delta rule takes key and value dims up to 256, and its backward refuses (`CapacityExceeded`, before allocating) when its state replay buffer, `B * H * min(T, 64) * Dk * Dv * 4` bytes, passes the device's binding size (B * H at most 32 at 128 x 128 on default limits). A linear-attention layer built from these ops matches the CPU Tape in `ojas-model/tests/wgpu_hybrid_tape.rs`. What is not claimed: a full Qwen3.5 training step through `TapeStepProvider` on wgpu (no test), throughput, and any adapter other than the one the lane's verify ran on (an Apple GPU through the Metal HAL).
- Adapter and attention limits: a CPU adapter (lavapipe, SwiftShader) is refused unless `OJAS_WGPU_ALLOW_CPU_ADAPTER=1` (`ojas-wgpu/README.md:83`). Attention refuses head dim above 256 with `UnsupportedHeadDim`, and the kw run left wgpu at 256 on purpose because WebGPU only guarantees 256 invocations per workgroup (BUILD_REPORT-kw-2026-11-22.md (a local session report at the repo root; gitignored, `.gitignore:166-170`, so not in a clone), card ft-0ae1027f).
- **Open bug, as recorded in tasks/gp-wgpu-folded-grid-tails.md (status ready, severity high; card undated; not re-run):** `norm_partial` and `sum_partial` have no tail guard on a folded grid, so the global grad norm can drop a chunk at Qwen3.5-2B embedding size. A capped-limit test harness exists (`ojas-wgpu/tests/folded_grid.rs:1-12`) and a 2 GiB test is ignored (`ojas-wgpu/tests/folded_grid.rs:236`); the card itself says the criteria are not closed (commit 7003f66 subject, "criteria 1 and 3 not closed").

### 1.3 HIP

`ojas-hip` is a copy probe: `copy_roundtrip` (`ojas-hip/src/lib.rs:84`), no `Backend` impl (no `impl Backend for` hit in `ojas-hip/src`). The user recorded on 2026-10-08 that it will become a full backend on ROCm (docs/backends.md:165); the card is status backlog (tasks/gp-hip-backend.md). The `hip` feature is never built in CI because `hip-runtime-sys` 0.1.2 panics without `hip/hip_runtime_api.h` (`.github/workflows/test.yml:264-268`), and the local script skips HIP on macOS (`scripts/ci_local.sh`, "ojas-hip check: not applicable on macOS").

### 1.4 Metal

- **Refusing methods.** On main, Metal overrides <!--cap:backend.metal.implemented-->120<!--/cap--> of <!--cap:backend.total-->175<!--/cap--> `Backend` methods; the refusing trait default is <!--cap:backend.metal.refusing_code_list-->`abs_backward`, `abs_forward`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `clamp_backward`, `clamp_forward`, `div_backward`, `div_forward`, `dropout_backward`, `dropout_forward`, `exp_backward`, `exp_forward`, `group_norm_backward`, `huber_loss_backward`, `huber_loss_forward`, `kl_div_backward`, `kl_div_forward`, `l1_loss_backward`, `l1_loss_forward`, `log_backward`, `log_forward`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `mse_loss_backward`, `mse_loss_forward`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `pow_backward`, `pow_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `sqrt_backward`, `sqrt_forward`, `sub_backward`, and `sub_forward`<!--/cap--> (and `autocast_region` is a trait default on every backend).
- **Data-dependent refusals ("Partial").** Examples: `conv2d_forward` refuses dilation other than 1 and groups other than 1 or depthwise; `chunked_gdn_forward` needs key dim 128 and a value dim that is a multiple of 16; `dequant_affine_bf16` refuses an operand window at a non-zero byte offset; an upload of a mapped buffer that is not a tessl `SharedBuf` is refused (docs/op-coverage.md, the UMA warning's 2026-11-02 update) (docs/op-coverage.md rows 266, 276 and 301).
- **Head dim & GQA.** Metal causal attention forward runs up to head dim <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> (`METAL_MAX_HEAD_DIM`); the backward, cached attention, and general attention kernels stop at <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> (`METAL_MAX_GENERAL_HEAD_DIM`), returning `UnsupportedHeadDim` above those limits. <!--cap:attention.gqa_training-->Training and eval both support grouped-query attention (n_head a multiple of n_kv_head); nanolab's default is multi-head.<!--/cap-->
- **Optional `sparsl` extension.** `sparsl` is <!--cap:extensions.sparsl.status-->optional; not wired into any ojas workspace manifest<!--/cap-->.
- **Deferred faults.** Metal and wgpu report a non-finite fault at the next sync point, not at the op that produced it, so a fault in op A surfaces on the next `sync`, `download` or `clip_grad_norm`, naming the first faulting op in recording order. A raw `Tensor::to_host` does not report or clear it. Faults are per backend, not per caller; callers needing isolation open one backend each (docs/metal-deferred-faults.md:§2, items 2-4 and §2.1). An encode error discards the whole open command buffer and loses other calls' pending faults (docs/metal-deferred-faults.md:342, §9.2, "An encode error discards earlier work"). Phase B is implemented; its remaining gaps are upload waits above 64 KiB for F32 or BF16 and an un-remeasured memory-cap wait split at 124M (docs/metal-deferred-faults.md:431-436, §9.4). The 2026-11-16 dated note says many file:line citations in §§1-8 have drifted (docs/metal-deferred-faults.md:7).
- **Platform.** The `ojas-metal` crate builds a stub whose `MetalBackend::new` returns `OjasError::Unsupported` on any non-macOS target or without the `metal` feature (ojas-metal/Cargo.toml:3-12; ojas-metal/src/lib.rs:59). Selecting Metal with no device fails closed; there is no CPU fallback (README.md:37).
- **CI never runs the real Metal tests.** Linux builds the stub and the macOS job uses `--exclude ojas-metal` (section 6).

## 2. Models

| Model | Status | Evidence |
| :--- | :--- | :--- |
| nanolab GPT | Trains on CPU, Metal, wgpu | docs/op-coverage.md:309 (test names cited there; not re-run) |
| Qwen3.5 (text tower) | CPU and Metal through `TapeStepProvider`; not wgpu | README.md:64, docs/op-coverage.md:310 |
| Toy image MLP | CPU and Metal; the Metal test is `#[ignore]`d | docs/op-coverage.md:311 |
| CNN, ViT | Not on main. The table says "not yet" (vision cards ft-4f11ce5a, ft-96023b34, ft-7f4f2d87) | README.md:66 |
| Qwen3.5 above 2B | Not supported: GDN value-head grouping, untied head, newer config keys and a bf16 memory model are open | tasks/gp-qwen35-above-2b.md:3-4 (title, status backlog) |

- **CNN and ViT.** The kw run (2026-11-22) moved the vision cards to review on unmerged branches: tanh, reduce ops, frozen-input dW, avg pool, BatchNorm2d and a Metal bilinear backward. It records **NOT MET**: torch goldens, LeNet and ResNet runs, bench rows, the im2col budget-peak test and the ViT golden; BatchNorm running statistics are not bit-identical to CPU by design (f32 tree on Metal, f64 on CPU; measured gap 4.8e-7) (BUILD_REPORT-kw-2026-11-22.md, cards ft-4f11ce5a and ft-96023b34). The SAM-oriented ops (conv2d, attention variants, group norm and others) do exist on CPU and Metal (docs/op-coverage.md:121-123).
- **Qwen3.5 coverage.** Measured and gated at 2B-Base (bench/results/2026-10-15-qwen35-2b-tape-gate/README.md:4) and the tiny fixtures. `ojas-qwen35` is macOS only (`ojas-qwen35/src/lib.rs:27`, `#![cfg(target_os = "macos")]`) and has no training step (`ojas-qwen35/src/lib.rs:1-12`). Its Metal GPU tests are `#[ignore]`d with reason "opens a Metal runtime; run in the GPU window" (`ojas-qwen35/tests/gpu_tape_provider.rs:419`), so a default test run does not exercise them; the g22 run noted they "were not run" (BUILD_REPORT-g22-2026-11-22.md (a local session report at the repo root; gitignored, `.gitignore:166-170`, so not in a clone)).
- **Quantised frozen bases.** A resident q8 base exists on the Tape (`Rec::LinearQ`, docs/status.md, 2026-11-02 to 2026-11-16 table); the card for the stage-2 resident base is backlog (tasks/gp-ft-quantized-stage2-resident-base.md).
- **Other base architectures** are card gp-ft-other-base-architectures, backlog.

## 3. Performance versus PyTorch

Read the sources, not this summary: [bench-gpu-vs-torch.md](../bench-gpu-vs-torch.md), [bench-cpu-vs-torch.md](../bench-cpu-vs-torch.md), and the run folders under `bench/results/`.

- **Direction only.** The README states the GPU comparison against torch MPS was "measured under heavy external GPU load, so only direction is verified" and that ojas "is slower on most rows" (README.md:75-76). In round 5 (torch 2.13.0, the latest paired round it names), a nanolab block forward plus backward read 1.07x [0.96-1.16] on Metal and 0.50x [0.49-0.56] on wgpu, both flagged "noisy - not quoted" (README.md:76, citing bench/results/2026-10-02-r5/summary.md:69,122). Round 1 read 0.37x and 0.18x. Treat these as dated (2026-10-01 and -02) and not representative of the current tree.
- **Noise caveats the docs carry.** docs/bench-gpu-vs-torch.md says "Every row is 'noisy - not quoted'" for a run where another process kept the GPU 54 to 79 percent busy (docs/bench-gpu-vs-torch.md:135-136) and that some rows swing up to 20 percent between runs (docs/bench-gpu-vs-torch.md:240). The CPU doc says to read columns against each other, not as absolute speeds, at load average 21 to 33 (docs/bench-cpu-vs-torch.md:137).
- **Leads are narrow and conditional.** Metal attention backward at head dim 64 and Metal AdamW led in noisy rounds (README.md:77). The `clip_grad_norm` lead is against torch 2.13 to 2.14 only; torch 2.15 fixed that kernel (README.md:77; docs/bench-gpu-vs-torch.md:71).
- **No bf16 accumulation on CPU or wgpu.** Metal has opt-in full bf16 accumulation (`MetalBackend::with_bf16_accumulation`); CPU and wgpu sum in f32 (README.md:69, "What does not run yet"). Muon runs Newton-Schulz in f32 by default; bf16 is opt-in via `Ns5Precision::Bf16` (docs/op-coverage.md:79).
- **Test counts come from one recorded run.** The counts in docs/data/test-runs.json come from one recorded run, at a9c807b on 2026-12-05, whose logs are kept outside the repository (docs/status.md, "Current test counts"). It replaced earlier records taken before the public cut (not in this repository), the oldest a 2026-11-01 record that had no surviving source.

## 4. Platform constraints

- **Sibling layout is mandatory.** ojas path-depends on tessl and gusset outside the repository: `ojas-metal`, `ojas-qwen35` and `ojas-cluster` on `../../tessl`, `ojas-gusset-engine` and `ojas-capi` on `../../../devtools/gusset/crates/gusset` (scripts/check_siblings.sh:4-8; AGENTS.md:37; `ojas-cluster/Cargo.toml:21` declares it as an optional dependency). The checkout must sit at `.../research/ojas` beside `.../research/tessl` and `.../devtools/gusset` (.github/workflows/test.yml:3-11). Cargo reads tessl's manifest on every OS, even though the dependency is macOS-only.
- **No build from a git worktree.** `scripts/check_siblings.sh` stops in a linked worktree: "ojas cannot be built from a worktree, at any path" (scripts/check_siblings.sh:46-56), because `../../tessl` resolves to nothing there. The error cargo would give names the wrong cause (scripts/check_siblings.sh:20-22: an agent read it as an MSRV failure for most of an hour). Parallel work therefore needs a separate clone with its own sibling layout (inferred from the script).
- **macOS-only crates.** `ojas-qwen35` is gated `cfg(target_os = "macos")`; `ojas-metal` is a stub elsewhere (section 1.4); the Metal path needs Apple Silicon with Metal 4 (AGENTS.md:31; README.md:82 records the host as an Apple M5 Pro, macOS 27). I did not find a code check of a minimum OS or GPU family in ojas itself; that requirement is enforced in tessl (unverified).
- **Toolchains.** The workspace `rust-version` is 1.100 (Cargo.toml:35), set by owner override on 2026-11-12 (AGENTS.md MSRV bullet). Go is 1.27.x in CI (test.yml env `GO_VERSION`). Rust 1.100 changed Cargo's build-dir layout: test binaries are under `target/<profile>/build/<pkg>/<hash>/out/`, so a `deps/` glob finds nothing (AGENTS.md Commands section).
- **Machine lock.** On macOS `scripts/ci_local.sh` takes the `mac_heavy` lock, found via `OJAS_MAC_HEAVY` or a sibling path, and fails closed (exit 1) if none exists; waits are bounded and its exit codes 75 and 76 pass through (scripts/ci_local.sh header). The lock script lives outside this repo, in the Lappi-decision checkout.
- **Linux.** The Linux CI job runs the whole workspace including wgpu on software Vulkan; the Metal stub runs, device tests do not (test.yml:101-116).
- **The 1 GiB default.** The C ABI session budget defaults to 1 GiB and draws from a process ceiling of 1 GiB until configured (`ojas-capi/src/load.rs:58-62`).

## 5. Data and IO limits

- **Tokens.** `ojas-data` reads headerless `u16` or `u32` windows and the FineWeb .bin format with its 1,024-byte header (256 little-endian `i32` words); sampling is non-overlapping T+1 windows, one epoch each (ojas-data/README.md:12-19). Multi-shard datasets with rank partitioning, sampler prefetch and buffer reuse are not built: card gp-data-io-scaling, status backlog, priority 3.
- **Distributed.** No collectives; the parity plan marks distributed collectives "Missing; not needed on one device" (docs/pytorch-parity-plan.md:82). `ojas-cluster` is k-means, not a training collective.
- **Images.** MNIST idx and CIFAR-10 binary only. PNG and JPEG are not supported (docs/data-formats.md:3-4). A label of 10 or more, a mismatched count or an over-budget payload is a typed `ImageError` (docs/data-formats.md:18-35). Pixels stay u8 on the host; there is no `DType U8` (docs/data-formats.md, "Host storage").
- **Safetensors.** Every dtype tag parses, but only F32, BF16, F16, I64 and U16 have decoders; others stay readable as raw bytes (`ojas-io/src/safetensors.rs:36-41`). Duplicate keys are refused, JSON depth is capped at 64 (ojas-io/README.md:71-74).
- **Tokenizer.** The GPT-2 BPE tokenizer is the supported path. The tests that parse the real Qwen3.5 tokenizer.json read the local Hugging Face cache and are `#[ignore]`d (`ojas-data/src/bpe.rs:1758`; `ojas-data/tests/pre_tokenizer_adversarial.rs:367`).
- **Checkpoints.** Checkpoint v1 and the adapter format are specified in [checkpoint-v1.md](../checkpoint-v1.md) and [adapter-checkpoint.md](../adapter-checkpoint.md). Export to PEFT is "not in this wave" and card gp-ft-export is backlog.
- **UMA zero-copy.** `Payload::Mapped` exists (`ojas-core/src/tensor.rs:204`). The UMA warning in docs/op-coverage.md (checked 2026-11-01) says no production path shares a mapped tensor; its 2026-11-02 update records that `Worker::upload` now adopts a tessl `SharedBuf` without copying (docs/op-coverage.md:166-168), while the other half, producing mapped tensors outside tests, remains open. Card gp-uma-zero-copy-io-and-budget-preflight is ready. Not re-run.
- **Fixtures need local files.** The SAM fixture tests need `OJAS_SAM_FIXTURES` (and `OJAS_SAM_WEIGHTS`) and are ignored without them (`ojas-metal/tests/sam_fixtures_metal.rs:62,199`); the 124M golden needs a generated `model.safetensors` (`ojas-oracle/tests/golden.rs:390`).

## 6. Tooling and CI

Compare: CI is `.github/workflows/test.yml` (330 lines); `scripts/ci_local.sh` is an approximation, not a copy (AGENTS.md Commands section). I checked the AGENTS.md account against both files and it matches, with the line numbers below.

**What CI runs** (jobs: linux, macos, go, gpu-compile, msrv, deny):

| Job | Lines | Runs |
| :--- | :--- | :--- |
| linux | test.yml:45-131 | tracked-targets guard, #[ignore]-reason check, sibling-guard self-tests, fmt, clippy, workspace tests (release, serialized, --no-fail-fast) with lavapipe and `OJAS_WGPU_ALLOW_CPU_ADAPTER=1` |
| macos | test.yml:133-192 | clippy; workspace tests `--exclude ojas-metal`, its `OJAS-SKIP:` lines held to the `macos-hosted` row of `scripts/skip_counts.txt`; `cargo test -p ojas-metal --release --no-run` (build only) |
| go | test.yml:194-248 | `sitegen -check`, `benchreport plots -check`, build of libgusset.a, `go test` (Linux and macOS matrix) |
| gpu-compile | test.yml:250-276 | `cargo check -p ojas-hip --all-targets` (no `hip` feature) |
| msrv | test.yml:278-311 | `cargo check --workspace --all-targets` at the manifest's `rust-version` |
| deny | test.yml:313-336 | cargo-deny |

**What CI does not run.** No job runs the real `ojas-metal` tests (Linux builds a stub, macOS excludes it), so every Metal result in this repository comes from a local run on a Mac (AGENTS.md Commands section; test.yml:167-170). No job runs a HIP build with the feature on, or any GPU kernel with a real adapter other than lavapipe. `ojas-qwen35`'s GPU tests are ignored. A CI pass is therefore not evidence about Metal numerics. Also, a push only reproduces a local tree whose sibling changes (tessl, gusset) have been pushed, since the jobs check out each sibling's `main` by default (test.yml:13-14).

**What ci_local runs that CI does not** (AGENTS.md; verified against `scripts/ci_local.sh`): the full `check_siblings.sh`, the `parity_check`, `gotip_simd` and `ci_local` self-tests, the real Metal tests on a Mac, `ojas-simd` tests with Accelerate, `simd_bench.sh` on a dated nightly, `gotip.sh`, `RUSTDOCFLAGS="-D warnings" cargo doc` and the Metal no-default-features clippy.

**ci_local exits 3 (INCOMPLETE) when a toolchain is missing.** The header of `scripts/ci_local.sh` defines it: exit 3 means every gate that ran passed but a gate could not run because gotip, the dated nightly or the MSRV toolchain is absent; the last line is `ci:local INCOMPLETE (...)` and "This is not a pass" (scripts/ci_local.sh:9-12, 367-372). `OJAS_CI_LOCAL_ALLOW_NOT_RUN` waives named steps and yields exit 0 with "OK WITH WAIVED SKIPS" (scripts/ci_local.sh:28-30, 367-368). Recorded examples:
- BRANCH_REPORT.md (a local session report at the repo root; gitignored, `.gitignore:166-170`, so not in a clone) (2026-11-19): ci:local on c2a7349 returned INCOMPLETE (exit 3), "nightly and msrv did not run" (BRANCH_REPORT.md:5-8).
- BUILD_REPORT-g22-2026-11-22.md (postland3): "OK WITH WAIVED SKIPS"; nightly, msrv and gotip did not run, so "not a plain OK".
- The MSRV gate wants a toolchain whose name starts with the `rust-version` (`scripts/ci_local.sh:197-221`).
Not run is never to be reported as passed.

**Gaps in the checks themselves.**
- The cargo-deny step uses the pinned action in CI and the installed binary locally (ci_local.sh header).
- Test counts quoted in README.md and docs/status.md come from `docs/data/test-runs.json`, whose counts come from one recorded run with its logs kept outside the repository (section 3).

## 7. Open known issues

Each entry gives its source and date. Status words are the card's or report's own, not re-checked.

### 7.1 Main state (as recorded in BUILD_REPORT-g22-2026-11-22.md on 2026-11-22; not re-run)

- **Main d405669 fails its own ci_local gate** at "bench charts": `benchreport plots -check` reports docs/bench-plots.md stale, because merge 8b9011f added a `bench/results/` folder without regenerating it. The next gate, the site gate, was also stale. Because those gates run before the test step, a ci_local run on main never reaches the workspace tests. The fix is commit c9393da on branch gp/g22-postland (docs and site only), unmerged. Branch postland3 on c9393da: ci_local "OK WITH WAIVED SKIPS", 506 test binaries, 4801 passed, 0 failed, 150 ignored.
- **The 2026-11-21 land was untested.** BUILD_REPORT-g22 says main d405669 "landed untested on 2026-11-21" (card ft-9f9d0818).
- **gp/e9-device-skip** (the branch that makes device tests report skips): 3 failing parity asserts fixed, one third copy of a "fixed before measured" bound still red on one wgpu test in the ds3 run (ojas-wgpu/tests/parity.rs, ordinary_rows_are_bit_identical_to_the_commit_before), then "Full gate green (ds4)". Unmerged; criteria C3, C7, C9, C10 open.

### 7.2 CI card that is older than the evidence

tasks/gp-ci-main-green.md (status ready, severity critical) says main CI is red on every push, Linux fmt fails on about 15 files and "Linux tests have not run since 85d1f5a (2026-10-05)". The card is undated and predates later fixes: later reports show fmt, clippy and the workspace tests running green on branch builds. Treat the card as superseded in part; the current known red is the bench-plots and site gate in 7.1. Whether GitHub Actions is green on origin/main is unverified, because origin/main was last recorded at e97125a with local main ahead and unpushed (BRANCH_REPORT.md:5-6, 2026-11-19).

### 7.3 Open cards worth knowing (status from the card front matter, read 2026-11-22)

| Card | Status | What it records |
| :--- | :--- | :--- |
| gp-wgpu-folded-grid-tails | ready, severity high | wgpu norm and sum partials lack a tail guard on a folded grid (section 1.2) |
| gp-uma-zero-copy-io-and-budget-preflight | ready, high | mapped-tensor path unused in production (section 5) |
| gp-gpu-step-throughput | ready, high | GPU step throughput |
| gp-test-suite-integrity | ready, high | test-suite integrity work (not read in detail; unverified) |
| gp-exact-libm-determinism-and-tape-capi-hardening | ready, high | determinism and C-API hardening |
| gp-backend-wrapper-forwarding | ready, high | wrapper backends forwarding trait methods |
| gp-bf16-compute-tier | ready, high | bf16 compute tier (CPU and wgpu have no bf16 accumulation, section 3) |
| gp-oom-error-class | in_progress, medium, priority 0 | an OOM error class |
| gp-gpu-vision-stack-and-vit-sdpa | backlog, high | CNN and ViT stack (section 2) |
| gp-hip-backend | backlog, medium | HIP backend (section 1.3) |
| gp-qwen35-above-2b | backlog, high | Qwen3.5 above 2B (section 2) |
| gp-data-io-scaling | backlog, low | multi-shard data, sampler prefetch, more safetensors dtypes |

Done cards (status done) include gp-attention-kernels, gp-data-and-checkpoint-robustness, gp-device-memory-probes and gp-gpu-runtime-hardening. A card reaching "done" needs the owner-started Manvi verify, and agents stop at review (BUILD_REPORT-kw-2026-11-22.md, "agent ceiling"), so "review" cards (for example gp-bidirectional-attention, gp-spatial-ops, gp-vision-norm-act-bias) are built but not accepted.

### 7.4 Notable ignored tests and what they hide

CI enforces that every `#[ignore]` has a reason (`scripts/check_ignore_reasons.sh`, test.yml:79-83). Reasons fall into four groups; counts are deliberately not quoted:
- **Needs a Metal runtime:** `ojas-qwen35/tests/gpu_tape_provider.rs`, `gpu_tape_2b.rs`, `gpu_memory_rows.rs`, and the Metal image-MLP resume test (op-coverage.md:311).
- **Needs local data:** SAM fixtures and weights, the 124M golden, the real tokenizer caches (section 5).
- **Slow or exhaustive:** the exp_exact sweep of about 2.2e9 inputs (`ojas-core/src/exp_exact.rs:224`), the 2 GiB wgpu gradient (`ojas-wgpu/tests/folded_grid.rs:236`), the GDN long-sequence check (`ojas-oracle/tests/gdn_stress.rs:629`), 1152 x 1152 conv references (`ojas-metal/tests/conv2d_gemm.rs:447`).
- **Benchmarks and known-out-of-scope:** timing tests, and two schedule tests marked "out of scope: inherited from Lappi LRSchedule parity, filed on ft-b5e64557" (`ojas-train/tests/schedule_adversarial.rs:579,609`).

### 7.5 Recorded and fixed (do not re-report)

- Metal deferred-fault early-return capi test: the Metal twin now exists (`ojas-capi/src/tests.rs:2404`), verified at bfc24e5 per docs/metal-deferred-faults.md:437. Not re-run.
- wgpu bf16 Newton-Schulz was refused and has run since 2026-10-10 (docs/status.md, "bf16 GEMM and Muon" row).

## Doc drift noticed

| Doc | Says | Code or newer evidence says |
| :--- | :--- | :--- |
| tasks/gp-ci-main-green.md | Main CI red on fmt; Linux tests not run since 2026-10-05 | Later branch gates are green; the current red is the bench-plots and site gate on d405669 (section 7) |

Gaps in this page: I did not check tessl's or sparsl's own limits (outside the assignment), did not re-run any test, and did not read every open card in full.
