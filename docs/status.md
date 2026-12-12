# ojas Status & Verification Matrix

Recorded: 2026-10-01, Apple M5 Pro, macOS 27. The dated change tables below were extended through 2026-11-16 from `git log` and the code; each table says whether its suites were re-run. The test counts were re-recorded on 2026-12-05, with their logs (Current test counts).

> [!IMPORTANT]
> **Verification Protocol Standards:**
> * **Verified:** A claim is verified when this session executed the command directly and recorded its exact output.
> * **Reported:** An earlier lane or audit session recorded the outcome and this session did not re-execute it.
> * **Inferred:** Logically deduced from code structure or invariant dependencies.

---

## Changes 2026-10-06 to 2026-10-08 (reported from git history; suites not re-run)

Source: the 37 non-merge commits from `9668bfa` to `0e3254f` (`git log --since=2026-10-05 --no-merges`). This entry was written from those commit subjects and from the result files under `bench/results/`; this session did not re-run any test suite, so the test totals for these commits are unverified here. The counts in this page are the recorded runs listed under Current test counts.

| Area | Commits | What changed |
| :--- | :--- | :--- |
| Qwen3.5 hybrid model | `6a0a926`, `b363802`, `66c5e52` | Gated DeltaNet and hybrid ops, sliding-window SDPA, bf16 Muon NS5; the hybrid-layer ops on tessl Metal kernels; the Qwen3.5 hybrid tower on `Tape` with sigmoid and GDN decay ops and per-group learning rates. |
| CPU and autograd hot paths | `7763814`, `a9af0a0`, `1dea12d` | In-place gradient fan-in, seed scaling, pooled accumulate, `cblas_ssyrk` for Muon's X·Xᵀ, tap-major conv1d sums, a tiled mirror. Measured in `bench/results/2026-10-08-cpu-hot-paths`: conv1d backward 0.08 of base, fused-CE seed one-quarter 0.17, gated-RMSNorm backward 0.25, 50304×768 accumulate 0.29 (min over 5 rounds, load 17–82; ratios between 0.9 and 1.1 are noise; each ratio is after / the ojas base build `86a1096`, interleaved A/B, not against torch). |
| GPU runtime | `0e3254f`, `2f10f3a`, `00adde8`, `9cd13e5`, `3c9c252` | Step-throughput work across wgpu, Metal and HIP; the saved-sigmoid gate pair (backward 7% faster on Metal, 15% on wgpu, forward within 2%); GPU session budgets planned from the device memory probe; the native grouped-query budget charge measured at the Qwen3.5 shape. |
| Attention | `6a0a926`, `143e469`, `19d834a`, `86a1096` | Saved log-sum-exp backward, landed in `6a0a926` and measured against `c74f3ba` at `86a1096` (0.76–0.81 of the old backward time on Metal and wgpu, forward within noise except grouped-query Metal at 0.89, `bench/results/2026-10-08-attn-lse-ab`); Fast flash backward forms delta from its own P; Exact SDPA goldens re-pinned; a causal SDPA backward diagnostic for Fast against Exact. |
| Inference | `7f0a9f3`, `8967457`, `420c4a1` | Device-side greedy argmax and upload-free decode steps; decode tokens/s rows on CPU, `CpuGpt`, Metal, wgpu and torch-mps. Before that change (`bench/results/2026-10-08-decode-before`), ojas-cpu decoded at 5.09 ms/token against torch-mps at 5.88, and the Metal and wgpu lanes were slower (12.42 and 29.52 ms/token). These are n=3 rounds on a tiny model, derived as (greedy median - prefill median) / (N - 1) with N = 32; the torch-mps prefill row is flagged noisy (`bench/results/2026-10-08-decode-before/summary.md:25,99-106`). Later runs are in `bench/results/2026-10-10-decode-after` (ojas-cpu 4.17 ms/token in `base/`, which also holds the CPU hot-path commits). |
| Correctness fixes | `a5ccdc5`, `0837e43`, `7c69ea3` | bf16 storage only for matmul-class operands under autocast; gated forwards pass `scale_grad` to the inner backend; MRoPE frequencies compared on cos and sin together. |
| bf16 GEMM and Muon | `fb98768` | Column-panel tile walk: the largest-B cases fall to 0.50–0.77 of the old time, controls stay near 1.0 (`bench/results/2026-10-06-gemm-bf16`); bf16 Muon throughput recorded in `2026-10-07-muon-bf16` (wgpu then refused bf16 Newton-Schulz; it has run it since 2026-10-10, `ojas-wgpu/tests/muon.rs`). |
| Imports | `1fc6a03`, `ca90094` | Research trees imported from MLSystemsLab; reference pages regenerated. Both trees were later removed from the public tree (`tasks/gp-imported-research-trees.md`). |
| Docs and tasks | `7eb09eb`, `b066122`, `cbd56ab`, `9668bfa`, `32e74b3`, `268c640`, `4be1069`, `afed9ad` | Op coverage, dtype, checkpoint and Metal fault docs synced; task briefs formatted to the GitPulse Task Brief v1 spec and consolidated into 9 roadmap and audit tasks, then 11 more briefs added. |
| Benchmark plots | (this change) | [bench-plots.md](bench-plots.md): a chart for every folder under `bench/results/` (83 charts), drawn by `scripts/benchreport` (Go). Run `go run scripts/benchreport/main.go plots` from the repository root to regenerate them. |

Also landed after the 37 commits above: merge `8060846` brings in the `inference-decode-path` branch (`84ab777`, `topk_rows` on every backend for top-k sampling; new `ojas-{cpu,metal,wgpu}/tests/topk_rows.rs` and `ojas-infer/src/cache.rs`; `ojas-infer/src/kernels.rs` removed). That merge was concluded as another session had resolved and staged it. It was **not built or tested** in this session, so treat it as unverified until the workspace suites are re-run.

---

## Changes 2026-10-25 to 2026-10-27: Vision, Spatial & SAM 3.1 Stack (PRs #1, #2, #3, session ojas-78)

Source: 120 commits from `83d7a29` to `6abdb31` on `main`, merging PR #1 (`dc21254`, spatial ops), PR #2 (`85ffe0d`, encoder forward ops), PR #3 (`c4db546`/`d2922fb`, general attention), and the subsequent session ojas-78 waves (build report 78, kept outside this repository).

| Area | Commits | What changed |
| :--- | :--- | :--- |
| **General attention** | `982b206`, `fa5771c`, `819c015`, `e4b57f9`, `f5de4c0`, `47d3691`, `8a6c546`, `44555bc` | `attention_forward`, `attention_forward_saving`, and `attention_backward` with `AttentionOpts { causal, window, bias, key_lens }`: non-causal/bidirectional and cross-attention ($T_q \ne T_k$), broadcastable additive score bias $[B, H, T_q, T_k]$ with dedicated gradient pass, and per-batch key-length mask. CPU reference reuses row kernels. Metal acceleration routes plain D=32 and D=64 to `tessl encoder_attn`, pads shorter $Q$ for $T_q < T_k \le 2.25 T_q$, uses split-K tiled kernels (`ojas_xattn_part_dD`/`combine`) for D=16 and 32 with bias (the saving form is refused with `CapacityExceeded` when the budget cannot hold their partials, the inference form runs the scalar kernel), and runs scalar `ojas_attn_gen_fwd` for causal, windowed and other head dims. Deferred faults accurately name `attention_forward`. |
| **Spatial operators** | `9d22a4f`, `76a1f07`, `b3ce6f4`, `4665a81`, `592aa4c`, `3d41ca2`, `4897d82`, `a7fd1ba` | SAM spatial ops on CPU and Metal: `conv2d_forward` (CPU im2col+GEMM with dilation/groups/bias; Metal arbitrary stride/padding im2col+GEMM, and direct depthwise kernel `ojas_dwconv`), `conv_transpose2d_forward` (GEMM + `ojas_convt_nchw`), `interpolate_bilinear_forward` (both `align_corners` modes on `ojas_bilinear`), `rope_interleaved_forward`/`_backward` on `ojas_rope` mode 2 with `axial_rope_2d_tables`, `max_pool2d_forward` on CPU. Window partition/merge and pixel shuffle/unshuffle via planned permute. |
| **Vision & encoder ops** | `dd94824`, `75880b7`, `ceb1f84`, `2086e46`, `32448ac`, `0817cf9`, `4f5d0e5`, `6a870f9`, `317d238`, `71fd64d`, `eddba6f` | Forward ops: `layer_norm_forward` (CPU two-pass f64 sums for mean & variance, Metal via tessl BERT), `channel_layer_norm_forward`, `gelu_erf_forward` (exact erf series), `relu_forward` (`ojas_relu_fwd`), `linear_bias_forward`, `broadcast_add_forward`, `broadcast_mul_forward`, `scale_forward`, `softmax_forward`. `group_norm_forward` on CPU (two-pass f64) and Metal (3-pass GPU kernel with large-mean residual correction). `concat`, `slice` (whole-input finite check), and `fill` (torch.full equivalent with U32 `Ids::Below` bound). |
| **Planned permute** | `6daa9da`, `a58410f`, `2dc0601`, `1e3e1ad` | `ojas-metal/src/permute.rs` plans row copies (`ojas_permute_runs`) for contiguous 16-float spans and 2-D transpose tiles (`ojas_permute_tile`) with fused finite checks; falls back to generic `ojas_permute`. 1-D transpose grid, refusal for plans that do not tile output. |
| **Oracle & SAM 3.1 parity** | `afdaf98`, `d694d2f`, `c10dd27`, `0675f00`, `1eef067` | `ojas-oracle::sam_fixtures` gates CPU and Metal against SpikeTrack's SAM 3.1 activation fixtures and real weights (`sam3.1_multiplex.safetensors`). |
| **Frame profiling & alloc bench** | `c4f53df`, `0c5678d`, `b35304c`, `f5ec7e8`, `4a9fe41`, `2229f25`, `5c98157`, `081a20e`, `6abdb31` | SpikeTrack frame ledger filled to 156 of 167 rows at F=1, 3, 7. cbd5565 frame profile reconciled against the ledger. `alloc_bench.rs` and decision rules examining buffer pool cache ceiling (1 GiB), memory cap (1 GiB), and memory churn under contention. |
| **C-API call table** | `f79ae5e`, `50d5141`, `16adc5f`, `907d2c7`, `d2922fb` | `ojas-capi` gate pinned at 75 ops total and 71 refused after cancel. |

---

## Changes 2026-10-28 to 2026-10-30: Waves 6–8, Softmax Collapse, Encoder Backwards & Pointwise Conv (commits `6abdb31` to `571dc7d`)

Source: 152 commits from `6abdb31` to `571dc7d` on `main`, covering waves 6 through 8 of session `ojas-78`.

| Area | Commits | What changed |
| :--- | :--- | :--- |
| **Encoder & vision backwards** | `8ad430d`, `667c89b`, `cded7b8`, `0631e56` | Added seven `Backend` methods with default `Unsupported`: `layer_norm_backward`, `channel_layer_norm_backward`, `gelu_erf_backward`, `linear_bias_backward`, `broadcast_add_backward`, `broadcast_mul_backward`, `softmax_backward`, plus `AffineGrad` and `gelu_erf_backward_exact`. CPU implementations use ascending f64 sums rounded once. `Tape` ops wired: `Tape::layer_norm`, `channel_layer_norm`, `gelu_erf`, `linear_bias` (skips $dW$ when weight is frozen), `broadcast_add`, `broadcast_mul`, `scale`, `softmax`. Tested against 31 PyTorch 2.15 goldens (`ojas-oracle/fixtures/encoder_bwd/`). C-API gate pinned to 90 ops, 86 refused after cancel. `SAM_AUTOCAST_POLICY` expanded to 32 ops. |
| **Pointwise Conv2d & bf16 lane** | `9ffe251`, `86efb70`, `571dc7d` | Metal `conv2d_forward` on 1x1 stride 1 pad 0 convs with one group executes directly as an NN GEMM per image without `ojas_im2col` or layout passes, saving memory and runtime (3.739 ms vs 7.592 ms in f32, 2.912 ms vs 6.136 ms in bf16-exact, over 2x speedup at `[1, 256, 288, 288]` 256 to 256 with bias). Conv2d selects the bf16 lane on bf16-exact operands via `Link::lane`. |
| **Softmax collapse defense** | `f8ef7fd`, `1af6904`, `53aae0a`, `2526b03`, `ce5f9f9`, `94ff21f`, `e93fc5c` | Softmax collapse (narrow rule, ft-f40eeed8): when target logit is the maximum and standard $p_t - 1$ rounds to 0, all backends (CPU, Metal `ojas_ce_fused`/`ojas_lce_*`, wgpu `ce_*`/`lce_*`) take the target-excluded form using $S = \sum_{j \ne t} \exp(z_j - z_t)$, with loss $\ln(1+S)$ via `log1p_exact` in `ojas-core`. Standard rows pay no second reduction tree. |
| **Budget-scoped readback counting** | `b9f6440`, `0b0df79`, `acadba8`, `6999e94` | The global process-wide `device_readbacks()` counter was removed in favor of `Budget::device_readbacks()`, eliminating test race conditions across threads and scoping audit counters to session budget trees. C-API tracks readbacks on session budget. |
| **Fast fused CE exponentials** | `2e15abe`, `dade47a` | Under `Numerics::Fast`, CPU fused CE switches to Fast SIMD exponentials. Fast GEMM chain pinned per target. |
| **TensorOps flash cross-attention** | `8b88328`, `821c874`, `2b14dca`, `ac5ec37` | Cross-attention (no key lengths) at D=32, 64, 128 or 256 on TensorOps hardware runs the flash kernel `ojas_attn_fwd_dD` in one dispatch once it launches at least `flash_min_groups()` threadgroups (56 with a bias); fewer stay on split-K (D=16, 32) or the scalar kernel. The row's measurement is D=32. 28.7× to 40.5× faster than the forced scalar kernel (`bench/results/2026-10-27-attention-mpp`). |
| **Window partition padding** | `f8549e7`, `9e469b3` | `window_partition` pads bottom/right with zeros when image dimensions are not divisible by window size; `window_merge` crops back. Supported on CPU and Metal via `fill`, `concat`, and `slice`. |
| **Metal memory cap API** | `7b6152b`, `fa1b328` | `MetalBackend::set_mem_cap(bytes)` and `mem_cap()` promoted to public documented API. `ResourcePlan` sets aside uncharged `mem_cap` bytes. |
| **Autograd Metal G6 test** | `453fc9d`, `1607235`, `0b0df79` | `ojas-autograd` added macOS-only `ojas-metal` dev-dependency and runs the G6 seeded-backward test on a real Metal GPU. Helpers unified in `tests/common/mod.rs`. |

---

## Changes 2026-10-31 to 2026-11-01: Milestones M1–M5 Unified Architecture, SAM 3.1 & Gemma Kernels, GitPulse Workflows & E2E Parity

Source: All 28 features delivered across `ojas`, `tessl`, and `SpikeTrack` with unanimous Reviewer/Challenger approval and clean Forensic Integrity Audits.

| Milestone | Scope | What changed |
| :--- | :--- | :--- |
| **M1: Workflows & Tooling** | Features 1–6 | Read the GitPulse boards of `ojas`, `tessl` and `SpikeTrack`; only SpikeTrack's board was written (18 tasks imported, 1 added, 10 → 29). No ojas or tessl board task was created or changed, so this is a read, not a reconciliation, and no committed artifact records a 262-task count (**unverified**; 15 tasks across the three boards carry a null severity, so "categorized" overstates it). Shipped `scripts/dev_fast_check.sh` (137 lines, `91bdd6f`; the script's own banner targets `< 15s` — **no measured runtime is recorded anywhere in this repo**), `scripts/parity_check.sh`, which exits non-zero when a cargo suite fails or runs zero tests, wraps the Metal suite in the hardware lock (`mac_heavy.sh`) when one is found, and under `OJAS_ALLOW_NO_GPU=1` off macOS skips Metal with exit 0 but closes with `INCOMPLETE, NOT A FULL PASS` (or `NOTHING RAN`) naming the skipped backend instead of `SUCCESS` (`scripts/parity_check_test.sh`), and developer guide `docs/WORKFLOWS.md`. |
| **M2: Unified Memory, HAL & Deduplication** | Features 7–12 | Shipped vendor-neutral HAL (`ojas_core::hal`) traits: `MappedBuffer`, `HostLease`, `Timeline`, and typed `AllocError`. Added the zero-copy Apple Silicon UMA *surface* — `Payload::Mapped` (`ojas-core/src/tensor.rs:204`) with `Tensor::from_mapped`/`from_mapped_reserved`, which `tessl::SharedBuf` implements and which charges `ojas_core::Budget` — and, since 2026-11-02, `Worker::upload` adopts a `SharedBuf`-backed tensor without a copy through `SharedBuf::to_gpu_buffer()` (`ojas-metal/src/device.rs:2458-2477`; `ojas-metal/tests/adversarial_m3_zero_copy.rs` asserts `mem_after == mem_before`, and `ojas-core/tests/zero_copy_uma.rs` covers the surface). **Still not reached from any production path** (checked 2026-11-01, re-checked at the 2026-11-02 merge): outside tests nothing constructs a mapped tensor, so a model run never takes it. "Integrated" overstated this; see the warning in [`op-coverage.md`](op-coverage.md). Enforced fail-closed placement invariants (`OjasError::Placement` on unleased host accessors). Wired `BudgetTrimHandler` and `BudgetLedger` for automatic freelist cache trimming and `OjasError::CapacityExceeded` pool capacity refusals across `tessl` and `ojas-metal`. Retired 3,735 lines of legacy `gpu.rs` in `ojas-metal`, and 1,595 lines of duplicate `json`, `npy`, `plain` and `safetensors` parsers in `tessl` (tessl `9790770`, which re-exports `ojas_io::{npy, safetensors}`), with `AdamWScalars` unified in `ojas-core`. |
| **M3: SAM 3.1 Vision Kernels & Flash Cross-Attention** | Features 13–20 | Delivered fused NT BF16 GEMM with register bias/round. Implemented Metal kernels for `max_pool2d_backward` (window inverse gather, zero atomics, row-major tie-breaks, signed zeroes `-0.0`), `conv_transpose2d` forward/backward, native decoupled $T_q \times T_k$ TensorOps flash cross-attention (`ojas_attn_fwd_d32` / `ojas_attn_fwd_d64`, on $5184 \times 5200$ memory cross-attention without $O(m^2)$ pad-q zero-padding), tile-register additive logit bias `boxRPB` via buffers `13..18` (on DETR cross-attention), and double-single 46-bit ViT encoder backward. Wired autograd `Tape` ops (`GroupNorm`, `Bilinear`, `RopeInterleaved`, `Concat`, `Slice`, `Relu`). The 3.4 GB `visem_22_f0` backbone fixture is described at `ojas-oracle/src/sam_fixtures.rs:6`. The CPU run in build report 78 (kept outside this repository; the six op rows in the table, with no weights) records max abs errors and tolerances per row: axial RoPE tables 6.0e-8 against 1e-6; interleaved RoPE 9.5e-7 against 1e-5; windowed attention 8.2e-6 against 1e-4; global attention 7.0e-5 against 1e-4 (cosine 0.999999999994); erf GELU 4.8e-7 against 1e-5; derived layer-norm rows 9.5e-6 against 1e-4. The weight-bearing run in the same report (`0675f00`) records 22 of 23 rows passing and one failing row, `blocks.0.norm1` (rel 2.0e-3 against `LAYER_NORM_TOL`'s 1e-3), later diagnosed as a test eps bug; its other rows have cosine at least 0.999999999994. Those are per-op report tables, not `bench/results` rows, and they are tolerance results, not bit equality. Provenance of the figures this row no longer states (a 1.77x GEMM speedup, 34.5x and 14.1x attention speedups, a 70.1x Metal speedup, "100% bit-exact"): `rg -uu` over `bench/results` finds no row that records any of them (checked 2026-11-12 at bfc24e5). The SpikeTrack scalar-arm rows are the only records found for these two cases: the scalar arms of the two attention cases in `bench/results/2026-10-27-attention-spiketrack/summary.md` (`:47` the 5184 x 5200 memory cross-attention, `:64` the DETR bias case, 11.10 / 12.06 ms min / median), which record no flash-kernel arm to divide them by. Later flash benches at other shapes exist (`bench/results/2026-11-01-sam-xattn-route`, `2026-11-02-sam-xattn-q2`, `2026-11-03-flash-fwd-specialize`); they were not matched to these two cases. The figures were removed, not disproved. |
| **M4: Gemma Embedding Kernels** | Features 21–26 | Implemented exact tanh GELU forward/backward via analytical sigmoid in `f64`, avoiding float cancellation on negative tails — which describes the **CPU** reference this sentence names, `gelu_tanh.rs` (`gelu_tanh_backward_exact`, `ojas-core/src/gelu_tanh.rs:61-69`, identical on `origin/main` at `0300578`, again at `09e5ea9`, and on this branch), whose derivative is formed in `f64` and rounded once. It is **not** true of the Metal kernels listed next, and cannot be (corrected 2026-11-01): every declaration in `ojas_gelu_tanh_bwd` is `const float`, and so is every one in `ojas_gelu_tanh_fwd` (checked on `origin/main` at `0300578` and at `09e5ea9`, on `28edc3d`, and on this branch: no `double` and no `half` in either kernel on any of them), and Metal has no `f64` at all — this repo says so itself at `ojas-metal/kernels/encoder_bwd.metal:6-7` — so a Metal kernel never evaluates in `f64` and agrees with the `f64` reference only to `f32` rounding. The *form* the device derivative takes settled while this row was being written. `28edc3d` ("fix(metal): form the gelu_tanh derivative from the sigmoid, not from 1 - t^2") replaced the cancelling `0.5(1 + t) + 0.5x(1 - t^2)u'` with one built from `e^-|u|`, where neither tail cancels, and it **is** pushed: `git log -S'precise::exp(-fabs(u))' -- ojas-metal/kernels/gemma_ops.metal` names it and it is an ancestor of `origin/main` (checked at `09e5ea9`, 2026-11-01). An earlier draft of this row said no pushed ref carried it — true of `origin/main` at `0300578`, false less than an hour later, which is why this cites the change and not the push state. One trap for anyone citing a sha in this repository: `67edfd3` carries the same subject line, the same author timestamp to the second and the same parent (`01c466a`) as `28edc3d`, and **no ref contains it**. Its kernel code is identical; the two trees differ only in the comment above the kernel, where the orphan calls the `precise::tanh` error one ulp and the commit that landed calls it two — so citing it would be citing both a dead commit and the weaker of two accounts of one measurement. Metal compute kernels `ojas_gelu_tanh_fwd`/`_bwd` and `ojas_segments_from_lens` carry hardware status word fault trapping (`GEMMA_ST_IN`/`OUT`). Non-causal sliding window attention ($\|i - j\| \le W$) with dual routing across $D \in \{32, 64, 256, 512\}$. Weightless per-head RMSNorm (`rms_qkv_norm_forward`), ragged sequence mean pooling (`seq_mean_forward`), and L2 normalization (`l2_normalize_forward`) with Matryoshka dimension slicing. Evaluated **26 ops across 22 test cases** with cosine similarity **1.0000000000** and max error **$1.132 \times 10^{-6}$ against a $1.8 \times 10^{-6}$ bound** (worst: `swa wide_window`), measured on Metal hardware via `gemma_golden_metal`, not on the CPU alone. The measurement and the bound are kept apart on purpose. The wording this replaces — "max error $\le 1.79 \times 10^{-6}$ (worst: `gelu_tanh_bwd tails`)" — read as a tolerance but was a measurement, and it was taken **before** `28edc3d` fixed that kernel, so it recorded a defect rather than a limit: `gelu_tanh_bwd tails` is now $5.96 \times 10^{-8}$, thirty times smaller, and the worst record has moved to the sliding-window case. The gate's bar stayed at $1.8 \times 10^{-6}$ and was deliberately **not** raised to the old figure, which would have masked a regression in the other 25 records; it is asserted per record in `ojas-metal/tests/adversarial_challenger_m4.rs:610-616`, with the cosine bar $1.0 - 10^{-9}$ at `:617-618`. The counts are asserted exactly rather than hand-written: `gemma_golden::MIN_CASES` pins the 22 cases (`ojas-oracle/src/gemma_golden.rs:27`; `check()` asserts equality, not a floor, at `:257-265`) and `expected_records` the 26 records (`adversarial_challenger_m4.rs:581-587`, the case count at `:588-594`), so a fixture that grows or loses a case fails instead of quietly disagreeing with this line. `28edc3d` did not touch the fixture — `ojas-oracle/fixtures/gemma_ops/golden.txt` was last changed by `5bf8548`. Those citations and the two counts were checked on `origin/main` (`09e5ea9`) and hold on `main` after the 2026-11-02 merge: `5bf8548` added the 22nd case and turned `MIN_CASES` from a floor of 15 into an equality of 22, and the fixture carries 22 cases. **Provenance of the three figures above: measured on device by the session that wrote `28edc3d`, run twice (post-fix and again at the committed tree), and relayed here — not re-measured by the docs session that wrote this row**, which could not build ojas. Everything else in this sentence was verified from committed source on `origin/main`. The counts and the `gemma_golden_metal` clause come from `c681f92`, which edited this same row on `origin/main`. |
| **M5: E2E Verification & Hardening** | Features 27–28 | 142 opaque-box E2E tests exist across Tiers 1–4 — `e2e_tier1_features` (65), `e2e_tier2_boundaries` (65), `e2e_tier3_combinatorial` (8), `e2e_tier4_production` (4), counted as `#[test]` attributes with no `#[ignore]` among them. **These four suites are CPU-only**: they construct `CpuBackend` and nothing else, `rg -uu` for `ojas_metal`/`MetalBackend`/`ojas_wgpu`/`WgpuBackend` over them returns zero hits, and `ojas-oracle/Cargo.toml` declares no `ojas-metal` or `ojas-wgpu` dependency, so they cannot reach a GPU backend. They are not a multi-backend or full-workspace E2E pass. 38 Tier-5 white-box adversarial tests exist (19 CPU in `ojas-oracle`, 5 Autograd, 14 Metal GPU in `ojas-metal/tests/adversarial_tier5_metal.rs` — the Metal ones do drive the GPU). All seven suites (the four E2E tiers and the three tier-5 files) pass in the logged 2026-12-05 run (the run's `workspace.log`, kept outside the repository). The Reviewer/Challenger approval is still **unverified**: no record of it was located in this repo. |
| **Metal GPU `bf16` Accumulation (2026-11-02)** | `ojas-metal` | Implemented opt-in step-by-step IEEE-754 RNE `bf16` accumulation (`MetalBackend::with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`) across the entire Metal GPU backend while keeping `f32` accumulation as the default: GEMM/Linear (`ojas_gemm_bf16_accum`), `conv2d` (im2col/pointwise/depthwise forward & backward), `conv_transpose2d` (forward & backward), `causal_conv1d_silu` (`ojas_conv1d_silu_{fwd,bwd_dx,bwd_dw}` with `CONV1D_BWD_ROWS = 256` pinned in `layout.rs`), the attention forwards (`causal_sdpa`, flash/split-K/scalar general attention, `cached_attention`, bypassing `tessl encoder_attn` when `bf16_accumulation` is on; attention backward refuses with `OjasError::Unsupported` under this mode, ft-4e2e0193), per-head sigmoid gate, norm forwards & backwards (`rms_norm`, `layer_norm`, `channel_layer_norm`, `gated_rms_norm`) and the `group_norm` forward (Metal has no `group_norm` backward; the trait default refuses it), `softmax_forward`/`_backward`, `cross_entropy_mean`, `linear_cross_entropy_mean`, `seq_mean_forward`, `l2_normalize_forward`/`_backward`, `max_pool2d_backward`, `interpolate_bilinear_forward`, `embedding_backward`, broadcast/bias/residual/value-residual/GDN-decay reductions & sums, `accumulate_grad`, and `muon_ns5_step`. Tested by `ojas-metal/tests/bf16_accumulation.rs` and the `ojas-metal` unit tests. |

---

## Changes 2026-11-02 to 2026-11-16 (reported from git history and a read of the code; suites not re-run)

Source: `git log --since=2026-11-02` on `main` (merge subjects up to `b7ecc97`, 2026-11-13) and the code at the 2026-11-16 working tree. No test suite was run for this entry, so it carries no test counts; the counts under Current test counts were re-recorded later, on 2026-12-05. Rows are taken from merge and commit subjects, except the `ojas-qwen35`, `ojas-cluster`, quantised-base (`Rec::LinearQ`), `OjasError` and `rust-version` facts, which were also read in the code at the 2026-11-16 working tree (not built or run).

| Area | Commits | What changed |
| :--- | :--- | :--- |
| Qwen3.5 training route | `f678ba7` (2026-10-31, in effect on `main` since) | `ojas-qwen35` has no training step: `Qwen35Step`, its gradient bank and its host AdamW were retired (decision D5, `ojas-qwen35/src/lib.rs:1-12`). The crate keeps the config reader, tensor names, optimizer groups and the state-directory format. Qwen3.5 trains through `ojas_model::qwen35::TapeStepProvider` on CPU and Metal. The `StepProvider` contract is defined in `ojas-core/src/step.rs` and re-exported as `ojas_train::lappi::step`. |
| New crate | `d35d9ee` (2026-11-10) | `ojas-cluster` (e-means and Lloyd's k-means; optional tessl dependency) is a workspace member (`Cargo.toml`). |
| Quantised base weights | `c5db67d`, `149d1e6` | MLX-exact affine q8/q4 host quantiser, `Backend::dequant_affine_bf16`, and a resident q8 base in the `Tape` (`Rec::LinearQ`). |
| Training semantics | `f82e65a` | Token-weighted micro-batches, warmup 0, infinite clip, torch lerp coefficient, skip cap and resume scan (ft-9c13f472). |
| Hardening | `e0ba8aa`, `dbe66b7`, `171b1fb`, `04443ae` | Typed Metal `WaitTimeout` (held and retryable) and `OjasError` `non_exhaustive`; per-read wgpu fault hold slots; mapped `to_host` is a fenced snapshot and Metal refuses a partial mapped upload; `ojas-io` `IoError` keeps the `std::io::Error` kind and source. |
| Toolchain | `f7e0810` (2026-11-13) | The workspace `rust-version` is 1.100 (`Cargo.toml`, owner override of 2026-11-12). |

### Runs on 2026-11-16 (working tree, not a commit)

Run for the Go 1.27 bump (`go/go.mod`) and the documentation pass of 2026-11-16, on `b7ecc97` plus uncommitted changes. Those changes include owner work in progress in `ojas-core/src/step.rs`, `ojas-model`, `ojas-qwen35/tests` and `ojas-train`, so these runs describe that tree, not a commit. Every cargo and GPU step ran under `mac_heavy.sh` on the Apple M5 Pro with Go 1.27.4 and the stable Rust toolchain. The logs were not kept: `backups/docs-verify-tools/logs/` is empty, and the gitignored `backups/docs-verify-tools/results.txt` records only each step's exit status (0 for every row below), so the table gives no counts. These runs are not part of `docs/data/test-runs.json`, which is recorded whole from one run (see Current test counts).

| Command | Result |
| :--- | :--- |
| `cargo build -p ojas-gusset-engine` | built |
| `go test -a -tags gusset_pkgconfig -count=1 -timeout 20m ./...` (in `go/`, Go 1.27.4) | `ok` |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| `cargo test -p ojas-train --release --no-fail-fast -- --test-threads=1` | passed (counts not kept) |
| `cargo test -p ojas-cluster --release --no-fail-fast -- --test-threads=1` | passed (counts not kept) |

---

## Current test counts

Recorded 2026-12-05 at `a9c807b` (tessl `b947d31`, gusset `4bf426a`), all in one run: the workspace suite, every workspace member on its own, and the Go suite. The logs are kept outside the repository; the script that ran them is `scripts/rerecord.sh` and the one that turned them into `docs/data/test-runs.json` is `scripts/mkruns.sh`. The script refused to start with a modified tracked file in ojas, tessl or gusset, and checked that no tree moved while it ran; no log has an `OJAS-SKIP:` line. The workspace run counts 23 more passes than the per-crate runs summed: `ojas-simd`'s three Accelerate suites (`accelerate.rs`, `vdsp.rs`, `vforce.rs`) run in the workspace build, where another member turns on its `accelerate` feature, and run nothing when the crate is tested alone. This record replaces earlier ones taken before the public cut, whose commits are not in this repository: a 2026-12-05 run of the first publication cut (the same counts), a 2026-11-30 run, and a 2026-11-01 record whose counts had no surviving run log or captured output.

The latest full workspace run: <!--count:ws.summary-->4353 passed, 0 failed, 99 ignored, 447 suites (`cargo test --workspace --release --no-fail-fast -- --test-threads=1` at `a9c807b`, 2026-12-05, Apple M5 Pro, macOS 27.2.1, Metal and wgpu on the real GPU, no OJAS-SKIP lines)<!--/count-->.

Per-crate counts are from the run of <!--count:crates.date-->2026-12-05<!--/count--> (<!--count:crates.sum-->4330<!--/count--> passed across the crates, <!--count:crates.command-->`cargo test -p <crate> --release --no-fail-fast -- --test-threads=1`<!--/count-->); Go: <!--count:go.passed-->55<!--/count--> passed (<!--count:go.command-->`go test -a -tags gusset_pkgconfig -count=1 -timeout 20m -v ./...`<!--/count-->):

<!--count:crates.list-->

- `ojas-core`: 356 passed, 6 ignored
- `ojas-test-support`: 115 passed
- `ojas-cpu`: 634 passed, 19 ignored
- `ojas-simd`: 61 passed
- `ojas-autograd`: 228 passed, 1 ignored
- `ojas-kernels`: 18 passed
- `ojas-wgpu`: 351 passed, 7 ignored
- `ojas-device`: 86 passed
- `ojas-oracle`: 258 passed, 14 ignored
- `ojas-io`: 231 passed
- `ojas-data`: 92 passed, 4 ignored
- `ojas-metal`: 855 passed, 24 ignored
- `ojas-model`: 595 passed, 8 ignored
- `ojas-train`: 155 passed, 4 ignored
- `ojas-infer`: 58 passed
- `ojas-hip`: 13 passed (feature off)
- `ojas-capi`: 127 passed, 1 ignored
- `ojas-gusset-engine`: 2 passed
- `ojas-qwen35`: 61 passed, 11 ignored
- `ojas-cluster`: 34 passed

<!--/count-->

These numbers are generated from [`docs/data/test-runs.json`](data/test-runs.json) by `go run scripts/sitegen/main.go`; edit that file after a run, not this page. Earlier runs, with their per-crate tables and what changed in each, are in [status-archive-2026-10-05.md](status-archive-2026-10-05.md).

---

## In-Process Go Client Test Suite

**Verified.** `cargo build -p ojas-gusset-engine` then:
```bash
cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...
```
Exited 0 with **<!--count:go.passed-->55<!--/count--> tests passed** in the run of <!--count:crates.date-->2026-12-05<!--/count-->.

> [!CAUTION]
> The `-a` flag is required because Go's build cache does not track changes to external archives like `libgusset.a`. `go/gusset.pc` links Apple frameworks (`-framework Accelerate`, `-framework Metal`); on Linux machines point `PKG_CONFIG_PATH` to `go/linux`.

---

## Component Implementation Status

```mermaid
flowchart LR
    accTitle: Component implementation status across host, backends, and probes
    accDescr: Organizes implemented crates into host-side subsystems, hardware compute backends covering CPU, Metal, and wgpu, and standalone HIP and device probes.
    subgraph Backends["Hardware Compute Backends"]
        direction TB
        b1["ojas-cpu CpuBackend (Exact, or Fast with Accelerate)"]
        b2["ojas-metal MetalBackend (118 of 120 Backend methods on 2026-11-30, device-resident, Fast f32 + opt-in bf16 accumulation)"]
        b3["ojas-wgpu WgpuBackend (device-resident WGSL, Fast)"]
    end

    subgraph Host["Host-Side Subsystems"]
        direction TB
        h1["ojas-core (Tensor host & device, Budget, Numerics)"]
        h2["ojas-autograd Tape (Reverse-mode AD, device tape)"]
        h3["ojas-infer (KV cache, greedy decode; CpuGpt on the CPU, DeviceDecoder on any Backend)"]
        h4["ojas-capi + go/ (In-process Go & C-ABI bridge)"]
        h5["ojas-io, ojas-data, ojas-oracle"]
        h6["ojas-model, ojas-train (StepProvider contract lives in ojas-core), ojas-qwen35 (config, names, groups, state; no step), ojas-cluster"]
    end

    subgraph Probes["HIP and Device Probes"]
        direction TB
        p2["ojas-hip (copy probe, feature hip)"]
        p3["ojas-device (kinds, system profile, ResourcePlan, bandwidth)"]
    end

    Host --> Backends
```

---

## Defect Countermeasures & Hardening Invariants

```mermaid
flowchart TD
    accTitle: Defensive hardening invariants and defect countermeasures
    accDescr: Summarizes five runtime safety guarantees covering checked AdamW step counters, all-ignored cross-entropy rejection, non-finite AdamW aborting, explicit GPU head-dimension caps, and bounded Safetensors header parsing.
    subgraph InvariantChecks["Defensive Hardening Guarantees"]
        C2["AdamW step counter overflow: next_step checked_add refuses u64::MAX"]
        C3["All-ignored cross-entropy: Zero valid targets returns Err(NonFinite)"]
        C4["AdamW non-finite store: Aborts before touching moment buffers"]
        C5["Head dim limit: Metal causal forward > 512; Metal backward, cached and general kernels and wgpu > 256 produce UnsupportedHeadDim"]
        C6["Safetensors parser: Capped 100MB header, max depth 64, no overlaps"]
    end
```

* **AdamW step counter overflow (verified):** `next_step` uses `checked_add` and refuses `u64::MAX`; verified by `step_counter_refuses_wrap` (`ojas-core/src/backend.rs`).
* **All-ignored cross entropy (verified):** Mean loss over zero valid targets returns `OjasError::NonFinite`; verified by `all_ignored_cross_entropy_is_nonfinite_not_a_zero_loss` (`ojas-cpu/tests/redteam.rs`).
* **AdamW non-finite store protection (verified):** Non-finite updates are rejected before moments change; verified by `adamw_refuses_a_nonfinite_f32_store_without_touching_moments` (`ojas-cpu/tests/redteam.rs`).
