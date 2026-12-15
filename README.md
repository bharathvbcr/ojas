# ojas

<p align="center">
  <img src="site/assets/ojas-tile-512.png" alt="The ojas logo: a dark red liquid-glass icosahedron with a glowing core" width="180" height="180" />
</p>

<p align="center">
  <a href="https://ojas.vbcr.dev/"><img src="https://img.shields.io/badge/docs-ojas.vbcr.dev-e11d48?style=flat-square" alt="Documentation"></a>
  <a href="https://ojas.vbcr.dev/#labs"><img src="https://img.shields.io/badge/interactive-live_labs-be123c?style=flat-square" alt="Interactive Labs"></a>
  <img src="https://img.shields.io/badge/rust-1.100%2B-orange?style=flat-square&logo=rust" alt="Rust 1.100+">
  <img src="https://img.shields.io/badge/go-1.27%2B-00ADD8?style=flat-square&logo=go" alt="Go 1.27+">
  <img src="https://img.shields.io/badge/metal-4-999999?style=flat-square&logo=apple" alt="Apple Silicon Metal 4">
  <img src="https://img.shields.io/badge/wgpu-portable_wgsl-blueviolet?style=flat-square" alt="wgpu Portable WGSL">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat-square" alt="License: MIT or Apache-2.0">
</p>

**ojas** (vital energy, the essence training spends) is a deterministic, **training-first universal framework in Rust**: tensors, autograd, optimizers, training loops, data, checkpoints and IO, with a CPU reference backend and wgpu and Metal backends plugging in as extensions (HIP is a copy probe behind a feature flag, not a backend). It is designed as a safe, modern alternative to PyTorch and TensorFlow for systems research and LLM training, and does only light inference (sampling and eval).

ojas serves as the central framework within a **modular compute ecosystem**:
- **[tessl](https://github.com/bharathvbcr/tessl)**: Dedicated Apple Silicon / Metal 4 acceleration extension and Mac inference engine (MPP TensorOps `matmul2d`, unified memory allocator, ICB decode, MLX quantization, EmbeddingGemma 2 multimodal towers, and canonical Metal compute kernels for `ojas-metal`).
- **[sparsl](https://github.com/bharathvbcr/sparsl)**: Dedicated Sparse Computing extension (CSR/CSC sparse matrix representations, deterministic SpMV, affine prefix scans, event-driven simulation, and structured sparsity).

> [!NOTE]
> **Modularity Rationale:** ojas, tessl, and sparsl are intentionally developed across separate checkouts and crates to guarantee:
> 1. **Decoupled Compile Cycles:** The universal training core is built in CI on Linux and macOS (`.github/workflows/test.yml` has no Windows job, so no CI job builds Windows; the only local check on record is an x86_64 Windows `cargo check` and clippy of `ojas-device` alone, `docs/adaptive-resources.md:50`, `:124`; a CI compile check is planned, ft-3902a4b3) without dragging in Xcode/Metal toolchains or heavy sparse proptest/mutation suites.
> 2. **Isolated Hardware Requirements:** Apple Silicon M-series specifics live in tessl; sparse event-driven kernels live in sparsl; universal CPU/wgpu training lives in ojas.
> 3. **Independent Profiling & Micro-Benchmarking:** GEMM tile sweeps and register tuning (tessl) vs sparsity crossover thresholds (sparsl) vs end-to-end training step throughput (ojas) iterate on their own benchmark harnesses.
> 4. **Independent Release Cadence & Separate Checkouts:** Downstream applications import only what they need without bloat (see [`docs/modular-extensions.md`](docs/modular-extensions.md) and [`docs/architecture.md`](docs/architecture.md)).

ojas pairs a compile-time safe Rust engine with an in-process Go API via `gusset`, zero-copy tensor views, reverse-mode automatic differentiation, and strict memory budgeting.

> [!TIP]
> **Setting up a checkout?** ojas does not build alone: tessl and gusset must sit beside it at fixed relative paths, on every OS. [Quick start](#quick-start) has the layout, the toolchains and a copy-paste [agent set-up prompt](#agent-set-up-prompt).

## Key Architectural Guarantees
- **Bit-Identical Reproducibility:** Single-threaded-order, index-increasing accumulation under `Numerics::Exact` guarantees bit-identical results across thread counts, worker scheduling, and machines.
- **Zero Silent Fallbacks:** Selecting a GPU backend (Apple Silicon Metal, wgpu) that cannot be initialized returns an explicit error immediately. It will **never silently downgrade to CPU execution**.
- **Explicit Budget Governance:** All allocations request permits from a hierarchical `Budget`. Over-budget allocations immediately return `OjasError::CapacityExceeded` without dynamic memory clamping, hidden page swapping, or uncatchable OOMs.
- **Zero-IPC Multi-Language Bindings:** High-performance Go and C-ABI integrations via `gusset` and `ojas-capi` link directly in-process with panic isolation boundaries, eliminating Python runtime overhead and serialization penalties.
- **Hardware Acceleration:** Native Apple Silicon Metal acceleration via `tessl` and custom Metal kernels, portable cross-platform `wgpu` compute shaders, and optimized CPU kernels (ARM64 NEON, x86_64 AVX2, Apple Accelerate).
- **Dual Optimizers & Target Model:** Out-of-the-box support for the nanolab GPT architecture with Muon NS5 (Newton-Schulz orthogonalization) and AdamW, sliding-window KV-cache autoregressive inference, top-k row sampling, streaming dataset loaders, and fast BPE tokenization.

**What runs today:**
- Coverage differs by backend; [`docs/op-coverage.md`](docs/op-coverage.md) has one row per `Backend` method (<!--cap:backend.total-->190<!--/cap-->). The CPU overrides <!--cap:backend.cpu.implemented-->173<!--/cap--> of the <!--cap:backend.total-->190<!--/cap-->; its other <!--cap:backend.cpu.defaults-->17<!--/cap--> are trait defaults: host behaviour for `upload`, `download`, `cast_bf16`, `to_bf16`, `to_f32`, `argmax_rows` and `topk_rows`, a constant for `sync`, `autocast_region` (which refuses `Bf16`), and `causal_sdpa_backward_recompute`, which composes the causal SDPA forward and backward. Metal overrides <!--cap:backend.metal.implemented-->144<!--/cap-->: <!--cap:backend.metal.refusing_code_list-->`abs_backward`, `abs_forward`, `adagrad_step`, `adam_step`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `cast_fp8_e4m3`, `cast_fp8_e5m2`, `clamp_backward`, `clamp_forward`, `grad_scaler_unscale_check`, `kl_div_backward`, `kl_div_forward`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `rmsprop_step`, `to_fp8_e4m3`, and `to_fp8_e5m2`<!--/cap--> is a trait default that refuses, and `autocast_region` is a default on every backend. wgpu overrides <!--cap:backend.wgpu.implemented-->138<!--/cap--> of the <!--cap:backend.total-->190<!--/cap-->: it runs the nanolab GPT op set and the Qwen3.5 hybrid-layer ops (causal conv1d+SiLU, chunked GDN, gated RMSNorm, partial RoPE, sigmoid and GDN log-decay, each a tolerance match to the CPU rather than bit for bit), and refuses the encoder and spatial ops. On wgpu, tiled GEMM (`gemm.wgsl`) keeps each lane's outputs in explicit `vec4<f32>` accumulators (four on the 64x64 tile, sixteen on the 128x128 tile) and reads or writes a whole `vec4` when all four elements are in bounds, with per-element guards at the edges; FlashAttention-2 (`attention.wgsl`, expanded by `ojas-kernels/src/source.rs`) holds its accumulators in generated `vec4<f32>` registers and runs the head-dimension loop (`d4`) outside the unrolled key columns (`c`); on Metal, RMSNorm, LayerNorm, RoPE, Per-Head Gate, and FlashAttention fold `ST_IN`/`ST_OUT` finiteness checks in-kernel (`ojas-metal/kernels/ojas_backend.metal`).
- General attention (`attention_forward`, `attention_forward_saving`, `attention_backward`): bidirectional self-attention, cross-attention ($T_q \ne T_k$), broadcastable additive score bias with dedicated gradient pass, and per-batch key-length masks. On Metal: routed to `tessl encoder_attn` at D=32/64 for self-attention ($T_q = T_k$), native decoupled $T_q \times T_k$ TensorOps flash cross-attention (`ojas_attn_fwd_d32` and `ojas_attn_fwd_d64`, without $O(m^2)$ pad-q zero-padding), tile-register additive logit bias (`boxRPB` via buffers `13..18`), split-K tiled attention (`ojas_xattn_part_dD`/`combine`) for short queries or D=16, and scalar fallback.
- Spatial operators: `conv2d` (arbitrary stride, pad, dilation, groups, depthwise; on Metal, 1x1 stride-1 unpadded conv skips im2col for direct NN GEMM, 2.03× (f32) and 2.1× (bf16-exact) faster than the im2col route it replaced at `[1, 256, 288, 288]` (min of 3 processes; no torch comparison; [`bench/results/2026-10-30-gemm-class/summary.md`](bench/results/2026-10-30-gemm-class/summary.md)), and selects the bf16 GEMM lane on bf16-exact operands), `conv_transpose2d` (kernel == stride), `max_pool2d`, `interpolate_bilinear` (both `align_corners` modes), window partition padding/cropping, and interleaved RoPE with 2-D axial tables. Planned `permute` executes row copies for contiguous 16-float spans and 2-D transpose tiles with fused finite tests.
- Vision & encoder forward and backward ops: LayerNorm forward and backward (two-pass f64 sums for mean and variance on CPU), channel LayerNorm forward and backward, `group_norm` (exact f64 two-pass on CPU, 3-pass GPU kernel on Metal with large-mean residual correction), erf GELU forward and backward (`gelu_erf_backward_exact`), `linear_bias` backward (evaluates $dX, dW, db$ simultaneously with frozen-weight $dW$ bypass), `broadcast_add` backward, `broadcast_mul` backward, `softmax_backward`, ReLU, `concat`, `slice` (whole-input finite check), and `fill` (torch.full equivalent with U32 `Ids::Below` bound).
- Cross-entropy: fused and linear cross-entropy on CPU, Metal and wgpu take the target-excluded form when standard target gradient $p_t - 1$ rounds to 0 (`log1p_exact`); Fast-tier vectorized exponentials under `Numerics::Fast`.
- Parity against real SAM 3.1 safetensors weights, PyTorch 2.14 activation fixtures via `ojas-oracle::sam_fixtures`, and 31 PyTorch 2.15 vision/encoder backward golden cases (`ojas-oracle/fixtures/encoder_bwd/golden.txt`, read by `ojas-oracle::encoder_golden`).
- The autograd `Tape` gradchecks a multi-head attention block against double-precision (`f64`) finite differences.
- `ojas-model` defines the nanolab GPT once (spec, `state_dict` names, order-independent init, the block) and runs it two ways: recorded on the `Tape` for training, eagerly through `Eval` for decoding. Its `Trainer` takes Muon + AdamW steps on any `Backend` and saves and resumes a checkpoint directory.
- The Go API drives that model in process: `LoadModel` or `NewModel` (`DeviceCPU`, `DeviceCPUParallel`, `DeviceCPUAuto`, `DeviceMetal`, `DeviceWgpu`), `OpenTrainer`, `TrainStep`, `SaveCheckpoint` and `Resume`, a high-throughput GPT-2 BPE tokenizer, and sampled `GenerateIDs`. Metal and wgpu fail closed when no device opens.
- `ojas-infer` decodes a nanolab-architecture model with `CpuGpt` on the CPU and with `DeviceDecoder` on any `Backend` (`ojas-infer/src/device.rs:42`; `ojas-infer/README.md` runs it on wgpu and Metal), greedy or sampled (top-k rows, temperature, top-p), with a sliding-window KV cache ring.
- `ojas-data` streams token binary formats (`u16`/`u32`), resumable batch sampling with counter-based RNG, and provides an optimized GPT-2 BPE tokenizer with byte and lossy decoding, pre-token caching, and output capping.
- CUDA is not part of this repository: a separate, private CUDA extension builds on these crates from outside, and no crate here depends on it.
- Qwen3.5 trains on the `Tape` through `ojas_model::qwen35::TapeStepProvider` (CPU or Metal). `ojas-qwen35` (macOS only) holds the host-neutral half of that route: the config reader, tensor names, optimizer groups and the state-directory format. It has no training step: the tessl whole-step provider was retired (decision D5, `ojas-qwen35/src/lib.rs:4-12`).
- Metal `bf16` accumulation (`MetalBackend::with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`): step-by-step nearest-even `bf16` accumulation on the Metal GPU across linear/GEMM (`ojas_gemm_bf16_accum`), spatial and hybrid convolutions (`conv2d` im2col/pointwise/depthwise, `conv_transpose2d`, and `causal_conv1d_silu` forward and backward), attention (`causal_sdpa`, flash/split-K/scalar general attention, `cached_attention`; attention backward refuses under this mode with `OjasError::Unsupported`), per-head sigmoid gate, all normalization forwards and backwards (`rms_norm`, `layer_norm`, `channel_layer_norm`, `group_norm`, `gated_rms_norm`), softmax and cross-entropy (`softmax_forward`/`_backward`, `cross_entropy_mean`, `linear_cross_entropy_mean`), sequence mean and L2 normalization (`seq_mean_forward`, `l2_normalize_forward`/`_backward`), pooling and interpolation (`max_pool2d_backward`, `interpolate_bilinear_forward`), `embedding_backward`, broadcast/bias/residual/value-residual/GDN-decay reductions and sums, `accumulate_grad`, and `muon_ns5_step`, while keeping default `f32` accumulation when off.

Model coverage by backend. A cell says "yes" only where a test in the repository constructs that backend and runs that model (read at bfc24e5; none of those tests was re-run for this table):

| Model | CPU | Metal | wgpu |
| :--- | :--- | :--- | :--- |
| nanolab GPT | yes: `oracle_forward_loss_and_logits` (`ojas-model/tests/oracle_parity.rs:364`, on `cpu_model`) | yes: `metal_trainer_matches_torch_on_the_tiny_fixtures` (`oracle_parity.rs:705`) | yes: `wgpu_trainer_matches_torch_on_the_tiny_fixtures` (`oracle_parity.rs:720`) |
| Qwen3.5 | yes: `six_straight_steps_equal_three_then_a_checkpoint_a_fresh_provider_and_three_more` (`ojas-model/tests/qwen35_step_provider.rs:520`, a `TapeStepProvider<CpuBackend>`) | yes: `on_metal_the_norm_and_the_update_read_each_gradient_once` (`qwen35_step_provider.rs:1686`) and `the_metal_tape_matches_transformers_and_the_cpu_tape` (`ojas-model/tests/qwen35_metal_tape.rs:47`, which returns early and passes when no Metal device opens, `:48`) | no `TapeStepProvider` test; the hybrid layer's ops match the CPU Tape in `the_layer_on_wgpu_matches_the_cpu_tape` and `the_gate_form_layer_on_wgpu_matches_the_cpu_tape` (`ojas-model/tests/wgpu_hybrid_tape.rs`, 2e-4 peak-relative) |
| toy image MLP (`ImageMlpProvider`, `ojas-model/src/image_mlp.rs:1-7`) | yes: `the_job_contract_is_enforced_literally` (`ojas-model/tests/image_mlp_provider.rs:307`, on `fresh()`, a CPU provider) | yes: `gpu_resume_is_bit_identical_and_matches_the_cpu_within_the_fast_tolerance` (`image_mlp_provider.rs:812`, `#[ignore]`, needs a Metal device) | no test |
| CNN, ViT | not yet (vision cards ft-4f11ce5a, ft-96023b34, ft-7f4f2d87) | not yet | not yet |

**What does not run yet:**
- bf16 accumulation on CPU and wgpu (Metal GPU supports full bf16 accumulation via `MetalBackend::with_bf16_accumulation(true)`; CPU and wgpu sum in `f32`, with bf16 as an optional autocast region and as `Bf16` operands to linear and attention).
- A HIP `Backend`: `ojas-hip` is a copy probe (`copy_roundtrip`, `ojas-hip/src/lib.rs:84`).
- Everything else on the ranked gap list below.

The ranked list of gaps, and what has closed since it was written, is in [`docs/pytorch-parity-plan.md`](docs/pytorch-parity-plan.md).

**Against PyTorch MPS on the GPU** ([`docs/bench-gpu-vs-torch.md`](docs/bench-gpu-vs-torch.md), measured under heavy external GPU load, so only direction is verified):
- ojas is slower on most rows. In round 5 (the latest paired round; torch 2.13.0 per `bench/results/2026-10-02-r5/env_torch.json`), a nanolab block forward + backward ran at 1.07× [0.96–1.16] torch's speed on Metal and 0.50× [0.49–0.56] on wgpu (`bench/results/2026-10-02-r5/summary.md:69,122`, both flagged "noisy - not quoted"; see Round 5 in `docs/bench-gpu-vs-torch.md`). Round 3 read 0.92× (Metal, mixed) and 0.41× (wgpu), also flagged noisy (`bench/results/2026-10-01-r3b/summary.md:69,122`), and round 1 read 0.37× and 0.18×. The GPU read 100% busy in rounds 3 and 5, so only the direction is verified.
- It led on Metal attention backward at head dim 64 only (mixed at 128; round 1 in `docs/bench-gpu-vs-torch.md`, section "Where ojas is faster"; round 5 read 1.71× and 1.79× at head dim 64 and 1.03× at 128, all flagged noisy, `bench/results/2026-10-02-r5/summary.md:34,36,38`) and on Metal AdamW in round 3 (1.55×, noisy; round 5's 1.53× is also flagged noisy, `bench/results/2026-10-02-r5/summary.md:61`), so those leads are direction only. Its `clip_grad_norm` lead is against torch 2.13–2.14 only, whose MPS norm ran each full reduction on one threadgroup. PyTorch fixed that kernel for 2.15. On the 2.15 nightly, torch's row takes 8.45 ms ([`bench/results/2026-10-05-torch215-clip`](bench/results/2026-10-05-torch215-clip/README.md)); ojas's Metal path, now tessl's `sq_norm`, takes 7.45 ms median (7.07 ms for the multi-tensor kernel it replaced; [`bench/results/2026-10-17-clip-sqnorm-ab`](bench/results/2026-10-17-clip-sqnorm-ab/README.md)). The two were not run together, so only the direction is verified. The 19.0 ms quoted earlier measured the path from before 0e3254f.
- HIP is a copy probe that does not implement `Backend`.

```
Status:          Kernel set, backends, nanolab model, trainer, adaptive resource planning and Go API built; remaining gaps in docs/pytorch-parity-plan.md
Host Target:     Apple M5 Pro (Metal 4), macOS 27 (Darwin 27.0.0 arm64)
Interactive App: https://ojas.vbcr.dev (Alternate: https://bharath.vbcr.dev/ojas)
License:         MIT OR Apache-2.0
```

**Verification:** the latest full workspace run: <!--count:ws.summary-->4353 passed, 0 failed, 99 ignored, 447 suites (`cargo test --workspace --release --no-fail-fast -- --test-threads=1` at `a9c807b`, 2026-12-05, Apple M5 Pro, macOS 27.2.1, Metal and wgpu on the real GPU, no OJAS-SKIP lines)<!--/count-->. Per-crate counts are from the run of <!--count:crates.date-->2026-12-05<!--/count--> (<!--count:crates.sum-->4330<!--/count--> passed across the crates below, Go <!--count:go.passed-->55<!--/count--> passed). Every number comes from [`docs/data/test-runs.json`](docs/data/test-runs.json); the run's logs are kept outside the repository, and `scripts/rerecord.sh` reproduces them.

> **Explore the Interactive Web Experience:** The [**ojas interactive documentation**](https://ojas.vbcr.dev) has live labs for each guarantee: bit-identical reductions across thread counts, memory budget refusal, no silent device fallback, the Go panic firewall, and checked shape arithmetic, plus the CPU versus PyTorch timings.

---

## Why ojas? (A PyTorch & TensorFlow Alternative)

Mainstream frameworks like PyTorch and TensorFlow carry decades of legacy baggage: hidden global state, silent CPU fallbacks that mask hardware misconfigurations, nondeterministic multithreaded reductions, memory fragmentation, and cumbersome multi-language bindings that rely on heavyweight Python runtimes.

ojas is engineered from first principles with radical architectural guarantees:

```mermaid
flowchart TD
    accTitle: Legacy deep learning framework issues mapped to ojas architectural guarantees
    accDescr: Contrasts six pain points of legacy frameworks—seed drift, silent CPU fallback, memory clamping, Python runtime overhead, integer overflow, and opaque C++ internals—against six explicit guarantees in ojas.
    subgraph PyTorchTF["Legacy Frameworks (PyTorch / TensorFlow)"]
        L1["Implicit Global State & Seed Drift"]
        L2["Silent CPU Fallback on Missing GPU\n(Hides deployment bottlenecks)"]
        L3["Dynamic Memory Clamping & OOM Panics"]
        L4["Heavyweight Python-Centric Runtime Stack"]
        L5["Integer Overflow Hazards in Long Training Steps"]
        L6["Complex C++ Codebase with Opaque Abstractions"]
    end

    subgraph ojasPrinciples["ojas Architectural Guarantees"]
        O1["Bit-Identical Determinism under Numerics::Exact (opt-in)"]
        O2["Zero Silent Fallbacks: Explicit Hardware Refusal\n(Fail fast, fail loud)"]
        O3["Explicit Budget Governance: try_reserve() Never Clamps"]
        O4["Pure Rust Core with Direct In-Process Go & C-ABI Bindings"]
        O5["overflow-checks = true in Release\n(step counters use checked_add; some ids wrap or saturate)"]
        O6["#![forbid(unsafe_code)] on most library crates\n(ojas-simd and ojas-device deny it and carry unsafe blocks; not set on ojas-gusset-engine or ojas-qwen35; lifted under the hip feature; ojas-metal/build.rs has one unsafe block)"]
    end

    L1 -.->|Solved By| O1
    L2 -.->|Solved By| O2
    L3 -.->|Solved By| O3
    L4 -.->|Solved By| O4
    L5 -.->|Solved By| O5
    L6 -.->|Solved By| O6
```

> [!IMPORTANT]
> **Deterministic Bit-Identicality:** `CpuBackend` defaults to `Numerics::Fast`: FMA, and on macOS Accelerate for GEMMs of at least 2^13 multiply-adds (`ojas_cpu::FAST_WHOLE_CALL_MACS`), as PyTorch's CPU `linear` does. Opt into `Numerics::Exact` with `.with_numerics(Numerics::Exact)` for single-threaded-order, index-increasing accumulation. Under Exact, identical seeds give identical bits across thread counts and machines. The C/Go API selects it for CPU sessions only: `LoadOptions.Numerics` (`NumericsExact`, `go/api.go:180-190`, decoded at `ojas-capi/src/load.rs:313-321`); Metal and wgpu sessions refuse a numerics choice, and the default is Fast.
> 
> **Zero Silent Fallback:** Selecting a GPU backend (Metal or wgpu) that cannot be initialized returns an explicit error immediately. It will **never silently downgrade to CPU execution**.

---

## Framework Architecture

ojas is structured as a modular stack of focused, single-responsibility crates:

```mermaid
flowchart TD
    accTitle: Full ojas workspace architecture and modular compute extensions
    accDescr: Maps Go, Rust, and C applications through gusset and ojas-capi into high-level model, autograd, training, inference, and clustering crates, core substrates, hardware compute backends, and external tessl and sparsl extensions.
    subgraph Applications["User Applications & Service APIs"]
        GoApp["Go Services & Applications\n(github.com/bharathvbcr/ojas/go)"]
        RustApp["Rust Binaries, Services & CLIs"]
        ForeignApp["C / C++ / Embedded Host Applications"]
    end

    subgraph Interop["In-Process Interop & Foreign Function Interface"]
        Gusset["ojas-gusset-engine\n(libgusset.a Worker Pool & Ticket Queue)"]
        CAPI["ojas-capi\n(C-ABI Engine, Session Store, Panic Isolation Boundary)"]
    end

    subgraph HighLevel["Model, Autograd & Inference Layer"]
        Infer["ojas-infer\n(Autoregressive Decoding, KV Cache, Logit Validation)"]
        Autograd["ojas-autograd\n(Dynamic Reverse-Mode Tape & f64 Gradcheck)"]
        Model["ojas-model\n(nanolab GPT written once: spec, init, Graph block, Trainer, checkpoint dir)"]
        Qwen35["ojas-qwen35\n(Qwen3.5 config, tensor names, optimizer groups, state format; macOS only; no step)"]
        Train["ojas-train\n(Training loop, schedules, recipes; re-exports the StepProvider contract)"]
        Cluster["ojas-cluster\n(e-means and Lloyd's k-means; CPU SIMD, Metal via tessl on macOS)"]
    end

    subgraph CoreEngine["Tensor Substrate & System Types"]
        Core["ojas-core\n(Tensor, Strides, Offset Slicing, Budget, DType, Errors)"]
        Device["ojas-device\n(Device Kinds, System Profile, ResourcePlan; no router)"]
        IO["ojas-io\n(Strict Safetensors Parser, Binary Checkpoint v1)"]
        Data["ojas-data\n(Dataset Streaming, Token Binary Formats, Deterministic RNG)"]
        Oracle["ojas-oracle\n(IEEE-754 f64 Numerical Reference Fixtures)"]
    end

    subgraph HardwareBackends["Pluggable Hardware Compute Backends"]
        CPU["ojas-cpu\n(CpuBackend: Fast default, Accelerate on macOS; Exact packed GEMM opt-in)"]
        SIMD["ojas-simd\n(NEON GEMM, AVX2, and Accelerate cblas_sgemm wrapper)"]
        Metal["ojas-metal\n(MetalBackend, device-resident, via tessl)"]
        WGPU["ojas-wgpu\n(WgpuBackend, device-resident WGSL)"]
        Kernels["ojas-kernels\n(Shared WGSL sources, workgroup geometry, parity harness)"]
        HIP["ojas-hip\n(Copy probe; no HIP kernel; not a Backend)"]
    end

    subgraph ModularExtensions["Modular Compute Extensions (Dedicated Checkouts)"]
        TesslExt["tessl (Metal 4 Extension & Mac Inference)\nMPP TensorOps, SharedBuf UMA, KV Caches, EmbeddingGemma 2"]
        SparslExt["sparsl (Sparse Computing Extension)\nDeterministic SpMV, CSR/CSC, Affine Scans, Event Simulation"]
    end

    GoApp --> Gusset
    Gusset --> CAPI
    ForeignApp --> CAPI
    RustApp --> HighLevel
    CAPI --> HighLevel
    Infer --> Model
    Model --> Autograd

    HighLevel --> CoreEngine
    HighLevel --> HardwareBackends
    HardwareBackends --> CoreEngine
    CoreEngine --> HardwareBackends

    Metal -->|Zero-Copy UMA & Metal 4 Kernels| TesslExt
    Cluster -.->|feature metal, macOS| TesslExt
    CoreEngine -.->|Sparse Tensor & Linear Algebra| SparslExt
```

---

## Core Capabilities & Subsystems

### 1. General-Purpose Tensor Engine (`ojas-core`)
* **Zero-Copy Views:** Tensor representations track an explicit `byte_offset`. Sub-views created via `.narrow()` adjust byte offsets without memory re-allocation or buffer copying.
* **Strict Memory Budgets:** Memory consumption is governed by an explicit `Budget`. When an allocation exceeds limits, `try_reserve()` returns `OjasError::CapacityExceeded` immediately rather than swapping or resizing.
* **Type System:** `DType` tags `F32`, `Bf16`, `F16` and `U32`. Every backend accumulates in `F32` by default (token ids in `U32`), and `MetalBackend` supports opt-in step-by-step `bf16` accumulation across all GPU reductions and dot products via `MetalBackend::with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`. The matmul-class ops (`linear_*`, `causal_sdpa_*`, `attention_*`, and `conv2d_forward`) also take `Bf16` operands on backends whose `bf16_operands()` is true (CPU, Metal and wgpu), widened into `f32` (or `bf16` on Metal when `bf16_accumulation` is enabled); on the CPU and Metal so does the tied table (the embedding gather and backward, and the fused cross-entropy's weight), read in place without an `f32` copy of the table. Every other op refuses non-`F32` dtypes (`docs/dtype-policy.md`). `ojas-io` decodes BF16/F16 safetensors to `f32` and encodes back with round-to-nearest-even.
* **Device Tensors:** `Tensor::from_device` wraps a backend's buffer. `to_host` copies it back and is counted per budget tree by `Budget::device_readbacks`. `device_buffer_mut` requires sole ownership of the storage. The default `Backend::upload` returns `Unsupported` for a host tensor on a non-CPU backend; there is no CPU fallback.

```mermaid
flowchart LR
    accTitle: Zero-copy tensor slicing over shared Arc storage
    accDescr: Shows a parent tensor view at byte offset 0 and a narrowed child view at byte offset 1024 sharing the same underlying active storage region without copying data.
    subgraph Storage["Shared Storage (Arc<Storage>: typed host Vec, device or mapped buffer)"]
        Pad["Leading Offset [0 .. byte_offset)"]
        Active["Active Tensor Slices [byte_offset .. byte_offset + active_bytes)"]
        Unused["Unused Capacity"]
    end

    subgraph View1["Parent Tensor [2, 16, 64]"]
        V1["byte_offset = 0"]
    end

    subgraph View2["Sliced View: narrow(1, 4, 8)"]
        V2["byte_offset = 1024 bytes (zero-copy)"]
    end

    View1 --> Active
    View2 --> Active
```

> [!NOTE]
> All tensor allocations must request permits from a `Budget`. If an allocation exceeds available capacity, `try_reserve()` returns `Err(OjasError::CapacityExceeded)`. Infallible runtime calls (`vec!`, `format!`, `thread::spawn`) operate outside this budget and can still abort if physical host RAM is exhausted.

---

### 2. Reverse-Mode Automatic Differentiation (`ojas-autograd`)
* **Tape-Based Computation Graph:** Dynamic tape recording variable nodes (`Var`) and operational adjoints for forward and reverse sweeps.
* **Numerical Gradcheck Oracle:** Analytical f32 gradients are verified against double-precision (`f64`) central finite differences, ensuring mathematical soundness down to machine tolerances.
* **Device Tape Residency:** On non-CPU backends (`MetalBackend`, `WgpuBackend`), `leaf` and input tensors are uploaded once. Reshape is a zero-copy view. The backward seed is uploaded, and non-root cross-entropy gradients are scaled on the device using rank-1 linears. Intermediate activations stay resident on GPU; the loss download is the only audited readback.

```mermaid
flowchart LR
    accTitle: Reverse-mode autograd forward tape and backward adjoint pass
    accDescr: Illustrates forward execution from leaf variables through linear and activation ops to loss, followed by reverse-mode adjoint propagation from a unit loss seed to accumulate weight and input gradients.
    subgraph ForwardTape["Forward Execution"]
        x["Var x"] --> op1["Op: Linear(x, W)"]
        W["Var W"] --> op1
        op1 --> h["Var h"]
        h --> op2["Op: Activation(h)"]
        op2 --> loss["Var Loss"]
    end

    subgraph BackwardTape["Reverse-Mode Adjoint Execution"]
        dLoss["Seed dLoss = 1.0"] --> adj2["Adjoint: dActivation"]
        adj2 --> adj1["Adjoint: dLinear"]
        adj1 --> dW["Accumulate dW"]
        adj1 --> dx["Accumulate dx"]
    end

    ForwardTape ==> BackwardTape
```

---

### 3. Native & Portable Hardware Backends
* **CPU (`ojas-cpu`):** `CpuBackend` defaults to `Numerics::Fast`; `Numerics::Exact` (opt-in) uses a packed GEMM on a persistent thread pool; bit-identical to pre-change golden digests at thread counts 1, 2, 3, 7, 16, and 18. `Numerics::Fast` on macOS sends products of $\ge 2^{13}$ multiply-adds (`FAST_WHOLE_CALL_MACS`) to Apple Accelerate `cblas_sgemm`; smaller Fast products stay on `tile_fast`. Off macOS the cutoff is $2^{21}$.
* **SIMD (`ojas-simd`):** Fast-tier GEMM kernels including ARM64 NEON (single-thread throughput not recorded in any committed artifact), x86_64 AVX2+FMA, portable FMA fallback, and Apple Accelerate wrapper.
* **Metal (`ojas-metal`):** `MetalBackend` implements <!--cap:backend.metal.implemented-->144<!--/cap--> of the <!--cap:backend.total-->190<!--/cap--> `Backend` methods on device tensors through `tessl` GEMM and its own `.metal` kernels (<!--cap:backend.metal.defaults_code_list-->`abs_backward`, `abs_forward`, `adagrad_step`, `adagrad_step_batch`, `adam_step`, `adam_step_batch`, `adamw_step_scaled`, `autocast_mode`, `autocast_region`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `cast_f16`, `cast_fp8_e4m3`, `cast_fp8_e5m2`, `clamp_backward`, `clamp_forward`, `grad_scaler_unscale_check`, `kl_div_backward`, `kl_div_forward`, `linear_accumulate`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `native_bf16_compute`, `native_f16_compute`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `rmsprop_step`, `rmsprop_step_batch`, `scan_f32_grads`, `to_f16`, `to_fp8_e4m3`, and `to_fp8_e5m2`<!--/cap--> are trait defaults on Metal; see `docs/op-coverage.md`). Causal attention is a tiled TensorOps forward plus a FlashAttention-2-style backward, with no `T×T` scores stored, at head dims up to <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> in the causal forward and <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> in the backward (`METAL_MAX_HEAD_DIM`, `METAL_MAX_GENERAL_HEAD_DIM`). Grouped-query attention is native: <!--cap:attention.gqa_training-->Training and eval both support grouped-query attention (n_head a multiple of n_kv_head); nanolab's default is multi-head.<!--/cap--> (`ojas-model/src/spec.rs:236`), and the kernels read each KV head in place. Numerics default to `Fast` (`f32` accumulation; opt-in step-by-step `bf16` accumulation via `with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`). `with_numerics(Numerics::Exact)` sends linear products and the grouped conv2d GEMM through tessl `gemm_fixed_order_*` (ascending `k`, contraction off). That flag does not redirect attention or the other reductions, and bf16 accumulation does not take the Exact GEMM.
* **wgpu (`ojas-wgpu`):** `WgpuBackend` keeps tensors device-resident and executes portable WGSL compute shaders. Numerics `Fast`, tolerance 1e-4 relative against CPU. Muon NS5 runs in f32 and is checked against `CpuBackend` (`ojas-wgpu/tests/muon.rs`). A non-finite result is reported at the next `sync`, `download` or `clip_grad_norm`, naming the first op that produced it (`ojas-wgpu/tests/faults.rs`).
* **Kernels (`ojas-kernels`):** WGSL shader modules for `WgpuBackend` (`ojas-kernels/src/wgsl/`), workgroup grid calculations, and a parity harness whose comparison fails on any non-finite value.
* **HIP (`ojas-hip`):** Optional compile flag (`--features hip`). `ojas-hip` is a copy probe and does not implement `Backend`; it is not reachable from Go.

```mermaid
flowchart TD
    accTitle: Explicit device selection and refusal paths in Go LoadModel
    accDescr: Branches on opts.Device to configure single-thread, parallel, or auto CPU sessions or probe Metal and wgpu hardware, returning an explicit error instead of silently falling back to CPU when a GPU is unavailable.
    LoadOn["Go LoadModel(ctx, path, LoadOptions)"] --> Kind{"opts.Device"}

    Kind -->|DeviceCPU| CPU["CpuBackend (1 thread)"]
    Kind -->|"DeviceCPUParallel (threads 1..=256)"| CPUP["CpuBackend, threads"]
    Kind -->|DeviceCPUAuto| CPUA["CpuBackend, auto_threads from plan thread ceiling"]
    Kind -->|DeviceMetal| Metal{"Metal device opens?"}
    Kind -->|DeviceWgpu| Wgpu{"wgpu adapter opens?"}

    Metal -->|Yes| MetalB["MetalBackend session (Device-Resident)"]
    Metal -->|No| MetalErr["Load returns explicit device error\n(NO silent CPU session)"]
    Wgpu -->|Yes| WgpuB["WgpuBackend session (Device-Resident)"]
    Wgpu -->|No| WgpuErr["Load returns explicit wgpu error\n(NO silent CPU session)"]
```

> [!WARNING]
> Metal and wgpu attention enforce strict head dimension limits. wgpu stops at $d_{\text{head}} \le$ <!--cap:attention.wgpu_max_head_dim-->256<!--/cap--> (`ATTENTION_MAX_HEAD_DIM`). Metal's causal attention forward runs to <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> (`METAL_MAX_HEAD_DIM`, the `ojas_attn_fwd_d512` kernel; a head of 257 to 511 pads onto it), while the other attention kernels ojas builds (the backward, cached attention, the general forward kernels) stop at <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> (`METAL_MAX_GENERAL_HEAD_DIM`; a non-causal `attention_forward` routed to tessl's `encoder_attn` runs 512 on that kernel's own limit). A larger head dimension returns `Err(OjasError::UnsupportedHeadDim)`; nothing is clamped or truncated. Causal SDPA accepts fewer KV heads than query heads.

---

### 4. Modular Compute Extensions (`tessl` & `sparsl`)

ojas delegates platform-specialized and domain-specialized execution to dedicated, decoupled modular extensions:

* **Apple Silicon Metal 4 Extension (`tessl`):**
  - **Role:** High-throughput Mac inference engine and canonical Metal 4 compute substrate for `ojas-metal`.
  - **Shared Memory Pools (Zero-Copy UMA):** `tessl::SharedBuf` implements `ojas_core::MappedBuffer` (`ojas-core/src/hal.rs`) over pooled `StorageModeShared` Metal allocations. CPU threads and Metal kernels access the same physical host pointers without intermediate memory copies, synchronized via timeline completion fences (`last_use`, `last_write`).
  - **Authoritative Budgeting:** `ojas_core::Budget` governs memory consumption; `BudgetTrimHandler` automatically flushes tessl's buffer pool freelist under pressure before allocations fail.
  - **Kernels:** MPP TensorOps `matmul2d`, cooperative register accumulation, flash cross-attention, KV-cache managers, MLX Q4 GEMV/GEMM, Q8 GEMV and a per-group matmul2d, int8 and W4A8 GEMM, decode-only grouped-query attention, a fixed-order f32 GEMM for `Numerics::Exact` linear products and the grouped conv2d GEMM, and EmbeddingGemma 2 multimodal towers.

* **Sparse Computing Extension (`sparsl`):**
  - **Workspace Status:** <!--cap:extensions.sparsl.status-->optional; not wired into any ojas workspace manifest<!--/cap-->.
  - **Role:** Deterministic sparse and scan compute kernels for event-driven simulation, structured sparsity, and sparse neural execution.
  - **Representations & Operations:** Compressed Sparse Row (CSR) and Column (CSC) matrix representations, deterministic Sparse Matrix-Vector multiplication (SpMV), chunked prefix scans over affine maps, and structure-of-arrays column buffers.
  - **Honesty Invariant & Fail-Closed Gates:** Backends cannot silently degrade or substitute CPU execution; every `SparseOp` validates column indices against matrix extents before dispatch.
  - **Deep Learning Interop:** Provides sparse gradient masks, dynamic sparse recompute maps, and event gating (`st-gate`) for sparse neural architectures.

* **The Modularity Rationale:**
  1. *Decoupled Compile Cycles:* Xcode Metal toolchain builds (`xcrun metal`, `metallib`) and intensive sparse property testing (`proptest`, mutation suites) do not block or slow down core universal framework builds on Linux (CI-built; Windows is planned, not built).
  2. *Isolated Hardware Requirements:* Apple Silicon M-series specifics live in `tessl`; generic CPU and optional Metal sparse kernels live in `sparsl`; universal multi-platform training lives in `ojas`.
  3. *Independent Profiling:* GEMM tile sweeps (`tessl`) vs sparse crossover thresholds (`sparsl`) iterate on distinct benchmark suites.
  4. *Independent Release Cadence:* Lightweight downstream consumers depend only on the exact compute capabilities they require.
  See [`docs/modular-extensions.md`](docs/modular-extensions.md) for full architectural contracts.

---

### 5. Dual Optimizer Architecture (`ojas-cpu`)

Model parameters are automatically partitioned across two distinct optimizers based on tensor rank:

```mermaid
flowchart TD
    accTitle: Dual optimizer architecture routing parameters to Muon and AdamW
    accDescr: Partitions model parameters so 2D weight matrices are optimized by Muon NS5 with Newton-Schulz orthogonalization and 1D vectors, embeddings, norms, and biases are optimized by AdamW.
    subgraph ModelParams["Model Parameter Topology"]
        Matrices["2D Weight Matrices (Rank >= 2)\n- Attention Q, K, V, Out Projections\n- SwiGLU Gate, Up, Down Projections\n- Attention Gate Matrix"]
        Vectors["1D Vectors & Embeddings (Rank < 2)\n- Token / LM Head Embeddings\n- RMSNorm Scale Weights\n- Attention Gate Biases\n- Value Residual Lambdas"]
    end

    subgraph DualOptimizers["Dual Optimizers"]
        Muon["Muon NS5 Optimizer\n- 5th-order Newton-Schulz polynomial in f32\n(bf16 by config; nanolab runs it in bf16)\n- Nesterov momentum (0.99)\n- Zeropower orthogonalization"]
        AdamW["AdamW Optimizer\n- PyTorch single-tensor order (decay first)\n- eps = 1e-8 outside square root\n- Cosine learning rate scheduling"]
    end

    Matrices --> Muon
    Vectors --> AdamW
```

* **Step Counter Safety:** `next_step` performs checked integer addition, returning `OjasError::OutOfRange` at `u64::MAX`.
* **Safe Gradient Clipping:** Global gradient norm clipping includes a regularizer (`CLIP_GRAD_NORM_EPS = 1e-6`) to prevent division by zero.
* **Moment Protection:** If an update evaluates to non-finite numbers, the step aborts before optimizer moments are modified.

---

### 6. In-Process Multi-Language Integration (`go/`, `ojas-capi`)
* **Zero-IPC Overhead:** Go calls the Rust engine in-process through CGO and `gusset`. Go sends paths, token ids and options; the engine holds each model on its device. The calls are `LoadModel`/`NewModel`, `OpenTrainer`, `TrainStep`, `SaveCheckpoint`/`Resume`, `LoadTokenizer`/`Tokenize`/`Detokenize`/`DetokenizeLossy`/`TokenID`, `GenerateIDs`, `SystemProfile`, `SetMemoryCeiling`, `Free`, and `Close` (see [`go/README.md`](go/README.md)). The old stub `Step` opcode is retired.
* **Device Selection:** `LoadOptions.Device` selects `DeviceCPU`, `DeviceCPUParallel`, `DeviceCPUAuto`, `DeviceMetal` or `DeviceWgpu`. `DeviceCPUAuto` automatically sizes CPU pool threads to the system thread ceiling (usable CPUs capped by cgroup quota). A GPU backend that cannot open is an error, never a CPU model. A step reads back only its loss.
* **One Memory Ceiling & Pressure Admission:** Every model's `BudgetBytes` is a child of a process-wide ceiling (default 1 GiB, or machine hard limit `hard_memory_limit` if smaller). `SetMemoryCeiling` raises it and is refused for 0, while any model is open, or if `bytes` exceeds physical RAM/cgroup limits (`ErrCapacity`). Under critical kernel memory pressure (`ErrPressure`), calls that allocate are refused before starting while `SaveCheckpoint` and `Free` continue to run.
* **Preflight & Step Budget Tracking:** Model load/new preflights parameter size against session budget before device allocation; `Trainer` preflights total state and optimizer scratch (`optimizer_scratch_bytes`), measuring high-water peak usage (`Budget::peak_bytes`) per step without memory leaks.
* **Panic Boundary Isolation:** Rust panics on worker threads are caught by `catch_unwind`, preventing host Go process crashes. The handle is then poisoned (`gusset.ErrPoisoned`) until closed.

```mermaid
sequenceDiagram
    accTitle: In-process Go to Rust training step sequence through gusset and ojas-capi
    accDescr: Traces a Go TrainStep call through libgusset.a, ojas-capi with panic isolation, and ojas-model Trainer onto the session backend, returning only the scalar loss and serialized StepResult stats.
    autonumber
    participant Go as Go Application (go/api.go)
    participant Gusset as Worker Pool (libgusset.a)
    participant CAPI as FFI Engine (ojas-capi)
    participant Model as ojas-model Trainer
    participant Backend as Backend (CPU / Metal / wgpu)

    Go->>Gusset: ojas.TrainStep(ctx, id)
    Gusset->>CAPI: dispatch(OP_TRAIN_STEP)
    Note over CAPI: catch_unwind catches panics (not aborts)
    CAPI->>Model: Trainer step on the session's backend
    Model->>Backend: Forward + fused CE + Backward + Muon/AdamW
    Backend-->>Model: loss (the only readback)
    Model-->>CAPI: StepResult{Loss, GradNorm, MatrixLR, AdamLR, Step, Tokens}
    CAPI-->>Gusset: Serialized stats
    Gusset-->>Go: ojas.StepResult, nil
```

> [!CAUTION]
> If a worker thread panics while holding the `ojas-capi` session table lock, the next lock acquisition **clears every session in the table** to prevent stale state corruption. `catch_unwind` cannot catch OS process aborts, stack overflows, or infallible memory allocation panics.

---

### 7. Target Model: nanolab Default GPT

The v1 target is the **124M parameter nanolab default GPT** (12 layers, width 768, 12 heads of 64, SwiGLU 2048, vocabulary 50304, tied embedding). [`ojas-model`](ojas-model) implements it once: `ModelSpec::nanolab_124m` and a small CI `ModelSpec::tiny`, nanolab `state_dict` names (so torch exports load unchanged), the block over a `Graph` trait, and a `Trainer`. CI runs the tiny spec and a checked-in 40 KB fixture (2 layers, d 16, vocabulary 64); docs/status.md records no full 124M training run. [`docs/framework-design.md`](docs/framework-design.md) has the design and [`docs/shape-contract.md`](docs/shape-contract.md) the shape rules every backend shares. `CpuGpt` in `ojas-infer` is the fast CPU decoder. Metal trains through `MetalBackend` and the same `Tape`; there is no separate Metal training step. The block below is the nanolab layer:

```mermaid
flowchart TD
    accTitle: nanolab default GPT transformer layer architecture
    accDescr: Follows input activations through pre-RMSNorm, QKV projections, per-head QK-norm, half-split RoPE, value residual blending, causal SDPA, per-head sigmoid gating, output projection, residual addition, post-RMSNorm, SwiGLU MLP, and final residual addition.
    subgraph TransformerBlock["nanolab GPT Transformer Layer"]
        In["Input x [B, T, D]"] --> Norm1["RMSNorm (eps = 1e-6)"]
        
        subgraph AttnBlock["Gated Causal Attention Mixer"]
            Norm1 --> QKV["Q, K, V Projections [B, T, H, d]"]
            QKV --> QKN["Per-Head RMS QK-Norm (q, k)"]
            QKN --> RoPE["Half-Split RoPE (q, k)"]
            QKV --> VR["Value Residual on v: (1 - s) v + s v0, s = sigmoid(vr_lambda)\n(layers after the first)"]
            RoPE --> SDPA["Causal Scaled Dot-Product Attention"]
            VR --> SDPA
            
            Norm1 --> Gate["Per-Head Gate on h: sigmoid(h W_g + b_g)"]
            SDPA --> GatedAttn["Gated Attn = SDPA * Gate"]
            Gate --> GatedAttn
            
            GatedAttn --> OutProj["Output Projection"]
        end
        
        OutProj --> ResAdd1["Residual Add (+)"]
        In --> ResAdd1
        
        subgraph MLPBlock["SwiGLU MLP Mixer"]
            ResAdd1 --> Norm2["RMSNorm (norm2)"]
            Norm2 --> SwiGLU["SwiGLU: down(silu(h2 W_gate) * (h2 W_up))"]
        end
        
        SwiGLU --> ResAdd2["Residual Add (+)"]
        ResAdd1 --> ResAdd2
        ResAdd2 --> Next["Next Layer Activations"]
    end
```

---

## Workspace Crate Catalog

Per-crate counts are from the run of <!--count:crates.date-->2026-12-05<!--/count-->: <!--count:crates.command-->`cargo test -p <crate> --release --no-fail-fast -- --test-threads=1`<!--/count-->, <!--count:crates.sum-->4330<!--/count--> passed across the crates below. The Go count is <!--count:go.command-->`go test -a -tags gusset_pkgconfig -count=1 -timeout 20m -v ./...`<!--/count-->. The latest recorded full workspace run is at the top of this file; the numbers live in [`docs/data/test-runs.json`](docs/data/test-runs.json) and details are in [`docs/status.md`](docs/status.md).

| Crate | Purpose | Key Symbols | Tests Run |
| :--- | :--- | :--- | :--- |
| [`ojas`](ojas) | Curated umbrella facade & unified prelude | `ojas::prelude::*`, `NanolabTrainConfig`, `LappiTrainConfig`, opt-in GPU features (`wgpu`, `metal`, `hip`) | see `cargo test -p ojas` |
| [`ojas-core`](ojas-core) | Core tensor engine & invariants | `Tensor` (host & device, typed host storage), `Backend` (`optimizer_scratch_bytes`), `Numerics`, `Budget` (`peak_bytes`, `reset_peak`, `check_room`), `DType`, `OjasError`, `shapes` validators | <!--count:crate.ojas-core-->356 passed, 6 ignored<!--/count--> |
| [`ojas-cpu`](ojas-cpu) | High-performance CPU backend | `CpuBackend`, `with_threads`, `with_numerics`, packed GEMM, Accelerate BLAS, cosine and WSD schedules, pointwise parallel, budget scratch & pool stress | <!--count:crate.ojas-cpu-->634 passed, 19 ignored<!--/count--> |
| [`ojas-simd`](ojas-simd) | SIMD GEMM & NEON vector kernels | NEON GEMM, AVX2, `sgemm_accelerate`, `gather_embedding_rows`, `split_nanolab_head_pairs_append`, token bands, vDSP, vForce | <!--count:crate.ojas-simd-->61 passed<!--/count--> |
| [`ojas-metal`](ojas-metal) | Apple Silicon Metal backend | `MetalBackend` (<!--cap:backend.metal.implemented-->144<!--/cap--> of <!--cap:backend.total-->190<!--/cap--> `Backend` methods; tiled attention, D ≤ <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> causal forward and D ≤ <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> otherwise, grouped-query; opt-in `with_bf16_accumulation`; deferred faults; training step) | <!--count:crate.ojas-metal-->855 passed, 24 ignored<!--/count--> |
| [`ojas-wgpu`](ojas-wgpu) | Portable WGSL backend | `WgpuBackend` (device-resident WGSL compute; Muon NS5; named first fault; linear CE) | <!--count:crate.ojas-wgpu-->351 passed, 7 ignored<!--/count--> |
| [`ojas-kernels`](ojas-kernels) | Shared kernel geometry & sources | Launch geometry, kernel source, NaN-safe parity harness | <!--count:crate.ojas-kernels-->18 passed<!--/count--> |
| [`ojas-kernelgen`](ojas-kernelgen) | Shared declarative GPU kernel codegen | Typed expression IR, deterministic WGSL/MSL/CUDA/Rust emitters, host parity mirrors | see `cargo test -p ojas-kernelgen` |
| [`ojas-autograd`](ojas-autograd) | Reverse-mode tape & gradcheck | `Tape`, `Var`, `Grad`, `backward_seeded`, `take_grad`, fused head, `central_diff` (f64 oracle) | <!--count:crate.ojas-autograd-->228 passed, 1 ignored<!--/count--> |
| [`ojas-nn`](ojas-nn) | Composable neural network modules, optimizers & generic trainer | `Module`, `Executor`, `Eval`, `Sequential`, `Linear`, `Conv2d`, `Embedding`, `LayerNorm`, `RmsNorm`, `GroupNorm`, `BatchNorm2d`, `ParamStore`, `AdamW`, `Adam`, `Sgd`, `RMSprop`, `Adagrad`, `Muon`, `GradScaler`, `Trainer` | see `cargo test -p ojas-nn` |
| [`ojas-dist`](ojas-dist) | Multi-rank distributed training primitives (DDP & FSDP) | `Communicator`, `InProcessGroup`, `ProcessGroup`, `Ddp`, `Fsdp`, `ReduceOp`, `all_reduce`, `all_gather`, `reduce_scatter` | see `cargo test -p ojas-dist` |
| [`ojas-model`](ojas-model) | The nanolab GPT, written once | `ModelSpec`, `param_table`, `init_params`, `Graph`, `Eval`, `block`, `Trainer` (`save`, `resume_from`, preflight room checks, step peak tracking) | <!--count:crate.ojas-model-->595 passed, 8 ignored<!--/count--> |
| [`ojas-io`](ojas-io) | Formats & serialization | Streaming safetensors (F32/BF16/F16/I64/U16), Checkpoint v1, `replace_dir_with` | <!--count:crate.ojas-io-->231 passed<!--/count--> |
| [`ojas-data`](ojas-data) | Dataset ingestion & tokenization | Token bins (u16/u32), seeded resumable batch sampler, GPT-2 BPE, counter-based RNG | <!--count:crate.ojas-data-->92 passed, 4 ignored<!--/count--> |
| [`ojas-infer`](ojas-infer) | Autoregressive inference | `CpuGpt` (nanolab block, GQA), KV cache, greedy and temperature/top-k/top-p sampling | <!--count:crate.ojas-infer-->58 passed<!--/count--> |
| [`ojas-qwen35`](ojas-qwen35) | Host-neutral half of the Qwen3.5 training route (no step; the step is `TapeStepProvider` in `ojas-model`) | Config reader that refuses unsupported fields, tensor-name pre-flight, parameter groups, state on disk; empty off macOS | <!--count:crate.ojas-qwen35-->61 passed, 11 ignored<!--/count--> |
| [`ojas-train`](ojas-train) | Training loop, schedules and recipes over ojas | `sha256` (re-exported from `ojas_io::sha256`), `lappi::{step, trainer, schedule, recipe, adamw, mock, run_control, pyjson}` (Lappi's `qd-train` modules, imported with history) | <!--count:crate.ojas-train-->155 passed, 4 ignored<!--/count--> |
| [`ojas-cluster`](ojas-cluster) | Scaling-law e-means and Lloyd's k-means clustering | `emeans_fit`, `EmeansEngine`, `EmeansSession`, `lloyd_fit`, `ClusterDevice` (CPU SIMD/Accelerate; Metal through tessl behind the default `metal` feature, macOS only) | <!--count:crate.ojas-cluster-->34 passed<!--/count--> |
| [`ojas-capi`](ojas-capi) | C-ABI dispatch & session store | `dispatch` opcodes (load, new, train, save, resume, tokenize, sample, system profile, memory ceiling), `DeviceCPUAuto`, preflight validation, typed error kinds (`ErrPressure`), panic firewall | <!--count:crate.ojas-capi-->127 passed, 1 ignored<!--/count--> |
| [`ojas-gusset-engine`](ojas-gusset-engine) | Go link archive | Umbrella staticlib `libgusset.a` for Go CGO integration | 0 tests (the Go suite covers it) |
| [`go/`](go) | Go client SDK | `LoadModel`, `NewModel`, `OpenTrainer`, `TrainStep`, `SaveCheckpoint`, `Resume`, `GenerateIDs`, `SystemProfile`, `SetMemoryCeiling`, `Free`, `Close`; `DeviceCPUAuto`, `ErrPressure` | <!--count:go.passed-->55<!--/count--> passed |
| [`ojas-device`](ojas-device) | Device kinds, system profile & resource planning | `Device`, `probe_system` (memory, CPU clusters, caches, unified memory, pressure), `measure_bandwidth` (bounded 2 shared buffers, row-split copy), `ResourcePolicy`, `ResourcePlan`, `GemmBlocks` | <!--count:crate.ojas-device-->86 passed<!--/count--> |
| [`ojas-oracle`](ojas-oracle) | Mathematical fixtures | IEEE-754 f64 oracle data fixtures | <!--count:crate.ojas-oracle-->258 passed, 14 ignored<!--/count--> |
| [`ojas-hip`](ojas-hip) | HIP probe | Copy probe behind feature `hip`; no kernel; not a `Backend` | <!--count:crate.ojas-hip-->13 passed (feature off)<!--/count--> |
| [`ojas`](ojas) | Umbrella facade crate | Re-exports `ojas-core`, `ojas-cpu`, `ojas-autograd`, `ojas-nn`, `ojas-model`, `ojas-data`, `ojas-io`, and `ojas-infer` behind feature flags | tested in workspace suite |
| [`ojas-test-support`](ojas-test-support) | Shared workspace test helpers | Common fixtures and test utilities | test support crate |
| [`xtask`](xtask) | Workspace maintenance CLI | `doc-parity` (capabilities/counts/op-coverage/snippet gates) | CLI binary |

All 25 workspace members from `Cargo.toml` are listed above. The dropped scaffold crates `ojas-optim` and `ojas-engine` are gone; composable layers, optimizers, and generic training helpers live in `ojas-nn`, and the nanolab GPT model lives in `ojas-model`.

---

## Quick start

### Checkout layout

ojas path-depends on two sibling repositories, and one of them path-depends back on ojas, so the directories must sit at these relative positions and keep these names. `$BASE` is any directory you choose; CI uses the same shape under `$GITHUB_WORKSPACE/code` (`.github/workflows/test.yml:3-14`).

| Path | Repository | Needed for |
| :--- | :--- | :--- |
| `$BASE/research/ojas` | [bharathvbcr/ojas](https://github.com/bharathvbcr/ojas) | this workspace |
| `$BASE/research/tessl` | [bharathvbcr/tessl](https://github.com/bharathvbcr/tessl) | every build, on every OS. `ojas-metal`, `ojas-qwen35` and `ojas-cluster` declare `path = "../../tessl"`, and cargo reads that manifest to resolve the workspace even where tessl itself does not compile (it builds only on macOS). tessl in turn names `ojas-core` and `ojas-io` as versioned crates.io dependencies (older tessl: paths `../ojas/ojas-core` and `../ojas/ojas-io`); the root `Cargo.toml` `[patch.crates-io]` points both at this workspace, since neither is published. |
| `$BASE/devtools/gusset` | [bharathvbcr/gusset](https://github.com/bharathvbcr/gusset) | every build, on every OS. `ojas-capi` and `ojas-gusset-engine` depend on `../../../devtools/gusset/crates/gusset`; `go/go.mod` (`replace`) and `go/gusset.pc` point at the same checkout. |
| `$BASE/research/sparsl` | [bharathvbcr/sparsl](https://github.com/bharathvbcr/sparsl) | optional. No ojas manifest depends on it; clone it only to work on the sparse extension. |

All three required repositories are public. The checkout directory must be named `ojas`, with `tessl` beside it and `gusset` at `../../devtools/gusset` from it, because tessl depends back on `../ojas`:

```bash
mkdir -p "$BASE/research" "$BASE/devtools"
git clone https://github.com/bharathvbcr/ojas.git   "$BASE/research/ojas"
git clone https://github.com/bharathvbcr/tessl.git  "$BASE/research/tessl"
git clone https://github.com/bharathvbcr/gusset.git "$BASE/devtools/gusset"
```

`./scripts/check_siblings.sh` checks this layout, resolves every path dependency, reports each sibling's branch and dirty state, and runs `cargo metadata --locked --offline`. Run it from the primary checkout: ojas cannot be built from a git worktree, because the ojas and tessl paths form a cycle (the script prints the details). tessl carries the mirror check at `tessl/scripts/check_siblings.sh`.

### Toolchains

- **Rust:** stable, at least the workspace `rust-version` in `Cargo.toml` (1.100), with `clippy` and `rustfmt`.
- **Go:** at least the `go` line in `go/go.mod` (1.27); CI uses the latest 1.27.x (`test.yml`, `GO_VERSION`).
- **macOS, for Metal and tessl:** macOS 26+ on Apple silicon, Xcode 26 with the Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`), so that `xcrun -f metal` resolves. `ojas-metal` compiles its kernels with `-std=metal4.0`.
- **Linux, for wgpu without a GPU:** `mesa-vulkan-drivers` and `libvulkan1` (lavapipe), and `OJAS_WGPU_ALLOW_CPU_ADAPTER=1` on the test command. Without it the wgpu tests fail closed instead of running on a CPU adapter.
- **Optional:** `cargo-deny` for `cargo deny check`.

### Set up by hand

```bash
BASE=~/Code   # any directory
mkdir -p "$BASE/research" "$BASE/devtools"
git clone https://github.com/bharathvbcr/ojas.git   "$BASE/research/ojas"
git clone https://github.com/bharathvbcr/tessl.git  "$BASE/research/tessl"
git clone https://github.com/bharathvbcr/gusset.git "$BASE/devtools/gusset"
git clone https://github.com/bharathvbcr/sparsl.git "$BASE/research/sparsl"   # optional

cd "$BASE/research/ojas"
./scripts/check_siblings.sh        # must end with "==> siblings ok"
cargo clippy --workspace --all-targets -- -D warnings
```

Then run the tests in [Verification & Test Commands](#verification--test-commands). On a Mac without a Metal 4 GPU, do what the macOS CI job does: `OJAS_ALLOW_NO_GPU=1 cargo test --workspace --release --exclude ojas-metal --no-fail-fast -- --test-threads=1`. That variable turns a GPU backend that fails to open into a printed `SKIP` instead of a failure, so do not set it on a machine whose GPU results you are reporting.

### Agent set-up prompt

Paste this into a coding agent (Claude Code, Codex, Cursor and the like), started either inside an existing ojas checkout or in an empty directory that should become `$BASE`. It stops after the layout check and clippy; the full test suites (CI gives them 60 to 90 minutes) run only when you ask.

```text
Set up the ojas workspace and the sibling repositories it builds against. Run every
command yourself, and report what passed and what failed with the actual output.
Do not guess a path, version or command: read it from the files named below.

1. Layout. Find BASE first. If the current directory is inside an ojas checkout
   (`git rev-parse --show-toplevel` is a directory named ojas whose Cargo.toml lists
   ojas-core), BASE is two levels above that root. Otherwise BASE is the current
   directory. Tell me the BASE you resolved and wait for my yes before cloning.
   These relative positions are fixed by the Cargo manifests, ojas/go/go.mod and
   ojas/go/gusset.pc, so keep the names exactly:
     BASE/research/ojas     https://github.com/bharathvbcr/ojas.git    required
     BASE/research/tessl    https://github.com/bharathvbcr/tessl.git   required on every OS
     BASE/devtools/gusset   https://github.com/bharathvbcr/gusset.git  required on every OS
     BASE/research/sparsl   https://github.com/bharathvbcr/sparsl.git  optional (no ojas build uses it)
   Clone only what is missing. If a repository already exists, do not re-clone, reset,
   pull or switch its branch: report its branch, HEAD and whether it has uncommitted work.
   tessl and gusset are needed even on Linux because cargo reads every path dependency's
   manifest before it builds anything, and tessl depends back on ojas-core and ojas-io (resolved through the root Cargo.toml [patch.crates-io]).

2. Toolchains. Check and report each version:
   - rustc/cargo stable, at least rust-version in ojas/Cargo.toml; clippy and rustfmt.
   - go, at least the go line in ojas/go/go.mod.
   - macOS only: Apple silicon, macOS 26+, Xcode 26 Metal Toolchain
     (xcodebuild -downloadComponent MetalToolchain); `xcrun -f metal` must resolve.
   - Linux only: mesa-vulkan-drivers and libvulkan1 for the wgpu tests.
   Install nothing system-wide without asking me first.

3. Layout check, from BASE/research/ojas (the primary checkout, never a git worktree):
     ./scripts/check_siblings.sh
   It must end with "==> siblings ok". If it fails, fix the layout it names; do not
   edit Cargo.toml paths to make it pass. If you will change tessl, also run
   BASE/research/tessl/scripts/check_siblings.sh.

4. Read before changing anything: ojas/AGENTS.md (invariants, commands, MSRV, docs and
   site rules), plus AGENTS.md in tessl, gusset or sparsl for any repository you touch.

5. Build, from BASE/research/ojas. This is the last set-up step:
     cargo clippy --workspace --all-targets -- -D warnings
   Run the test suites below only when I ask (each takes tens of minutes):
     macOS with a Metal 4 GPU:
       cargo test --workspace --release --no-fail-fast -- --test-threads=1
     macOS without one (what the macOS CI job runs):
       OJAS_ALLOW_NO_GPU=1 cargo test --workspace --release --exclude ojas-metal --no-fail-fast -- --test-threads=1
     Linux without a GPU (what the Linux CI job runs):
       OJAS_WGPU_ALLOW_CPU_ADAPTER=1 cargo test --workspace --release --no-fail-fast -- --test-threads=1
   Go bindings (the -a flag is required: Go's cache does not track libgusset.a):
     cargo build -p ojas-gusset-engine
     cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...
     (on Linux use PKG_CONFIG_PATH="$PWD/linux")
   Every SKIP line is a test that did not run; count and report them separately.

6. Rules for any change you make afterwards:
   - Format with ./scripts/fmt_check.sh (--fix to apply), never `cargo fmt --all`,
     which reformats tessl and gusset too.
   - After editing docs/*.md or any README, run `go run scripts/sitegen/main.go`, then
     `go run scripts/sitegen/main.go -check`. Never hand-edit site/.
   - Test counts in README.md and docs/status.md come from docs/data/test-runs.json.
   - Keep the invariants: no silent CPU fallback, Numerics::Exact is bit-identical,
     budgets refuse and never clamp, shapes are validated in ojas-core first.
   - Ask before adding a dependency.

7. Report: each repository's path, branch, HEAD and dirty state; tool versions; the
   check_siblings.sh result; and for each build or test command you ran its pass, fail,
   ignored and SKIP counts, with any failure output verbatim. Name anything you skipped
   and why.
```

---

## Verification & Test Commands

The per-crate command below is how the counts above were produced (see `docs/data/test-runs.json`). CI gates on `cargo clippy --workspace --all-targets -- -D warnings` and `./scripts/fmt_check.sh` (use it, not `cargo fmt --all`, which also formats the tessl and gusset path dependencies). Every command needs the sibling checkouts from [Quick start](#quick-start) on every OS. The real Metal tests need macOS with a Metal 4 GPU; `ojas-qwen35` is empty off macOS.

```bash
# Run one crate's suite in release mode (how docs/status.md counts are taken)
cargo test -p ojas-model --release --no-fail-fast -- --test-threads=1

# Run the complete workspace test suite in release mode
cargo test --workspace --release -- --test-threads=1
```

### In-Process Go Client Tests

```bash
# 1. Build the umbrella Rust static library archive
cargo build -p ojas-gusset-engine

# 2. Run the Go tests with pkg-config linking against target/debug/libgusset.a
cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...
```

> [!CAUTION]
> The `-a` flag is **mandatory** when testing Go bindings because Go's build cache does not monitor changes to `libgusset.a`. `go/gusset.pc` links Apple frameworks; on Linux systems use `PKG_CONFIG_PATH="$PWD/linux"`.

---

## Documentation & Web Directory

* [**Interactive Documentation**](https://ojas.vbcr.dev) ([`site/index.html`](site/index.html)) — Live labs for determinism, memory budgets, device refusal, the panic firewall, and checked shapes, plus the benchmark comparison.
* **Handbook** ([`docs/handbook/README.md`](docs/handbook/README.md)):
  * [`docs/handbook/why-ojas.md`](docs/handbook/why-ojas.md) — Why ojas exists, its principles, scope and non-goals, and ecosystem roles.
  * [`docs/handbook/getting-started.md`](docs/handbook/getting-started.md) — Checkout layout, toolchains, first build, and first run.
  * [`docs/handbook/using-ojas.md`](docs/handbook/using-ojas.md) — Feature guide for Rust and Go callers.
  * [`docs/handbook/specifications.md`](docs/handbook/specifications.md) — Contracts: errors, budgets, shapes, numerics, and checkpoints.
  * [`docs/handbook/limitations-and-known-issues.md`](docs/handbook/limitations-and-known-issues.md) — Backend gaps, platform limits, and open known issues.
  * [`docs/handbook/for-ai-agents.md`](docs/handbook/for-ai-agents.md) — How coding agents navigate, change, and verify this repository.
* [`docs/web-and-domain.md`](docs/web-and-domain.md) — Domain architecture, CNAME routing (`ojas.vbcr.dev`), and deployment topology.
* [`docs/architecture.md`](docs/architecture.md) — Comprehensive architectural specification and memory layout.
* [`docs/io-ownership.md`](docs/io-ownership.md) — Owner decision (2026-11-01, completed 2026-11-02): ojas owns safetensors, JSON, and NPY IO; tessl re-exports `ojas_io::{npy, safetensors}` directly with zero duplicate parsers.
* [`docs/status.md`](docs/status.md) — Verification run logs, test matrices, and machine profile.
* [`docs/adaptive-resources.md`](docs/adaptive-resources.md) — System profiling, adaptive resource planning, CPU topology, cache sizing, copy bandwidth, and unified memory governance.
* [`docs/bench-cpu-vs-torch.md`](docs/bench-cpu-vs-torch.md) — Benchmarks against PyTorch 2.13 CPU (tiny and larger step, single linear), plus Fast/Accelerate, Metal, and wgpu numbers taken under machine load.
* [`docs/bench-gpu-vs-torch.md`](docs/bench-gpu-vs-torch.md) — Metal and wgpu against PyTorch MPS at nanolab shapes.
* [`docs/bench-plots.md`](docs/bench-plots.md) — 83 benchmark charts covering every result folder, comparing ojas Metal, wgpu, and CPU against PyTorch MPS and CPU across training and inference runs.
* [`docs/op-coverage.md`](docs/op-coverage.md) — Mathematical specification of core operators and reference models.
* [`docs/checkpoint-v1.md`](docs/checkpoint-v1.md) — Binary checkpoint specification and framing.
* [`docs/dtype-policy.md`](docs/dtype-policy.md) — Data types, precision policies, and epsilon invariants.
* [`docs/backends.md`](docs/backends.md) — Hardware support matrix, adopted libraries, and backend dispatch.
* [`docs/framework-design.md`](docs/framework-design.md) — The approved framework layer: `ojas-model`, the `Graph` block, the trainer, names, init and the checkpoint directory.
* [`docs/pytorch-parity-plan.md`](docs/pytorch-parity-plan.md) — Ranked gaps against what training and inference need, with verified, inferred and unverified labels.
* [`docs/shape-contract.md`](docs/shape-contract.md) — One shape validator per `Backend` op, run before any budget or dispatch.
* [`docs/typed-storage-plan.md`](docs/typed-storage-plan.md) — Typed host storage (`f32`, `u32`, `u16`) and the bounded readback and load pieces.
* [`docs/metal-deferred-faults.md`](docs/metal-deferred-faults.md) — Metal's deferred-fault contract, matching wgpu.
* [`docs/audit-resources.md`](docs/audit-resources.md) — What the resource governor locks, with verified and reported rows. Earlier audits: [`audit-phase2`](docs/audit-phase2.md), [`audit-phase3`](docs/audit-phase3.md), [`audit-close`](docs/audit-close.md), [`audit-cpu-hot`](docs/audit-cpu-hot.md), [`audit-larger-step`](docs/audit-larger-step.md).
* [`docs/audit.md`](docs/audit.md) — Defect analysis of upstream engines and ojas defensive countermeasures.
* [`docs/baseline.md`](docs/baseline.md) — Benchmarks, toolchain baselines, and Apple Accelerate BLAS measurements.

---

## Topics & Discoverability

`rust` · `deep-learning` · `machine-learning` · `neural-networks` · `pytorch-alternative` · `tensorflow-alternative` · `deterministic-ai` · `metal-compute` · `wgpu` · `autograd` · `nanolab-gpt` · `muon-optimizer` · `adamw` · `in-process-go` · `gusset` · `zero-silent-fallback` · `memory-budget` · `tensor-engine` · `systems-research`

---

## License & Acknowledgements

Dual-licensed under either **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) or **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) at your option.

- **[Keller Jordan (`KellerJordan/modded-nanogpt`)](https://github.com/KellerJordan/modded-nanogpt)** & **[OpenAI (`openai/parameter-golf`)](https://github.com/openai/parameter-golf)** — Their value-residual GPT architecture, Muon Newton-Schulz optimizer and parameter-golf speedrun benchmarks informed research behind ojas.
- **[Andrej Karpathy (`karpathy/nanoGPT`)](https://github.com/karpathy/nanoGPT)** — Minimalist GPT training reference that informed `ojas-Models` and `nanolab`.
- **Google DeepMind (`Gemma`)** & **Alibaba Cloud (`Qwen`)** — Reference transformer architectures studied in research behind ojas.
- **[Apple MLX (`ml-explore/mlx`)](https://github.com/ml-explore/mlx)** — Reference Apple Silicon Metal runtime, benchmarked in research that informed ojas.
