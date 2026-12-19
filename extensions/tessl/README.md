<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/png/logo-dark@900.png">
    <img src="assets/png/logo@900.png" alt="tessl" width="420">
  </picture>
</p>

<p align="center">
  <strong>Dedicated Apple Silicon / Metal 4 acceleration and Mac inference extension of ojas.</strong><br>
  Low-overhead, zero-host-wait GPU tensor runtime powered by MPP TensorOps <code>matmul2d</code>, neural network kernels, zero-copy UMA memory sharing, and PyTorch interop.
</p>

---

`tessl` is a Rust GPU runtime substrate that executes high-performance matrix multiplication and deep learning operations on Apple silicon through Metal 4 and Metal Performance Primitives (MPP) `matmul2d`, targeting the neural accelerators on Apple M-series hardware.

The name is short for *tessellation* — the design centers around how matrix operations are partitioned into tile geometries and the order in which those tiles are traversed.

> [!NOTE]
> **Role & Unified Architecture.** tessl has two core roles. It is the **Mac inference engine**: hand-tuned Qwen3.5 prefill and decode, the decode ICB, KV caches, MLX Q4/Q8 quantization, EmbeddingGemma 2, BERT, and the fused kernels under them are its product. It is also the **dedicated Metal 4 extension of [ojas](https://github.com/bharathvbcr/ojas)**, the universal Rust training framework: providing the Metal runtime, allocator, and compute kernels that ojas's Metal backend uses for training and general ops.
>
> *Unified Memory & HAL Integration:* `SharedBuf` in `src/shared_buf.rs` implements ojas's `MappedBuffer` trait, providing zero-copy CPU/GPU memory sharing over pooled `StorageModeShared` allocations guarded by timeline fences and host leases (`HostLease`, `HostLeaseMut`), plus `SharedBuf::to_gpu_buffer()` for zero-copy device tensor adoption on `ojas-metal` upload. Memory allocations are tracked under `ojas_core::Budget` via `PoolLedger` (`src/pool_ledger.rs`) with `BudgetTrimHandler` clearing freelist caches under memory pressure.
>
> *ABI 14 Updates:* Under ABI version 14 (`tessl_abi_version`), tessl retired standalone whole-step training, gradient banks, and host AdamW from its C-API surface into ojas's autograd `Tape` (`TapeStepProvider`), establishing ojas as the sole authoritative training engine while tessl focuses on hardware-accelerated Metal execution (`src/qwen35_adamw.rs` delegates scalar calculation to `ojas_core::AdamWScalars::new`).
>
> *Checkpoint & Format IO:* The owner decided on 2026-11-01 (completed in Milestone M2 on 2026-11-02) that ojas owns safetensors, JSON, and NPY IO. `src/safetensors.rs`, `src/json.rs`, `src/npy.rs`, and `src/plain.rs` (-1,595 LOC) are retired in full: `src/lib.rs` re-exports `pub use ojas_io::{npy, safetensors};` directly and `src/config_json.rs` consumes `ojas_io::json::{JsonValue, JsonLimits}`. See [`docs/io-ownership.md`](docs/io-ownership.md).
>
> **The Modularity Rationale (Why a Dedicated Extension):**
> 1. *Decoupled Compile Cycles:* Xcode 26 and Metal toolchain compilation (`xcrun metal`, `metallib`, `-std=metal4.0`) remain fully isolated from ojas's multi-platform CI and standard Linux/Windows development environments.
> 2. *Isolated Hardware Requirements:* Targets Apple Silicon Neural Accelerators and Metal 4 (`MTL4*`) directly without forcing macOS dependencies onto universal CPU/wgpu/CUDA users.
> 3. *Independent Profiling:* Register occupancy sweeps, cooperative destination tile swizzling (`bench_gemm_sweep`), and ICB replay optimization iterate on specialized benchmark harnesses.
> 4. *Independent Release Cadence:* Lightweight downstream Mac inference tools import tessl directly without dragging in the full ojas autograd and training framework.

<p align="center">
  <a href="https://tessl.vbcr.dev/"><img src="https://img.shields.io/badge/website-tessl.vbcr.dev-F59E0B?style=flat&logo=safari&logoColor=white" alt="Website"></a>
  <a href="https://crates.io/crates/tessl"><img src="https://img.shields.io/crates/v/tessl.svg" alt="crates.io"></a>
  <a href="https://docs.rs/tessl"><img src="https://img.shields.io/docsrs/tessl" alt="docs.rs"></a>
  <a href="https://github.com/bharathvbcr/tessl/actions/workflows/ci.yml"><img src="https://github.com/bharathvbcr/tessl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="#license"><img src="https://img.shields.io/crates/l/tessl.svg" alt="MIT OR Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Metal_4-macOS_26+-007AFF?style=flat&logo=apple&logoColor=white" alt="Metal 4">
  <img src="https://img.shields.io/badge/Hardware-Apple_Silicon_M--series-000000?style=flat&logo=apple&logoColor=white" alt="Apple Silicon">
  <img src="https://img.shields.io/badge/Rust-1.100+-DEA584?style=flat&logo=rust&logoColor=white" alt="Rust 1.100+">
</p>

<p align="center">
  <a href="https://tessl.vbcr.dev/"><strong>Live Interactive Benchmark Showcase (tessl.vbcr.dev)</strong></a> ·
  <a href="https://docs.rs/tessl"><strong>API documentation</strong></a> ·
  <a href="https://crates.io/crates/tessl"><strong>crates.io</strong></a> ·
  <a href="docs/README.md">Docs Index</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/benchmarking.md">Benchmarking</a> ·
  <a href="docs/verification.md">Verification</a>
</p>

| | |
| --- | --- |
| **Status** | [`0.2.0`](https://crates.io/crates/tessl) — Metal 4 / MPP TensorOps verified on M5 Pro |
| **API docs** | [docs.rs/tessl](https://docs.rs/tessl) — built on `aarch64-apple-darwin` with all features |
| **Tests** | 2,081 `#[test]` attributes by source count on 2026-10-23: 1,727 across 168 integration test files and 354 in `src/` (299 in the library, 55 in bench and profile binaries and their shared helpers), plus doc tests; `ignore` is not subtracted. The last full GPU run on record (2026-10-15, `60a6240`, [docs/verification.md](docs/verification.md)) passed 1,255 with 0 failed and 16 ignored. Run it with `cargo test --release -- --test-threads=1`; the GPU suite needs an M-series Mac. |
| **Kernel coverage** | All 45 promoted kernels have a numeric test, not only a name check |
| **Platform** | Apple silicon, macOS 26+, Xcode 26 Metal Toolchain |
| **License** | MIT OR Apache-2.0 |

---

## Key Highlights

- **Pure Metal 4 Architecture:** Built strictly on Metal 4 primitives (`MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLResidencySet`). Legacy `MTLCommandQueue` and command buffer paths are deliberately absent.
- **Hardware-Accelerated GEMM:** Direct integration with MPP TensorOps `matmul2d` across NN, TN, and NT layouts in `f32`, `bf16` (with `f32` accumulate), and `tf32-relaxed` precision modes.
- **Cooperative Register Accumulators:** High-throughput cooperative destination kernels (`get_destination_cooperative_tensor`) holding `f32` accumulators in GPU registers across the entire $K$-reduction, eliminating device memory round-trips for NN, TN, NT, and accumulating paths.
- **In-Kernel Grid Swizzling & Bounds Checking:** Column-panel tile swizzling bounding operand rereads (once $B$ holds $\ge 2^{23}$ elements, one `tile_walk` policy for every GEMM family), combined with origin-shifted slice bounds checking for ragged edges.
- **Zero-Wait Execution Pipeline:** Packed command encoding with bump-allocated constant arenas (16 MiB) and `MTLSharedEvent` synchronization—host threads never block mid-step, except to rewind the constant arena once per ~12 MiB of constants in a run that never synchronizes.
- **Neural-Network Kernel Library:** 50 Metal source files providing 438 kernel entry points — RMSNorm, gated MLP activations (SiLU / GELU-tanh), flash attention (sliding-window $h{=}128/256$, global $h{=}512$), fused RMSNorm+QKV+RoPE, MLX-format Q4 GEMV/GEMM, Q8 GEMV and per-group matmul2d, KV-cache stores, embedding lookup, row-wise softmax/sum/max, and softcap sampling. All reachable through 95 shape-checked entry points in `tessl::nn`, not as raw pipeline-name strings.
- **Qwen3.5 Layer Kernels (`tessl::qwen35`):** the gated delta net as two fused dispatches (a parallel per-chunk prep with the 64×64 triangular solve in threadgroup memory, then a sequential `simdgroup_matrix` scan), a snapshot-reading recurrent decode, shared-prefix attention (one KV prefix at batch stride 0 for many questions), causal conv+SiLU, gated RMSNorm, Qwen's partial RoPE and output gate, and scoring of only the answer rows — see [docs/qwen35.md](docs/qwen35.md). Checked against transformers' own Qwen3.5 code on a CPU emulator of the kernels and compiled by Apple's Metal compiler in CI (`-std=metal4.0 -Werror`), and tested on the M5 Pro GPU (`tests/qwen35_kernels.rs`); per-kernel, forward and `train_step` timings on the M5 Pro are in the same document.
- **Qwen3.5 Training kernels (`qwen35_bwd`, `gdn_train`, `attn_train`, `cross_entropy`; the whole-step `tessl::qwen35_train` retired with ABI 14, owner decision D5, and ojas's Tape now owns the step):** historically one full training step of the Qwen3.5 text model — forward with per-layer recompute, causal-LM loss, and every parameter's gradient — without leaving Metal. The gated delta rule saves one state per 64 tokens (32 MiB/layer at the 2B's shapes, T = 2048, versus 435 MiB in torch); the LM-head cross-entropy runs in vocabulary chunks and never forms `[rows, vocab]` logits; every weight gradient is a per-block partial summed in order, so a step is deterministic with no atomics. A step can also be split in two halves for a loss computed outside tessl, accumulated into a gradient bank, and scored only at chosen positions. Measured against transformers' own f32 reference in [docs/qwen35.md](docs/qwen35.md).
- **TimesFM 3 forecasting (`tessl::timesfm3`, `timesfm3_forecast`, `timesfm3_host`):** `google/timesfm-3.0-pytorch` from `config.json` and `model.safetensors` to quantile forecasts on the GPU: upstream's forecaster (ragged series, NaN filling, z-normalisation, symmetric averaging, covariates, grouping) and `decode()` on the host around an exact-f32 Metal forward, plus a `timesfm3_forecast` command line from CSV to CSV — no Python on the path. Held to upstream's own PyTorch code on a seeded tiny model and on the real checkpoint (max error ≤ 1.4e-5 of peak) in [TimesFM 3](docs/timesfm3.md).
- **EmbeddingGemma 2, multimodal (`tessl::embedgemma2`, `embedgemma2_vision`, `embedgemma2_audio`, `embedgemma2_mm`, `embedgemma2_tok`, `embedgemma2_pre`, `media`):** the `google/embeddinggemma-2` text encoder, vision tower and audio tower from the checkpoint, so text, images, audio clips, videos (with or without timestamps) and mixed items embed in one call with one GPU wait — exact f32 or bf16 operands, Matryoshka prefixes normalized on the GPU. Its own tokenizer, image/audio/video preprocessing and file decoding (ImageIO, AudioToolbox, AVFoundation) are in Rust, so no Python stands between a file and its embedding. Held to sentence-transformers' output in [EmbeddingGemma 2](docs/embedgemma2.md).
- **BERT & DistilBERT Sparse Encoders (`tessl::bert`):** `BertForMaskedLM` and `DistilBertForMaskedLM` checkpoints producing exact vocabulary term weights (`max_t log1p(relu(logits))`) directly from safetensors. Features fused LayerNorms, exact erf GELU, and segmented sparse vocabulary reductions without materializing full logit tensors — see [BERT Encoders](docs/bert.md).
- **Whisper Transcription & Word-Level Timestamps (`tessl::whisper`, `tessl_whisper`):** Native Metal 4 / MPP TensorOps Whisper (`tiny`..`large-v3-turbo` in `f32`, `bf16`, IEEE `f16` via zero-transpose `gemm_nt_f16`, and `i8`) directly from HuggingFace safetensors with AudioToolbox media decoding, GPU 400-pt STFT + Slaney log-mel, Conv1d `k=3` im2col, fused `D=64` cross-attention alignment-head capture, GPU median/z-score post-processing, DTW word alignment, and HyperFrames `caption-skin.html` / SRT / VTT export — see [Whisper](docs/whisper.md).
- **Qwen3.5 bf16 Storage Training & Optimizers (retired with ABI 14; the kernels remain):** Trained `Precision::Bf16` models with matrices kept in bf16 and arithmetic in f32. Supports `UpdateRule` strategies (`F32Master`, `Bf16Kahan`, `Bf16Stochastic`) and `MomentStorage::Block8` (8-bit quantized moments with one f32 scale per 256 elements), fitting 4B training into a 48 GiB working set. Features scaled per-parameter learning rates (`adamw_step_scaled`) and unwaited AdamW execution.
- **Device AdamW (`tessl::qwen35_adamw`):** `adamw_step` on any f32 tensor (the model-level optimizer retired with ABI 14); it was also `Qwen35Model::adamw_step` over the model's own parameters in place — packed windows included — with `clip_grad_norm_`-style clipping and checkpoint/restore of the moments and step count. Params, gradients and both moments for the 2B come to 32 GB, which is what lets it fit a 64 GB Mac.
- **bf16 Operands per Call (`GemmOperands`):** `gemm_bf16`, `gemm_tn_bf16`, `gemm_nt_bf16`, and `cross_entropy` options choose bf16 operands (f32 accumulate) for one call without changing f32 storage. Whole-step `qwen35_train` retired with ABI 14 into `ojas`'s autograd `Tape`; bf16 operand training-step speedups and gradient parity against exact `f32` are measured via `cargo run --release -p ojas-model --example bf16_train_step_bench -- --backend metal` on AC power (pending a quiet Apple Silicon run).
- **C ABI and torch binding (`src/capi.rs`, `python/tessl_torch`):** `libtessl.dylib` exposes, at ABI version 14 (`tessl_abi_version`), the cross-entropy, the Qwen3.5 parameter table and its copies, and `clip_coef` (the Qwen3.5 training step, its gradient bank, AdamW and `chunk_gated_delta_rule` retired with ABI 14: ojas owns Metal training), so a torch loop can call into tessl, and EmbeddingGemma 2 from raw texts, pixels, PCM and video frames (`tessl_embedgemma2_*`). See [python/README.md](python/README.md).
- **Go binding (`go/`):** `github.com/bharathvbcr/tessl/go/embedgemma2` embeds text, images, audio, video (with or without timestamps), mixed items and files or bytes from Go, in-process on Metal with no Python, through [gusset](https://github.com/bharathvbcr/gusset) and a one-archive Rust engine (`go/engine`). Concurrent goroutines share one worker thread per model, `ctx` cancellation is bounded by what a GPU wait allows (documented), and errors are typed with tessl's own message. Equal to the Rust C ABI bit for bit, and to sentence-transformers within 4e-7 on the real checkpoint — see [the Go README](go/README.md) and [EmbeddingGemma 2 from Go](docs/embedgemma2.md#go).
- **Ollama-Compatible Embedding Server (`tessl-embed`):** `go/cmd/tessl-embed` serves EmbeddingGemma 2 over Ollama's `/api/embed` on `127.0.0.1` via [gusset](https://github.com/bharathvbcr/gusset) in-process without Python, matching sentence-transformers float32 on the real checkpoint to max abs 5.4e-7 and cosine 1.000000000 with 9–13 µs boundary overhead.
- **Qwen3.5 Decode Fusion (`Decode::set_fusion`):** Fused add+RMSNorm and gate/up GEMV+SiLU kernels (`TESSL_QWEN35_DECODE_FUSION=1`), reducing per-token dispatches from 273 to 225 on Qwen3.5-2B in bf16 (saving 2 per layer across 24 layers; 4 saved per layer in exact f32).
- **Direct MLX 4-bit Weights (`Qwen35Model::load_mlx_q4`):** Loads MLX affine 4-bit quantized safetensors directly into Q4 model banks with validate-before-allocate checks, matching mlx-lm float32 (155/155 default prompt top-1 match, KL 3.7e-5).
- **Numerically Stable Cross-Entropy:** Evaluates loss as `softplus(-margin)` with the target excluded from the log-sum-exp (Barron arXiv:2610.31642), preventing target gradient collapse past margin 16.6 in f32, with IEEE 754 bit-pattern classification for `-inf` and zero to avoid fast-math `-FLT_MAX` comparison hazards.
- **Embedded Metallib:** `GpuRuntime::new` loads the shader library from bytes included at compile time (`newLibraryWithData`), so a binary no longer depends on the build directory's `.metallib` still existing. `add_metallib_bytes` is the same load for an overlay.
- **Fused GEMM Epilogue:** `C = activation(alpha * A@B + beta * C_prev + bias)` in a single dispatch, applied while the accumulator is still in registers across `bf16`, `f16`, relaxed `f32`, and exact `f32` on `GemmBackend::TensorOps` (benchmarked via `bench_epilogue_cost` and `bench/epilogue_cost_mlx.py` under `bench_paired`; no current quiet Apple Silicon evidence artifact is committed yet).
- **Mixed Precision & Quantization:** `f32`, `bf16`, `tf32-relaxed`, IEEE `binary16` (`DType::F16`), and an exact `int8 x int8 -> int32` GEMM with fused per-column dequantization (`nn::gemm_i8_dequant`).
- **Quantized TensorOps and fixed-order f32:** `nn::gemm_q8_tensorops` folds group-wise Q8 (`scale * (q - zero)`, groups 32/64/128) into a `float × int8` `matmul2d`. `i8_pipeline::gemm_i8` is int8×int8 with per-row and per-group scales, and `gemm_w4a8` is the int4b arm and the zero-point-8 unpack arm. `gqa_decode` is decode-only grouped-query attention at head dims 32, 64, 128, 256, and 512. `gemm_fixed_order_{nn,tn,nt}` is the ascending-k f32 fold with contraction off; it matches an IEEE CPU fold bit for bit only when no operand, product or partial sum is an f32 subnormal, because the GPU flushes those to zero (measured on an M5 Pro, see `gemm::gemm_fixed_order_nn`). No speedup is claimed for the quantized kernels.
- **Strided Batched GEMM:** `gemm_batched` with explicit per-operand batch strides, so a batch dimension is expressed rather than inferred from a rank-2 shape.
- **Decode ICB Capture & Replay (opt-in, off by default):** Indirect Command Buffer (ICB) capture of a Binder tape and ping-pong replay through MTL4 prebuilt argument tables, for the mini and layer-level decode graphs. It is a measured experiment, not the shipping decode path: dispatch with prebuilt argument tables beat the ICB bind variants on product tok/s (the freeze-binds, range-batch and coarse-range variants were removed), and the full decode graph is not migrated. See Known Gaps.

> [!IMPORTANT]
> **Platform Requirements:**
> - **OS:** macOS 26+
> - **Toolchain:** Xcode 26 with the Metal Toolchain component (`xcodebuild -downloadComponent MetalToolchain`).
> - **Hardware:** Apple Silicon GPU with Neural Accelerators (Apple M-series) for the MPP TensorOps path. A portable `simdgroup_matrix` fallback is available for A/B testing, but is 2–3× slower.

---

## System Architecture

```mermaid
flowchart TD
    accTitle: tessl system architecture and downstream ecosystem
    accDescr: Shows downstream frameworks including ojas and gemma-metal calling the tessl public API surface for GPU runtime, GEMM, and neural network kernels.
    subgraph Downstream["Primary Framework & Downstream Ecosystem"]
        Ojas["ojas (Universal Training Framework)<br/>ojas-metal adapter &amp; ojas-core HAL"]
        Gemma["gemma-metal<br/>(LLM Inference Runtime)"]
        Arch02["tessl-arch02<br/>(Value Residual Training)"]
        CustomApp["Custom Overlays & Pipelines<br/>(links = 'tessl', DEP_TESSL_KERNELS)"]
    end

    subgraph TesslAPI["tessl Public API Surface"]
        GpuRt["GpuRuntime<br/>(Device, Allocator, Encoder Lease)"]
        GemmAPI["GEMM Suite<br/>gemm() · gemm_epilogue() · gemm_batched()"]
        NnAPI["tessl::nn (93 Typed Entry Points)<br/>RMSNorm · FlashAttn · Softmax · Q4 GEMV/GEMM · Q8 GEMV/matmul2d"]
        BertAPI["tessl::bert (Sparse Encoders)<br/>BERT · DistilBERT · OpenSearch"]
        TensorTypes["Tensor &lt;T&gt; / GpuBuffer<br/>(DType: F32, BF16, F16, I8, I32)"]
        IcbAPI["DecodeIcb &amp; PingPongCbReplay<br/>(ICB Capture &amp; Dual-Slot Replay)"]
    end

    subgraph CoreEngine["tessl Core Runtime Engine"]
        RuntimeMod["runtime.rs<br/>• MTL4 Buffers, FreeList Pools, Bump Arena<br/>• 16 MiB Constant Arena (Scalar Binds)<br/>• Deferred Recycle on MTLSharedEvent"]
        GemmMod["gemm.rs<br/>• Rank-2 Extent &amp; Alignment Validation<br/>• Layout Resolution (NN, TN, NT, Batched)<br/>• Coop Destination (128x64 &amp; 64x64 sg4)<br/>• Short-M bf16 &amp; Epilogue Tile Specialization"]
        DispatchMod["dispatch.rs<br/>• Binder &amp; 31-slot MTL4ArgumentTable<br/>• Threadgroup Grid Geometry Helpers"]
        NnMod["nn.rs<br/>• Checked elems() &amp; require::&lt;T&gt; Bounds<br/>• _with_scalars Binding Seam"]
        IcbMod["decode_icb.rs &amp; cb_replay.rs<br/>• Capture Tape, Freeze-Binds &amp; Range-Batching<br/>• Dual-Slot Ping-Pong State Machine"]
        MtlTensorMod["mtl_tensor.rs<br/>• Quantized MTLTensor Prep (WWDC26-330)"]
    end

    subgraph Metal4Driver["Metal 4 Driver &amp; Hardware Abstraction Layer"]
        CmdBuf["MTL4CommandBuffer &amp; CommandAllocator"]
        ComputeEnc["MTL4ComputeCommandEncoder<br/>(Packed with_binder encoding)"]
        ArgTable["MTL4ArgumentTable (31 Buffer Slots)"]
        ResSet["MTLResidencySet (Hot, Cold, Bump, External)"]
        SharedEvt["MTLSharedEvent (Zero-Host-Wait Synchronization)"]
    end

    subgraph MetallibShaders["Compiled Metallib Shader Kernels"]
        TensorOps["matmul_tensorops.metal<br/>(MPP TensorOps matmul2d · Register Accumulation)"]
        SimdFallback["matmul_simdgroup.metal<br/>(Portable SIMDgroup Matrix Fallback)"]
        NnKernels["49 Kernel Sources (414 Entry Points)<br/>RMSNorm · FlashAttn SWA/Global · MLX Q4/Q8 · RoPE · Qwen3.5 fwd/bwd · AdamW · BERT"]
    end

    Downstream -->|Typed API Calls| TesslAPI
    TesslAPI --> CoreEngine
    CoreEngine --> Metal4Driver
    Metal4Driver --> MetallibShaders
```

---

## Performance vs. PyTorch MPS & MLX

Cross-runtime GEMM comparisons run through `scripts/bench_gemm_paired.sh` using
`bench_paired --format rows:shape,backend,gflops --evidence --clean-env --max-spread 1.25`
(recipe in [docs/benchmarking.md](docs/benchmarking.md)) against PyTorch (MPS) and MLX.
Every timed lane of `bench_gemm_sweep` reads back matrix `C` outside the timed loop and
verifies inline `f64` output parity before emitting GFLOP/s, and every JSON output from
`bench_gemm_sweep`, `bench/gemm_sweep_mlx.py`, and `bench_paired` stamps exact `git_sha`,
`torch_version`, `mlx_version`, `macos_version`, and `device_name` metadata.

Unverified external MLSystemsLab imports (`bench/results/PROVENANCE.md`) no longer back
this table: they omitted PyTorch and MLX versions, mixed `tf32-relaxed` into the same
table as exact `f32`, skipped inline output parity, and failed the hard 1.25×
paired-spread gate. On HEAD, the 2026-11-09 M5 Pro re-measure against PyTorch 2.15.0 MPS
was refused at the 1.25× noise floor (A/A controls spread up to 4.1× on `tessl` and 2.8×
on PyTorch on the small shapes; see
`bench/results/gemm_speed_bf16_vs_torch215_m5pro_verdict.txt`). Until a quiet Apple
Silicon run passes both A/A controls and paired A/B rounds within 1.25× plus inline `f64`
parity, no unverified HEAD speedup ratio is published.

### Precision-Matched GEMM Comparisons (`bf16` vs `bf16`, exact `f32` vs `f32`)

| Comparison | Precision Match | Inline `f64` Parity | 1.25× Spread Gate | HEAD Status / Artifact |
|---|---|---|---|---|
| **bf16 vs. PyTorch MPS bf16** | `bf16` vs `bf16` | Required (`bench_gemm_sweep`) | **Refused** (A/A spread up to 4.1× / 2.8×) | No ratio published (`bench/results/gemm_speed_bf16_vs_torch215_m5pro_verdict.txt`) |
| **f32 exact vs. PyTorch MPS f32** | exact `f32` vs `f32` | Required (`bench_gemm_sweep`) | **Pending quiet HEAD run** (≤ 1.25× gate) | No verified HEAD artifact yet (`scripts/bench_gemm_paired.sh`) |
| **bf16 vs. MLX bf16** | `bf16` vs `bf16` | Required (`bench_gemm_sweep`) | **Pending quiet HEAD run** (≤ 1.25× gate) | No verified HEAD artifact yet (`scripts/bench_gemm_paired.sh`) |
| **f32 exact vs. MLX f32** | exact `f32` vs `f32` | Required (`bench_gemm_sweep`) | **Pending quiet HEAD run** (≤ 1.25× gate) | No verified HEAD artifact yet (`scripts/bench_gemm_paired.sh`) |

### Accuracy-Trading GEMM Comparisons (`tf32-relaxed` vs `f32`)

> [!IMPORTANT]
> **Precision difference.** `tensorops-tf32` trades mantissa precision relative to
> full-precision `f32` and is never grouped with exact `f32` comparisons. It is measured
> in a separate `bench_paired` invocation (`gemm_tf32_relaxed.json`) by
> `scripts/bench_gemm_paired.sh`.

| Comparison | Precision Pair | Inline `f64` Parity | 1.25× Spread Gate | HEAD Status / Artifact |
|---|---|---|---|---|
| **tf32-relaxed vs. PyTorch MPS f32** | `tf32-relaxed` vs full `f32` (accuracy-trading) | Required (`bench_gemm_sweep`, tf32 budget) | **Pending quiet HEAD run** (≤ 1.25× gate) | No verified HEAD artifact yet (`scripts/bench_gemm_paired.sh`) |
| **tf32-relaxed vs. MLX f32** | `tf32-relaxed` vs MLX `f32` (accuracy-trading) | Required (`bench_gemm_sweep`, tf32 budget) | **Pending quiet HEAD run** (≤ 1.25× gate) | No verified HEAD artifact yet (`scripts/bench_gemm_paired.sh`) |

**End to end, tessl is not the fastest Mac runtime.** Qwen3.5-2B prefill plus
scoring of 17 answer rows, bf16, M5 Pro, 2026-10-23: paired and interleaved
(`bench_paired --evidence --max-spread 1.25 --rounds 6`), the same Base snapshot,
token ids and work on every lane, GPU idle checked inside the lock, min of
rounds. tessl is 5.09× / 5.35× / 5.35× / 4.47× faster than torch 2.14.1 on MPS at
200 / 1,024 / 2,048 / 8,192 tokens, **but mlx-lm 0.32 beats tessl at every
length**: it takes 0.890× / 0.887× / 0.896× / 0.836× of tessl's time, each
interval entirely below 1. This supersedes the earlier unpaired 8k comparison.
Raw file: `bench/results/qwen35_prefill_score_h2h_m5pro.txt`, which also records the
open follow-up to profile the MLX lead at 1k and 8k. The same comparison is in
[docs/qwen35.md](docs/qwen35.md).

Peak observed throughput is measured with `cargo run --release -p tessl --bin bench_gemm_sweep -- --paired-peaks`
(repeated interleaved rounds with inline `f64` parity, a hard 10% baseline self-spread guard,
and `tf32-relaxed` reported separately from precision-matched `bf16` and exact `f32`):

| Precision | Category | Inline `f64` Parity | 10% Spread Gate | HEAD Status / Artifact |
|---|---|---|---|---|
| `bf16` | Precision-matched | Required | **Pending quiet HEAD run** | Run `bench_gemm_sweep --paired-peaks` on idle AC-powered Apple Silicon |
| `f32 exact` | Precision-matched | Required | **Pending quiet HEAD run** | Run `bench_gemm_sweep --paired-peaks` on idle AC-powered Apple Silicon |
| `tf32-relaxed` | Accuracy-trading | Required (tf32 budget) | **Pending quiet HEAD run** | Run `bench_gemm_sweep --paired-peaks` on idle AC-powered Apple Silicon |

> [!WARNING]
> **Benchmarking rigor.**
> - **Clock drift.** Single-run cross-runtime numbers fluctuate 15–20% on identical
>   work as the power governor moves. Use the paired sweep
>   (`scripts/bench_gemm_paired.sh` / `bench_paired`, [docs/benchmarking.md](docs/benchmarking.md));
>   for kernel-vs-kernel A/B use `bench_gemm_tile_tune` or `bench_gemm_tnnt_tune` behind
>   `TESSL_GEMM_TUNE=1`.
> - **Dispatch floor.** Below ~2 GFLOP of total work both runtimes sit on a
>   ~0.25 ms host submit-and-wait floor, which measures driver dispatch latency
>   rather than shader throughput.
> - **Provenance gate.** Previous single-run peak figures without repeated-round
>   spread bounds were retracted; only provenance-stamped runs passing the 10%
>   internal spread guard and 1.25× paired spread gate are published.

---

## Metal 4 Memory & Residency Hierarchy

`tessl` manages GPU memory allocations explicitly to eliminate mid-command buffer host stalls and memory thrashing.

```mermaid
flowchart TD
    accTitle: Metal 4 memory pools and residency hierarchy in tessl
    accDescr: Illustrates how tessl organizes unified system memory into Hot, Cold, Bump, and External buffer pools alongside the 16 MiB constant staging arena.
    subgraph UnifiedMem["Unified System Memory (Apple Silicon Unified Memory)"]
        subgraph Pools["tessl Managed Buffer Pools (BufferKind)"]
            Hot["BufferKind::Hot<br/>(Weights, Biases, Long-lived State)<br/>• Registered once in MTLResidencySet<br/>• Retired on Drop after in-flight CBs"]
            Cold["BufferKind::Cold<br/>(Intermediate Activations)<br/>• Active FreeList (2 GiB default cap)<br/>• Recycled via removeAllocation on CB completion"]
            Bump["BufferKind::Bump<br/>(Ephemeral Per-Step Slabs)<br/>• Sub-allocated linear views<br/>• Cursor reset at synchronize()"]
            Ext["BufferKind::External<br/>(Caller-Owned MTLBuffer)<br/>• Wrapped via from_mtl_buffer()<br/>• Stays resident; never enters FreeList"]
        end

        subgraph LowLatencyArenas["Low-Latency Host-to-Device Staging"]
            ConstArena["Constant Arena (16 MiB Linear Bump)<br/>• 16-byte aligned scalar &amp; uniform offsets<br/>• Zero per-dispatch allocation tax<br/>• Bump offset reset at synchronize()"]
        end
    end

    subgraph DriverResidency["Metal 4 Driver &amp; Synchronization Architecture"]
        ResSet["MTLResidencySet<br/>(Driver Residency Management)"]
        ArgTable["MTL4ArgumentTable (31-slot Buffer Table)"]
        SharedEvt["MTLSharedEvent<br/>(Deferred Drop &amp; FreeList Recycling)"]
    end

    Hot -->|Registered Once| ResSet
    Ext -->|Registered for Lifetime| ResSet
    Cold -->|Dynamic Register / FreeList Recycle| ResSet
    Bump -->|Pre-allocated Slabs| ResSet
    ConstArena -->|Direct 16-byte Offset Binds| ArgTable
    Cold -.->|Arc::drop triggers pending_cold_recycle| SharedEvt
    Hot -.->|Arc::drop triggers pending_retirement| SharedEvt
    SharedEvt -->|Signal on CB Completion| Pools
```

- **`BufferKind::Hot`**: Persistent allocations (model weights, optimizer state, KV cache banks). Added to the `MTLResidencySet` once at initialization and retained across steps. Retired via `pending_retirement` on `Drop` after GPU in-flight completion.
- **`BufferKind::Cold`**: Intermediate activations. Managed via an active freelist pool with a default 2 GiB cap (`DEFAULT_POOL_CACHE_BYTES`). Unused slabs are evicted via `removeAllocation` upon command buffer completion (`pending_cold_recycle`). A buffer dropped after a wait is also released by the next allocation, when no command buffer is open and the GPU has finished everything submitted, so it serves that allocation without a commit in between.
- **`BufferKind::Bump`**: Ephemeral scratch memory allocated linearly from pre-committed slabs. Bump cursors are reset at synchronization points without individual buffer deallocations.
- **`BufferKind::External`**: Caller-owned `MTLBuffer` allocations wrapped through [`Tensor::from_mtl_buffer`](https://docs.rs/tessl). Stays resident in the working set without entering the cold freelist upon drop.
- **`SharedBuf` Zero-Copy UMA Sharing**: Implements `MappedBuffer` from `ojas-core`. Provides zero-copy CPU/GPU memory sharing over pooled `StorageModeShared` buffers with timeline fences (`last_use`, `last_write`), mutual exclusion leases, poison detection on failed dispatches, and `SharedBuf::to_gpu_buffer()` for direct zero-copy `GpuBuffer` adoption in `ojas-metal`.
- **Constant Arena (16 MiB)**: Eliminates per-dispatch host allocation overhead for scalars and small metadata buffers by writing directly into a shared staging buffer at 16-byte aligned offsets into the 31-slot argument table.

---

## GEMM Pipeline & Cooperative Destination Execution

```mermaid
flowchart TD
    accTitle: tessl GEMM validation and cooperative dispatch pipeline
    accDescr: Traces GEMM entry points through argument validation into batched, fused-epilogue, simdgroup fallback, or TensorOps cooperative execution paths.
    Start["gemm() / gemm_tiled() / gemm_epilogue() / gemm_epilogue_tiled() / gemm_batched()"] --> Validate{"validate_gemm()<br/>• Rank-2, Non-empty, Bounds &lt;= 2^31<br/>• 16-byte operand alignment, every family<br/>• Same runtime, No In/Out overlap"}
    Validate -- Fail --> Err["Return Err(String)"]
    Validate -- Pass --> EpilogueCheck{"Epilogue / Batched?"}

    EpilogueCheck -- "Batched GEMM" --> BatchedDispatch["gemm_batched()<br/>• BatchStrides (A, B, C strides)<br/>• Stride-B = 0 broadcasts weight B<br/>• 16-byte alignment at every batch start"]
    EpilogueCheck -- "Fused Epilogue" --> EpilogueDispatch["gemm_epilogue() / gemm_epilogue_tiled()<br/>• Requires Coop Path (BF16, F16, TF32)<br/>• Evaluates alpha*A@B + beta*C + bias<br/>• Row-stride-0 column bias broadcast<br/>• In-register clamped activation<br/>• 64x64 tile specialization for short-M bf16"]
    EpilogueCheck -- "Standard GEMM" --> BackendCheck{"Backend?"}

    BackendCheck -- SimdGroup --> SimdGroupKernel["matmul_simdgroup / edges<br/>• Portable fallback (16x16 / 32x32)<br/>• Direct write to device memory C"]
    BackendCheck -- TensorOps --> LayoutCheck{"Layout Resolution"}

    LayoutCheck -- "TN exact f32, C under 128 tiles, K of 2+ partitions" --> ParTN["matmul2d_tensorops_tn_splitk_par_f32<br/>+ reduce_partitions_f32<br/>(all K partitions in one dispatch)"]
    LayoutCheck -- "TN / NT Layout" --> SplitKCheck{"prefer_tn_splitk?<br/>(K &gt;= 2048, M,N &lt;= 384,<br/>min(M,N) &lt;= 128)"}
    SplitKCheck -- Yes --> SplitKKernel["bf16: matmul2d_tensorops_tn_splitk_par_bf16_f32<br/>+ reduce_partitions_f32 (all K partitions in one dispatch)<br/>exact f32 C +=: matmul2d_tensorops_tn_splitk_f32"]
    SplitKCheck -- No --> CoopTN["matmul2d_tensorops_tn/nt_*_f32<br/>• 128x64 sg4 Cooperative Destination<br/>• Single store, zero host pre-zeroing"]

    LayoutCheck -- "NN Layout" --> PrecisionCheck{"Precision Mode"}
    
    PrecisionCheck -- "f32 exact, call opted in (gemm_small_m), N up to 512, K of 512+, C under 64 tiles of 32x32" --> ParNN["matmul2d_tensorops_nn_splitk_par_f32<br/>+ reduce_partitions_f32<br/>(small M: all K partitions in one dispatch)"]
    PrecisionCheck -- "f32 exact" --> F32Exact["matmul2d_tensorops_f32<br/>• Tile: 32x32, 1 simdgroup<br/>• Packed C-zero + matmul binder"]
    
    PrecisionCheck -- "bf16 / f16 / tf32-relaxed" --> NNTable{"nn_coop_kernel()<br/>(bf16 and M &lt; 128) or N &lt;= 512?"}
    
    NNTable -- "Yes (Narrow 64x64)" --> NNNarrow["matmul2d_tensorops_*_64x64_sg4<br/>• TILE_COOP_NARROW (64x64, 4 simdgroups)<br/>• Register accumulator, cT.store<br/>• Origin-shifted edge-checked slices"]
    
    NNTable -- "No (Default 128x64)" --> NNDefault["matmul2d_tensorops_*<br/>• TILE_COOP_DEFAULT (128x64, 4 simdgroups)<br/>• 8-tile-row column swizzle if grid &gt;= 2048<br/>• Register accumulator, cT.store<br/>• Origin-shifted edge-checked slices"]
```

### Cooperative Destination Advantages

1. **Register Accumulation:** `op.template get_destination_cooperative_tensor<...>()` maintains the full `f32` accumulator in hardware SIMDgroup registers across the entire $K$-reduction loop.
2. **Zero Pre-Zero Overhead:** Register accumulators are initialized via `.set(i, 0.0f)` in shader code. The host-side `zero_f32(C)` pre-pass is completely eliminated.
3. **Single Store to Memory:** Device memory $C$ is written **exactly once** (`cT.store(tC)`) at threadgroup termination.
4. **Ragged Edge Handling:** Boundary tiles use origin-shifted full-extent tensor slices (`mA.slice(...)`, `mB.slice(...)`, `mC.slice(...)`), executing the same cooperative register accumulation without dropping tail elements.
5. **Column-Panel Grid Swizzling:** For large dispatch grids ($\text{tiles}_n \times \text{tiles}_m \ge 2048$), threadgroups are swizzled into 8-tile-row bands to bound operand $B$ cache rereads. The exact-f32 kernels (NN, TN, NT and their accumulate forms), the bf16 TN/NT coop kernels (plain and accumulate) and the int8 dequant kernel use the same walk (`tile_walk`) in bands of 512 rows of C, chosen by the size of $B$ rather than the grid: once $N \times K \ge 2^{23}$ elements (32 MiB of f32, 16 MiB of bf16, 8 MiB of int8), at which point row-major order re-reads all of $B$ from DRAM for every tile row. Square power-of-two grids keep their Morton order. Paired panel-swizzle measurements are run via `TESSL_GEMM_TUNE=1 cargo run --release -p tessl --bin bench_gemm_tile_tune -- --panel-swizzle` and `bench_gemm_tnnt_tune` under the 10% baseline self-spread guard (earlier pre-2026-10-10 blocked-rig ratios were retracted pending a quiet Apple Silicon run).

---

## Indirect Command Buffer (ICB) Decode Pipeline

For auto-regressive generation where kernel execution times approach dispatch overheads, `tessl` provides Indirect Command Buffer (ICB) capture and tape replay.

```mermaid
sequenceDiagram
    accTitle: Indirect Command Buffer decode capture and replay pipeline
    accDescr: Details the two-phase decode workflow between Host, Binder, DecodeIcb Capture Tape, Metal 4 MTLIndirectCommandBuffer, and Apple Silicon GPU.
    autonumber
    participant Host as Host Runtime / Client
    participant Binder as Binder / Dispatcher
    participant Tape as DecodeIcb Capture Tape
    participant ICB as Metal 4 MTLIndirectCommandBuffer
    participant GPU as Apple Silicon GPU

    rect rgb(240, 245, 255)
    Note over Host,GPU: Phase 1: Capture &amp; Bake Tape (Warmup / Initial Step)
    Host->>Binder: begin_decode_icb_capture()
    loop Decode Graph Dispatches
        Host->>Binder: bind_buffer(), set_pipeline(), dispatch()
        Binder->>Tape: Record Command (PSO, ArgTable, Buffer Pointers, Grid Geometry)
    end
    Host->>Tape: take_decode_icb_capture()
    Tape->>ICB: Encode ICB Commands<br/>(inheritBuffers: pipeline + grid per command)
    end

    rect rgb(245, 255, 245)
    Note over Host,GPU: Phase 2: Steady-State Low-Latency Replay (Subsequent Tokens)
    loop Each Autoregressive Token
        Host->>Tape: try_replay_icb(runtime)
        Tape->>ICB: executeCommandsInBuffer:withRange:<br/>(prebuilt argument tables · recorded barriers)
        Host->>GPU: Commit MTL4CommandBuffer (Ping-Pong A/B allocators)
        GPU-->>Host: Signal MTLSharedEvent (Zero-wait async execution)
    end
    end
```

---

## Quickstart

```bash
cargo add tessl
```

That fetches the crates.io release, 0.2.0 (published 2026-09-18). It predates the
`ojas-core` and `ojas-io` path dependencies, so it lacks the API this README
describes. `ojas-core` and `ojas-io` are not on crates.io, so current `main` builds
only from source, with an ojas checkout beside this one:

```bash
git clone https://github.com/bharathvbcr/ojas.git  research/ojas
git clone https://github.com/bharathvbcr/tessl.git research/tessl
cd research/tessl && ./scripts/check_siblings.sh
```

The directories must be named `ojas` and `tessl` and sit side by side (`Cargo.toml`
points at `../ojas/ojas-core`). To set up ojas, tessl and gusset together, with a
copy-paste prompt for a coding agent, see ojas's README, "Quick start"
(<https://github.com/bharathvbcr/ojas#quick-start>).

Both snippets below are compiled and run as examples, so they cannot drift from
the API:

```bash
cargo run --release --example gemm      # the GEMM quickstart
cargo run --release --example nn_layer  # RMSNorm -> gate/up -> GELU -> residual
```

### Basic GEMM

```rust
use tessl::{gemm, GemmBackend, GpuRuntime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rt = GpuRuntime::new()?;

    let a = rt.alloc_tensor_f32(&[4096, 2304])?;
    let b = rt.alloc_tensor_f32(&[2304, 768])?;
    let c = rt.alloc_tensor_f32(&[4096, 768])?;

    gemm(&a, &b, &c, GemmBackend::TensorOps)?;   // C = A @ B via MPP TensorOps
    rt.synchronize()?;
    Ok(())
}
```

### Consuming kernels from a downstream crate

`tessl` sets `links = "tessl"` and exports `DEP_TESSL_KERNELS`, so a crate that
compiles its own metallib can build against the canonical kernel sources rather
than keeping a copy that silently drifts. In a downstream `build.rs`:

```rust
let tessl_kernels = std::path::PathBuf::from(std::env::var("DEP_TESSL_KERNELS").unwrap());
let matmul_shader = tessl_kernels.join("matmul_tensorops.metal");
// ... compile matmul_shader into your own metallib
```

`GpuRuntime::new()` needs no file on disk: tessl's own metallib is embedded in
the binary at build time. `metallib_path()` and `DEP_TESSL_METALLIB` still name
the on-disk artifact for tooling that wants it.

To overlay a custom metallib at runtime:

```rust
use std::path::Path;

let rt = GpuRuntime::from_metallib_path(Path::new("/path/to/custom.metallib"))?;

// Or overlay onto tessl's default library. Pipeline names must be unique across
// the primary library and every overlay: an overlay that repeats an entry point
// is refused with an error naming it and the library that already holds it.
let rt = GpuRuntime::new()?;
rt.add_metallib(Path::new("/path/to/custom_overlay.metallib"))?;

// Or overlay from bytes already in memory (for example include_bytes!).
rt.add_metallib_bytes(include_bytes!("custom_overlay.metallib"))?;
```

---

## Neural-Network Kernels

Every kernel is reached through a typed, shape-checked function in `tessl::nn`.
None of them require the caller to name a pipeline string or hand-compute a
threadgroup grid.

| Group | Entry points | Notes |
|---|---|---|
| Normalization | `rms_norm_f32` | Fused weight multiply; `eps` applied inside the kernel. |
| MLP | `mlp_silu`, `mlp_gelu_tanh`, `gate_up_*` | `GeluTanh` uses a clamped `precise::tanh`; plain `tanh` lowers to `air.fast_tanh` at `-O2` and returns NaN past roughly \|10\|. |
| Attention | `flash_attn_swa_h128/h256`, `flash_attn_global_h512` | Sliding-window and global variants, selected by `AttnHeadDim`. |
| Fused prologue | `rms_qkv_rope` | RMSNorm → QKV projection → RoPE in one dispatch. |
| Reductions | `softmax_rows_f32`, `row_sum_f32`, `row_max_f32` | Max-subtracted softmax; a fully masked row returns uniform, not NaN. |
| Quantized | `Q4Bank`, `Q4MlxBank`, `gemv_q8`, `gemm_q8_tensorops`, `gemm_i8_dequant`, `gemm_q4_mlx_tensorops` | Signed-int4 and MLX unsigned-affine Q4, plus group-wise Q8. Qwen Q4 with `M>1` calls `gemm_q4_mlx_tensorops` (`Q4Weight::matmul`, `project_residual`). `M==1` stays on `gemv_q4_mlx_simd`. A fused residual for `M>1` is a separate add. `gemm_q8_tensorops` takes groups 32, 64, and 128: f32 activations times packed int8, with `scale * (q - zero)` in the epilogue. `gemv_q8` stays the M=1 decode path. gemma-metal's multi-row Q8 path calls `gemm_q8_tensorops`. Both kernels were timed on `(M, 4096, 4096)` for M in {1, 16, 64, 128, 256, 512, 1024, 2048}. No speedup is claimed. |
| Cache / IO | `kv_store`, `embed_lookup`, `softcap_sample` | |

Argument validation is not advisory. Every entry point checks buffer capacity
and dimension products before encoding anything, and returns `Err` without
dispatching — `tests/nn_adversarial.rs` asserts all three properties (error
returned, no panic, dispatch count still zero) across the whole surface.

---

## Fused GEMM Epilogue

`gemm_epilogue` computes `C = activation(alpha * A@B + beta * C_prev + bias)` in
one dispatch.

Every term there is otherwise a separate kernel that reads all of `C` and writes
all of `C`. A bias plus an activation costs two extra full round-trips through
device memory — on a bandwidth-bound machine, most of what the GEMM saved.
Applied inside the cooperative-destination kernel the accumulator is still in
registers, so `C` is written exactly once and read at most once, only when
`beta != 0`.

```rust
use tessl::{gemm_epilogue, Activation, Epilogue, GemmBackend};

gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, Epilogue {
    alpha: 1.0,
    beta: 0.0,                 // skips reading C entirely
    bias: Some(&bias),         // per-column, length N
    activation: Activation::GeluTanh,
})?;
```

Bias is per-column and broadcasts across rows through a **row-stride-0 tensor
view**, so the same cooperative `load` that fetches `C_prev` fetches the bias
with no separate indexing.

| Shape | `gemm` | Fused | `gemm` + one pass over C | Epilogue cost | vs. one pass |
|---|---:|---:|---:|---:|---:|
| 512³ | 0.377 ms | 0.558 ms | 0.661 ms | 0.181 ms | **1.57× cheaper** |
| 1024³ | 0.471 ms | 0.584 ms | 0.746 ms | 0.113 ms | **2.43× cheaper** |
| 2048×2048×512 | 0.916 ms | 1.139 ms | 1.297 ms | 0.223 ms | **1.71× cheaper** |

`cargo run --release --example epilogue_cost`. The comparison arm is `gemm` plus
a *single* `add_inplace_f32` sweep — strictly less work than a real bias
broadcast, and half the work of bias plus a separate activation. Fusing beats
even that lower bound at every shape. All three arms are GPU-side in one
interleaved run, so machine load during measurement affects them alike.

It requires the cooperative-destination path — bf16 operands, or f32 with
relaxed precision. The exact-f32 and simdgroup kernels write `C` straight from
the matmul with no register accumulator, so there is nothing to fuse into; those
are refused rather than silently falling back to separate dispatches, which
would make the call quietly slower than the unfused code it replaced.

---

## Verification

```bash
# Full suite. GPU tests are not thread-safe across concurrent OS threads
# sharing default command encoders, so --test-threads=1 is required.
cargo test --release -- --test-threads=1

# Validate static TileGeom definitions against compiled Metal kernel constants
# (a #[test]; it is also part of the full suite above)
cargo test --release --test audit_gemm_tiles

# The device-free selection the hosted CI job runs, with the Metal device hidden
# from every test (a test in it that opens a device fails)
scripts/hosted_tests.sh

# Quick shape fuzz (160 cases) runs as part of the ordinary suite:
cargo test --release --lib -- --test-threads=1 --nocapture gemm_fuzz_quick

# Deep soak (2500 cases), #[ignore]d so it stays out of the default run:
cargo test --release --lib -- --ignored --test-threads=1 --nocapture gemm_fuzz_deep

# Replay a specific failing seed:
STRESS_SEED=0xdeadbeef cargo test --release --lib -- --test-threads=1 gemm_fuzz_quick
```

**Static tile audit** (`tests/audit_gemm_tiles.rs`) reads the Rust selectors
(`coop_kernel`, `epi_kernel`, the batched `match`, `SplitKPar::kernel`) and every
`pipeline("matmul2d_tensorops_...")` site, and cross-references each `TileGeom`
they pair a kernel with against the `constexpr int SM/SN` parameters compiled into
`matmul_tensorops.metal`, including macro-instantiated kernels
(`NN_COOP_KERNEL`, `TN_NT_COOP_KERNEL`). A mismatch would make the host dispatch
incorrect threadgroup grids, silently leaving output tiles unwritten.

**Shape fuzzer** `gemm_fuzz_quick` / `gemm_fuzz_deep` check numerical correctness
across non-standard dimensions, reporting the failing seed for replay via
`STRESS_SEED`.

> [!NOTE]
> An earlier version of this section claimed the fuzzer "asserts its own
> coverage — the test panics if any selectable NN kernel is exercised in fewer
> than 1% of fuzz iterations". No such assertion is implemented. It named a test
> (`gemm_randomized_shape_fuzz`) and environment variables (`GEMM_FUZZ_SEED`,
> `GEMM_FUZZ_CASES`) that do not exist either, so the documented command ran zero
> tests and reported success. Per-kernel coverage accounting would be worth
> adding; until it is, the fuzzer checks correctness on the shapes it happens to
> draw and nothing more.

---

## Benchmarking & Tuning Binaries

Tuning and A/B measurement kernels (152 variants) are excluded from the default
metallib to keep release binaries light (0.20 MB vs. 1.07 MB):

`TESSL_GEMM_TUNE` is a build-time variable that decides what the metallib
holds, so every `cargo` command that may rebuild it needs it (a plain
`cargo run` afterwards rebuilds the metallib without the tune kernels):

```bash
TESSL_GEMM_TUNE=1 cargo run --release --bin bench_gemm_tnnt_tune
```

| Binary | Purpose |
|---|---|
| `bench_gemm_tile_tune` | Exhaustive tile geometry ($SM \times SN$) and $BK$ ladder benchmark. |
| `bench_gemm_tnnt_tune` | TN/NT tile sweep; the paired, round-interleaved A/B comparison lane. |
| `bench_gemm_coop_tile` | Paired, interleaved A/B benchmark for GEMM tile geometries (128×64 vs 64×64); `--family plain` or `--family epilogue`. |
| `bench_gemm_sweep` | Cross-runtime sweep (`f32`, `tf32`, `bf16`) with JSON telemetry output. |
| `bench_nn_kernels` | Throughput of the `nn` library, timed both batched and solo so the dispatch floor is visible rather than hidden. |
| `bench_qwen35_layers` | `Qwen35Model` prefill, per-layer and decode timings at the 2B's shapes (random or `--weights=DIR`); `--paired-attn` times paired prefill attention. |
| `bench_qwen35_train` | Retired with ABI 14 (the step it timed is ojas's now; the rows below are records). Was: The training step's time at Qwen3.5-2B's shapes, each activation mode alone; `--batch` times a batch run row by row. |
| `bench_paired` | Rust round-robin runner for paired benchmark lanes (JSON workloads, `METRIC` lines, or cross-runtime rows) with per-round ratios, per-lane environment, a drift gate and, with `--evidence`, provenance and atomic publication. |
| `bench_embedgemma2` | EmbeddingGemma 2 benchmark over ragged workloads, measuring peak device allocation and RSS. |
| `bench_embedgemma2_{vision,audio,video,mm,pre,tok}` | EmbeddingGemma 2 per-tower, mixed-call, preprocessing and tokenizer benchmarks; `profile_embedgemma2{,_vision,_audio}` time each stage class alone. |
| `bench_media_decode` | Native image, audio and video decode time per format (`tessl::media`). |
| `bench_media_resample`, `bench_jpeg_decode` | The Rust sample-rate converter against `AudioConverter`, and the native JPEG decoder against ImageIO, on the same files. |
| `bench_encoder_attn` | Encoder attention (EmbeddingGemma 2, BERT, vision towers), kernel against kernel, including the tune geometries (`TESSL_GEMM_TUNE=1`). |
| `plot_results` | Draws the benchmark figures in `bench/results/*.svg` from their JSON, with no plotting dependency. |
| `results_report` | Rebuilds the tables in `bench/results/*.txt` from raw profile and benchmark output. |
| `release_check`, `dialect_lint` | Release gates (README, CHANGELOG, Cargo.lock) and the Metal dialect lint; each builds with a bare `rustc` for CI runners that cannot build tessl. |
| `probe_gdn_scan` | Probe of the gated-delta-net scan; `--paired` times paired 32- vs 16-column slice widths. |
| `probe_gemm_parity` | Bit-exact verification probe comparing TensorOps against the reference SIMD path. |
| `probe_gemm_bits` | Hashes every production GEMM entry point's output over a fixed shape grid; diff two builds' output to show a refactor kept every bit. |
| `probe_storage_memory` | Measures parameter and optimizer memory footprint across Qwen3.5 precision variants. |
| `probe_load_memory` | Measures model load memory and residency behavior. |

---

## Environment Variables

All runtime configuration uses the canonical `TESSL_*` prefix. Legacy
`METAL_RUNTIME_*` variants are still accepted.
The removed `GEMMA_METAL_*` and `METAL_NATIVE_*` spellings are no longer read.

| Variable | Default | Description |
|---|---|---|
| `TESSL_GEMM_TUNE` | `0` | Compiles the 152-kernel A/B tuning suite into the metallib (build-time). |
| `TESSL_HAZARD_BARRIERS` | `0` (barriers on) | **Unsafe, do not enable.** `1` *removes* the always-on Dispatch→Dispatch device barrier. The sense is the opposite of what this row said until 2026-08-31, and following the old wording to "enforce barriers" removed them. Enabling it requires the caller to place an explicit `Binder::barrier` at every RAW edge, and tessl's own ops do not: measured on an M5 Pro, `gemm_tn_accum_train` 64×64×128 under async encode produced wrong results in **300 of 300** repetitions with this set. |
| `TESSL_COARSE_BARRIERS` | inherits `TESSL_HAZARD_BARRIERS` | Replaces per-RAW barriers with coarse phase-level synchronization. |
| `TESSL_MID_COMMIT=N` | `0` | Overlaps host command encoding with GPU execution every $N$ dispatches. |
| `TESSL_DECODE_ICB` | `0` | Enables the Indirect Command Buffer capture and execution path. |
| `TESSL_SKIP_AOT` | unset | Offline escape hatch: skips the `build.rs` shader compile. Requires `TESSL_PREBUILT_METALLIB`; the build panics if that is missing, not absolute, or not a file. The prebuilt library is embedded the same way a freshly built one is. |
| `TESSL_PREBUILT_METALLIB` | unset | Absolute path of an existing metallib to embed when `TESSL_SKIP_AOT` is set. Ignored otherwise. |
| `TESSL_ICB_EXECUTE` | `0` | Executes captured decode commands through the ICB. |
| `TESSL_ICB_PIPELINES` | `0` | Builds ICB-capable pipelines. Needed for ICB execute; replay refuses without it rather than running a path that cannot execute. |
| `TESSL_ICB_PREBUILT_TABLES` | `1` (on) | Freezes buffer binds into per-command argument tables, shared by fingerprint. `0` opts out. |
| `TESSL_ICB_TRIAGE` | `0` | Decode-ICB triage mode for diagnosing a replay regression. |
| `TESSL_ICB_SMOKE` | `0` | Opt-in ICB smoke wiring. |
| `TESSL_ATTN_TILED` | unset | Set (any value) to force the original tiled attention kernels instead of the router's split-KV/rows kernels. Read once per process. It is `bench_flash_attn`'s A/B baseline (kept on purpose, with `nn::flash_attn_swa_tiled`, `nn::flash_attn_global_h512_tiled` and the `flash_attn_*_with_scalars` entries), not a production path. |
| `TESSL_KERNEL_TRACE` | unset | Set (any value) to record which kernels a process used. |

---

## Feature Flags

| Feature | Default | Description |
|---|---|---|
| `quant-prep` | **Disabled** | Compiles `mtl_tensor`'s host-side `MTLTensor` helpers (WWDC26-330): size, allocate, wrap a buffer as, and bind an Int8 tensor. Off by default because nothing calls them and no quantized GEMM is built on them. Quantized TensorOps does not need this feature: `nn::gemm_i8_dequant` is in the default build. Its tests run with `cargo test --release --features quant-prep --lib mtl_tensor:: -- --test-threads=1`. |

---

## Documentation

| Document | Topic & Scope |
|---|---|
| [**Docs index**](docs/README.md) | Central guide and index to all architecture, model, benchmarking, and Apple Silicon hardware docs. |
| [**API reference**](https://docs.rs/tessl) | Every public type, entry point and feature flag on docs.rs, rendered from the source of the released version. Start at the crate root for the platform requirements, the two quickstarts and the module map. |
| [**Architecture**](docs/architecture.md) | Deep dive into kernel selection, cooperative destination register mechanics, $K$-reduction bandwidth analysis, and TN/NT layout optimizations. |
| [**Benchmarking**](docs/benchmarking.md) | The paired measurement protocol, GPU thermal and frequency scaling mitigation, five measurement pitfalls, and plots of every recorded result in `bench/results/` (tessl against PyTorch and MLX, tile tuning, attention, Qwen3.5 memory and step time). |
| [**EmbeddingGemma 2**](docs/embedgemma2.md) | The `google/embeddinggemma-2` text encoder, vision and audio towers, tokenizer, preprocessing and media decoding: what each computes, its kernels, the bounds it is held to against sentence-transformers and the errors observed on an M5 Pro. |
| [**TimesFM 3**](docs/timesfm3.md) | Time-series forecasting with `google/timesfm-3.0-pytorch`: the forecaster, host steps and Metal forward, the command line, compatibility with upstream at 918df02, and the errors measured against upstream's PyTorch code. |
| [**BERT & DistilBERT**](docs/bert.md) | Learned sparse document encoders: fused LayerNorms, exact erf GELU, and segment sparse max reduction. |
| [**Qwen3.5**](docs/qwen35.md) | The Qwen3.5 kernels, the training step and its backward, training-memory attribution against torch, AdamW, numerics and measured timings. |
| [**torch binding**](python/README.md) | `tessl_torch`: calling the cross-entropy, GDN seam and whole-model `train_step` / AdamW from a PyTorch loop. |
| [**Go binding**](go/README.md) | `embedgemma2` for Go over gusset: the one-archive build, one worker thread per model, what a context can cancel, typed errors, and the parity, thread and overhead results. |
| [**Verification**](docs/verification.md) | Static tile geometry audit, randomized shape fuzzing, and fault injection test suites. |
| [**Tuning log**](bench/results/bf16_tile_tune_FINDINGS.md) | Empirical $BK$ ladder benchmarks, root causes, and the landed M5 Pro speedups. |
| [**Changelog**](CHANGELOG.md) | Release history. |

---

## Known Gaps

Recorded rather than implied. Every kernel is wired to a typed Rust API and the
suite is warning-free. Each row is a capability the crate does not have.

| Gap | Why it matters | Why not yet |
|---|---|---|
| **Full decode-graph ICB replay** | Replaying a whole decode step from an indirect command buffer would skip the per-token host encode. | `MTL4CommandBuffer` has no replay-prior-encoding API, so `PingPongCbReplay::try_replay` returns `CbReplayError::NotWired` outside dry runs. Mini and layer-level `DecodeIcb` replay is real (`PingPongCbReplay::try_replay_icb`, opt-in via `TESSL_DECODE_ICB`) but the full decode graph is not migrated. `cb_replay_api_gap_summary()` is the single record of the surveyed gaps. |
| **No off-device check for `attn_prefill`** | `attn_prefill` (the TensorOps tiled kernel, which `attn_prefill_by_length` calls at every query length) is checked against f64 only on a Metal 4 device. | The CPU emulator in `tools/msl_emu` cannot execute TensorOps, so there is no off-device numeric check; `check_qwen35.py`'s host contract reads its buffer slots and `TILED_ATTN_*` constants from source and nothing more. The same holds for `encoder_attn_tiled_*`; the rows kernels `encoder_attn_rows_*` and `embed_pool.metal` are emulated. |
| **Host `MTLTensor` Int4 descriptor** | A host-created Int4 tensor would let this module build a prefill descriptor itself. | `nn::gemm_q4_mlx_tensorops` is built, parity-tested (`tests/gemm_q4_mlx_tensorops.rs`, `tests/int4b_tensorops.rs`), and called by Qwen Q4 with `M>1` (`src/qwen35_q4.rs`, `src/qwen35_model.rs`). `M==1` stays on `gemv_q4_mlx_simd`. A fused residual for `M>1` is a separate add. `gemm_q8_tensorops` is the group-wise Q8 matmul (groups 32, 64, and 128); gemma-metal's multi-row Q8 path calls it, and `gemv_q8` stays the M=1 path. Both cooperative GEMMs were timed on `(M, 4096, 4096)` for M in {1, 16, 64, 128, 256, 512, 1024, 2048}. No speedup is claimed. `QUANT_PREFILL_GEMM_WIRED` stays false because the host `MTLTensor` Int4 descriptor is unbound. `nn::gemm_i8_dequant` still ships the legacy int8 case. `i8_pipeline::gemm_i8` and `gemm_w4a8` are the newer int8 and int4-weight paths; a failed int4b probe is an explicit unsupported error and does not fall back to the host. |
| **No CPU fallback** | Without a Metal 4 device, nothing runs. | Deliberate. This is an Apple-silicon runtime, and a silent CPU path would make every "GPU" benchmark here meaningless. |
| **GPU CI on hosted runners** | Whether the suite runs unattended, or only on hardware I own. | Measured, not assumed: it does not. On `macos-26` the Metal Toolchain installs and every source under `kernels/` compiles and lints — the `check` job's `cargo build` does exactly that every push — but the device probe fails, so the shaders build there and cannot execute. The suite therefore runs on a gated self-hosted M5 runner. CI covers build, clippy, rustdoc, the device-free cargo tests (run with the Metal device hidden, including the static tile audit), the kernel IR fast-math scan and the parity harness's host-only sections on every push; the GPU tests do not run unattended. The `gpu` job is gated on `vars.HAS_METAL_RUNNER == 'true'` and skips pull requests from forks, but that `if` lives in a workflow file a fork's PR can edit, so it is a guard against accidents, not a security boundary. **No runner is registered**, and none should be on this public repository until the owner has set "Approval for running fork pull request workflows from contributors" to "Require approval for all external contributors" (Settings, Actions, General) and limited the runner to this repository with a runner group; neither is asserted to be set. Both are owner actions (ft-2ffbdcd5). Until then the recorded manual GPU run (ft-2238696a) is the stand-in. |
| **Benchmark numbers in CI** | The GFLOP/s figures above are reproducible only by hand. | Hosted runners are virtualised and shared, so a timing from one describes the runner. The `bench` job runs the sweep on bare-metal Apple silicon and is gated behind `vars.HAS_METAL_RUNNER == 'true'` and the same accident guard as `gpu` (not a security boundary; see that row). **No runner is registered** (owner action, ft-2ffbdcd5), so the job never runs; ft-2238696a's recorded manual run is the stand-in for numbers. |

---

## Ecosystem & Topics

`tessl` powers low-latency inference and on-device training workloads across the Apple Silicon GPU ecosystem:

- **Keywords & Topic Tags:** `metal-4`, `apple-silicon`, `gemm`, `tensorops`, `mpp`, `rust`, `deep-learning`, `machine-learning`, `pytorch`, `qwen35`, `embeddinggemma`, `bert`, `gpu-computing`, `llm`, `matrix-multiplication`, `neural-networks`, `bf16`, `zero-copy`
- **Related Projects:**
  - [**Interactive Benchmark Showcase**](https://tessl.vbcr.dev/) — Live benchmark telemetry, interactive visual charts, and device performance ladders.
  - [**`tessl_torch`**](python/README.md) — PyTorch bindings and drop-in autograd extensions via `libtessl.dylib`.
  - [**`sparsl`**](https://github.com/bharathvbcr/sparsl) — Metal 4 sparse matrix multiplication (SpMV / CSR / SpMM) companion library for Apple silicon.

---

## Requirements

- **OS:** Apple Silicon, macOS 26 or newer
- **Toolchain:** Xcode 26 with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`)
- **Sibling checkout:** ojas at `../ojas` (see Quickstart); `./scripts/check_siblings.sh` verifies it
- **Language:** Rust 1.100+ (owner override, 2026-11-12; it was 1.97, the floor the `ojas-core` / `ojas-io` path dependencies inherit from the ojas workspace, which is 1.100 as well)

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

The JPEG decoder (`src/media/jpeg/`) is based in part on the work of the Independent JPEG
Group; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
