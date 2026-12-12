# Documentation

Comprehensive architectural references, kernel documentation, benchmarks, and platform guides for `tessl`.

---

## Core Guides

| Document | Topic & Scope |
|---|---|
| [**tessl's role**](architecture.md#tessls-role-metal-extension-of-ojas-and-the-mac-inference-engine) | Metal extension of ojas and the Mac inference engine: what tessl owns, what it should not grow, how ojas uses it, and the open decision on its Qwen3.5 training. Target versus current. |
| [**Architecture**](architecture.md) | Deep dive into Metal 4 execution, kernel selection, cooperative destination register accumulation, memory hierarchies, and tile swizzling. |
| [**Benchmarking**](benchmarking.md) | Measurement methodology, paired sweep protocol, thermal and clock drift mitigations, and performance comparison against PyTorch MPS and MLX. |
| [**IO ownership**](io-ownership.md) | Owner decision of 2026-11-01 (completed in Milestone M2, 2026-11-02): ojas owns safetensors, JSON, and NPY IO. `src/safetensors.rs`, `src/json.rs`, `src/npy.rs`, and `src/plain.rs` are retired in full; `src/lib.rs` re-exports `ojas_io::{npy, safetensors}` and `src/config_json.rs` consumes `ojas_io::json`. |
| [**Verification**](verification.md) | Correctness guarantees: static tile geometry audits, shape fuzzing, CPU emulation (`tools/msl_emu`), and numerical parity ladders. |
| [**Developer guide**](developer-guide.md) | Why tessl exists, what it owns versus ojas, prerequisites, build and test, a feature tour with entry points, the contracts it keeps (Metal 4 only, host waits, SharedBuf leases, C ABI 14), and notes for AI coding agents. |
| [**Limitations and known issues**](limitations-and-known-issues.md) | Platform limits, refused shapes and dtypes, features retired to ojas, and the open issues recorded in local reports, tasks, CHANGELOG and `#[ignore]` tests, each dated and marked not re-run. |

---

## Models & Architectures

| Document | Topic & Scope |
|---|---|
| [**Qwen3.5**](qwen35.md) | Gated Delta Net (GDN) chunked prep and scan, read-only recurrent decode, training backward pass, vocabulary-chunked cross-entropy, and fused AdamW. |
| [**TimesFM 3**](timesfm3.md) | Time-series forecasting from `google/timesfm-3.0-pytorch`: upstream's forecaster and `decode()` on the host, the mixing transformer on Metal, a CSV command line, and parity with upstream's PyTorch code. |
| [**EmbeddingGemma 2**](embedgemma2.md) | Full text encoder execution from SafeTensors: symmetric sliding-window attention, per-layer inputs, mean pooling, and Matryoshka dimension truncation. |
| [**BERT & DistilBERT**](bert.md) | Learned sparse document encoders (`BertForMaskedLM` / `DistilBertForMaskedLM`): fused LayerNorms, exact erf GELU, and segment sparse max reduction. |
| [**Whisper**](whisper.md) | Native Metal 4 Whisper transcription (`tiny`..`large-v3-turbo` in `f32`, `bf16`, `f16`, `i8`): GPU log-mel, Conv1d im2col, fused `D=64` cross-attention alignment, DTW word timestamps, and HyperFrames `caption-skin.html` CLI. |
| [**PyTorch Interop**](../python/README.md) | `tessl_torch` C ABI bindings: drop-in cross-entropy, GDN seam patching, and full model `train_step` integration. |
| [**Go Interop & Ollama Server**](../go/README.md) | In-process Go binding for EmbeddingGemma 2 via `gusset` and `tessl-embed` HTTP server implementing Ollama's `/api/embed`. |

---

## Apple Silicon Hardware & Optimization

The [`docs/apple-silicon/`](apple-silicon/README.md) directory contains specialized reference documentation:

| Document | Focus |
|---|---|
| [`apple_ml_stack.md`](apple-silicon/apple_ml_stack.md) | 2026-10-30 survey of Metal tensors, unified memory, the M5/M6 chips, Core AI, Core ML, MLX, and what macOS 27.2 does not change. |
| [`machine_profile_m5_pro.md`](apple-silicon/machine_profile_m5_pro.md) | Apple M5 Pro hardware characteristics, GPU core counts, bandwidth, and cache topology. |
| [`gemm_architecture.md`](apple-silicon/gemm_architecture.md) | Low-level GEMM layout mechanics, $K$-partitioning, and cooperative tile selection. |
| [`metal4_mpp.md`](apple-silicon/metal4_mpp.md) | Metal 4 modern encode pipeline, argument tables, residency sets, and MPP TensorOps. |
| [`kernel_hardening.md`](apple-silicon/kernel_hardening.md) | Kernel robustness, bounds-checking guarantees, and memory hazard prevention. |
| [`optimization_map.md`](apple-silicon/optimization_map.md) | Ongoing optimization milestones, audit tracking, and runtime budgets. |
| [`mlx.md`](apple-silicon/mlx.md) | Architectural comparison with Apple's MLX framework. |
| [`mlx_audit.md`](apple-silicon/mlx_audit.md) | 2026-10-30 MLX 0.32.4 versus `main`: which Metal paths are NAX, which quantized layouts tessl already loads, and what not to port. |
| [`beta_nightly_gap.md`](apple-silicon/beta_nightly_gap.md) | 2026-10-30 check of Apple beta notes, nightlies, and the doc lines that contradicted the source. No seed after macOS 27.2. GPU cores 20. Wired budget is 0.9× the 48 GiB recommendation. |
| [`coreml_metal_ml.md`](apple-silicon/coreml_metal_ml.md) | Trade-offs between Metal 4 compute, Core ML, and Apple Neural Engine (ANE). |
