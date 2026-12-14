# Hardware Backends & Device Architecture

Survey date: 2026-10-01.

This machine is an **Apple M5 Pro** (`system_profiler`: Metal 4, 20 GPU cores, vendor Apple `0x106b`). Neither `nvcc` nor `/opt/rocm` is present.

---

## Who Selects the Device

There is no device router in Rust. `ojas-device` defines the `Device` kinds (`Cpu`, `Metal`, `Cuda`, `Hip`, `Vulkan`), `require_kind` (returns `DeviceMismatch` when two kinds differ), `probe()` (host CPU only; GPU probes live in the crates that link those runtimes), what those crates share (`poll_until`, the one bounded device wait, and `free_bytes_fit`, the free-memory check), and memory planning (`ResourcePlan`, `ResourcePolicy`). It does not open a GPU and does not choose a backend.

A caller chooses a backend by constructing it in Rust (`CpuBackend`, `MetalBackend`, `WgpuBackend`), or through the Go `LoadModel(ctx, path, LoadOptions{Device: ...})` or `NewModel` call, which `ojas-capi` turns into a session on one backend at load time:

```mermaid
flowchart TD
    accTitle: Explicit device selection and failure paths in LoadModel
    accDescr: Branches on opts.Device in Go LoadModel to open single-thread, parallel, or auto CPU sessions, or to probe Metal or wgpu hardware and either start a device-resident session or return an explicit error with no silent CPU fallback.
    LoadOn["Go LoadModel(ctx, path, LoadOptions)"] --> Kind{"opts.Device"}

    Kind -->|DeviceCPU| CPU["CpuBackend (1 thread)"]
    Kind -->|"DeviceCPUParallel (threads 1..=256; 0 or >256 refused)"| CPUP["CpuBackend, threads"]
    Kind -->|DeviceCPUAuto| CPUA["CpuBackend (threads from ResourcePlan thread_ceiling)"]
    Kind -->|DeviceMetal| Metal{"Metal device opens?"}
    Kind -->|DeviceWgpu| Wgpu{"wgpu adapter opens?"}

    Metal -->|Yes| MetalB["MetalBackend session\nTrainStep / GenerateIDs on device"]
    Metal -->|No| MetalErr["Load returns explicit device error\n(NO silent CPU session)"]
    Wgpu -->|Yes| WgpuB["WgpuBackend session\nTrainStep / GenerateIDs on device"]
    Wgpu -->|No| WgpuErr["Load returns explicit wgpu error\n(NO silent CPU session)"]
```

> [!IMPORTANT]
> **Zero Silent Fallback Policy:** HIP has no Go device selector and does not implement `Backend`. The C API refuses device code 5 (CUDA) at load. If Metal or wgpu cannot open their respective hardware contexts, `LoadModel` or `NewModel` returns an immediate error—**it will never silently substitute a CPU session**.
>
> **CPU Auto Thread Selection:** `DeviceCPUAuto` automatically queries `ResourcePlan::thread_ceiling` (usable host CPUs capped by cgroup CPU quota) to configure the CPU thread pool. If the host CPU count is unreadable, load is refused rather than guessed.

On a GPU session, `TrainStep` reads back only the loss; the device tape keeps activations resident. `to_host` reads in 1 MiB pieces and checkpoint load in 64 KiB pieces, so the peak is the window plus one piece ([`typed-storage-plan.md`](typed-storage-plan.md)). Every backend validates shapes through one shared contract before reserving budget ([`shape-contract.md`](shape-contract.md)), and Metal reports device faults at the next `sync` like wgpu ([`metal-deferred-faults.md`](metal-deferred-faults.md)). Every backend implements `optimizer_scratch_bytes` so training preflights memory requirements before optimizer updates take place.

Device tensors: `Tensor::from_device` wraps a backend buffer, `to_host` copies it back and is counted per budget tree by `Budget::device_readbacks`, and `device_buffer_mut` requires sole ownership. The default `Backend::upload` returns `Unsupported` for a host tensor on a non-CPU backend, so a backend that has not implemented upload does not silently compute on the host.

---

## Memory Residency & Zero-Copy Lifecycle

```mermaid
flowchart LR
    accTitle: Host and GPU memory residency and readback audit lifecycle
    accDescr: Shows explicit tensor movement from Host RAM to GPU memory via Backend upload and counted transfers back to Host RAM via Tensor to_host, which triggers the Budget device_readbacks audit counter.
    subgraph HostRAM["Host RAM"]
        HostTen["Host Tensor (typed Vec: f32, u32 or u16)"]
        Audit["Budget::device_readbacks Audit Counter"]
    end

    subgraph GPUMem["GPU Unified / VRAM"]
        DeviceTen["Device Tensor (DeviceBuffer)"]
    end

    HostTen -->|"Backend::upload() [Explicit]"| DeviceTen
    DeviceTen -->|"Tensor::to_host() [Counted Transfer]"| HostTen
    DeviceTen -.->|Triggered on download| Audit
```

> [!CAUTION]
> Host tensor accessors (`to_f32_vec`, `f32_slice`) refuse device-resident tensors immediately rather than reading them back implicitly across the bus. This prevents unmetered PCIe/memory bus bottlenecks from corrupting latency profiles.

---

## Backend Status (2026-10-05, Apple M5 Pro)

| Backend | Implements `Backend` | Numerics | Tests | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `CpuBackend` (`ojas-cpu`) | Yes | `Fast` default; `Exact` opt-in | <!--count:crate.ojas-cpu-->634 passed, 19 ignored<!--/count--> | Exact: packed GEMM, persistent thread pool, bit-identical to golden digests across thread counts. Fast on macOS: $\ge 2^{13}$ multiply-adds (`FAST_WHOLE_CALL_MACS`) dispatch to Accelerate `cblas_sgemm`; smaller stay on `tile_fast`. Off macOS cutoff $2^{21}$. Fast fused cross-entropy exponentials. Hardened layout, pointwise parallelization across scoped worker threads, in-place AdamW, embedding lookup, general attention (bidirectional/cross-attention with score bias and key-length masks), spatial ops forward/backward (conv2d, conv_transpose2d, max_pool2d, bilinear interpolate, interleaved RoPE; window padding/crop), encoder ops forward/backward (two-pass f64 LayerNorm, channel LayerNorm, exact f64 group_norm forward, erf GELU with `gelu_erf_backward_exact`, linear bias, broadcast add/mul, softmax), and target-excluded cross-entropy on collapsed rows |
| `ojas-simd` | No (kernels for `ojas-cpu`) | — | <!--count:crate.ojas-simd-->61 passed<!--/count--> | NEON single-thread throughput has no committed measurement. Accelerate alone does 512×768×768 in 0.41 ms, about 1.47 TFLOP/s (`bench-cpu-vs-torch.md:164`), and 2048³ in 9.7 ms, about 1.77 TFLOP/s (`bench-cpu-vs-torch.md:451`, recorded under load); `baseline.md:100-103` records 772–1112 GFLOP/s best f32 through NumPy on Accelerate. ARM64 NEON embedding gather, nanolab head pair splitting, token bands, Apple Accelerate vDSP/vForce vectorization, vector sign/abs/neg, and IEEE 754 edge float handling |
| `MetalBackend` (`ojas-metal`) | Yes, device-resident: <!--cap:backend.metal.implemented-->120<!--/cap--> of the <!--cap:backend.total-->175<!--/cap--> `Backend` methods; <!--cap:backend.metal.defaults_code_list-->`abs_backward`, `abs_forward`, `adamw_step_scaled`, `autocast_mode`, `autocast_region`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `clamp_backward`, `clamp_forward`, `div_backward`, `div_forward`, `dropout_backward`, `dropout_forward`, `exp_backward`, `exp_forward`, `group_norm_backward`, `huber_loss_backward`, `huber_loss_forward`, `kl_div_backward`, `kl_div_forward`, `l1_loss_backward`, `l1_loss_forward`, `linear_accumulate`, `linear_q_backward_input`, `linear_q_forward`, `log_backward`, `log_forward`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `mse_loss_backward`, `mse_loss_forward`, `native_bf16_compute`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `pow_backward`, `pow_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `scan_f32_grads`, `sqrt_backward`, `sqrt_forward`, `sub_backward`, and `sub_forward`<!--/cap--> are trait defaults (<!--cap:backend.metal.refusing_code_list-->`abs_backward`, `abs_forward`, `bce_loss_backward`, `bce_loss_forward`, `bce_with_logits_backward`, `bce_with_logits_forward`, `broadcast_div_backward`, `broadcast_div_forward`, `broadcast_sub_backward`, `broadcast_sub_forward`, `clamp_backward`, `clamp_forward`, `div_backward`, `div_forward`, `dropout_backward`, `dropout_forward`, `exp_backward`, `exp_forward`, `group_norm_backward`, `huber_loss_backward`, `huber_loss_forward`, `kl_div_backward`, `kl_div_forward`, `l1_loss_backward`, `l1_loss_forward`, `log_backward`, `log_forward`, `log_softmax_backward`, `log_softmax_forward`, `matmul_backward`, `matmul_forward`, `mse_loss_backward`, `mse_loss_forward`, `neg_backward`, `neg_forward`, `nll_loss_backward`, `nll_loss_forward`, `pow_backward`, `pow_forward`, `reduce_max`, `reduce_max_backward`, `reduce_min`, `reduce_min_backward`, `sqrt_backward`, `sqrt_forward`, `sub_backward`, and `sub_forward`<!--/cap--> refuses; the default `linear_accumulate` composes `linear_forward` and `residual_add_forward`) (`docs/op-coverage.md`, per-method table; verified from `docs/data/capabilities.json`) | `Fast` default (`f32`; opt-in `bf16` accumulation via `with_bf16_accumulation`). `Exact` opt-in (`with_numerics`) sends linear products and the grouped conv2d GEMM through tessl `gemm_fixed_order_*`; bf16 accumulation does not redirect that path. Metal's fixed-order GEMMs flush every subnormal value to zero (operands, products, partial sums and results), so bit-identity with CPU Exact holds only when no operand, product, partial sum or result is subnormal; this is a property of the Apple GPU path (hardware or driver), not a build setting (tessl card ft-02eec315) | <!--count:crate.ojas-metal-->855 passed, 24 ignored<!--/count--> | Tiled causal attention and general attention (routed to `tessl encoder_attn` for plain self-attention $T_q = T_k$ at D=32/64 when `bf16_accumulation` is off, native decoupled $T_q \times T_k$ TensorOps flash cross-attention `ojas_attn_fwd_d32` and `ojas_attn_fwd_d64` without $O(m^2)$ pad-q zero-padding, tile-register additive logit bias `boxRPB` via buffers `13..18`, split-K tiled attention for short queries or D=16, scalar fallback; cross-attention floor `flash_min_groups()`), head dim above <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> refused (`METAL_MAX_GENERAL_HEAD_DIM`) except in the causal forward, which refuses above <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> (`METAL_MAX_HEAD_DIM`), and in a non-causal `attention_forward` routed to tessl `encoder_attn`, which runs 512 on that kernel's own limit. Opt-in step-by-step IEEE-754 RNE `bf16` accumulation (`with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`) across GEMM (`ojas_gemm_bf16_accum`), spatial and hybrid convolutions, the attention forwards (attention backward refuses under this mode with `OjasError::Unsupported`), per-head gate, all norm forwards/backwards, softmax/CE/LCE, `seq_mean`, `l2_normalize`, `max_pool2d_backward`, `interpolate_bilinear`, `embedding_backward`, broadcast/bias/residual/GDN-decay reductions, `accumulate_grad`, and `muon_ns5_step`. Spatial ops: conv2d (im2col+GEMM at arbitrary stride/pad, 1x1 stride 1 pad 0 NN GEMM skipping im2col, bf16 lane selection on bf16-exact operands, direct depthwise kernel `ojas_dwconv`, and GPU backward), conv_transpose2d forward/backward, max_pool2d forward/backward, bilinear interpolate (`ojas_bilinear`), interleaved RoPE (`ojas_rope` mode 2). Planned permute (`ojas_permute_runs`, `ojas_permute_tile`). Encoder/vision forward and backward ops: group_norm (3-pass GPU kernel with large-mean residual correction), LayerNorm, channel LayerNorm, GELU, ReLU (`ojas_relu_fwd`), softmax, linear_bias, broadcast add/mul, concat, slice, and fill. Target-excluded cross-entropy on collapsed rows (`ojas_ce_fused`, `ojas_lce_*`). In-kernel `ST_IN`/`ST_OUT` finiteness folding across RMSNorm, LayerNorm, RoPE, Per-Head Gate, and FlashAttention forward/backward, plus the standalone scalar grid-stride scan `ojas_check_finite` (one thread per 4 elements; there is no `float4` variant). Zero-copy UMA adoption via `SharedBuf::to_gpu_buffer()` on `Backend::upload`. Public `set_mem_cap`/`mem_cap` API. Faults surface at the next `sync` ([`metal-deferred-faults.md`](metal-deferred-faults.md)). Attention forward/backward, device-resident training step. Readbacks counted per budget tree |
| `WgpuBackend` (`ojas-wgpu`) | Yes, device-resident (<!--cap:backend.wgpu.implemented-->114<!--/cap--> of <!--cap:backend.total-->175<!--/cap--> `Backend` methods) | `Fast`, 1e-4 relative tolerance | <!--count:crate.ojas-wgpu-->351 passed, 7 ignored<!--/count--> | Muon NS5 in f32, checked against CPU. Register-promoted tiled GEMM (`acc0..acc15` `vec4<f32>` registers with unbranched full-tile fast paths) and tiled FlashAttention-2 (`acc0..`, `dk0..`, `dv0..`, `q_reg0..` registers with `(d4, c)` loop inversion), head dim above <!--cap:attention.wgpu_max_head_dim-->256<!--/cap--> refused. Gradient accumulation (`accumulate_grad`), KV cache writes, tiled linear cross-entropy (`linear_ce`), and deferred fault reporting at next `sync` |
| `ojas-kernels` | No (shared geometry and sources) | — | <!--count:crate.ojas-kernels-->18 passed<!--/count--> | Launch geometry (`gemm_grid`, `attention_tiles`, `ATTENTION_MAX_HEAD_DIM`), WGSL modules in `src/wgsl/` with template-expanded register accumulators for attention and GEMM, NaN-safe parity harness |
| `ojas-cuda` | Not in this repository: the CUDA backend is a separate extension (`ojas-cuda`, its own repository) that implements `Backend` against these crates | — | — | Nothing in this workspace depends on it, and this repository's CI does not build it |
| `ojas-hip` | No (full backend planned) | — | <!--count:crate.ojas-hip-->13 passed (feature off)<!--/count--> | Copy probe behind `--features hip`; no kernel. Device ordinal is explicit (`open_ordinal`) |

> [!WARNING]
> `WgpuBackend` enforces $d_{\text{head}} \le$ <!--cap:attention.wgpu_max_head_dim-->256<!--/cap--> for attention operations (`ATTENTION_MAX_HEAD_DIM`). `MetalBackend`'s causal attention forward runs to <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> (`METAL_MAX_HEAD_DIM`) while the Metal backward, cached attention and general forward kernels stop at <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> (`METAL_MAX_GENERAL_HEAD_DIM`); a non-causal `attention_forward` routed to tessl's `encoder_attn` also runs 512. A larger head dimension raises `OjasError::UnsupportedHeadDim` loud and early. <!--cap:attention.gqa_training-->Training and eval both support grouped-query attention (n_head a multiple of n_kv_head); nanolab's default is multi-head.<!--/cap-->

> Attention and a non-finite `V` row: it is a fault on every backend, because the query at that position always attends to its own key. On Metal the tiled attention kernel zeroes `P` (not `V`) outside the window and multiplies the whole 64-key tile, so a non-finite `V` row in a visited tile reaches `O` as `0 * NaN` for every row that visits the tile, and the output check reports the op's `NonFinite` at the next `sync`; the backward checks every operand up front. wgpu skips out-of-window keys, so only the rows that see the key are non-finite; the CPU refuses the call before it runs (`attention_masked_nonfinite.rs` in each backend's tests).

---

## Modular Extensions Architecture

In addition to in-tree backends, ojas coordinates execution with dedicated, out-of-tree modular extensions that provide specialized hardware runtimes and mathematical substrates:

```mermaid
flowchart TD
    accTitle: ojas modular extensions architecture for Metal and sparse computing
    accDescr: Connects the universal ojas training framework to the tessl Metal 4 runtime through the ojas-metal adapter for zero-copy UMA and kernels, and optionally to the sparsl extension for deterministic sparse computing.
    Ojas["ojas (Universal Training Framework)"]
    
    subgraph MetalExtension["Apple Silicon Extension"]
        OMetal["ojas-metal (Adapter)"]
        Tessl["tessl (Metal 4 Runtime & Mac Inference)"]
    end
    
    subgraph SparseExtension["Sparse Computing Extension"]
        Sparsl["sparsl (Deterministic SpMV & Affine Scan)"]
    end
    
    Ojas --> OMetal
    OMetal -->|Zero-Copy UMA & Kernels| Tessl
    Ojas -.->|Sparse Tensors & Masks| Sparsl
```

### 1. `tessl`: Dedicated Apple Silicon / Metal 4 Extension
- **Role:** High-performance GPU tensor runtime for Apple Silicon and Mac inference engine.
- **Contract:** Implements `ojas_core::MappedBuffer` (`SharedBuf`), providing zero-copy UMA sharing between host pointers and GPU device addresses, gated by timeline fences (`Timeline`, `HostLease`). Memory allocations are accounted under `ojas_core::Budget` with `BudgetTrimHandler` clearing freelist caches under pressure.
- **Why Separate:** Isolates Xcode 26 toolchain and Metal AOT shader compilation (`-std=metal4.0`) from the universal cross-platform Rust training engine.

### 2. `sparsl`: Dedicated Sparse Computing Extension
- **Workspace Status:** <!--cap:extensions.sparsl.status-->optional; not wired into any ojas workspace manifest<!--/cap-->.
- **Role:** Deterministic sparse and scan compute kernels (CSR/CSC, SpMV, prefix scans over affine maps, event-driven simulation).
- **Contract:** Provides fail-closed backend gates (`BackendUnavailable` rather than silent fallback) and validated sparse operators (`SparseOp`). Bridges to ojas for sparse gradient masking, sparse attention recompute maps, and event gating.
- **Why Separate:** Isolates sparse crossover profiling and heavy property-based testing suites (`proptest`, mutation suites) from dense neural network training loops.

See [`modular-extensions.md`](modular-extensions.md) for full contracts and design details.

---

## Package Adoption Decisions

```mermaid
flowchart LR
    accTitle: Adopted and rejected external framework decisions
    accDescr: Contrasts adopted dependencies wgpu, pollster, hip-runtime-sys, and tessl against rejected alternatives Burn, Candle, CubeCL, and Go GPU modules.
    subgraph Adopted["Adopted Frameworks"]
        WGPU["wgpu (30.0.1)\nPortable compute launcher"]
        Pollster["pollster (1.0.1)\nBlocks async adapter acquisition"]
        HipSys["hip-runtime-sys (0.1.2)\nOptional feature 'hip'"]
        Tessl["tessl (0.2.0)\nApple Metal 4 training kernels"]
    end

    subgraph Rejected["Rejected Frameworks"]
        Burn["Burn (hand port, ~2,900 ms/step vs 56.6 ms/step; see table)"]
        Candle["Candle (Avoid heavy generic dependency)"]
        Cubecl["CubeCL (Indirect compiler dependency)"]
        Gorgonia["Go GPU modules (Keep Gusset C-ABI boundary)"]
    end
```

### Adopted

| Package | Version | License | Role | Decision | Rationale |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `wgpu` | `30.0.1` | MIT OR Apache-2.0 | Portable compute launcher | **Adopt** | Executes portable WGSL across Vulkan and Metal (DX12 is compiled in by wgpu but never requested, `ojas-wgpu/src/lib.rs:67-68`). |
| `pollster` | `1.0.1` | MIT OR Apache-2.0 | Future blocker | **Adopt** | Minimal future executor for `request_adapter()`. |
| `hip-runtime-sys` | `0.1.2` | MIT OR Apache-2.0 | AMD HIP runtime bindings | **Adopt (Feature)** | Direct C-ABI bindings for ROCm/HIP. Feature `hip` off by default. |
| `tessl` | `0.2.0` | MIT OR Apache-2.0 | Apple Metal 4 kernels | **Keep** | Native Apple Silicon GEMM and normalization. |

### Rejected

| Package | Version | Reason for Rejection |
| :--- | :--- | :--- |
| `burn` | `0.21.0` | Heavy runtime; ~2,900–3,400 ms/step vs 56.6 ms/step native, per the arch02 metal-native README, an imported research tree kept outside this repository (re-verified 2026-07-12, M5 Pro, B=16, f32). The Burn side is that README's hand-ported baseline ("burn-port sota"), not a tuned Burn run, and no artifact for it is kept here (unverified). |
| `candle-core` | `0.11.0` | Avoid broad general runtime dependency on performance-critical paths. |
| `cubecl` | `0.10.0` | JIT kernel compiler layer; ojas relies on static native Metal & WGSL shaders. |
| Go GPU modules | — | Go GPU engines (`gorgonia`, `gocu`) add GC interference. The in-process gusset C-ABI boundary keeps compute in Rust. |

---

## HIP Decision

Recorded 2026-10-08 by the user: `ojas-hip` will become a full `ojas_core::Backend` on ROCm. The roadmap, the CI runner it needs, and its acceptance gates are in [`tasks/gp-hip-backend.md`](../tasks/gp-hip-backend.md). Until that lands, `ojas-hip` remains the copy probe described above, and no engine path can select HIP: the C API has no HIP device code and the Go API no HIP selector, so a HIP request is refused at load.

The probe already reports failures in the classes the backend will keep: a missing runtime or device (HIP status 3, 4, 35, 100, 101, or an ordinal outside `hipGetDeviceCount`) is `NoDevice`; out of memory (2) is `Capacity`; every other status from a device that answered, including copy, stream and event failures, is `Launch`. Every `unsafe` site carries a `// SAFETY:` comment. The runtime calls are declared locally to return the raw `c_int` status rather than hip-runtime-sys's `hipError_t` enum, so a status the binding does not list is an error value, not undefined behaviour.

## HIP Verification Status

**Reported** from an earlier session; not re-run on 2026-10-01.

| Check | Command | Reported Result |
| :--- | :--- | :--- |
| **HIP Default** | `cargo test -p ojas-hip` | **Passed:** `tests::default_build_reports_not_compiled` |
| **HIP Bindings** | `cargo check -p ojas-hip --features hip` | **Skipped:** Build stopped in `hip-runtime-sys` (no `/opt/rocm`). 2026-10-08: `cargo clippy -p ojas-hip --features hip --all-targets -- -D warnings` passed with `HIP_PATH` pointing at an empty stub `include/hip/hip_runtime_api.h` (type-check only; the build script only checks that file exists and nothing links) |
| **HIP Execution** | Copy probe (there is no HIP kernel) | **Skipped:** `--features hip` was not built; no `/opt/rocm` and no AMD GPU |
