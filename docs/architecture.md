# ojas Architecture & System Design

This document specifies the technical architecture, memory model, execution graphs, and invariants of **ojas** as a modern, deterministic deep learning framework and PyTorch/TensorFlow alternative.

---

## Modular Ecosystem: ojas Universal Framework with tessl and sparsl Extensions

> [!NOTE]
> **Status of this section.** Everything under "Target" below reflects the unified modular architecture. "Today" statements are read from the code at this commit and carry `file:line`. Nothing here changes an invariant in [`AGENTS.md`](../AGENTS.md): no silent fallback, `Numerics::Exact` stays bit-identical, budgets refuse, shapes are validated at the boundary, and library crates stay safe Rust.

**The Split and System Roles:**
- **`ojas`**: The central, universal, training-first framework in Rust. It owns `Tensor`, `DType`, `OjasError`, `Budget` (root ledger), the `Backend` trait, the shape validators, autocast, the autograd `Tape`, optimizers, training loops, data, checkpoints, IO, and the CPU reference backend (`Numerics::Exact`). Portable GPU compute (`wgpu`) and the HIP copy probe plug in directly. The CUDA `Backend` is the separate `ojas-cuda` extension, in its own private repository: it implements the `Backend` traits from outside this workspace, and nothing here depends on it. ojas does light inference only (sampling and eval) and deliberately avoids building redundant platform-specific or domain-specific engines.
- **`tessl`**: The dedicated **Apple Silicon / Metal 4 acceleration extension and Mac inference engine**. Its hand-tuned paths (Qwen3.5 prefill and decode, ICB decode, quantization, EmbeddingGemma 2 multimodal towers, BERT, KV caches, fused kernels) are its product. It is also the canonical Metal compute substrate for ojas: providing the Metal runtime, unified memory allocator (`SharedBuf`), and kernels that `ojas-metal` drives for training and general ops.
- **`sparsl`**: The dedicated **Sparse Computing extension of ojas**. It provides deterministic sparse matrix representations (CSR, CSC), sparse linear algebra (SpMV), chunked prefix scans over affine maps, and event-driven simulation. In neural graph execution, sparsl provides sparse gradient masking, dynamic sparse recompute maps, and event gating (`st-gate`).

### The Modularity Rationale: Why ojas, tessl, and sparsl are separate checkouts

Developing `ojas`, `tessl`, and `sparsl` as decoupled checkouts rather than a single monolithic repository is an intentional architectural decision driven by four core constraints:

1. **Decoupled Compile Cycles & Toolchain Isolation:**
   - `ojas` targets standard cross-platform Rust environments across x86_64, aarch64, Linux and macOS; no CI job builds Windows (`.github/workflows/test.yml` has no Windows job); the only local check on record is an x86_64 Windows `cargo check` and clippy of `ojas-device` alone (`docs/adaptive-resources.md:50`, `:124`), and nothing was run there. A CI compile check is planned (ft-3902a4b3).
   - `tessl` requires Xcode 26, the macOS Metal Toolchain (`xcrun metal`, `metallib`), and Objective-C bindings (`objc2`, `objc2-metal`). Absorbing `tessl` directly into `ojas` would impose heavy macOS/Xcode build prerequisites on all core engine developers and Linux CI runners.
   - `sparsl` incorporates extensive property-based testing suites (`proptest`, mutation testing campaigns) that iterate independently of deep learning neural graph training.
2. **Isolated Hardware Requirements:**
   - `tessl` targets Apple Silicon Neural Accelerators and Metal 4 (`MTL4*`).
   - `sparsl` targets sparse event-driven execution on generic CPUs with optional Apple Silicon Metal compute.
   - `ojas` provides portable cross-platform execution (CPU and wgpu; HIP is a copy probe, not a `Backend`). Isolating platform-specific runtimes prevents dependency bloat and eliminates compile-time friction.
3. **Independent Profiling & Hardware Tuning:**
   - `tessl` development requires micro-benchmarking register occupancy, cooperative destination swizzling, tile geometry tuning (`bench_gemm_sweep`, `bench_gemm_tile_tune`), and ICB replay benchmarks.
   - `sparsl` development requires crossover benchmark suites (`scan_crossover`, `spike_crossover`, `narrow_crossover`) characterizing exact density thresholds where sparse formats beat dense GEMM.
   - `ojas` focuses on end-to-end training step throughput, autograd tape overhead, optimizer step convergence, and PyTorch parity tolerances.
4. **Independent Release Cadence & Clean Dependency Boundaries:**
   - Downstream consumers take only what they need: an event-driven simulation imports `sparsl`; a Mac inference tool imports `tessl`; a training system imports `ojas` (pulling in `ojas-metal -> tessl` or `sparsl` only when requested).

### Crate layers: today and target

Today, ojas connects to its modular extensions via clean path dependencies:

```mermaid
flowchart TD
    accTitle: ojas universal framework and modular extension layers
    accDescr: Shows how ojas-core anchors training, CPU reference, portable GPU backends, and the ojas-metal adapter, while ojas-metal connects via HAL traits and kernels to the tessl Apple Silicon Metal 4 extension and ojas-core connects optionally to the sparsl sparse computing extension.
    subgraph OjasUniversal["ojas: Universal Framework"]
        GCore["ojas-core: Tensor, DType, OjasError, Budget, Backend, validators, autocast"]
        GTrain["ojas-autograd, ojas-model, ojas-train, ojas-io, ojas-data, ojas-infer, ojas-qwen35, ojas-cluster"]
        GCpu["ojas-cpu (reference, Exact)"]
        GExt["portable backends: ojas-wgpu, ojas-hip (copy probe)"]
        GAdapter["ojas-metal: Metal extension ADAPTER (maps Backend ops onto tessl)"]
        GTrain --> GCore
        GCpu --> GCore
        GExt --> GCore
        GAdapter --> GCore
    end

    subgraph TesslExtension["tessl: Apple Silicon Metal 4 Extension"]
        TRt["SharedBuf (StorageModeShared) + BufferPool under Budget"]
        TKern["kernel library: GEMM, norms, attention, AdamW, GDN, quant"]
        TInf["inference engines: Qwen3.5, EmbeddingGemma 2, BERT, KV caches, ICB decode"]
        TRt --> TKern --> TInf
    end

    subgraph SparslExtension["sparsl: Sparse Computing Extension"]
        SRpr["Sparse Representations: CSR, CSC, Structure-of-Arrays"]
        SKern["Sparse Kernels: SpMV, Affine Scan, Event Simulation"]
        SGate["Fail-Closed Gates & Property Verification"]
        SRpr --> SKern --> SGate
    end

    GAdapter -->|HAL Traits & Kernels| TRt
    GCore -.->|Sparse Matrices & Masking| SRpr
```

### Unified memory: single shared pool for CPU and GPU (shipped in M2)

On Apple Silicon, one authoritative root ledger (`ojas_core::Budget`) manages unified-memory allocations that carry both a host pointer and a GPU address, eliminating duplicate memory representations and bridging `tessl::SharedBuf` and `ojas-core::MappedBuffer` via `Payload::Mapped`.

- **Sole Authoritative Root Ledger (`ojas_core::Budget`):** All memory permits are requested from `Budget`. `BudgetTrimHandler` connects `tessl`'s buffer pool to the budget, automatically draining freelist caches under memory pressure before failing.
- **Zero-Copy Host/GPU Sharing (`Payload::Mapped`):** `tessl::SharedBuf` (`src/shared_buf.rs`) implements `ojas_core::MappedBuffer` (`ojas-core/src/hal.rs`) over pooled `StorageModeShared` Metal allocations. CPU threads and the Metal GPU read and write the exact same physical bytes with zero intermediate copies. This is the HAL surface and `Worker::upload`'s adoption path: outside tests nothing constructs a mapped `Tensor`, so no model run takes it (`docs/op-coverage.md`, zero-copy warning, rechecked 2026-11-16 with `rg from_mapped`).
- **Fence Synchronization & Mutual Exclusion:** Host access acquires RAII leases (`HostLease` for read, `HostLeaseMut` for exclusive write). Leases synchronize with GPU completion stamps (`last_use`, `last_write`) on the `Timeline`. A GPU bind against an active host lease is refused immediately (`FenceError::Busy`).
- **Fail-Closed Placement Invariants:** Host slice accessors (`host_window`, `host_data`, `host_data_mut`) fail closed with `OjasError::Placement` when called on mapped or device tensors, preventing unmetered out-of-band CPU reads. Callers must acquire a host lease explicitly or call `.to_host(budget)`.
- **Elimination of Duplicate Code:** 3,735 lines of unverified `gpu.rs` were eliminated from `ojas-metal`, routing all Metal allocation and execution through `tessl`'s allocator under `Budget`.

### What is deliberately not duplicated

- **No generic logic in an extension.** Shape and dtype validation (`ojas_core::*_dims`), autocast, `Budget` accounting, optimizer scalar formation, the `Tape`, models and the training loop live once, in ojas. An extension only maps a `Backend` op onto its device.
- **No ojas `.metal` kernel where tessl has one.** On the default f32 path, GEMM, GDN, conv1d, gated RMS norm, encoder attention, layer norm and erf GELU are single-sourced in tessl. `ojas-metal/kernels` does carry its own MSL for ops tessl lacks and for the opt-in bf16-accumulation variants of some of these (`ojas_gemm_bf16_accum`, `ojas_conv1d_silu_*`, `ojas_gated_rms_*`, `ojas_ln_fwd`, all in `ojas_backend.metal`). Where both repos carry an op, converging them is a numerics decision that respects parity gates.
- **No second Mac inference engine in ojas.** New Mac inference engines belong in tessl. `ojas-qwen35` keeps only the host-neutral Qwen3.5 config, tensor names, optimizer groups and state format (it has no step; training goes through `ojas_model::qwen35::TapeStepProvider`), and `ojas-infer` stays sampling and eval (`CpuGpt` on the CPU, `DeviceDecoder` on any `Backend`).
- **No sparse primitives duplicated in ojas.** Sparse representations (CSR/CSC), deterministic SpMV, and affine scans live strictly in `sparsl`.
- **No tessl or sparsl copy of ojas types.** Neither tessl nor sparsl grows its own `Budget`, typed error, or `Tape`. Conversely ojas does not grow Metal runtime code.

What stays separate on purpose: the CPU reference for every op, the wgpu backend and the `ojas-hip` copy probe (HIP is not a `Backend`), tessl's inference engines, and sparsl's event-driven sparse kernels. On Metal, `Numerics::Exact` is opt-in and covers linear products and the grouped conv2d GEMM: `ojas-metal` calls tessl `gemm_fixed_order_{nn,nt,tn}` (one thread per output, ascending `k`, contraction off), so those products match the CPU fold bit for bit. Metal's fixed-order GEMMs flush every subnormal value to zero (operands, products, partial sums and results), so bit-identity with CPU Exact holds only when no operand, product, partial sum or result is subnormal; this is a property of the Apple GPU path (hardware or driver), not a build setting (tessl card ft-02eec315). The default stays `Numerics::Fast` (TensorOps, its own reduction order). The bf16-accumulation flag does not redirect the Exact path. Depthwise conv, attention, and the other reductions stay on their existing kernels.

---

## 1. System Philosophy: A Modern DL Engine

ojas is architected from first principles to overcome fundamental design flaws common in legacy machine learning frameworks:

```mermaid
flowchart TD
    accTitle: The five architectural pillars of ojas
    accDescr: Lists the five foundational principles of ojas, namely deterministic bit-identicality, zero silent fallbacks, strict memory budgets, an in-process multi-language runtime, and zero-copy tensor views.
    subgraph CorePillars["The Five Pillars of ojas"]
        P1["1. Deterministic Bit-Identicality\n(Reproducible scientific results without hidden seed drift)"]
        P2["2. Zero Silent Fallbacks\n(Hardware unavailability fails loud and early; no secret CPU throttling)"]
        P3["3. Strict Memory Budgets\n(try_reserve refuses. vec!, format!, and thread::spawn can still abort)"]
        P4["4. In-Process Multi-Language Runtime\n(Native Rust core exposed seamlessly to Go and C without IPC overhead)"]
        P5["5. Zero-Copy Tensor Views\n(Slices preserve explicit byte offsets across multi-backend kernels)"]
    end
```

> [!IMPORTANT]
> **Radical Determinism:** Deep learning research requires exact reproducibility. ojas enforces bit-identical outputs across single-threaded CPU runs and across SIMD backends in the Exact tier, avoiding nondeterministic thread reduction tree races. (On Metal, the fixed-order GEMMs flush every subnormal value to zero, so bit-identity with CPU Exact holds only when no operand, product, partial sum or result is subnormal; tessl card ft-02eec315.)
> 
> **Zero Silent Fallback Guarantee:** When an accelerator backend is selected (Metal, wgpu, HIP), driver initialization failures produce immediate, explicit errors—**never silently falling back to host CPU execution**.

---

## 2. Framework Decomposition

ojas separates concerns into decoupled layers with unidirectional dependencies:

```mermaid
flowchart TD
    accTitle: Five-layer ojas framework decomposition
    accDescr: Depicts five stacked layers from top to bottom, flowing from Go, Rust, and C client applications through the gusset and ojas-capi FFI bridge, high-level model, autograd, training, and inference crates, hardware compute backends, and down to core tensor, device, IO, data, and oracle substrates.
    subgraph Layer5["5. Language Bindings & Client Applications"]
        GoPkg["Go API (github.com/bharathvbcr/ojas/go)"]
        RustApps["Rust Client Applications"]
        ForeignHost["C / C++ Embeddings"]
    end

    subgraph Layer4["4. In-Process Runtime & FFI Bridge"]
        Gusset["ojas-gusset-engine (Worker Pool & Ticket Management)"]
        CAPI["ojas-capi (C-ABI Engine, Session Store, Panic Boundaries)"]
    end

    subgraph Layer3["3. Models, Autograd & High-Level Primitives"]
        Infer["ojas-infer (KV Cache, Greedy and Sampled Decode, Logit Guard; CpuGpt on the CPU, DeviceDecoder on any Backend)"]
        Model["ojas-model (nanolab GPT written once: spec, init, Graph block, Eval, Trainer, checkpoint dir)"]
        Qwen35["ojas-qwen35 (Qwen3.5 config, tensor names, optimizer groups, state format; all platforms, tessl cross-check on macOS; no step: TapeStepProvider in ojas-model)"]
        Autograd["ojas-autograd (Reverse-Mode Tape; uploads on GPU)"]
        Train["ojas-train (Training loop, schedules, recipes; re-exports the StepProvider contract from ojas-core)"]
        Cluster["ojas-cluster (e-means and Lloyd's k-means; CPU SIMD, Metal via tessl on macOS)"]
    end

    subgraph Layer2["2. Hardware Compute Acceleration Backends"]
        CPU["ojas-cpu (CpuBackend: Exact packed GEMM, or Fast with Accelerate)"]
        SIMD["ojas-simd (NEON GEMM, AVX2, Accelerate cblas_sgemm, vDSP / vForce)"]
        Metal["ojas-metal (MetalBackend via tessl & MSL, device-resident)"]
        WGPU["ojas-wgpu (WgpuBackend, device-resident WGSL)"]
        Kernels["ojas-kernels (Shared WGSL sources, workgroup geometry)"]
        HIP["ojas-hip (copy probe, feature hip; not a Backend)"]
    end

    subgraph Layer1["1. Core Substrates & Data Ingestion"]
        Core["ojas-core (Tensor host & device, Layout, Budget, DType, Numerics, OjasError)"]
        Device["ojas-device (Device kinds, host probe, ResourcePolicy; no router)"]
        IO["ojas-io (Safetensors Reader/Writer, Checkpoint v1 Binary Codec)<br/>canonical for tessl too — see io-ownership.md"]
        Data["ojas-data (Dataset Binary Streaming, Deterministic Counter RNG)"]
        Oracle["ojas-oracle (IEEE-754 f64 Analytical Reference Data)"]
    end

    Layer5 --> Layer4
    Layer4 --> Layer3
    Layer3 --> Layer2
    Layer2 --> Layer1
    Layer3 --> Layer1
```

Inside layer 3, `ojas-model` sits on `ojas-autograd`, `ojas-io` and `ojas-data`, and `ojas-infer` sits on `ojas-model`. `ojas-capi` depends on the model, inference, io, data, cpu, wgpu, metal and device crates. `ojas-qwen35` depends on `ojas-core`, `ojas-io`, and `ojas-model` across all platforms (plus `tessl` on macOS for config cross-checks), so all of its modules compile on every platform (`ojas-qwen35/src/lib.rs:25-26`).

`ojas-io` is the canonical safetensors, JSON, and NPY reader/writer for both repositories: tessl retired its duplicate `safetensors`, `json`, `npy`, and `plain` modules (-1,645 LOC), re-exports `ojas_io::{npy, safetensors}` directly in `tessl/src/lib.rs`, and parses model configs via `ojas_io::json`, while `ojas-qwen35` opens checkpoints through `ojas-io` directly. The ownership split and deduplication record are in [`io-ownership.md`](io-ownership.md). The design is in [`framework-design.md`](framework-design.md).

---

## 3. General-Purpose Tensor Engine & Memory Model

### 3.1 Tensor View Model
A `Tensor` in `ojas-core` is an immutable or mutably borrowable view into typed host storage (`HostData`: `Vec<f32>` for `F32`, `Vec<u32>` for `U32`, `Vec<u16>` for `Bf16`/`F16`) or an accelerator backend's device buffer (`Arc<dyn DeviceBuffer>`). `Tensor::from_device` wraps a device buffer; `to_host` copies it back and is counted per budget tree by `Budget::device_readbacks`; `device_buffer_mut` requires sole ownership. Host accessors such as `to_f32_vec`, `f32_slice`, and `f32_slice_mut` refuse a device tensor rather than reading it back implicitly across the PCIe/memory bus.

$$\text{Element Index}(\mathbf{i}) = \text{byte\_offset} + \sum_{k=0}^{\text{rank}-1} i_k \cdot \text{strides}[k] \cdot \text{dtype.size\_bytes}()$$

```mermaid
flowchart LR
    accTitle: Zero-copy tensor view model over physical memory
    accDescr: Illustrates a physical buffer divided into leading offset padding, an active tensor slice, and trailing capacity, with two tensor views referencing overlapping active regions via different byte offsets and shapes without copying.
    subgraph PhysicalBuffer["Underlying Physical Memory (typed host Vec, or a device buffer)"]
        Prefix["Leading Offset Padding\n[0 .. byte_offset)"]
        Active["Active Tensor Slice\n[byte_offset .. byte_offset + active_bytes)"]
        Suffix["Trailing Capacity\n[byte_offset + active_bytes .. capacity)"]
    end

    subgraph View1["Tensor View A [B, T, D]"]
        OffA["byte_offset = 0"]
        ShapeA["shape = [1, 16, 64]"]
    end

    subgraph ViewB["Tensor View B (Slices View A)"]
        OffB["byte_offset = 2048"]
        ShapeB["shape = [1, 8, 64]"]
    end

    View1 --> Active
    ViewB --> Active
```

> [!NOTE]
> `Tensor::narrow(dim, start, len)` creates a new zero-copy view by calculating the new `byte_offset` and updating dimensions. It never copies underlying buffer elements or causes memory fragmentation.

---

### 3.2 Memory Budgeting State Machine
All tensor allocations in `ojas` must request permits from a `Budget`. Memory cannot be silently resized, overcommitted, or swapped:

```mermaid
stateDiagram-v2
    accTitle: Memory budget reservation state machine
    accDescr: Shows budget lifecycle transitions from Initialized to Active when try_reserve fits within remaining capacity, back to Initialized when a Reservation drops, and to Rejected returning CapacityExceeded when a request exceeds remaining bytes.
    [*] --> Initialized: Budget#58;#58;new(max_bytes)
    
    Initialized --> Active: try_reserve(req) [req <= remaining]
    Active --> Active: try_reserve(req) [req <= remaining]
    Active --> Initialized: drop(Reservation) [frees bytes]
    
    Initialized --> Rejected: try_reserve(req) [req > remaining]
    Active --> Rejected: try_reserve(req) [req > remaining]
    
    Rejected --> [*]: Returns Err(OjasError#58;#58;CapacityExceeded)
```

> [!IMPORTANT]
> If an allocation exceeds remaining budget limits, `try_reserve()` returns `Err(OjasError::CapacityExceeded)` immediately. The engine **refuses to silently swap to disk or resize limits**. `check_room(bytes)` allows checking capacity ahead of multi-step execution without reserving, and `peak_bytes()` / `reset_peak()` enable exact phase-by-phase peak memory measurement. Device readbacks are strictly scoped and audited per budget tree via `Budget::device_readbacks()`. On Apple Silicon Metal, `MetalBackend::set_mem_cap` and `mem_cap` allow enforcing hard device memory ceilings. Infallible system allocators (`vec!`, `format!`, `thread::spawn`) operate outside this software budget and can still abort if physical host memory is exhausted.

---

### 3.3 Unified Hardware Abstraction Layer (HAL) & Zero-Copy UMA

The vendor-neutral HAL (`ojas_core::hal`) provides the traits through which backends share memory with host CPU code without copying:
* **`MappedBuffer`:** trait extending `DeviceBuffer` representing host-visible GPU memory allocations (e.g. `StorageModeShared` on Apple Silicon). Exposes `host_ptr()`, `gpu_address()`, and safe lease-acquisition methods (`host_read()`, `host_write()`).
* **`HostLease` & `HostLeaseMut`:** RAII shared read and exclusive write borrows over a mapped buffer. Synchronizes with GPU execution timeline stamps (`last_use`, `last_write`), ensuring mutual exclusion between GPU kernels and CPU memory slices.
* **`Timeline`:** Monotonic device completion counter tracking submitted and finished sequence numbers, with poison state handling.
* **`AllocError`:** Strongly typed device allocation error enum (`OverBudget`, `Exhausted`, `TooLarge`, `InvalidAlignment`, `DeviceLost`) with one `From<AllocError> for OjasError` (`ojas-core/src/hal.rs:152`): the first three become `CapacityExceeded`, `InvalidAlignment` becomes `Shape`, and `DeviceLost` becomes `OjasError::DeviceLost`.
* **`Payload::Mapped`:** Tensor storage variant that encapsulates `Arc<dyn MappedBuffer>`, bridging `tessl::SharedBuf` into the ojas tensor engine. On `MetalBackend::upload`, `Worker::upload` downcasts `SharedBuf` and calls `SharedBuf::to_gpu_buffer()` to adopt the unified memory buffer directly into the device buffer table with zero byte copies (`mem_after == mem_before`). Direct host accessors fail closed with `OjasError::Placement`.

---

## 4. Dynamic Reverse-Mode Autograd Tape

`ojas-autograd` implements a dynamic tape-based automatic differentiation engine. On a CPU backend the tensors stay as given and the cross-entropy seed is scaled on the host. On any other backend, `leaf` and the saved inputs are uploaded, reshape is a zero-copy `Tensor::view`, and the backward seed is uploaded. A non-root cross-entropy gradient is scaled with two rank-1 linears and a multiply, all on that backend.

The tape records transformer, vision/encoder, and embedding operational adjoints:
- **Core Ops:** `Tape::linear`, `Tape::rms_norm`, `Tape::silu`, `Tape::attention`, `Tape::cross_entropy`.
- **Gemma Embedding Ops:** `Tape::gelu_tanh` (exact analytical sigmoid backward in `f64`).
- **Vision & Encoder Backwards:** `Tape::layer_norm`, `Tape::channel_layer_norm` (2D LayerNorm over channels), `Tape::gelu_erf` (`gelu_erf_backward_exact`), `Tape::relu`, `Tape::linear_bias` (simultaneous $dX, dW, db$; frozen weights with `!needs_grad` bypass $dW$ GEMM computation entirely), `Tape::broadcast_add`, `Tape::broadcast_mul`, `Tape::scale`, `Tape::softmax`, `Tape::group_norm`, `Tape::bilinear`, `Tape::rope_interleaved`, `Tape::concat`, `Tape::slice`.
- **Spatial Backwards:** `Tape::conv2d`, `Tape::conv_transpose2d`, `Tape::max_pool2d` (window inverse gather).
- **Hardware Device Testing:** On macOS Metal, `tests/metal_tape.rs` runs real GPU device-resident seeded backward adjoint sweeps with zero unbudgeted readbacks.

```mermaid
flowchart TD
    accTitle: Dynamic reverse-mode autograd tape forward and backward passes
    accDescr: Compares forward graph construction from input and weight variables through linear, activation, and loss nodes against the reverse adjoint sweep starting from a unit loss seed and accumulating gradients for weights and inputs.
    subgraph GraphBuilding["Dynamic Graph Construction (Forward Pass)"]
        X["Input Var x"] --> L1["Linear Node"]
        W1["Weight Var W1"] --> L1
        L1 --> A1["Activation Node (SiLU / GELU / ReLU)"]
        A1 --> L2["Linear Node"]
        W2["Weight Var W2"] --> L2
        L2 --> LossNode["Loss Node (Cross-Entropy / MSE)"]
    end

    subgraph BackwardSweep["Reverse Adjoint Sweep (Backward Pass)"]
        Seed["Seed: dLoss = 1.0"] --> AdjLoss["Adjoint: Cross-Entropy Backward"]
        AdjLoss --> AdjL2["Adjoint: Linear Backward"]
        AdjL2 --> GradW2["Accumulate dW2"]
        AdjL2 --> AdjA1["Adjoint: Activation Backward"]
        AdjA1 --> AdjL1["Adjoint: Linear Backward"]
        AdjL1 --> GradW1["Accumulate dW1"]
        AdjL1 --> GradX["Accumulate dx"]
    end

    GraphBuilding ==> BackwardSweep
```

### 4.1 Numerical Verification Oracle (`central_diff`)
Every gradient calculation is mathematically tested against an offline `f64` numerical oracle using central finite differences:

$$\frac{\partial f}{\partial x_i} \approx \frac{f(\mathbf{x} + h \mathbf{e}_i) - f(\mathbf{x} - h \mathbf{e}_i)}{2h}$$

Where $h = 10^{-5}$ in double precision (`f64`). Analytical gradients must match within specified absolute and relative tolerances (`atol`, `rtol`), otherwise tests fail fast with detailed coordinate diagnostics.

---

## 5. In-Process Multi-Language Bridge (`gusset` + `ojas-capi`)

Rather than relying on Python runtimes with global interpreter locks (GIL), `ojas` supports seamless in-process foreign language integration (e.g. Go, C):

```mermaid
sequenceDiagram
    accTitle: In-process Go and C FFI call sequence through gusset and ojas-capi
    accDescr: Traces a TrainStep call from the host application through the CGO wrapper, gusset worker pool, and ojas-capi dispatcher to the session backend, returning a serialized StepResult on success or catching a Rust panic and poisoning the handle on failure.
    autonumber
    participant App as Host Application (Go / C)
    participant CGO as CGO Wrapper (go/ffi.go)
    participant Gusset as Worker Pool (libgusset.a)
    participant CAPI as Dispatcher (ojas-capi)
    participant Engine as Session Backend (CpuBackend / MetalBackend / WgpuBackend)

    App->>CGO: ojas.TrainStep(ctx, id)
    CGO->>Gusset: Submit job to worker thread
    Gusset->>CAPI: dispatch(OP_TRAIN_STEP)
    
    Note over CAPI: catch_unwind catches a panic, not an abort
    alt Successful Execution
        CAPI->>Engine: Trainer step: forward, fused CE, backward, Muon + AdamW
        Engine-->>CAPI: StepResult{Loss, GradNorm, MatrixLR, AdamLR, Step, Tokens}
        CAPI-->>Gusset: Serialized f32 Result Buffer
        Gusset-->>CGO: Return Buffer
        CGO-->>App: StepResult, nil
    else Rust Panic Triggered
        Gusset->>Gusset: catch_unwind on the worker, poison the handle
        Gusset-->>CGO: gusset.ErrPanic
        CGO-->>App: error (later calls: gusset.ErrPoisoned until Close)
    end
```

The Go surface is `LoadModel` or `NewModel` (`DeviceCPU`, `DeviceCPUParallel`, `DeviceCPUAuto`, `DeviceMetal`, `DeviceWgpu`), `OpenTrainer`, `TrainStep`, `SaveCheckpoint` and `Resume`, `LoadTokenizer`, `Tokenize`, `Detokenize`, `DetokenizeLossy`, `TokenID`, `GenerateIDs`, `SystemProfile`, `SetMemoryCeiling`, `Free` and `Close`. The opcodes are in `ojas-capi/src/engine.rs`; the old stub step opcode (2) is retired. Every model's byte budget is a child of one process-wide ceiling (default 1 GiB, or machine hard limit `hard_memory_limit` if smaller), which `SetMemoryCeiling` raises up to physical/cgroup limits and which cannot change while a model is open. Failures cross the boundary as typed kinds (`ErrCapacity`, `ErrNonFinite`, `ErrDeviceLost`, `ErrBusy`, `ErrPoisoned`, `ErrPressure`), listed in [`go/README.md`](../go/README.md).

> [!CAUTION]
> A panic on a gusset worker is caught by `catch_unwind` and poisons the entire gusset handle: subsequent calls return `gusset.ErrPoisoned` until the handle is closed. If the panic occurred while holding the session table lock, the next lock acquisition **drops every session in the table** (`ojas-capi/src/session.rs`) to prevent corruption. Note that `catch_unwind` cannot intercept OS process aborts or stack overflows.

---

## 6. Flagship Reference Architecture: nanolab Default GPT

To validate full-stack training, `ojas` targets the 124M nanolab default GPT (12 layers, width 768, 12 heads of 64, SwiGLU 2048, vocabulary 50304, tied embedding) as its v1 vertical slice. `ojas-model` writes the model once. The `Graph` trait has one method per op, and two executors implement it: `ojas_autograd::Tape` records for training and `Eval` runs eagerly for decoding, so training and decoding share one block. Parameter names are nanolab `state_dict` keys, init is order-independent (one counter RNG per name), and `Trainer` saves and resumes a checkpoint directory. CI exercises `ModelSpec::tiny` and a 40 KB fixture; no full 124M run is recorded in [`status.md`](status.md). The block:

```mermaid
flowchart TD
    accTitle: nanolab default GPT transformer block data flow
    accDescr: Follows an input tensor through pre-RMSNorm, QKV projections, QK-norm, half-split RoPE, value residual blending, causal scaled dot-product attention multiplied by a per-head sigmoid gate, output projection, first residual add, post-RMSNorm, SwiGLU MLP, and second residual add.
    subgraph TransformerBlock["Transformer Block with Gated Attention & Value Residual"]
        In["Input x [B, T, D]"] --> PreNorm["RMSNorm (eps=1e-6)"]
        
        PreNorm --> QKV["Q, K, V Projections"]
        QKV --> QKN["RMS QK-Norm (Q and K)"]
        QKN --> RoPE["Half-Split RoPE (Q and K)"]
        RoPE --> SDPA["Causal Scaled Dot-Product Attention (scale=1/8)"]
        QKV --> VR["Value Residual Blend on V: (1 - s) v + s v0, s = sigmoid(vr_lambda)"]
        VR --> SDPA
        
        PreNorm --> Gate["Linear Gate + Bias: sigmoid(x W_g + b_g)"]
        SDPA --> GatedAttn["Per-Head Gated Attn = SDPA * Gate"]
        Gate --> GatedAttn
        
        GatedAttn --> OutProj["Linear Output Projection"]
        OutProj --> ResAdd1["Residual Add (+)"]
        In --> ResAdd1
        
        ResAdd1 --> PostNorm["RMSNorm (eps=1e-6)"]
        PostNorm --> SwiGLU["SwiGLU MLP: (silu(x W_gate) * (x W_up)) W_down"]
        SwiGLU --> ResAdd2["Residual Add (+)"]
        ResAdd1 --> ResAdd2
    end
```

### Dual Optimizer Topology

```mermaid
flowchart TD
    accTitle: Dual optimizer parameter routing topology
    accDescr: Splits model parameters into two groups, routing hidden 2D weight matrices to the Muon NS5 optimizer with Newton-Schulz orthogonalization and routing 1D parameters, embeddings, norms, biases, and value residual lambdas to AdamW.
    subgraph ModelWeights["Model Parameters"]
        HiddenMat["Hidden 2D Weight Matrices (Rank >= 2)\n- Q, K, V Projections\n- Attention Out Projection\n- SwiGLU Gate, Up, Down Projections\n- Attention Gate Weight"]
        OneD["1D Parameters & Embeddings\n- Token / LM Head Embedding\n- RMSNorm Scale Weights\n- Attention Gate Biases\n- Value Residual Lambdas (vr_lambda)"]
    end

    subgraph Optimizers["Dual Optimizers"]
        Muon["Muon NS5 Optimizer\n- LR = 0.025, Momentum = 0.99, Nesterov = True\n- 5th-order Newton-Schulz iterate (f32 by default, bf16 with Ns5Precision::Bf16)\n- Zeropower orthogonalization"]
        AdamW["AdamW Optimizer\n- PyTorch single-tensor order (decay first)\n- eps = 1e-8 outside sqrt\n- Weight decay = 0.0 on Muon hybrid"]
    end

    HiddenMat --> Muon
    OneD --> AdamW
```

* **Matrices ($\text{rank} \ge 2$):** Optimized via **Muon NS5** (Nesterov momentum, quintic Newton-Schulz iterate in `f32` by default in ojas, or `bf16` with `Ns5Precision::Bf16`, on CPU, Metal and wgpu; nanolab baseline runs `bf16`).
* **Vectors & Embeddings ($\text{rank} < 2$):** Optimized via **AdamW** (PyTorch single-tensor order, decay first, $\varepsilon=10^{-8}$ outside square root).

---

## 7. Web Documentation, Identity & Domain Ecosystem

### 7.1 Web Application Architecture
The site ([`site/index.html`](../site/index.html)) is one page. The labs, why, benchmarks, roadmap, and guide are sections of it:
* **Guarantee labs:** a determinism lab that sums the same float32 values with split-k and with the Exact order, plus memory budget, device refusal, panic firewall, and checked shape and view labs. Each prints the error text from the source.
* **Why ojas:** the reasons, the author's account of the defects in `docs/audit.md` that led to ojas, and what it is and is not ready for.
* **Benchmarks:** the 2026-10-02 CPU plots (block forward + backward, both recorded training-step runs, and the ops where ojas is slower) beside the scorecard tables.
* **Roadmap:** the model and trainer have landed. What is left is proof at full size, speed against PyTorch, and breadth.
* **Developer docs:** quickstart (with Rust and Go snippets compiled against this tree), core concepts, feature reference, Go API reference, architecture and crates, status and limits, and contributing rules.
* **Command palette:** `⌘K` or `/` searches the labs and every section.

### 7.2 Visual Identity (ojas)
One logo: a regular icosahedron of dark red liquid glass with a glowing core, in the same material as the LiquiTask logo. [`docs/brand/ojas-logo-source.png`](brand/ojas-logo-source.png) is the only source; [`docs/brand/render.sh`](brand/render.sh) derives the transparent logo, the tile, the favicon, touch and manifest icons, and the 1200×630 social card from it. Asset list and regeneration: [`web-and-domain.md`](web-and-domain.md#2-visual-identity-one-logo).

### 7.3 Domain Wiring & Deployment Topology
* **Canonical Domain:** [`https://ojas.vbcr.dev/`](https://ojas.vbcr.dev/) via [`site/CNAME`](../site/CNAME) and [`.github/workflows/deploy-pages.yml`](../.github/workflows/deploy-pages.yml).
* **Integrated Portfolio Route:** [`https://bharath.vbcr.dev/ojas`](https://bharath.vbcr.dev/ojas) resolved via `APP_ROUTES['ojas']` and `PROJECT_SITES['ojas']` (`p41`) in the portfolio engine.
