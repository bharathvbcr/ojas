# Modular Compute Extensions Architecture

This document specifies the architecture, integration contracts, and design rationale behind **ojas** and its dedicated modular extensions: **tessl** (Apple Silicon Metal 4 acceleration and Mac inference) and **sparsl** (deterministic sparse computing and scan kernels).

---

## 1. System Topology & Ecosystem Roles

The public runtime (`ojas`) and vendored Rust/Go FFI bridge (`ffi/gusset`) live in `github.com/bharathvbcr/ojas`, while the Apple Silicon Metal 4 extension (`tessl`, including `ojas-metal`, `ojas-cluster-metal`, and `ojas-qwen35-metal`), `sparsl` (optional sparse computing extension), and `ojas-cuda` (private NVIDIA CUDA backend) live in separate repositories with a strict one-way dependency graph (`gusset <- ojas <- tessl`):

```mermaid
flowchart TD
    accTitle: System topology of ojas with tessl and sparsl extensions
    accDescr: Shows the central ojas workspace crates feeding one-way into the dedicated tessl Metal 4 repository (ojas-metal, ojas-cluster-metal, ojas-qwen35-metal) and connecting optionally to the sparsl sparse computing extension.
    subgraph UniversalCore["Central Universal Framework: ojas (github.com/bharathvbcr/ojas)"]
        Core["ojas-core (Tensor, DType, Budget, OjasError, HAL Traits)"]
        Tape["ojas-autograd (Dynamic Tape, Var, f64 Gradcheck)"]
        Cpu["ojas-cpu (CpuBackend, Numerics::Exact, Packed GEMM)"]
        Models["ojas-model / ojas-train (nanolab GPT, Trainers, TapeStepProvider)"]
        PortBe["ojas-wgpu (Portable WGSL) / ojas-hip (copy probe)"]
        Core --> Tape --> Models
        Core --> Cpu
        Core --> PortBe
    end

    subgraph AppleExtension["Dedicated Metal 4 Extension: tessl (github.com/bharathvbcr/tessl)"]
        MetalAd["ojas-metal / ojas-cluster-metal / ojas-qwen35-metal"]
        SharedBuf["SharedBuf (StorageModeShared UMA)"]
        Pool["BufferPool with BudgetTrimHandler"]
        MetalKern["Metal 4 Kernels (MPP TensorOps, GEMM, Norms, Attention)"]
        MacInf["Mac Inference (Qwen3.5, EmbeddingGemma 2, ICB Decode, Quant)"]
        MetalAd --> SharedBuf --> Pool --> MetalKern --> MacInf
    end

    subgraph SparseExtension["Dedicated Sparse Extension: sparsl"]
        SparseRep["Sparse Formats (CSR, CSC, Structure-of-Arrays)"]
        SparseKern["Deterministic Kernels (SpMV, Affine Scan, LIF Update)"]
        SparseGates["Fail-Closed Gates (Device Availability, SparseOp Bounds)"]
        SparseRep --> SparseKern --> SparseGates
    end

    MetalAd -->|depends one-way on| Core
    Core -.->|Sparse Matrices & Masking| SparseRep
```

### Role Separation Matrix

| Component | Location / Repository | Primary Role | Target Hardware | Code Duplication Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`ojas`** | `github.com/bharathvbcr/ojas` (workspace root) | Central universal training framework, autograd tape, budget ledger, CPU reference | Universal (x86_64, aarch64; CPU, wgpu, HIP) | Authoritative owner of tensors, budgets, training loops, and validation contracts; zero dependency on `tessl` |
| **`tessl`** | `github.com/bharathvbcr/tessl` (external, depends one-way on `ojas`) | Dedicated Apple Silicon / Metal 4 acceleration (`ojas-metal`, `ojas-cluster-metal`, `ojas-qwen35-metal`) and Mac inference | Apple Silicon M-series (macOS 26+, Metal 4; target-gated stub off macOS) | Canonical source for Metal kernels (`DEP_TESSL_KERNELS`) and Mac inference engines; no generic training loops |
| **`gusset`** | `github.com/bharathvbcr/ojas` (`ffi/gusset`) | In-process Rust-to-Go FFI runtime contract (panic firewall, bounded concurrency, allocator accounting) | Unix (Linux, macOS) | Single umbrella staticlib (`ojas-gusset-engine` -> `libgusset.a`) per Go binary |
| **`sparsl`** | `github.com/bharathvbcr/sparsl` (external, optional) | Dedicated sparse computing, SpMV, and affine prefix scan substrate | Generic CPU (SIMD), optional Apple Silicon Metal | Canonical source for sparse matrix representations and scan algorithms; no dense tensor runtime duplication |
| **`ojas-cuda`** | private repository (external, optional) | NVIDIA CUDA backend | — | Implements `ojas_core::Backend` from outside the workspace; nothing in ojas depends on it |

---

## 2. One-Way Dependency Graph & Modular Boundaries

To avoid Cargo `links = "tessl"` collisions and circular workspace dependencies, the ecosystem enforces a strict one-way dependency graph: **`gusset <- ojas <- tessl`**.

- **`ojas` never depends on `tessl`:** Every crate in `github.com/bharathvbcr/ojas` builds and tests in complete isolation without `tessl` or Apple Metal toolchains. Host-neutral types and CPU implementations (`ojas-cluster`, `ojas-qwen35`, `ojas-core`, `ojas-device`) remain in `ojas`.
- **`tessl` depends one-way on `ojas`:** `github.com/bharathvbcr/tessl` owns `tessl`, `ojas-metal`, `ojas-cluster-metal`, and `ojas-qwen35-metal`, resolving `ojas-*` crates via pinned git dependencies in standalone builds or via `[patch."https://github.com/bharathvbcr/ojas.git"]` for local sibling co-development.
- **`ffi/gusset` stays vendored in `ojas`:** `ffi/gusset` remains vendored inside `ojas` so `ojas-gusset-engine` builds self-contained.
- **External Extensions Remain Decoupled:** Neither `sparsl` nor `ojas-cuda` is depended on by any `ojas` manifest.

---

## 3. Integration Contracts & Shared Memory Architecture

### Shared Memory Pools (Zero-Copy UMA)
On Apple Silicon, unified memory allows CPU cores and GPU execution units to access the same physical DRAM. `ojas` and `tessl` share memory with zero copies through an explicit Hardware Abstraction Layer (HAL):

1. **`ojas_core::hal::MappedBuffer` Trait:**
   Implemented by `tessl::SharedBuf` (`src/shared_buf.rs`) over pooled `StorageModeShared` allocations. Exposes a raw host pointer (`*mut u8`), a 64-bit GPU device address (`gpu_address`), and a timeline reference.
2. **`Payload::Mapped` on `Tensor`:**
   `ojas_core::Tensor` wraps `Arc<dyn MappedBuffer>`. `Tensor::host_view_window()` acquires a timeline-fenced `HostLease` over the existing memory without `memcpy` or a budget charge (`ojas-core/src/tensor.rs:1362`). `to_host()` on a mapped tensor reads under the same lease but returns a host snapshot, a copy charged to the budget (`:1437`). Calling `upload()` on `MetalBackend` downcasts `tessl::SharedBuf` and invokes `SharedBuf::to_gpu_buffer()` to adopt the unified memory allocation directly into the device buffer table without copying (`mem_after == mem_before`).
3. **Timeline Completion Fences:**
   RAII leases (`HostLease`, `HostLeaseMut`) synchronize CPU reads and writes against GPU timeline stamps (`last_use`, `last_write`). Submitting a GPU command encoder against a buffer held by a host write lease returns `FenceError::Busy` immediately.
4. **Hierarchical Budget Ledger:**
   `ojas_core::Budget` serves as the sole authoritative ledger. `tessl::BufferPool` allocates within a child budget (`pool.cache`) via `OjasBudgetLedger` wired in `Worker::open`. Under memory pressure, `BudgetTrimHandler` automatically flushes freelist caches before any allocation is refused, and over-budget pool allocations return `OjasError::CapacityExceeded`.

### Sparse Substrate Interoperability
<!--cap:extensions.sparsl.interop_note-->Status: `sparsl` is currently optional and not wired into any `ojas` workspace manifest; the interop points below describe the planned extension boundary rather than an in-tree dependency.<!--/cap-->

`sparsl` is designed to interoperate with `ojas` for structured and unstructured sparse neural network execution:
- **Sparse Recompute Masks:** `sparsl::CsrMatrix` generates boolean and integer change maps for video object tracking and attention recomputation gating (`st-gate`).
- **Gradient Pruning:** Sparse projection masks generated by `sparsl` can allow `ojas-autograd` to zero or bypass inactive parameter gradient updates without dense matrix instantiation.
- **Fail-Closed Availability:** `sparsl` backends fail closed with `BackendUnavailable` if requested hardware is absent, honoring `ojas`'s core invariant of zero silent fallback.

---

## 4. Invariants Enforced Across Extensions

1. **Zero Silent Fallback:** A GPU or accelerator backend that cannot execute an operation returns an explicit error (`OjasError::Unsupported` or `BackendUnavailable`). It never quietly executes on host CPU threads.
2. **Deterministic Bit-Identicality:** Reductions under `Numerics::Exact` run in a single-threaded-order, index-increasing accumulation order, guaranteeing identical bits across machines, thread counts, and scheduling runs.
3. **Budget Governance:** Allocations must reserve space in an explicit `Budget`. Over-budget requests fail immediately with `OjasError::CapacityExceeded`.
4. **Boundary Validation:** All tensor shapes, dtypes, and sparse column bounds are validated prior to kernel dispatch or memory reservation.
5. **No Duplicate Kernels:** Metal compute kernels are single-sourced in `tessl` via `DEP_TESSL_KERNELS`; sparse representations are single-sourced in `sparsl`; autograd tape and universal training algorithms are single-sourced in `ojas`.

---

## 5. Fusion and Placement: What the Measurements Say (2026-11)

`ojas-metal` maps each `Backend` op onto one or a few kernels, so a model runs as a sequence of dispatches whose outputs go through memory. Two workloads measured on the M5 Pro show where that costs speed and where it does not. The evidence, sources and a checklist are in tessl's [`docs/apple-silicon/fusion_and_placement.md`](https://github.com/bharathvbcr/tessl/blob/main/docs/apple-silicon/fusion_and_placement.md); the Gemma half is `gemma-metal/DECISIONS.md` D20.

- **Vision at batch 1 pays for fusion.** SpikeTrack runs SAM 3.1 on `ojas-metal`. A compiled Core ML program in place of the per-op ViT trunk cut dispatches from 6,284 to 4,007 per frame and frame time to 0.80× (fp32). Core ML runs SAM's whole segmentation head in 24.8 ms, less than `ojas-metal`'s two 3×3 convs alone (26.9 + 6.2 ms isolated), because the 3×3 route materialises an im2col matrix (~764 MB at 288²). Task ft-d62b1248 replaces it with an implicit-GEMM conv.
- **LLM decode: not where it was assumed.** Removing 90 of the ~600 dispatches per token, encode-once and ICB replay all left E4B tok/s flat. Measured alone, tessl's Q4 GEMV streams weights at 83-89% of the bandwidth ceiling and matches MLX (`gemma-metal/bench/results/gemv_fraction_of_peak_20261104/`, task ft-5b2a72ee). So a token's GEMVs are about 13 ms of about 42 ms, and the gap is between kernels. A per-dispatch profile of a real token comes before the megakernel probe ft-e6d8035e.
- **A framework boundary costs host copies.** Core ML programs that were 2–4× faster alone gained nothing inside a Metal frame, because each crossing tensor is copied through the host. One exception: SAM's necks paid in fp16 (0.89-0.92× the frame, E30) once they ran on the trunk program's own worker thread, where their input never crossed the boundary. tessl task ft-77620e66 (Core ML on `SharedBuf` memory) and ojas task ft-f6dcf4c5 (zero-copy `read_with` / `upload_with`) remove those copies.
- **Fusion belongs in `tessl`.** A fused region or megakernel is a Metal kernel, so by invariant 5 it lands in `tessl`; `ojas-metal` routes the op to it.
