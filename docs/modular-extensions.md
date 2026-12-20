# Modular Compute Extensions Architecture

This document specifies the architecture, integration contracts, and design rationale behind **ojas** and its dedicated modular extensions: **tessl** (Apple Silicon Metal 4 acceleration and Mac inference) and **sparsl** (deterministic sparse computing and scan kernels).

---

## 1. System Topology & Ecosystem Roles

Dependency direction is a strict one-way external DAG (`gusset <- ojas <- tessl`): the hardware-neutral `ojas` framework and in-process FFI bridge (`ffi/gusset`) live in `github.com/bharathvbcr/ojas`, while `tessl` (Apple Silicon Metal 4 extension and Mac inference engine, hosting `ojas-metal`, `ojas-cluster-metal`, and `ojas-qwen35-metal`), `sparsl` (optional sparse computing extension), and `ojas-cuda` (private NVIDIA CUDA backend) live in separate external repositories:

```mermaid
flowchart TD
    accTitle: System topology of ojas with standalone tessl and sparsl extensions
    accDescr: Shows the central hardware-neutral ojas workspace crates consumed one-way by standalone tessl (hosting ojas-metal, ojas-cluster-metal, and ojas-qwen35-metal), private ojas-cuda, and optional sparsl.
    subgraph UniversalCore["Central Universal Framework: ojas"]
        Core["ojas-core (Tensor, DType, Budget, OjasError, HAL Traits)"]
        Tape["ojas-autograd (Dynamic Tape, Var, f64 Gradcheck)"]
        Cpu["ojas-cpu (CpuBackend, Numerics::Exact, Packed GEMM)"]
        Models["ojas-model / ojas-train (nanolab GPT, Trainers, TapeStepProvider)"]
        PortBe["ojas-wgpu (Portable WGSL) / ojas-hip (copy probe)"]
        Core --> Tape --> Models
        Core --> Cpu
        Core --> PortBe
    end

    subgraph AppleExtension["Standalone Metal 4 Extension: github.com/bharathvbcr/tessl"]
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

    MetalAd -->|One-way dep on ojas-core / ojas-io| Core
    Core -.->|Sparse Matrices & Masking| SparseRep
```

### Role Separation Matrix

| Component | Location / Repository | Primary Role | Target Hardware | Code Duplication Rule |
| :--- | :--- | :--- | :--- | :--- |
| **`ojas`** | `github.com/bharathvbcr/ojas` (workspace root) | Central universal training framework, autograd tape, budget ledger, CPU reference | Universal (x86_64, aarch64; CPU, wgpu) | Authoritative owner of tensors, budgets, training loops, and validation contracts; zero dependencies on `tessl` |
| **`tessl`** | `github.com/bharathvbcr/tessl` (external, public) | Dedicated Apple Silicon / Metal 4 acceleration, `ojas-metal`, `ojas-cluster-metal`, `ojas-qwen35-metal`, and high-throughput Mac inference | Apple Silicon M-series (macOS 26+, Metal 4) | Single canonical source for Metal kernels (`DEP_TESSL_KERNELS`), `ojas-metal`, and Mac inference engines; consumes `ojas` one-way |
| **`gusset`** | `github.com/bharathvbcr/ojas` (`ffi/gusset`) | In-process Rust-to-Go FFI runtime contract (panic firewall, bounded concurrency, allocator accounting) | Unix (Linux, macOS) | Single umbrella staticlib (`ojas-gusset-engine` -> `libgusset.a`) per Go binary |
| **`sparsl`** | `github.com/bharathvbcr/sparsl` (external, optional) | Dedicated sparse computing, SpMV, and affine prefix scan substrate | Generic CPU (SIMD), optional Apple Silicon Metal | Canonical source for sparse matrix representations and scan algorithms; no dense tensor runtime duplication |
| **`ojas-cuda`** | private repository (external, optional) | NVIDIA CUDA backend | NVIDIA CUDA GPUs | Implements `ojas_core::Backend` from outside the workspace; nothing in `ojas` or `tessl` depends on it |

---

## 2. Strict One-Way Dependency DAG (`gusset <- ojas <- tessl`)

`ojas` stays strictly hardware-neutral and declares zero dependencies on `tessl`, `ojas-metal`, `sparsl`, or `ojas-cuda`:

### 1. Independent Release Cadences Without Cycles
- **`ojas` builds standalone:** A single `git clone` of `ojas` builds and passes all CPU, WGPU, and Go tests on Linux and macOS without Xcode Metal toolchains or a `tessl` checkout.
- **`tessl` owns all Metal runtime and inference releases:** Standalone `bharathvbcr/tessl` hosts `tessl`, `ojas-metal`, `ojas-cluster-metal`, and `ojas-qwen35-metal`, consuming `ojas-*` crates one-way and pinning its validated `ojas` commit in `tessl/OJAS_PIN`.
- **No circular path dependencies:** Because `ojas` never depends on `tessl`, linked `git worktree` checkouts and independent crates.io publishing work cleanly without circular Cargo graph cycles.

### 2. Synchronized Downstream Pins
- Downstream consumers (`ojas-cuda` and `Lappi-decision`) lock a validated `(ojas, tessl)` commit pair (`OJAS_PIN` + `TESSL_PIN` in `ojas-cuda`, `upstream.lock.json` in `Lappi-decision`), and CI verifies that the pinned `tessl` commit's `OJAS_PIN` matches the downstream `ojas` pin.
- While `ojas-core` and `ojas-io` remain unpublished on crates.io, downstream workspaces retain `[patch.crates-io]` overrides pointing at their sibling `ojas` checkout.

### 3. External Extensions Remain Decoupled
- **`sparsl` stays external:** No `ojas` manifest depends on `sparsl`; keeping it separate avoids pulling its heavy mutation and property-test suites into every dense-training build.
- **`ojas-cuda` stays private and external:** `ojas-cuda` continues to build beside this repository (`../ojas-cuda`) against `ojas-core` and sibling crates via its `OJAS_PIN` contract, with zero reverse dependencies from public `ojas` or `tessl`.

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
