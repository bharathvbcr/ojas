# ojas-core

`ojas-core` is the foundational crate of the **ojas** stack. It defines core tensor abstractions, error invariants, memory budgeting, data types, and checkpoint schema structures.

It depends exclusively on the Rust standard library (`#![forbid(unsafe_code)]`).

---

## Core Abstractions

```mermaid
classDiagram
    accTitle: ojas-core class diagram for Tensor, Budget, Reservation, DType, and OjasError
    accDescr: Shows fields and methods of Tensor, Budget, Reservation, DType, and OjasError, with Tensor referencing DType and returning OjasError on invalid views and Budget creating Reservation guards.
    class Tensor {
        +Arc~Storage~ storage (host Vec, DeviceBuffer or MappedBuffer)
        +usize byte_offset
        +Box~[usize]~ shape
        +Box~[usize]~ strides
        +DType dtype
        +view(shape, strides, byte_offset) Result~Tensor~
        +narrow(extra_byte_offset, shape, strides) Result~Tensor~
        +f32_slice() Result~&[f32]~
        +f32_slice_mut() Result~&mut [f32]~
        +u32_slice() Result~&[u32]~
        +to_f32_vec() Result~Vec[f32]~
        +num_elements() Result~usize~
        +from_device(buf, shape, dtype) Tensor
        +to_host(budget) Result~Tensor~
        +device() Option~BackendId~
    }

    class Budget {
        +u64 cap_bytes
        +AtomicU64 live_bytes
        +AtomicU64 peak_bytes
        +try_reserve(bytes) Result~Reservation~
        +check_room(bytes) Result~()~
        +peak_bytes() u64
        +reset_peak()
        +child(cap_bytes) Budget
        +live_bytes() Result~u64~
    }

    class Reservation {
        -usize bytes
        -Budget budget
        +drop()
    }

    class DType {
        <<enumeration>>
        F32
        Bf16
        F16
        U32
        +size() usize
    }

    class OjasError {
        <<enumeration>>
        Shape
        Dtype
        OutOfRange
        NonFinite
        UnsupportedHeadDim
        CapacityExceeded
        Poisoned
        DeviceLost
        WaitTimeout
        Backend
        Unsupported
        Placement
    }

    Tensor --> DType
    Budget ..> Reservation : creates
    Tensor ..> OjasError : returns on invalid view
```

---

## Zero-Copy Tensor View Model

Tensors track memory via an explicit `byte_offset` into an underlying shared `Storage` (a typed host `Vec`, a backend's device buffer handle, or a mapped buffer). Slicing with `view()` or `narrow()` creates a new view without copying bytes:

```mermaid
flowchart TD
    accTitle: Zero-copy tensor slicing over shared Arc storage
    accDescr: Illustrates two tensor views sharing one underlying physical allocation by indexing into the active region with different byte offsets and shapes.
    subgraph Storage["Physical Allocation (Arc<Storage>)"]
        Padding["Leading Offset [0 .. byte_offset)"]
        Active["Active Tensor Elements [byte_offset .. byte_offset + active_bytes)"]
        Remaining["Unused Capacity"]
    end

    subgraph ViewA["Tensor View A [Batch=2, Seq=16, Dim=64]"]
        OffsetA["byte_offset = 0"]
        ShapeA["shape = [2, 16, 64]"]
    end

    subgraph ViewB["Tensor View B: slice of dim 1, rows 4..12"]
        OffsetB["byte_offset = 4 * 64 * 4 = 1024 bytes"]
        ShapeB["shape = [2, 8, 64]"]
    end

    ViewA --> Active
    ViewB --> Active
```

> [!NOTE]
> Every offset calculation accounts strictly for `dtype.size()`. View bounds are checked before pointer arithmetic to guarantee safe memory access.

---

## Memory Budgeting & Capacity Control

All tensor allocations in `ojas` must secure permits from an explicit `Budget`. Memory is never silently overcommitted or clamped:

```mermaid
stateDiagram-v2
    accTitle: Budget reservation and capacity refusal state machine
    accDescr: Shows transitions from Initialized to Active upon successful try_reserve calls, back to Initialized when a Reservation drops, and to Rejected returning CapacityExceeded when a request exceeds remaining capacity.
    [*] --> Initialized: Budget#58;#58;new(max_bytes)
    
    Initialized --> Active: try_reserve(req) [req <= remaining]
    Active --> Active: try_reserve(req) [req <= remaining]
    Active --> Initialized: drop(Reservation) [releases bytes]
    
    Initialized --> Rejected: try_reserve(req) [req > remaining]
    Active --> Rejected: try_reserve(req) [req > remaining]
    
    Rejected --> [*]: Returns Err(OjasError#58;#58;CapacityExceeded)
```

> [!IMPORTANT]
> When an allocation request exceeds remaining budget capacity, `try_reserve()` returns `Err(OjasError::CapacityExceeded)` immediately. The engine **refuses to silently swap, clamp shapes, or resize limits**.
> 
> * **Preflight Room Check:** `check_room(bytes)` verifies whether `bytes` more would fit without reserving or charging anything. High-level callers use this to fail fast before initiating multi-step operations.
> * **Peak High-Water Mark:** `peak_bytes()` tracks the highest live allocation recorded since budget creation or the last reset. `reset_peak()` restarts tracking at the current live bytes, allowing callers (like `Trainer::step`) to measure exact memory usage per phase.
> * **Hierarchical Child Budgets:** `child(cap_bytes)` creates scoped sub-budgets that charge parent budgets hierarchically, guaranteeing multi-session bounds within a single global ceiling.
> 
> *Note on infallible allocations:* Standard Rust allocations like `vec!`, `format!`, and OS thread spawning (`thread::spawn`) operate outside the software budget and can still abort if the host operating system exhausts physical memory.

---

## Compute Backend Contract (`Backend`)

The `Backend` trait defines the uniform operator interface implemented by compute engines (`CpuBackend`, `MetalBackend`, `WgpuBackend`). `Backend` is an aggregate trait with a blanket impl, `pub trait Backend: BackendFloat + BackendInt + BackendModule {}` (`ojas-core/src/backend.rs:2935`); `BackendFloat` builds on `BackendModule`, and `BackendInt` and `BackendModule` on `BackendCore`:
* Forward and backward linear transformations, activations (GELU erf, GELU tanh, SiLU, ReLU, Sigmoid), and causal multi-head attention.
* **GELU Tanh (`gelu_tanh`):** Exact tanh-approximate Gaussian Error Linear Unit forward and backward evaluated via an analytical sigmoid formulation in `f64` (`ojas_core::gelu_tanh_exact`, `gelu_tanh_backward_exact`), avoiding catastrophic negative-tail floating-point cancellation.
* **General attention:** `attention_forward`, `attention_forward_saving`, and `attention_backward` with `AttentionOpts { causal, window, bias, key_lens }` for bidirectional attention, cross-attention ($T_q \ne T_k$), broadcastable additive score bias $[B, H, T_q, T_k]$, and key-length masks.
* **Gemma embedding operations:** `seq_mean_forward` (ragged sequence mean pooling over variable-length inputs without padding waste), `l2_normalize_forward` (L2 vector normalization with epsilon stabilization and Matryoshka dimension prefix slicing), and `rms_qkv_norm_forward` (weightless per-head Q/K/V RMSNorm).
* **Spatial operations (`ojas_core::spatial`):** forward and backward for `conv2d` and `conv_transpose2d`, `max_pool2d_forward`/`_backward`, `interpolate_bilinear_forward`/`_backward`, `rope_interleaved_forward`/`_backward`, and window partition/merge (supporting zero-padding for non-divisible dimensions) and pixel shuffle/unshuffle helpers.
* **Vision and encoder operations:** forward and backward `layer_norm_forward`/`_backward`, `channel_layer_norm_forward`/`_backward`, `group_norm_forward`/`_backward`, `gelu_erf_forward`/`_backward`, `relu_forward`/`_backward`, `linear_bias_forward`/`_backward`, `broadcast_add_forward`/`_backward`, `broadcast_mul_forward`/`_backward`, `scale_forward`, `softmax_forward`/`_backward`, `concat`, `slice`/`slice_backward`, and `fill`.
* **Numerics & Exponentials (`ojas_core::exp_exact`):** Bit-exact ascending exponential reductions and `log1p_exact` providing stable loss evaluation for softmax collapse / target-excluded cross-entropy forms.
* **Pure shape contract (`ojas_core::shapes`):** Pure `*_dims` validators for every backend operation (forward and backward), evaluated before budget allocation or kernel dispatch to guarantee uniform error classification across backends.
* Fused head cross-entropy computation (`linear_cross_entropy_mean`) and key-value cache operations.
* In-place optimizer steps: `adamw_step` and `muon_ns5_step`.
* **Step-provider contract (`ojas_core::step`):** `StepProvider`, `SequenceJob`, `RowTargets`, `BankMode` and `StepError` (`ojas-core/src/step.rs`) define what a model offers a training loop that is not its own. `ojas_train::lappi::step` re-exports them; `ojas-model`'s `TapeStepProvider` is the Tape implementation.
* **Optimizer Scratch Sizing:** `optimizer_scratch_bytes(kind, rows, cols)` reports the exact or bounding scratch memory needed for an optimizer step. This permits training routines to preflight memory before taking steps, preventing out-of-memory errors from poisoning parameter states.

---

## Unified Hardware Abstraction Layer (HAL) & Zero-Copy UMA

`ojas-core` provides a vendor-neutral Hardware Abstraction Layer (`ojas_core::hal`) defining traits for unified memory architectures (Apple Silicon UMA):

```mermaid
flowchart TD
    accTitle: Unified HAL and zero-copy UMA tensor access invariants
    accDescr: Connects the root Budget ledger and trim handler to Payload Mapped tensors backed by MappedBuffer and Timeline synchronization, allowing safe host read and write leases while failing closed on direct host_data access.
    subgraph RootBudget["Authoritative Root Ledger (ojas_core::Budget)"]
        Ledger["live_bytes / peak_bytes / cap_bytes"]
        Trim["BudgetTrimHandler (freelist cache trimming)"]
    end

    subgraph UMATensor["Zero-Copy UMA Tensor (Payload::Mapped)"]
        Mapped["MappedBuffer Trait"]
        TimelineSync["Timeline (Monotonic Completion Counter)"]
    end

    subgraph Accessors["Safe Access Invariants"]
        ReadLease["MappedBuffer::host_read() -> HostLease"]
        WriteLease["MappedBuffer::host_write() -> HostLeaseMut"]
        CPUReject["Direct host accessors (host_data) FAIL CLOSED\nReturns Err(OjasError::Placement)"]
    end

    RootBudget --> Mapped
    Trim -.->|Pressure Callback| Mapped
    Mapped --> TimelineSync
    TimelineSync --> ReadLease
    TimelineSync --> WriteLease
    Mapped --> CPUReject
```

### Core HAL Traits (`ojas_core::hal`)
1. **`MappedBuffer`:** Extends `DeviceBuffer` for host-visible GPU memory (e.g. `StorageModeShared` on Apple Silicon). Exposes `host_ptr()`, `gpu_address()`, and safe fence-guarded lease accessors (`host_read()`, `host_write()`).
2. **`HostLease` & `HostLeaseMut`:** RAII shared (read) and exclusive (write) leases. A lease waits on the underlying `Timeline` until in-flight GPU dispatches finish before yielding raw slices (`as_bytes()`, `as_f32()`; `as_bytes_mut()`, `as_f32_mut()` on `HostLeaseMut`, `ojas-core/src/hal.rs:359-397`). GPU bindings against a live host lease are refused immediately (`FenceError::Busy`).
3. **`Timeline`:** Monotonic device completion sequence counter. Tracks submitted and completed stamps; detects command buffer timeouts and marks the device poisoned (`FenceError::Poisoned`).
4. **`AllocError`:** Strongly typed device allocation failures (`OverBudget`, `Exhausted`, `TooLarge`, `InvalidAlignment`, `DeviceLost`). Maps directly to `OjasError::CapacityExceeded` without string parsing.

### Zero-Copy UMA Integration (`Payload::Mapped`)
* `Tensor::from_mapped(buffer, shape, dtype)` constructs zero-copy tensors whose underlying buffer implements `MappedBuffer` (e.g. `tessl::SharedBuf`).
* **Fail-Closed Placement Invariants:** Calling the host accessors (`f32_slice`, `f32_slice_mut`, `u32_slice`, `to_f32_vec`, ...) on device or mapped tensors is an explicit programming defect that fails closed with `OjasError::Placement` (the private `host_window`, `host_data`, `host_data_mut` helpers at `tensor.rs:878,914,937`). Callers must either acquire an explicit lease via `.host_view()` (`tensor.rs:1322`) or call `.to_host(budget)` to obtain a host-fenced copy.
* **`BudgetTrimHandler`:** Registered via `Budget::set_trim_handler()`. When memory requests encounter budget pressure, the budget invokes this callback to trim cached freelist slabs across `tessl` and `ojas-metal` before failing.

---

## Device Tensors & Readback Tracking

`Tensor::from_device` encapsulates device-resident memory handles managed by GPU backends (`MetalBackend`, `WgpuBackend`).

```mermaid
flowchart LR
    accTitle: Device tensor upload, download, and readback audit flow
    accDescr: Traces explicit tensor upload from host memory to a device buffer and explicit to_host download back to host memory, which increments the Budget device_readbacks audit counter.
    HostMem["Host Tensor (HostData)"] -->|"Backend::upload()"| DeviceMem["Device Tensor (DeviceBuffer)"]
    DeviceMem -->|"Tensor::to_host()"| HostCopy["Host Tensor Copy (HostData)"]
    DeviceMem -.->|"Budget::device_readbacks counter increments"| Counter["Readback Audit Counter"]
    HostCopy --> Counter
```

> [!CAUTION]
> Host accessors such as `.f32_slice()`, `.f32_slice_mut()`, or `.to_f32_vec()` **refuse device tensors** rather than triggering an implicit, unmetered readback across PCIe / unified memory buses. Callers must explicitly call `.to_host(budget)`, which increments the counted readback metric.

---

## Immutable Numerical Invariants

1. **Epsilon Regularization Constants:**
   * `RMS_NORM_EPS = 1e-6`: Denominator variance offset in normalization.
   * `ADAMW_EPS = 1e-8`: Second moment offset added **outside** the square root.
   * `CLIP_GRAD_NORM_EPS = 1e-6`: Denominator safety offset for global gradient norm clipping.
   *(These constants represent distinct physical dimensions and are never interchanged).*

2. **Step Counter Arithmetic:**
   `next_step(current)` increments training step counters using `checked_add`, returning `OjasError::OutOfRange` at `u64::MAX` rather than silently wrapping to zero.

3. **No Silent Clamping:**
   Dimensions exceeding kernel capabilities (e.g. $d_{\text{head}} >$ `METAL_MAX_HEAD_DIM` = 512 for Metal's causal forward via `refuse_unsupported_metal_head_dim`, $>$ `METAL_MAX_GENERAL_HEAD_DIM` = 256 for the backward, cached and general attention kernels ojas builds for Metal via `refuse_unsupported_metal_general_head_dim`, and $>$ `ATTENTION_MAX_HEAD_DIM` = 256 on wgpu) yield `OjasError::UnsupportedHeadDim` loud and early.

4. **Cached Finiteness:**
   `Tensor::all_finite_cached(scan)` runs a backend's NaN/infinity scan at most once per storage. A finite result for the whole allocation answers for every view of it until the storage is next written, and every mutable host access resets it. A smaller window is scanned and records nothing. The scan is trusted, so it must check every element with `f32_all_finite`; debug builds re-check a `true` for the whole allocation and panic if it was wrong.
