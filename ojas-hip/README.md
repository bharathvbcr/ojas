# ojas-hip

`ojas-hip` provides an optional AMD ROCm/HIP GPU memory and execution probe for **ojas** via `hip-runtime-sys`.

It is feature-gated under `--features hip` and is disabled in the default workspace build.

---

## Execution Model & Compilation Gate

```mermaid
flowchart TD
    accTitle: ojas-hip compilation gate and memory copy probe lifecycle
    accDescr: Checks whether the hip feature is enabled, immediately returning DeviceError NotCompiled when disabled, or initializing HIP, allocating buffers, running an async host-device copy probe with a 30-second timeout, and freeing or leaking resources on timeout.
    Init["HipDevice::open()"] --> CheckFeature{"Is 'hip' feature flag enabled?"}
    
    CheckFeature -->|"No (Default Build)"| NotCompiled["Return Err(DeviceError::NotCompiled)\n(Strict refusal; never CPU fallback)"]
    CheckFeature -->|Yes| HipContext["Initialize hipInit() & hipGetDeviceCount()"]
    
    HipContext --> Ordinal["Check the ordinal & hipSetDevice()"]
    Ordinal --> Buffer["Allocate HIP device memory (hipMalloc)"]
    Buffer --> Copy["Memory Transfer Probe (hipMemcpyAsync HtoD / DtoH)"]
    Copy --> Wait["Poll the copy's event (30 s bound)"]
    Wait -->|Drained| Free["Deallocate HIP memory (hipFree)"]
    Wait -->|"Timed out or failed"| Leak["Leak the buffers, stream and event"]
```

---

## Architectural Role & Boundaries

> [!NOTE]
> `ojas-hip` does **not** implement the `ojas_core::Backend` trait and carries no compute kernels. It operates strictly as an isolated device and memory transfer probe for AMD ROCm hardware. A full HIP backend is planned: see [`tasks/gp-hip-backend.md`](../tasks/gp-hip-backend.md) and the HIP decision in [`docs/backends.md`](../docs/backends.md).

`HipDevice::open()` opens device 0; `HipDevice::open_ordinal(n)` opens device `n` and refuses an ordinal outside `hipGetDeviceCount` with `NoDevice`. Every copy sets the device first, because HIP keeps the current device per thread.

---

## Defensive Countermeasures & Safety Guarantees

> [!IMPORTANT]
> 1. **Zero Silent Fallback:** Invocations in builds without `--features hip` return `Err(DeviceError::NotCompiled)` immediately. **Missing ROCm drivers never silently trigger CPU execution.**
> 2. **Device Mismatch Defense:** Passing a device kind other than `Device::Hip` to `HipDevice::copy_roundtrip` immediately raises `Err(DeviceError::DeviceMismatch)`.
> 3. **Failures are named by class:** a missing runtime or device (HIP status 3, 4, 35, 100, 101) is `NoDevice`; out of memory (2) is `Capacity`; any other status from a device that answered, including copy, stream and event failures, is `Launch`.
> 4. **Every wait is bounded, and so is what follows it:** the copy's event is polled for at most `COPY_TIMEOUT` (30 s) through `ojas_device::poll_until`, and the error names that bound. Once a copy is queued, its buffers, stream and event are freed only after a wait saw the stream drain (`ojas_device::leak_unless_idle`); after a timed-out or failed wait they are leaked, because freeing them would wait on the device again without a bound.
> 5. **Every `unsafe` site carries a `// SAFETY:` comment.** HIP calls go through a local `extern "C"` block that returns the raw `c_int` status, so a status the binding's `hipError_t` enum does not list cannot be an invalid enum value. The crate is `forbid(unsafe_code)` when the `hip` feature is off.
