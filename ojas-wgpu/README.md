# ojas-wgpu

`ojas-wgpu` provides a **portable GPU compute backend** for `ojas`, executing deep learning workloads across diverse operating systems and graphics hardware using **WebGPU (WGSL)** via the `wgpu` runtime.

It implements full device-resident tensor operations (`WgpuBackend`), running through the Metal HAL on macOS and iOS and the Vulkan HAL on every other host (`hal_backends`, `ojas-wgpu/src/lib.rs:64-75`; the open path at `context.rs:1075`). DirectX 12 is never requested, and Windows is untested (CI has no Windows job).

---

## Compute Pipeline & Device Residency

```mermaid
flowchart TD
    accTitle: WgpuBackend device-resident WGSL compute pipeline
    accDescr: Shows host tensor upload entering a device-resident sequence of RMSNorm, tiled GEMM, RoPE, causal SDPA, SwiGLU, cross-entropy, and optimizer WGSL passes backed by WgpuBuffer with only a 4-byte loss or logit readback.
    subgraph Host["Host Application"]
        Upload["Tensor Upload"]
        Readback["Loss / Greedy Logit Readback"]
    end

    subgraph WgpuDevice["Portable GPU Device (WgpuBackend)"]
        subgraph Pipeline["WGSL Compute Pass Pipeline"]
            RMS["RMSNorm (norm.wgsl)"]
            GEMM["Tiled GEMM (gemm.wgsl with whole-vec4 stores)"]
            RoPE["Rotary Embeddings (pointwise.wgsl)"]
            SDPA["Causal SDPA, tiled flash attention (attention.wgsl)"]
            SwiGLU["SiLU / mul (pointwise.wgsl)"]
            CE["Cross-Entropy Loss (loss.wgsl)"]
            AdamW["AdamW and Muon NS5 (optim.wgsl)"]
        end
        
        BufferStore["Device Buffer Store (WgpuBuffer)\n[Zero intermediate host transfers]"]
    end

    Upload --> RMS
    RMS --> GEMM --> RoPE --> SDPA --> SwiGLU --> CE --> AdamW
    Pipeline <--> BufferStore
    CE -.->|4 Bytes| Readback
```

---

## WGSL Kernel Distribution & Hardware Portability

```mermaid
flowchart LR
    accTitle: WGSL kernel portability across Metal and Vulkan HALs
    accDescr: Shows the wgpu runtime requesting an adapter over Apple Metal on macOS or Vulkan on Linux to execute shared WGSL shaders from ojas-kernels.
    subgraph WgpuInstance["wgpu Runtime Instance"]
        Adapter["request_adapter()"]
    end

    subgraph HAL["Native Hardware Abstraction Layers"]
        MetalHAL["Apple Metal HAL (macOS)"]
        VulkanHAL["Vulkan HAL (Linux and other non-Apple hosts; Windows untested)"]
    end

    subgraph Shaders["Compiled WGSL Shaders (ojas-kernels)"]
        Common["common.wgsl (fault words), fault.wgsl, layout.wgsl (permute)"]
        Ops["attention, gemm, norm, pointwise, reduce, loss, optim"]
    end

    Adapter --> MetalHAL
    Adapter --> VulkanHAL
    MetalHAL --> Shaders
    VulkanHAL --> Shaders
```

---

## Numerical Tolerance & Backend Contract

> [!NOTE]
> * **Tolerance:** `WgpuBackend` operates in `Numerics::Fast` tier with a strict relative tolerance of **$10^{-4}$** against `ojas-cpu`.
> * **Muon NS5:** f32 Newton-Schulz on the device with the CPU reference's semantics (Nesterov momentum, Frobenius normalization, five steps on the wide orientation, `max(1, rows/cols)^0.5` scale, decoupled decay), reusing the WGSL GEMM. Parity against `ojas-cpu` is checked at 1e-4 of the largest reference value on square, wide and tall shapes including 768x768, 768x2304 and 2304x768 (`tests/muon.rs`).
> * **Permute:** `Backend::permute` moves `u32` words on the device, so the output bits equal the input bits. F32 only.
> * **Non-finite values are deferred:** an op that produces a non-finite value returns `Ok`; the next `sync`, `download` or `clip_grad_norm` returns `NonFinite` naming the first op, in recording order, that faulted. `sync` is the `Backend::sync` override, so a caller holding `&dyn Backend`, `impl Backend` or `Arc<WgpuBackend>` sees the fault too; a lost device makes it return `Backend` naming the loss. `adamw_step` and `muon_ns5_step` write nothing when their own values are non-finite. See the `backend` module docs.
> * **Causal SDPA:** tiled flash attention for head widths up to 256 (padded to 16/32/64/128/256). The forward keeps an online softmax per row and writes the output and the row log-sum-exp. The backward takes both: one pass forms `rowsum(dO * O)` (its only scratch, `B * Hq * T` floats), then it rebuilds the probabilities in tiles as `exp(s - lse)`, in a dQ pass and a dK/dV pass, with no `T x T` matrix and no atomics, so repeated runs give the same bits (`tests/attention.rs`). Accumulators and dot products are template-expanded into explicit scalar/vector registers (`acc0..`, `dk0..`, `dv0..`, `q_reg0..`) with `(d4, c)` loop inversion to avoid thread-local array spilling; the dK/dV pass keeps each query block's `Q` in registers so it is not read from global memory a second time after the `dO` pass. Grouped-query heads read their KV head in place; the dK/dV pass runs per KV head and loops its query heads in a fixed order. An optional sliding window `W` (query `t` sees keys `t - W < j <= t`) starts and ends each row's key loop at the window (`tests/attention_window.rs`).
* **Tiled GEMM (`gemm.wgsl`):** 64x64 and 128x128 tiled matrix multiplication with explicit `vec4<f32>` register accumulators (four per lane, `acc0..acc3`, on the 64x64 tile; sixteen, `acc0..acc15`, on the 128x128 tile) and unrolled component extraction. Loads and stores move a whole `vec4` when all four elements are in bounds and use per-element guards at the edges. Every output keeps the ascending $k = 0 \dots K-1$ summation order.
> * **RMSNorm:** a row is reduced by `next_pow2(min(D, 256))` lanes, so a 256-lane workgroup holds `256 / width` rows (four rows of D = 64). The segmented tree sum pairs lanes as the full 256-lane tree does, so the bits do not depend on the packing. `rms_qk_norm_forward` / `_backward` record q and k in one submission and give the bits, refusals and fault names of two `rms_norm` calls; a refused k still records q first, as the composition would (`tests/norm.rs`).
> * **No subgroups:** the kernels use shared memory and barriers only. A subgroup-shuffle row exchange for SDPA was measured at 0.98-1.02x and removed (no artifact kept; the only source is prose at `docs/pytorch-parity-plan.md:256`), and a probe that dropped the tree reductions' sub-32 barriers outright (the ceiling of what removing them could gain) is recorded as prose only, with no artifact, run count or noise floor: it found under 10% possible in RMSNorm and cross-entropy; this line used to say it moved them "by no more than the noise". Treat the result as a bound under 10%, not as a measured zero. The two statements (here and `docs/pytorch-parity-plan.md:256`) both date from c686bb0, 2026-10-01, and are inferred to describe one probe.
> * **Shape first:** every op calls its `ojas_core::shapes` validator before placement, id and target ranges, optimizer scalars, device limits or any budget charge, so a malformed call returns the validator's exact error whatever the budget, values or placement (docs/shape-contract.md). `clip_grad_norm` checks `max_norm` after the norm, as the CPU does. `tests/shape_first.rs` sweeps every op under `Budget::new(0)`, an inputs-only cap, a NaN operand and host operands.
> * **Bounded drop:** wgpu's `Queue` drop waits for the queue to go idle with no timeout. Dropping the last handle on a context (the backend and every tensor) waits at most `DROP_WAIT` (2 s) for that; past it, a background thread finishes the drop, and until the GPU is done the queue, the device and their memory stay alive (`tests/drop.rs`).
> * **Threads:** `WgpuBackend` is `Send + Sync`; threads sharing one backend get the bits a serial run gives, and a device lost mid-flight fails every thread with an error (`tests/stress.rs`).
> * **Training and decode ops (T2-T5):** `accumulate_grad` adds in the accumulator's own buffer when it is the sole owner (a shared one gets a new buffer); `linear_cross_entropy_mean` keeps at most `chunk.rows x chunk.cols` logits alive, folds vocabulary tiles into an online softmax, and accumulates both gradients through the GEMM (`tests/linear_ce.rs`); `cached_attention_forward` splits the keys of a time-major cache so one decode query still fills the GPU, with grouped-query heads and rows that never read past their own position; `kv_cache_write` refuses before recording anything and copies only if the source is finite, so the cache is unchanged on every error (`tests/kv_cache.rs`). Non-finite values in these ops are reported at the next sync point, as for every op.
> * **Softmax collapse defense:** On rows where the target gradient $p_t - 1$ rounds to 0, `ce_fwd`, `ce_bwd`, and `lce_*` take the target-excluded cross-entropy form with $\ln(1+S)$ (`log1p_exact`). Standard rows pay only a single uniform branch load rather than a second reduction tree.
> * **SAM and encoder ops refusal:** All 52 ops of `ojas_core::SAM_AUTOCAST_POLICY` (spatial ops, LayerNorm, erf GELU, linear bias, broadcast add/mul, softmax backwards, etc.) return `OjasError::Unsupported` under their exact op names as trait defaults (`tests/sam_ops_refused.rs`).
> * **CPU adapters** (lavapipe, SwiftShader) are refused unless `OJAS_WGPU_ALLOW_CPU_ADAPTER=1`; Linux CI sets it to run the tests on lavapipe.

---

## Defensive Countermeasures & Safety Guarantees

> [!IMPORTANT]
> 1. **Whole-`vec4` Stores for Race Prevention:** A race condition in tiled WGSL matrix multiplication that occasionally zeroed output elements on specific GPU architectures was resolved by enforcing whole-`vec4` aligned store instructions.
> 2. **Explicit Device Failures:** If a compatible graphics adapter is missing or fails to initialize, `WgpuBackend::open` returns an explicit `DeviceError::NoDevice` (`ojas-wgpu/src/lib.rs:91-96`, `context.rs:1075`) immediately—**never silently falling back to CPU execution**.
> 3. **Memory Overflow Protections:** Buffer allocations exceeding hardware device limits (`max_buffer_size`) return `OjasError::CapacityExceeded` before attempting GPU queue allocation.
> 4. **Zero-Readback Autograd:** The `wgpu_tape` autograd integration keeps all forward activations and backward adjoints on the device, downloading only the final scalar loss.

---

## Test Suites

The last recorded run: <!--count:crate.ojas-wgpu-->351 passed, 7 ignored<!--/count--> (from [`docs/data/test-runs.json`](../docs/data/test-runs.json)).

- `tests/accumulate_grad.rs`: In-place vs buffered gradient accumulation and bit-matching against CPU.
- `tests/attention.rs`: Tiled causal attention forward/backward, long sequences, and head dimensions up to 256.
- `tests/attention_window.rs`: Sliding-window and grouped-query attention and the row log-sum-exp against CPU; native grouped-query against repeated heads, and the saved-statistics backward against the recomputing one, bit for bit.
- `tests/contract.rs`: Backend trait implementation contracts and deferred fault reporting.
- `tests/drop.rs`: Bounded timeout on queue and buffer cleanup.
- `tests/faults.rs`: Non-finite deferred fault recording order and naming.
- `tests/gemm.rs`: Tiled WGSL GEMM determinism and nanolab projection shapes.
- `tests/kv_cache.rs`: Grouped-query cached attention and boundary slice writes.
- `tests/linear_ce.rs`: Tiled linear cross-entropy online softmax and memory bounds.
- `tests/muon.rs`: 5-step Newton-Schulz optimizer execution on device tensors.
- `tests/norm.rs`: RMSNorm, QK-norm reductions, and workgroup segment packing.
- `tests/parity.rs`: Full-breadth numerical parity against CPU reference operations.
- `tests/permute.rs`: Every rank-4 axis order against a host reference, bit for bit.
- `tests/attention_masked_nonfinite.rs`: A non-finite value row outside a query's causal and window range, forward and backward.
- `tests/bench.rs`: Release benchmark, `#[ignore]`d (run with `--ignored`).
- `tests/bf16_operands.rs` and `tests/cast_bf16.rs`: The bf16 operand contract and the device `to_bf16` / `to_f32` round.
- `tests/dispatch_cost.rs`: The fixed host cost of a dispatch, counted through `CacheStats`.
- `tests/folded_grid.rs` and `tests/folded_grid_ops.rs`: Folded 2-D dispatch grids under a device capped at a few workgroups per dimension.
- `tests/gate_saved.rs`: The saved-sigmoid per-head gate pair against the plain pair, bit for bit.
- `tests/linear_ce_collapse.rs`: Softmax collapse through `linear_cross_entropy_mean`.
- `tests/sam_ops_refused.rs`: Every op in `SAM_AUTOCAST_POLICY` is the trait's refusing default.
- `tests/to_host_raw_read.rs` and `tests/to_host_raw_read_adv.rs`: The raw-read contract of `DeviceBuffer::read_bytes` and `Tensor::to_host`.
- `tests/topk_rows.rs`: `topk_rows` ordering against a full sort, ids kept on the device.
- `tests/upload_heap.rs`: An upload never holds a second full host copy.
- `tests/residency.rs`: End-to-end device activation residency during training loops.
- `tests/shape_first.rs`: Shape validator enforcement across zero-capacity budgets and NaN inputs.
- `tests/stress.rs`: Multi-threaded concurrency, device loss handling, and Send+Sync safety.
- `tests/atk_vision_refusals.rs`, `tests/vision_refusals.rs`: The vision and CNN ops the wgpu backend does not implement are the trait's refusing default, each naming its own op, on well-formed and on malformed calls; `linear_backward_weight` equals the full path's weight gradient.
- `tests/gdn.rs`: `chunked_gdn_forward` and `chunked_gdn_backward` against the CPU backend: checkpoints, slices, initial state, extreme rows, byte-offset views, capped grids and the refusals.
- `tests/hybrid.rs`: Sigmoid and the Qwen3.5 gated delta rule's log decay, forward and backward, against the CPU backend and an f64 reference, with the deferred non-finite fault and the folded-grid tail guard.
