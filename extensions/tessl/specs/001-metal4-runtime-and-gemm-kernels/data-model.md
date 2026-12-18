# Data Model

tessl has no database. Its runtime state is process memory and GPU buffers; durable state is committed benchmark evidence and fixtures. Persistence is none at runtime.

## 1. Entities & Types

| Entity | Defined in | Role |
| :--- | :--- | :--- |
| `GpuRuntime` | `src/runtime.rs` | One device, one Metal 4 queue, encoder lease, shared events, residency set, pipeline cache and allocator pools. `!Send` and `!Sync`. Created with `GpuRuntime::new()` or `new_inference()`; `synchronize()` waits for the GPU; `has_tensorops()` reports TensorOps support. |
| `BufferKind` | `src/runtime.rs` | Residency and recycle policy for pooled buffers: `Cold` (mid-step temporaries, recycled after the command buffer completes), `Hot` (weights and long-lived state), `Bump` (bump slab with sub-allocated views), `External` (a caller-owned `MTLBuffer` wrapped by `Tensor::from_mtl_buffer`). The enum is `#[non_exhaustive]`. |
| `GpuBuffer` | `src/tensor.rs` | A pooled device buffer. |
| `Tensor`, `DType` | `src/tensor.rs` | A typed view over a buffer with shape and byte offset. `DType` is f32, bf16 or f16. Tensors belong to one runtime and can overlap-check against each other (`overlaps`). |
| `SharedBuf` | `src/shared_buf.rs` | Pooled `StorageModeShared` allocation implementing `ojas_core::MappedBuffer`; `to_gpu_buffer()` adopts it zero-copy. Host access is through `HostRead` and `HostWrite` leases synchronised with GPU completion stamps (`last_use`, `last_write`) on the `Timeline` (`src/shared.rs`). `SharedAlloc` allocates one from a runtime. |
| `PoolLedger`, `OjasBudgetLedger` | `src/pool_ledger.rs` | Trait and implementation that charge pool allocations to an `ojas_core::Budget`. |
| `GemmBackend` | `src/gemm.rs` | `TensorOps` (the MPP `matmul2d` kernel) or `Simdgroup` (portable). |
| `GemmOperands` | `src/gemm.rs` | Selects exact f32 operands or bf16 operands with f32 accumulation. |
| `TileGeom` | `src/gemm.rs` (crate-private) | Host-side tile constants (for example the 128x64 default cooperative tile) that the static audit cross-checks against the Metal `SM`/`SN` constants. |
| `Layout` | `src/gemm.rs` (private) | `NN`, `TN`, `NT` operand layouts used by `validate_gemm`. |
| `GEMM_VIEW_ALIGN` | `src/gemm.rs` | The 16-byte operand-view alignment contract. |
| result files | `bench/results/` | JSON, TXT and SVG measurement outputs; `PROVENANCE.md` indexes those imported from another tree. |
| kernel coverage allowlist | `bench/kernel_coverage_allowlist.txt` | Lines `kernel_name: class: path detail` with class `test-only`, `probe`, `one-shot` or `tune-variant`; read by `kernel_coverage --check`. |
| hosted manifest | `scripts/hosted_tests.txt` | Lines naming a cargo test selection and its exact expected test count (`bin`, `bins`, `lib`, `exact`, `ignored`, `outside`). |

Errors in the GEMM and `nn` surfaces are `Result<_, String>` with a descriptive message (`gemm` returns `Result<(), String>`); the C ABI turns them into status codes (spec 002).

## 2. Invariants

1. Every public GEMM path runs `validate_gemm` before casting, allocating scratch or encoding: non-empty rank-2 tensors; element count at most `i32::MAX`; operand views on a 16-byte boundary; one runtime for all three tensors; `C` is f32 and A/B dtype matches the selected precision path; inner dimensions and output shape agree; the output does not overlap either input.
2. Every `nn` entry validates extents, bounds and dtypes before command encoding, and a refusal dispatches nothing.
3. Metal 4 primitives only; the classic queue path is absent.
4. Host access to a `SharedBuf` goes through a lease; the host never blocks inside a step (`MTLSharedEvent` synchronisation with bump-allocated 16 MiB constant arenas, per `AGENTS.md`).
5. A manifest entry in `scripts/hosted_tests.txt` runs exactly its recorded count; a filter that matches nothing fails.
6. A kernel that no bench dispatches must appear in the coverage allowlist with a caller that exists, and an allowlist entry for a kernel that no longer exists fails.
7. Files in `bench/results/` listed in `PROVENANCE.md` are not evidence about this tree until the owning bench is rerun.
