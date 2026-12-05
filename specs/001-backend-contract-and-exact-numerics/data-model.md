# Data Model

## 1. Entities & Types

| Entity | Defined in | Notes |
| :--- | :--- | :--- |
| `Tensor` | `ojas-core/src/tensor.rs` | The value every `Backend` method takes and returns; shape and dtype are checked by the validators, not by each backend. |
| `Backend` | `ojas-core/src/backend.rs` | The trait every compute substrate implements. Framework ops default to `OjasError::Unsupported`. The method list in `with_backend_methods!` generates every forwarding wrapper and is checked against the trait by a test. |
| `Numerics` | `ojas-core/src/backend.rs` | `Exact` (the default: fixed reduction order, bit-identical across thread counts and machines) or `Fast` (tolerance-bounded). |
| `GemmProvider` | `ojas-core/src/backend.rs` | Which GEMM a backend may run. Under `Exact`, only `CpuReference` or `TesslFixedOrder`; MPS, MLX and Accelerate promise no summation order and are never selected for `Exact`. |
| `OjasError` | `ojas-core/src/error.rs` | Variants at `4a0d65b`: `Shape`, `Dtype`, `OutOfRange`, `NonFinite`, `UnsupportedHeadDim`, `CapacityExceeded`, `Poisoned`, `DeviceLost`, `WaitTimeout`, `Backend`, `Unsupported`, `Placement`. A backend returns one of these; it never computes on the host instead. |
| `Budget` | `ojas-core/src/budget.rs` | A shared, hierarchical byte cap (`Budget::new`, `Budget::child`). Outputs and scratch are charged before allocation. Trim handlers can free reclaimable pool memory before a charge is refused. `Budget::device_readbacks` replaced a process-wide counter. |
| Shape validators | `ojas-core/src/shapes.rs`, `ojas-core/src/spatial.rs` | Pure `*_dims` functions; the single source of shape and dtype refusal for every backend (`docs/shape-contract.md`). |
| Autocast policy | `ojas-core/src/autocast.rs` | Per-op bf16 policy (rounded operands, f32-kept gradients, or passed through); `docs/dtype-policy.md`. |
| Exact math | `ojas-core/src/exp_exact.rs`, `ojas-core/src/tanh_exact.rs`, `ojas-core/src/erf_exact.rs`, `ojas-core/src/gelu_tanh.rs` | libm-independent functions with committed pins (`ojas-core/src/exp_exact_pins.txt`). |
| Skip record | `ojas-test-support/src/skip.rs`, `scripts/skip_counts.txt` | The one reader of `OJAS_ALLOW_NO_GPU`; skips are counted against an allowlist by `scripts/check_skips.sh`. |

## 2. Invariants

- No silent fallback: an op a device cannot run is an error, never a host computation.
- Under `Numerics::Exact` the bits of every reduction are independent of thread count, tiling and machine.
- A `Budget` refuses; it never clamps or shrinks an allocation.
- Every backend refuses a malformed call with the same `OjasError` variant and op name, because they share the validators.
- Size arithmetic is checked: release builds keep `overflow-checks = true` (`Cargo.toml`).

## 3. Serialization

This spec defines no on-disk format. Checkpoint and safetensors formats belong to `specs/002-training-stack-and-go-surface`.
