# Migration Guide

This guide documents breaking API changes across the `ojas` workspace and how
to migrate downstream callers.

## `TapeStepProvider` defaults to `RowBatch::Auto` (PR `#224`)

### What changed

`TapeStepProvider` in `ojas-model/src/qwen35/step_provider.rs` now defaults to
`RowBatch::Auto` instead of `RowBatch::Off`, batching as many same-width
sequences as fit in the pre-flight budget. Multi-row passes sum weight gradients
across the batched rows at once, matching the per-row path to floating-point
rounding rather than bit-for-bit.

### How to migrate

If your workflow or parity test requires bit-identical per-row gradients, opt
back into single-row passes after constructing the provider:

```rust
provider.set_row_batch(RowBatch::Off);
```

## `ojas` umbrella facade aliases and `ojas::train::lappi` deprecated (commit `c42cc510`)

### What changed

In `ojas/src/lib.rs`, the legacy aliases `NanolabTrainConfig`,
`LappiTrainConfig`, `NanolabLrSchedule`, and `LappiLrSchedule` are marked
`#[deprecated]` at the crate root and removed from `ojas::prelude`.
`ojas::train::lappi` is also marked `#[deprecated]` in favor of
`ojas::train::step_loop`.

### How to migrate

Replace the legacy aliases with their semantic equivalents (all exported in
`ojas::prelude::*` and at the `ojas` crate root) and import step-loop APIs from
`ojas::train::step_loop`:

```rust
// Before:
// use ojas::{LappiLrSchedule, LappiTrainConfig, NanolabLrSchedule, NanolabTrainConfig};
// use ojas::train::lappi::schedule::Decay;

// After:
use ojas::prelude::{GptLrSchedule, GptTrainConfig, StepLoopLrSchedule, StepLoopTrainConfig};
use ojas::train::step_loop::schedule::Decay;
```

## `DType` enum expanded with 9 new variants (PR `#111`)

### What changed

`DType` in `ojas-core/src/dtype.rs` (which is not `#[non_exhaustive]`) gained 9
new variants beyond the original `F32`, `Bf16`, `F16`, and `U32`: `F64`, `I8`,
`I16`, `I32`, `I64`, `U8`, `Bool`, `Fp8E4M3`, and `Fp8E5M2`. Existing
exhaustive `match` expressions over `DType` will fail to compile until updated.

### How to migrate

Handle the new variants explicitly or add a fallback arm that returns
`OjasError::Unsupported` (or your crate's unsupported-dtype error) for dtypes
your code path does not support:

```rust
match dtype {
    DType::F32 => { /* ... */ }
    DType::Bf16 | DType::F16 => { /* ... */ }
    other => return Err(OjasError::Unsupported {
        op: "my_op",
        reason: format!("unsupported dtype {other:?}"),
    }),
}
```

## `Tape::grad`, `Tape::take_grad`, and `Tape::backward` (PR `#61`)

### What changed

1. `Tape::grad(var)` now returns `Result<Grad<&Tensor>, OjasError>` instead of
   `Option<&Tensor>`, and `Tape::take_grad(var)` returns
   `Result<Grad<Tensor>, OjasError>` instead of `Option<Tensor>`.
   `Grad<T>` distinguishes four states: `Present(T)`, `Frozen`, `Taken`, and
   `NotComputed`.
2. `Tape::backward(loss)` requires a scalar root tensor (single element). For
   non-scalar outputs, reduce to a scalar first (e.g. `tape.reduce_sum` /
   `tape.reduce_mean`) or pass an explicit upstream gradient tensor with
   `Tape::backward_with_grad(var, grad)`.

### How to migrate

```rust
// Before:
// tape.backward(y)?;
// let dw = tape.grad(w).expect("w has a gradient");

// After:
let loss = tape.reduce_sum(y, 2)?;
let loss = tape.reduce_sum(loss, 1)?;
let loss = tape.reduce_sum(loss, 0)?;
tape.backward(loss)?;
let dw = tape.grad(w)?.present().expect("w has a gradient");
```

## `ojas-nn` composable modules (PR `#67`)

### What changed

Composable neural-network layers (`Linear`, `Conv2d`, `RmsNorm`, `LayerNorm`,
`GroupNorm`, `BatchNorm2d`, `Sequential`) and stateful optimizers (`AdamW`,
`Muon`, `Sgd`, `Trainer`) now live in `ojas-nn` (also re-exported via
`ojas::nn`).

### How to migrate

Replace hand-rolled `Tape` layer plumbing with `ojas_nn::Module` implementations
and `ojas_nn::ParamStore`, which run identically on both `ojas_autograd::Tape`
(training) and `ojas_nn::Eval` (inference).

## `BackendCore::capabilities` (PR `#39`)

### What changed

`BackendCore::capabilities(&self) -> BackendCapabilities` was added to
`ojas-core` and implemented on `CpuBackend`, `MetalBackend`, and `WgpuBackend`.

### How to migrate

Query `backend.capabilities()` directly instead of invoking ops and matching
`OjasError::Unsupported` to probe backend feature support. Custom `Backend`
implementations can keep the default `capabilities()` or override it to
advertise device-specific limits.
