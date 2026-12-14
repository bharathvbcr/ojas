# Migration Guide

This guide documents breaking API changes across the `ojas` workspace and how
to migrate downstream callers.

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
