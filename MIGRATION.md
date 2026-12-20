# Migration Guide

This guide documents breaking API changes across the `ojas` workspace and how
to migrate downstream callers.

## Strict one-way dependency graph (`gusset <- ojas <- tessl`): Metal crates moved to `tessl`

### What changed

1. **Workspace decoupling (`Cargo.toml`, `ojas/Cargo.toml`):** Removed
   `extensions/tessl`, `extensions/tessl/numcheck`, and `ojas-metal` from the
   `ojas` workspace, and removed the optional `metal` feature from `ojas-ml`.
   The `ojas` workspace no longer depends on `tessl`, eliminating the
   `links = "tessl"` Cargo collision when building `tessl` against `ojas`.
2. **Host-neutral `ojas-cluster` and `ojas-qwen35`:** Removed the `tessl`
   dependency and `metal` feature from `ojas-cluster` and `ojas-qwen35`. Host
   CPU logic and public Rust APIs (`ojas_cluster::*`, `ojas_qwen35::*`,
   including `Qwen35Error::Tessl`) remain in `ojas`.
3. **Metal acceleration lives in `bharathvbcr/tessl`:** `ojas-metal`,
   `ojas-cluster-metal`, and `ojas-qwen35-metal` live in
   `github.com/bharathvbcr/tessl` and depend one-way on `ojas` crates.

### How to migrate (macOS researchers)

If you previously enabled Metal acceleration via `ojas-ml` with `--features metal`:

```toml
# Before
[dependencies]
ojas-ml = { version = "0.1", features = ["metal"] }
```

Depend on `ojas-metal` (and `ojas-cluster-metal` / `ojas-qwen35-metal` as
needed) from `bharathvbcr/tessl` alongside `ojas-ml`:

```toml
# After
[dependencies]
ojas-ml = "0.1"
ojas-metal = { git = "https://github.com/bharathvbcr/tessl.git" }
```

And replace `ojas_ml::metal::MetalBackend` imports with
`ojas_metal::MetalBackend` (and `ojas_cluster::*` Metal runs with
`ojas_cluster_metal`, `ojas_qwen35::*` Metal runs with `ojas_qwen35_metal`).
For local co-development across sibling checkouts of `ojas` and `tessl`, copy
`tessl/.cargo/config.local.toml.example` to `tessl/.cargo/config.local.toml`
and configure `[patch."https://github.com/bharathvbcr/ojas.git"]` to point to
your local `../ojas` checkout.

## Checkpoint v3 and mandatory `shard_digest` (PR `#307`)

### What changed

1. **Checkpoint v3 (`ojas-core/src/checkpoint.rs`, `ojas-io/src/checkpoint.rs`):**
   Added `CHECKPOINT_VERSION_V3` (`3`), `prefix_bytes_v3()`, and
   `CheckpointV1::shard_digest: Option<String>` (encoded as a length-prefixed
   UTF-8 string in v3 checkpoints and decoded as `None` for legacy v1/v2 files).
   `read_prefix_versioned` now accepts versions `{1, 2, 3}`.
2. **Mandatory `Objective::shard_digest` (`ojas-train/src/lappi/trainer.rs`):**
   `Objective::shard_digest(&self) -> Option<&str>` no longer has a default
   `None` implementation; every `Objective` implementor must explicitly return
   its backing shard digest (or `None` when not backed by a token shard).
3. **Resume verification (`ojas-model/src/checkpoint.rs`):** `Trainer::save`
   writes v3 checkpoints carrying the `TokenBin` SHA-256 digest, and
   `Trainer::resume_from` verifies `shard_digest` in constant time and refuses
   checkpoints without a non-empty `shard_digest`.

### How to migrate

- Add `shard_digest` when constructing `CheckpointV1` literals and implement
  `fn shard_digest(&self) -> Option<&str>` on custom `Objective` types.
- Use `ojas_core::read_prefix_versioned` (or `ojas_io::read_checkpoint`) to
  read v1, v2, and v3 checkpoints:

```rust
use ojas_core::{
    prefix_bytes_v3, read_prefix_versioned, CheckpointV1, DataCursor, OptimizerCheckpoint,
    CHECKPOINT_VERSION_V3,
};

let prefix = prefix_bytes_v3();
assert_eq!(read_prefix_versioned(&prefix)?.version, CHECKPOINT_VERSION_V3);

let ckpt = CheckpointV1 {
    config: Vec::new(),
    tokenizer_hash: [0u8; 32],
    git_sha: [0u8; 20],
    weights: Vec::new(),
    optimizer: OptimizerCheckpoint::default(),
    step: 0,
    rng_state: Vec::new(),
    data_cursor: DataCursor::default(),
    shard_digest: Some("0123456789abcdef".to_string()),
};
```

## `#[non_exhaustive]` on `BaseIdentity` and `OpenConfig` (PR `#300`)

### What changed

`BaseIdentity` (`ojas-model/src/qwen35/adapters.rs`) and `OpenConfig`
(`ojas-model/src/qwen35/step_provider.rs`) are now marked `#[non_exhaustive]`
so future fields can be added without breaking downstream callers. Direct
struct-literal construction outside `ojas-model` no longer compiles.

### How to migrate

Replace struct literals with `BaseIdentity::single` / `BaseIdentity::sharded`
(and `.with_shards(...)` / `.with_quantizer(...)`) and `OpenConfig::new` (and
`.with_base_file(...)`, `.with_linears(...)`, `.with_table(...)`,
`.with_chunk(...)`, `.with_activations(...)`):

```rust
use ojas_core::DType;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{OpenConfig, Qwen35Spec};

let base_id = BaseIdentity::single("model.safetensors", sha256_hex, None);
let open_cfg = OpenConfig::new(spec, "model.", base_path, base_id, 16)
    .with_linears(DType::Bf16)
    .with_table(DType::Bf16);
```

## `StepProvider` generalization with `BatchStepProvider` and `TapeModelAdapter` (PR `#81`)

### What changed

1. **`BatchStepProvider<B: ?Sized>` and `SequenceProviderAdapter<P>`
   (`ojas-core/src/step.rs`, re-exported from `ojas_train::lappi::step`):**
   Generalized the step-provider contract to accept arbitrary batch payloads `B`
   without imposing language-model concepts (`SequenceJob`, `vocab_size`,
   `hidden_size`, `HiddenGrad`) on vision, regression, or custom models.
2. **Generalized training loop and Tape adapter (`ojas-train`):** Added
   `ojas_train::{ParamRegistry, ModelStep, TapeModelAdapter}`,
   `ojas_train::optim::DeviceAdamW`, and generalized `ojas_train::train`
   (`train_batches`) / `ojas_train::train_epochs` (`train_batches_epochs`) /
   `ojas_train::parameters_digest` alongside `ojas_train::lappi::trainer::train`.

### How to migrate

- Existing `StepProvider` implementations continue to work with
  `ojas_train::lappi::trainer::train`, and can interoperate with generic
  `BatchStepProvider` loops by wrapping them in `SequenceProviderAdapter`:

```rust
use ojas_core::step::{BatchStepProvider, SequenceProviderAdapter, StepProvider};

fn wrap_sequence_provider<P: StepProvider>(provider: P) -> SequenceProviderAdapter<P> {
    let adapter = SequenceProviderAdapter(provider);
    let _params = adapter.parameters();
    adapter
}
```

- New non-LM models can implement `ojas_train::ModelStep` with
  `TapeModelAdapter` (or implement `BatchStepProvider<B>` directly) and run
  through `ojas_train::train` / `ojas_train::train_epochs`.

## FP8 autocast keeps pointwise outputs in `f32` and keys all 13 matmul ops (PR `#260`)

### What changed

In `ojas-core/src/autocast.rs`, `AutocastMode::Fp8` now keeps pointwise op
outputs in `f32` (`emit_precision` returns `keep_f32` for `Fp8E4M3` rather than
re-quantizing pointwise activations to FP8) and routes all 13 matmul-class ops
through keyed delayed per-tensor scaling (`prep_keyed` / `prep_bf16_keyed`).

### How to migrate

If tests or callers previously asserted FP8-quantized outputs from pointwise ops
inside an `AutocastMode::Fp8` region, update those assertions to expect `F32`
outputs (while matmul-class operands continue to use delayed per-tensor FP8
scaling, stepped with `BackendCore::step_fp8_scaling`).

## Built-in optimizers unified with shared lifecycle and fixed-slot checkpoint codec (PR `#243`)

### What changed

In `ojas-nn/src/optim.rs`, all six built-in optimizers (`AdamW`, `Adam`, `Sgd`,
`RMSprop`, `Adagrad`, `Muon`) now share a unified lifecycle macro and a
fixed-slot checkpoint state codec for saving and restoring optimizer state.

### How to migrate

Use the standard `ojas_nn::Optimizer` trait methods (`step`, `zero_grad`,
`state_dict`, `load_state_dict`) rather than relying on per-optimizer internal
state layout details. Any hand-constructed optimizer state blobs that assumed
pre-PR `#243` ad-hoc slot ordering should be regenerated through `state_dict`.

## `ojas_core::DType` marked `#[non_exhaustive]` (PR `#237`)

### What changed

`DType` in `ojas-core/src/dtype.rs` is now annotated with `#[non_exhaustive]` so
future dtype additions are non-breaking for downstream crates.

### How to migrate

Add a wildcard fallback arm (`other => ...` or `_ => ...`) to every `match`
expression over `ojas_core::DType` outside `ojas-core`, returning
`OjasError::Unsupported` (or your crate's unsupported-dtype error) for unknown
variants:

```rust
match dtype {
    DType::F32 => { /* ... */ }
    DType::Bf16 | DType::F16 => { /* ... */ }
    other => return Err(OjasError::Unsupported {
        op: "my_op",
        detail: format!("unsupported dtype {other:?}"),
    }),
}
```

## Backend-fused optimizers, `F16`/`Fp8` autocast, v2 checkpoints, and `ojas-dist` (PR `#227`)

### What changed

1. **Backend-fused optimizers:** `ojas-core` added `sgd_step`, `adam_step`,
   `adam_step_batch`, `rmsprop_step`, `rmsprop_step_batch`, `adagrad_step`,
   `adagrad_step_batch`, and `grad_scaler_unscale_check` to `BackendModule`.
2. **`F16` and `Fp8` autocast:** `AutocastMode` gained `F16` (paired with
   `GradScaler`) and `Fp8` (delayed per-tensor scaling via
   `Fp8DelayedScalingConfig` and `BackendCore::step_fp8_scaling`), along with
   FP8 cast/conversion ops (`cast_fp8_e4m3`, `cast_fp8_e5m2`, `to_fp8_e4m3`,
   `to_fp8_e5m2`).
3. **Checkpoint v2:** `ojas-core/src/checkpoint.rs` added
   `CHECKPOINT_VERSION_V2` (`prefix_bytes_v2`, `read_prefix_versioned`) for
   checkpoints containing extended or FP8 dtypes (`DType::tag() > 3`). Checkpoints
   with only v1 dtypes (`F32`, `Bf16`, `F16`, `U32`) remain v1.
4. **Distributed training (`ojas-dist`):** Added the `ojas-dist` workspace crate
   providing `DDP` and `FSDP` over `ojas-core`'s collective primitives.

### How to migrate

- Custom `Backend` implementations inherit refusing defaults for the new fused
  optimizer and FP8 ops unless they override them; update exhaustive matches on
  `AutocastMode` to handle `AutocastMode::F16` and `AutocastMode::Fp8`.
- Callers reading checkpoints that may contain extended or FP8 dtypes should use
  `ojas_core::read_prefix_versioned` (or `ojas_io::read_checkpoint`) instead of
  the v1-only `ojas_core::read_prefix`.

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

## `ojas` umbrella facade aliases and `ojas::train::lappi` consolidated (PR `#161`)

### What changed

The dual training stacks (`ojas_model::Trainer<B>` / `Nanolab*` and
`ojas_train::lappi::*` / `Lappi*`) were consolidated onto one unified
`StepProvider`-driven `Trainer<P>`, `TrainConfig`, and `LrSchedule` in
`ojas-train`. The training modules moved from `ojas_train::lappi::*` to the crate
root (`ojas_train::trainer`, `ojas_train::step`, ...). The old names stay as aliases
of the unified types, not copies: `ojas_train::lappi` re-exports the moved modules,
`ojas_train::trainer::LappiTrainConfig` is `TrainConfig`, the borrowing free
functions (`train`, `train_with_table`, `train_with_after_step`, `train_epochs`,
`train_epochs_with_table`) keep their signatures and run the same loop as `Trainer`,
and the `ojas` facade keeps `GptTrainConfig`, `StepLoopTrainConfig`, `GptLrSchedule`,
`StepLoopLrSchedule`, `ojas::train::step_loop` and the deprecated `Nanolab*` /
`Lappi*` aliases. `TrainConfig` gained `on_nonfinite`, `tokenizer_hash` and `git_sha`,
and `OptimizerRecipe` gained `matrix_lr`: code that builds either with a struct literal
adds those fields (or starts from `TrainConfig::new` / `OptimizerRecipe::adamw`).

### How to migrate

Import the unified `Trainer`, `TrainConfig`, `LrSchedule`, and `GptStepProvider`
directly from `ojas::prelude::*` and import training submodules directly from
`ojas::train::*`:

```rust
// Before:
// use ojas::{LappiLrSchedule, LappiTrainConfig, NanolabLrSchedule, NanolabTrainConfig};
// use ojas::train::lappi::schedule::Decay;

// After:
use ojas::prelude::{GptStepProvider, LrSchedule, TrainConfig, Trainer};
use ojas::train::schedule::Decay;
```

## `DType` enum expanded with 9 new variants (PR `#111`; marked `#[non_exhaustive]` in PR `#237`)

### What changed

`DType` in `ojas-core/src/dtype.rs` (subsequently marked `#[non_exhaustive]` in
PR `#237`) gained 9 new variants beyond the original `F32`, `Bf16`, `F16`, and
`U32`: `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `Bool`, `Fp8E4M3`, and
`Fp8E5M2`. Existing exhaustive `match` expressions over `DType` will fail to
compile until updated with explicit arms or a wildcard fallback arm.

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
        detail: format!("unsupported dtype {other:?}"),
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
