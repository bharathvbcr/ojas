# Using ojas: a feature guide

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page tours the subsystems of the ojas workspace one by one: what each is for, where its entry points are, a snippet lifted from a real test, and the traps. It follows the main path of each crate and links to the crate README for depth. Sibling pages: [index](README.md), [why ojas](why-ojas.md), [getting started](getting-started.md), [specifications](specifications.md), [limitations and known issues](limitations-and-known-issues.md), [notes for AI agents](for-ai-agents.md).
Conventions. Paths are relative to the ojas repo root. Line numbers were read at the stamp above and may drift; the symbol name is the stable handle. Every Rust and Go code block on this page is synchronized from compiled, tested starter sources in `ojas-examples/` and `go/example_test.go` via `scripts/sitegen/main.go`.

## Map of the workspace

The workspace members are listed in `Cargo.toml:3-25` (21 crates). The ones this page covers:

| Layer | Crates |
| :--- | :--- |
| Frozen API, no kernels | `ojas-core` (`#![forbid(unsafe_code)]`, std only: `ojas-core/src/lib.rs:1-9`) |
| Backends | `ojas-cpu` (Exact reference), `ojas-simd` (Fast GEMM), `ojas-metal`, `ojas-wgpu`, `ojas-hip` |
| Autograd, models, training | `ojas-autograd`, `ojas-model`, `ojas-train`, `ojas-qwen35` |
| Serving | `ojas-infer` |
| Data and IO | `ojas-data`, `ojas-io` |
| Host boundary | `ojas-capi`, `ojas-gusset-engine`, `go/` |
| Examples and extras | `ojas-examples`, `ojas-cluster`, `ojas-oracle`, `ojas-device`, `ojas-kernels`, `ojas-test-support` |

Running things (commands that exist in the repo): the per-crate form is `cargo test -p <crate> --release --no-fail-fast -- --test-threads=1` (`README.md:417`); the lint gate is `cargo clippy --workspace --all-targets -- -D warnings` (`README.md:482`); Go is `go test -a -tags gusset_pkgconfig ./...` with `PKG_CONFIG_PATH` pointing at the `.pc` directory (`.github/workflows/test.yml:226`). On a machine without a Metal 4 GPU, `README.md:485` documents `OJAS_ALLOW_NO_GPU=1`, which turns a GPU backend that cannot open into a printed SKIP; never set it when reporting GPU results. For test counts and run provenance see [status.md](../status.md) and [docs/data/test-runs.json](../data/test-runs.json); this page quotes none of them.

## 1. The tensor engine and the Backend trait

**For.** One host-visible tensor type and one trait, [ojas-core](../../ojas-core/README.md), that every device implements. Callers pick the device explicitly; nothing falls back (`ojas-core/src/backend.rs:17` "Callers choose one. Nothing here picks for them").

| What | Where |
| :--- | :--- |
| `BackendId` (Cpu, Metal, Wgpu, Cuda, Hip) | `ojas-core/src/backend.rs:19` |
| `BackendCore`, `BackendFloat`, `BackendInt`, `BackendModule` | `ojas-core/src/backend.rs:933`, `:1196`, `:1670`, `:1766` |
| `Backend` (the union of the three op traits) | `ojas-core/src/backend.rs:2935` |
| `BACKEND_METHODS` (the op-name list a unit test keeps in step with the trait) | `ojas-core/src/backend.rs:3090`, test at `:4436` |
| `Tensor`, `Tensor::zeros`, `Tensor::from_f32`, `Tensor::reshape` | `ojas-core/src/tensor.rs:116`, `:423`, `:506`, `:1646` |
| `Budget`, `Budget::new` (byte cap; every allocation is charged) | `ojas-core/src/budget.rs:19`, `:81` |
| `DType` (F32, Bf16, F16, U32) | `ojas-core/src/dtype.rs:5` |
| `CpuBackend`, `CpuBackend::with_threads`, `with_numerics` | `ojas-cpu/src/backend.rs:109`, `:126`, `:135` |
| `MetalBackend::new` (macOS with the `metal` feature only) | `ojas-metal/src/backend.rs:283`, gate at `ojas-metal/src/lib.rs:45-46` |

Minimal use, from `ojas-examples/src/bin/tensor_ops.rs`:

<!--snippet:ojas-examples/src/bin/tensor_ops.rs#using_ojas_tensor_exact:rust-->
```rust
use ojas_core::{BackendModule, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;

let exact = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], exact.budget()).unwrap();
let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], exact.budget()).unwrap();
let raw = exact.linear_forward(&x, &w).unwrap();
assert_eq!(raw.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
```
<!--/snippet-->

**Gotchas.**

- A tensor lives on one backend. The default `upload` on a non-CPU backend refuses a host tensor with `OjasError::Unsupported` and another device's tensor with `OjasError::Placement`; the default `download` on a host backend copies back and counts in `Budget::device_readbacks` (`ojas-core/src/backend.rs:952-985`). Tests use that counter to prove "no hidden readback" (`ojas-autograd/tests/device_tape.rs:26-37`).
- Allocation is charged to a `Budget`, and a tensor that does not fit is an error (`ojas-core/src/budget.rs:19`; the type's docs describe refusal). Tests build one `Budget` and clone it into the backend and the tensors, e.g. `ojas-autograd/tests/frozen.rs:146` (`CpuBackend::new(budget.clone())`).
- The trait has many methods with refusing defaults; whether a backend implements a given op is per-backend and per-method. Read [op-coverage.md](../op-coverage.md) (the per-method table) and [backends.md](../backends.md) rather than assuming.
- `MetalBackend::new` off macOS, or without the `metal` feature, returns `OjasError::Unsupported` (`ojas-metal/src/backend.rs:281-283` doc; the real device module is gated at `ojas-metal/src/lib.rs:45-46`, with a stub in the other configuration).

Depth: [ojas-core README](../../ojas-core/README.md), [dtype-policy.md](../dtype-policy.md), [framework-design.md](../framework-design.md).

## 2. Numerics tiers, autocast and bf16

**For.** Choosing between a bit-reproducible reference and faster kernels, and lowering matmul-class ops to bf16 for a region of code.

| Tier | Contract | Source |
| :--- | :--- | :--- |
| `Numerics::Exact` (the enum and trait default, not the backends' starting tier; opt in with `CpuBackend::with_numerics(Numerics::Exact)`, `ojas-cpu/src/backend.rs:135`) | Reductions in ascending index order in f32, no fused multiply-add, bits independent of thread count. `ln` still comes from the platform libm, so a loss matches across thread counts, not across platforms. | `ojas-core/src/backend.rs:27-45` |
| `Numerics::Fast` | May fuse, use SIMD or a vendor BLAS, reorder inside a reduction; bits still independent of thread count; compared to Exact at a stated tolerance. | `ojas-core/src/backend.rs:27-45` |

`GemmProvider::select(numerics, backend)` (`ojas-core/src/backend.rs:56`, `:83`) maps the pair to an implementation: Exact picks the CPU reference or tessl's fixed-order Metal GEMM; Fast picks Accelerate on macOS CPU, tessl TensorOps on Metal, a portable tile elsewhere. Accelerate, MPS and MLX never serve Exact. `BackendCore::numerics` (`ojas-core/src/backend.rs:948`) reports a backend's tier: the trait default is Exact (and so is `Numerics::default()`, `ojas-core/src/backend.rs:40-45`), but the concrete backends start at Fast: `CpuBackend::new` and `with_threads` (`ojas-cpu/src/backend.rs:116-131`) and `MetalBackend` (`ojas-metal/src/backend.rs:301`). Opt in to the reference tier with `.with_numerics(Numerics::Exact)` (`ojas-cpu/src/backend.rs:135`).

**bf16 autocast.** `Autocast<B>` (`ojas-core/src/autocast.rs:464`, `new` at `:470`) wraps any `Backend`. `autocast_region(AutocastMode::Bf16)` (`ojas-core/src/backend.rs:1179`) returns an `AutocastGuard` (`ojas-core/src/autocast.rs:436`); while it is alive, matmul-class ops on that thread round untagged f32 operands and activation outputs to bf16 values held in f32 storage. Real bf16 storage comes from `DType::Bf16` tensors you hold yourself (`to_bf16` `ojas-core/src/backend.rs:1124`, `cast_bf16` `:1064`, `bf16_operands` `:1111`). The helpers `bf16_to_f32` / `f32_to_bf16` / `round_f32_to_bf16` are at `ojas-core/src/autocast.rs:66`, `:89`, `:99`.

From `ojas-examples/src/bin/tensor_ops.rs`:

<!--snippet:ojas-examples/src/bin/tensor_ops.rs#using_ojas_autocast_bf16:rust-->
```rust
use ojas_core::{Autocast, AutocastMode, BackendCore, BackendModule, Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;

let wrapped =
    Autocast::new(CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact));
let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], wrapped.budget()).unwrap();
let w = Tensor::from_f32(&[0.5, 0.25, -0.5, 1.0], &[2, 2], wrapped.budget()).unwrap();
let region = wrapped.autocast_region(AutocastMode::Bf16).unwrap();
let y = wrapped.linear_forward(&x, &w).unwrap();
drop(region);
assert_eq!(y.shape(), &[2, 2]);
```
<!--/snippet-->

The trainer applies the same switch from config: `TrainConfig::autocast` (`ojas-model/src/trainer.rs:142`) enters a region only for `AutocastMode::Bf16` (`ojas-model/src/trainer.rs:981-985`), and `muon_ns5: Ns5Precision` chooses the precision of Muon's Newton-Schulz iterate (`ojas-model/src/trainer.rs:146`, enum at `ojas-core/src/backend.rs:569`).

**Gotchas.**

- `autocast_region(Bf16)` on a bare backend is `OjasError::Unsupported`: only `Autocast` owns the region stack (`ojas-core/src/backend.rs:1174-1190`). Wrap first.
- The guard is not `Send`, and a region is a per-thread stack on one `Autocast` value, not a process global (`ojas-core/src/autocast.rs:3-4`, `:434`). Bind the guard (`#[must_use]`).
- Norms, embeddings, the loss, the optimizer and the gated delta rule stay f32 inside a region (`ojas-core/src/autocast.rs:11-13`). A bf16 region does not make a model "a bf16 model".
- Exact is not exact everywhere: on Metal only the linear products and `conv2d_forward` GEMMs honour it (`ojas-core/src/backend.rs:944-947`), and the Apple GPU flushes subnormals to zero, so CPU-Exact bit identity holds only when no value is subnormal (`ojas-core/src/backend.rs:59-65`).

Depth: [dtype-policy.md](../dtype-policy.md), [bench-gpu-vs-torch.md](../bench-gpu-vs-torch.md), [ojas-simd README](../../ojas-simd/README.md) (the Fast tier).

## 3. Autograd: the Tape

**For.** Dynamic reverse-mode autodiff over any `Backend`, with device-resident gradients. [ojas-autograd README](../../ojas-autograd/README.md) lists the supported ops and the f64 central-difference oracle.

| What | Where |
| :--- | :--- |
| `Tape<B: Backend = CpuBackend>`, `Tape::new` | `ojas-autograd/src/tape.rs:596`, `:608` |
| `Var` (handle), `leaf`, `frozen_leaf`, `value`, `grad`, `take_grad` | `ojas-autograd/src/tape.rs:21`, `:637`, `:657`, `:692`, `:699`, `:713` |
| `linear`, `rms_norm`, `attention`, `cross_entropy`, `linear_cross_entropy` | `ojas-autograd/src/tape.rs:734`, `:765`, `:879`, `:1310`, `:1338` |
| `backward`, `backward_seeded` | `ojas-autograd/src/tape.rs:1836`, `:1858` |
| `TinyTrain` (a one-layer train loop used by tests) | `ojas-autograd/src/tiny.rs` (exported from `lib.rs`) |

From `ojas-examples/src/bin/autograd.rs`:

<!--snippet:ojas-examples/src/bin/autograd.rs#using_ojas_autograd_tape:rust-->
```rust
use ojas_autograd::Tape;
use ojas_core::{Budget, Tensor};
use ojas_cpu::CpuBackend;

let budget = Budget::new(1 << 20);
let mut tape = Tape::new(CpuBackend::new(budget.clone()));
let x = tape
    .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap())
    .unwrap();
let w1 = tape
    .frozen_leaf(Tensor::from_f32(&[0.5, -0.25, 0.25, 0.75], &[2, 2], &budget).unwrap())
    .unwrap();
let w2 = tape
    .leaf(Tensor::from_f32(&[1.0, -1.0, 0.5, 0.5], &[2, 2], &budget).unwrap())
    .unwrap();

let h = tape.linear(x, w1).unwrap();
let y = tape.linear(h, w2).unwrap();
tape.backward(y).unwrap();

assert!(tape.grad(x).is_some());
assert!(tape.grad(w1).is_none()); // frozen leaves allocate no weight gradient
assert!(tape.grad(w2).is_some());
```
<!--/snippet-->

**Gotchas.**

- `grad` returns `Option`: a frozen leaf's gradient is absent, not zero (`ojas-autograd/tests/frozen.rs:1-6`). The dX-only backward is bit-equal to the full path and allocates no weight gradient (same file, `dx_only_equals_the_full_path_bit_for_bit_and_allocates_no_dw`).
- `backward_seeded` scales the root seed; the Qwen3.5 provider uses it to turn a mean cross-entropy into a scaled sum (`ojas-model/src/qwen35/step_provider.rs:1-40` module docs). A subnormal or otherwise unsafe seed is refused.
- On a device backend the forward and backward are meant to do zero intermediate readbacks; the loss download is the audited exception (`ojas-autograd/tests/device_tape.rs:26-37` asserts `device_readbacks` is unchanged across forward and backward on a resident test double).
- A tape holds every recorded value until dropped or cleared; for deep models use activation checkpointing (section 5, `ActivationCheckpoint`) instead of a bigger budget.

## 4. The nanolab GPT and its Trainer

**For.** Training nanolab's default GPT from scratch with Muon on hidden matrices and AdamW on the embedding and vectors, with atomic checkpoints and bit-for-bit resume. [ojas-model README](../../ojas-model/README.md).

| What | Where |
| :--- | :--- |
| `ModelSpec`, `nanolab_124m`, `tiny` | `ojas-model/src/spec.rs:45`, `:76`, `:96` |
| `init_params` (order-independent, seeded per parameter name) | `ojas-model/src/init.rs:114` |
| `Graph` trait, `Eval<B>` (eager forward) | `ojas-model/src/graph.rs:20`, `:292` |
| `Trainer<B>`, `Trainer::new`, `step`, `step_tokens` | `ojas-model/src/trainer.rs:338`, `:496`, `:744`, `:795` |
| `TrainConfig`, `TrainConfig::nanolab`, `validate` | `ojas-model/src/trainer.rs:111`, `:157`, `:233` |
| `NonFinitePolicy` (Abort, SkipBatch), `TrainState` (Ready, Poisoned) | `ojas-model/src/trainer.rs:95`, `:103` |
| `Trainer::save`, `save_polled`, `resume_from` | `ojas-model/src/checkpoint.rs:529`, `:538`, `:695` |
| `MODEL_FILE`, `OPTIM_FILE`, `STATE_FILE` | `ojas-model/src/checkpoint.rs:52`, `:54`, `:56` |
| `load_model`, `load_spec` | `ojas-model/src/load.rs:57`, `:48` |
| Muon NS5 constants, AdamW constants | `ojas-core/src/backend.rs:161-173` |
| `CosineSchedule`, `LrSchedule` (enum), `HybridOptimizer`, `OptimGroup` | `ojas-cpu/src/schedule.rs:34`, `:205`; the last two are imported in `ojas-model/tests/trainer.rs:15-17` |

From `ojas-examples/src/bin/nanolab_gpt.rs`, which trains a step, saves a checkpoint, drops the trainer, and resumes on a fresh backend:

<!--snippet:ojas-examples/src/bin/nanolab_gpt.rs#using_ojas_nanolab_checkpoint:rust-->
```rust
use ojas_core::{Budget, Numerics};
use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
use ojas_data::TokenBin;
use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

let tmp_dir = std::env::temp_dir().join(format!("ojas-example-ckpt-{}", std::process::id()));
let _ = std::fs::remove_dir_all(&tmp_dir);
std::fs::create_dir_all(&tmp_dir).unwrap();
let token_path = tmp_dir.join("tokens.bin");
let ckpt_dir = tmp_dir.join("ckpt");
let raw_tokens: Vec<u8> = (0..20_000u32)
    .flat_map(|i| ((i * 17 + 3) as u16 % 256).to_le_bytes())
    .collect();
std::fs::write(&token_path, raw_tokens).unwrap();

let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
let cfg = TrainConfig {
    tokenizer_hash: [1u8; 32],
    git_sha: [2u8; 20],
    ..TrainConfig::nanolab(2, 32, 1, 1337, schedule)
};
let params = init_params(&ModelSpec::tiny(), 5, &Budget::new(1 << 30)).unwrap();
let exact = || CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);

let mut first = Trainer::new(
    exact(),
    ModelSpec::tiny(),
    &params,
    TokenBin::open_headerless(&token_path).unwrap(),
    cfg,
)
.unwrap();
let _ = first.step().unwrap();
first.save(&ckpt_dir).unwrap();
drop(first);

let mut resumed = Trainer::resume_from(
    exact(),
    &ckpt_dir,
    TokenBin::open_headerless(&token_path).unwrap(),
    cfg,
)
.unwrap();
let next = resumed.step().unwrap();
assert_eq!(next.step, 2);
assert!(next.loss.is_finite());

let _ = std::fs::remove_dir_all(&tmp_dir);
```
<!--/snippet-->

`TokenBin` is from `ojas-data` (section 7); `checkpoint.rs` (`ojas-model/tests/checkpoint.rs`) runs a 20-step bitwise resume gate over the same API.

**Gotchas.**

- **Name collisions.** `ojas_model::TrainConfig` (`ojas-model/src/trainer.rs:111`) is the nanolab trainer's config. `ojas_train::lappi::trainer::TrainConfig` (`ojas-train/src/lappi/trainer.rs:553`) is a different struct used by the Qwen3.5 loop (section 5). Likewise `ojas_cpu::LrSchedule` (an enum, `ojas-cpu/src/schedule.rs:205`) is not `ojas_train::lappi::schedule::LrSchedule` (a struct, `ojas-train/src/lappi/schedule.rs:154`). `Trainer<B>` is a struct; `train(...)` is the free function of the other trainer.
- `save` and `resume_from` are in `checkpoint.rs`, not `trainer.rs`. A checkpoint is three files: weights, optimizer moments and a v1 state file (`ojas-model/src/checkpoint.rs:1-8`).
- Resume is strict: the saved config text (`TrainConfig::to_json`) must equal the caller's, `data_seed` must agree, and a different `tokenizer_hash` is refused; `git_sha` may differ (`ojas-model/src/checkpoint.rs:690-725`). Every check runs before the first tensor is read.
- `Poisoned`: an optimizer or sync error leaves parameters partly updated; further steps and saves are refused until a resume (`ojas-model/src/trainer.rs:103-105` and the refusal at `:830`; module docs `:26-27`).
- `NonFinitePolicy::Abort` keeps the data cursor so the next step retries the same batches; `SkipBatch` advances it. The consecutive-skip counter lives in memory and restarts at 0 on resume (`ojas-model/src/trainer.rs:88-101`).
- `grad_clip` must be finite and positive; 0 is refused because torch's clip with 0 zeroes every gradient (`ojas-model/src/trainer.rs:125-128`).
- Save replaces an existing target only if it is empty or an earlier checkpoint (test `save_replaces_only_empty_or_checkpoint_directories`, `ojas-model/src/checkpoint.rs:1190`).
- The sampler is not nanolab's (with-replacement) batcher, so a loss curve will not match nanolab step for step; see section 7.

## 5. Qwen3.5 training: TapeStepProvider and LoRA

**For.** LoRA (and full) fine-tuning of the Qwen3.5 hybrid tower (gated delta net plus gated attention) on the CPU and Metal, through one provider over the Tape. There is no second training path: `ojas-qwen35` keeps only the config reader, tensor names, optimizer groups and state format, and says so (`ojas-qwen35/README.md:1-6`).

| What | Where |
| :--- | :--- |
| `StepProvider` contract (one definition, below every backend) | `ojas-core/src/step.rs:292`; contract text `ojas-core/src/step.rs:1-50` |
| `TapeStepProvider<B>` | `ojas-model/src/qwen35/step_provider.rs:627` |
| `open_lora`, `open_full` | `ojas-model/src/qwen35/step_provider.rs:677`, `:820` |
| `OpenConfig`, `LoraInit`, `DeviceHooks` | `ojas-model/src/qwen35/step_provider.rs:177`, `:197`, `:158` |
| `Qwen35TextConfig::tape_spec` (spec from a Hugging Face `config.json`) | `ojas-qwen35/src/config.rs:844` |
| `load_hf_pinned` (base pinned by sha256, onto the host), `place_hf_pinned` (the same pin, placed straight onto a backend: what `open_lora` and `open_full` use), `lora_targets` | `ojas-model/src/qwen35/params.rs:1195`, `:1217`, `:1794` |
| `LoraConfig::new` (rank, alpha, dropout) | `ojas-model/src/lora.rs:101` (struct), `:111` (constructor) |
| `ActivationCheckpoint` (Off, Blocks) | `ojas-model/src/block.rs:324` |
| The loop: `train`, `train_with_after_step`, `train_epochs` | `ojas-train/src/lappi/trainer.rs:694`, `:760`, `:1408` |
| `CheckpointPolicy`, `ResumeState`, `Hooks`, `TableRule` | `ojas-train/src/lappi/trainer.rs:546`, `:635`, `:659`, `:676` |
| `NextToken`, `WindowBatch` (window objective) | re-exported at `ojas-model/src/qwen35/lm_objective.rs:8` from `ojas_train::lappi::lm` |
| Adapter checkpoint: `write_adapter_checkpoint`, `read_adapter_checkpoint` | `ojas-model/src/qwen35/adapters.rs:809`, `:1059` |
| `ADAPTERS_FILE`, `MOMENTS_FILE`, `ADAPTER_LAYOUT_VERSION` | `ojas-model/src/qwen35/adapters.rs:73`, `:75`, `:71` |

**CPU path.** Open a LoRA provider and hand it to `train`. From `ojas-examples/src/bin/qwen35_lora.rs` (running on the checked-in `qwen35_tiny` fixture):

<!--snippet:ojas-examples/src/bin/qwen35_lora.rs#using_ojas_qwen35_lora_cpu:rust-->
```rust
use ojas_core::{Budget, DType, Numerics};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::open_sha256_hex;
use ojas_io::SafeTensors;
use ojas_model::lora::LoraConfig;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::lm_objective::{NextToken, WindowBatch};
use ojas_model::qwen35::{
    lora_targets, DeviceHooks, LoraInit, OpenConfig, Qwen35Lora, Qwen35Mixer, Qwen35Spec,
    TapeStepProvider, LORA_KINDS,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::trainer::{train, CheckpointPolicy, Hooks, TrainConfig, TrainError};

let spec = Qwen35Spec {
    vocab: 8320,
    hidden: 64,
    intermediate: 128,
    layers: vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention],
    q_heads: 2,
    kv_heads: 1,
    head_dim: 256,
    rotary_dim: 64,
    rope_theta: 1e4,
    gdn_heads: 2,
    gdn_key_dim: 128,
    gdn_value_dim: 128,
    conv_width: 4,
    eps: 1e-6,
    max_positions: None,
    reserved_token_ids: Vec::new(),
};
let budget = Budget::new(1 << 30);
let lora_cfg = LoraConfig::new(4, 8.0, 0.0).unwrap();
let base_file = SafeTensors::open(&base_path).unwrap();
let targets = lora_targets(&spec, &base_file, "model.", &LORA_KINDS).unwrap();
let adapters = Qwen35Lora::init(&spec, &targets, &lora_cfg, 11, &budget).unwrap();
let sha256 = open_sha256_hex(&base_path).unwrap().1;

let mut provider = TapeStepProvider::open_lora(
    CpuBackend::new(budget).with_numerics(Numerics::Exact),
    DeviceHooks::default(),
    OpenConfig {
        spec,
        prefix: "model.".to_string(),
        base_path: base_path.clone(),
        base_id: BaseIdentity {
            file_name: "model.safetensors".to_string(),
            sha256,
            quantizer: None,
        },
        linears: DType::F32,
        table: DType::F32,
        widest: 8,
        chunk: DEFAULT_CE_CHUNK,
        activations: ActivationCheckpoint::Off,
    },
    LoraInit {
        config: lora_cfg,
        targets,
        adapters,
    },
)
.unwrap();

let batches: Vec<Result<WindowBatch, TrainError>> = (0..2u64)
    .map(|i| {
        let ids: Vec<u32> = (0..=8u64)
            .map(|k| ((i * 997 + k * 37 + 11) % 8320) as u32)
            .collect();
        WindowBatch::full(i, &ids)
    })
    .collect();
let train_cfg = TrainConfig {
    schedule: LrSchedule::new(5e-3, 4, 1, 5e-4).unwrap(),
    cap: WallClockCap::new(3600.0).unwrap(),
    grad_accum: 2,
    optimizer: OptimizerRecipe {
        lr: 5e-3,
        beta2: 0.999,
        lower_layers: None,
    },
    max_grad_norm: 1.0,
    epoch: 0,
    epochs: 1,
    seed: 11,
    checkpoint: Some(CheckpointPolicy {
        dir: ckpt_dir.clone(),
        every: 1,
    }),
    eta: None,
};

let result = train(
    &mut provider,
    &mut NextToken::new(2).unwrap(),
    batches,
    &train_cfg,
    &MonotonicClock::new(),
    None,
    &mut Hooks::default(),
)
.unwrap();
assert_eq!(result.steps.len(), 1);
```
<!--/snippet-->

**Metal path.** Same provider, with two hooks that make the backend honour a frozen base and a child budget (`ojas-examples/src/bin/qwen35_lora.rs`):

<!--snippet:ojas-examples/src/bin/qwen35_lora.rs#using_ojas_qwen35_metal_hooks:rust-->
```rust
use ojas_core::{Budget, Tensor};
use ojas_metal::MetalBackend;
use ojas_model::qwen35::DeviceHooks;

DeviceHooks {
    freeze: Some(Box::new(|m: &MetalBackend, t: &Tensor| m.freeze_checked(t))),
    rebind: Some(Box::new(|m: &MetalBackend, b: Budget| m.with_budget(b))),
}
```
<!--/snippet-->

**CUDA.** A private CUDA extension exists outside this repository and is not part of it; ojas never depends on it.

**LoRA and the adapter checkpoint.** An adapter entry is `<module>.lora_A.weight` (`[r, in]`) and `<module>.lora_B.weight` (`[out, r]`), PEFT-style (`ojas-model/src/qwen35/adapters.rs:20-30`). A checkpoint is a directory of two safetensors files, `adapters.safetensors` and `moments.safetensors`, swapped in whole through `ojas_io::replace_dir_with_if` (`ojas-model/src/qwen35/adapters.rs:5-16`). The layout contract is [adapter-checkpoint.md](../adapter-checkpoint.md); the code module is its writer and reader.

**Gotchas.**

- LoRA dropout must be 0: no dropout stream is checkpointed, so a run could not resume (`ojas-model/src/qwen35/step_provider.rs:686-693`; the adapter writer also refuses it, `ojas-model/src/qwen35/adapters.rs:37-41`).
- The base is one file, pinned by name and sha256 (`BaseIdentity`, `ojas-model/src/qwen35/adapters.rs:389`); a sharded base is refused (`ojas-model/src/qwen35/adapters.rs:30-34`), and a resume against a different base, rank or alpha is refused with its own error (`ojas-model/src/qwen35/adapters.rs:42-58`).
- `open_full` trains every base parameter, needs an F32 base, and has no checkpoint (the adapter layout names LoRA entries) (`ojas-model/src/qwen35/step_provider.rs:815-830`).
- `ActivationCheckpoint::Blocks` trades compute for memory and leaves values unchanged (`ojas-model/src/block.rs:324-335`).
- The Metal route has a calibrated pre-flight (`Calibration`, `dry_run` in `ojas-model/src/preflight.rs:158`, `:480`); see [lappi-lora-mac-runbook.md](../lappi-lora-mac-runbook.md) for the Mac workflow.

Depth: [ojas-model README](../../ojas-model/README.md) (its test index), [ojas-qwen35 README](../../ojas-qwen35/README.md), [adaptive-resources.md](../adaptive-resources.md).

## 6. Inference

**For.** KV-cached decoding of the nanolab attention block on the CPU or on any `Backend`, with greedy and seeded temperature / top-k / top-p sampling. The model is defined once, in ojas-model; `GptConfig` is `ModelSpec` and `GptWeights` is `ModelParams<Tensor>` ([ojas-infer README](../../ojas-infer/README.md)).

| What | Where |
| :--- | :--- |
| `CpuGpt`, `CpuGpt::new`, `with_numerics` | `ojas-infer/src/gpt.rs:46`, `:233`, `:277` |
| `forward_token`, `forward_tokens`, `greedy_decode`, `generate` | `ojas-infer/src/gpt.rs:353`, `:368`, `:411`, `:439` |
| `KvCache`, `KvCache::new`, `for_model`, `reset`, `truncate` | `ojas-infer/src/gpt.rs:113`, `:122`, `:141`, `:207`, `:216` |
| `DeviceDecoder<B>`, `new`, `forward`, `forward_greedy`, `forward_top` | `ojas-infer/src/device.rs:42`, `:96`, `:204`, `:227`, `:263` |
| `DeviceDecoder::greedy_decode`, `generate` | `ojas-infer/src/device.rs:343`, `:370` |
| `SamplingConfig`, `GenerateConfig`, `sample_token` | `ojas-infer/src/sample.rs:37`, `:79`, `:89` |

From `ojas-examples/src/bin/inference.rs`:

<!--snippet:ojas-examples/src/bin/inference.rs#using_ojas_inference_generate:rust-->
```rust
use ojas_core::Budget;
use ojas_infer::{CpuGpt, GenerateConfig, KvCache, SamplingConfig};
use ojas_model::{init_params, ModelParams, ModelSpec};

let budget = Budget::new(1 << 26);
let spec = ModelSpec::tiny();
let weights = ModelParams::from_flat(&spec, init_params(&spec, 7, &budget).unwrap()).unwrap();
let model = CpuGpt::new(&spec, &weights).unwrap();
let prompt = [3u32, 9, 14];

let mut cache = KvCache::for_model(&model, spec.max_seq, &budget).unwrap();
let sampled = model
    .generate(
        &prompt,
        &mut cache,
        &GenerateConfig {
            sampling: SamplingConfig {
                temperature: 1.5,
                top_k: None,
                top_p: None,
            },
            seed: 77,
            max_new_tokens: 12,
            stop_tokens: Vec::new(),
        },
    )
    .unwrap();
assert_eq!(sampled.len(), 12);

// Temperature 0 is greedy and matches greedy_decode token for token.
cache.reset();
let greedy = model
    .generate(
        &prompt,
        &mut cache,
        &GenerateConfig {
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            seed: 1,
            max_new_tokens: 12,
            stop_tokens: Vec::new(),
        },
    )
    .unwrap();
cache.reset();
assert_eq!(
    greedy,
    model.greedy_decode(&prompt, &mut cache, 12).unwrap()
);
```
<!--/snippet-->

**Gotchas.**

- Temperature 0 is greedy; top-k is strict (ranked by logit descending then index ascending), so `top_k = 1` equals greedy; top-p exists (nanolab has none). `SamplingConfig::validate` refuses negative or non-finite temperature, `top_k == 0` and `top_p` outside (0, 1] (`ojas-infer/src/sample.rs:50-72`).
- The last token returned by `generate` is not in the cache, and `N` new tokens need `prompt + N - 1` free positions, checked before any forward (ojas-infer README "Decoding"; test `generate_stops_at_a_stop_token_and_never_forwards_the_last_token`, `ojas-infer/tests/sampling.rs:329`).
- On a device, only greedy (and `top_k = 1`) selects on the device; any other sampling reads the `[vocab]` logit row back and ranks on the host (README table "What a decode step reads back"; `forward_top` at `ojas-infer/src/device.rs:263`).
- These decoders run the attention block only. I found no gated-delta-net code in `ojas-infer/src` (`rg -uu -i "gdn|delta" ojas-infer/src` returned nothing, with build dirs excluded), so Qwen3.5 hybrid layers are not decoded here (inferred; README "Scope" says the same). The batch is one request; paged KV is out of scope (README "Scope").

## 7. Data: token shards, the sampler, the BPE tokenizer

**For.** Reading pre-tokenized corpora, drawing deterministic resumable batches, and GPT-2-style tokenization. [ojas-data README](../../ojas-data/README.md).

| What | Where |
| :--- | :--- |
| `TokenBin`, `BinLayout` (Headerless, FineWeb), `TokenWidth` (U16, U32) | `ojas-data/src/tokens.rs:38`, `:49`, `:22` |
| `open_headerless`, `open_fineweb`, `open` | `ojas-data/src/tokens.rs:65`, `:86`, `:104` |
| `BatchSampler`, `new`, `resume`, `cursor`, `next_batch`, `windows_per_epoch` | `ojas-data/src/sampler.rs:136`, `:153`, `:159`, `:221`, `:241`, `:216` |
| `SamplerConfig`, `Batch` | `ojas-data/src/sampler.rs:117`, `:128` |
| `Bpe`, `BpeBuilder`, `load_hf_gpt2`, `load_hf_gpt2_dir` | `ojas-data/src/bpe.rs:44`, `:103`, `:588`, `:610` |
| `encode` (one scalar per piece), `encode_ordinary` (GPT-2 regex split), `decode`, `decode_ordinary` | `ojas-data/src/bpe.rs:236`, `:367`, `:331`, `:436` |
| `check_gpt2_pre_tokenizer` | `ojas-data/src/bpe.rs:655` |

From `ojas-examples/src/bin/data_loading.rs`: 103 tokens with T = 8 give 12 windows, each visited once per epoch.

<!--snippet:ojas-examples/src/bin/data_loading.rs#using_ojas_data_sampler:rust-->
```rust
use ojas_data::{BatchSampler, SamplerConfig, TokenBin};

// Write 103 headerless u16 tokens; with seq_len = 8, that yields 12 windows per epoch.
let path = std::env::temp_dir().join(format!("ojas-example-data-{}.bin", std::process::id()));
let bytes: Vec<u8> = (0..103u16).flat_map(|i| i.to_le_bytes()).collect();
std::fs::write(&path, bytes).unwrap();

let tokens = TokenBin::open_headerless(&path).unwrap();
let mut sampler = BatchSampler::new(
    &tokens,
    SamplerConfig {
        seq_len: 8,
        batch: 5,
        seed: 7,
    },
)
.unwrap();
assert_eq!(sampler.windows_per_epoch(), 12);

let before = sampler.cursor(); // DataCursor { shard: epoch, token_index: ordinal }
let batch = sampler.next_batch().unwrap(); // batch.x, batch.y: [batch, seq_len] u32
assert_eq!((before.shard, before.token_index), (0, 0));
assert_eq!((batch.batch, batch.seq_len), (5, 8));

let _ = std::fs::remove_file(&path);
```
<!--/snippet-->

**Gotchas.**

- `y` is `x` shifted by one; a batch that runs past an epoch end continues into the next epoch (`ojas-data/src/sampler.rs:126-132` for `y`, `:8` for the epoch rollover; README). The order is a Feistel permutation keyed by (seed, epoch), so there is no per-epoch table.
- Resume uses `DataCursor` from the checkpoint schema: `shard` holds the epoch and `token_index` the next window ordinal (`ojas-data/src/sampler.rs:15`, `:221`). The trainer saves it for you (section 4).
- A FineWeb file must be exactly header plus whole tokens, and a headerless file with a partial trailing token is an error, never a truncated prefix (`ojas-data/src/tokens.rs:49-62`).
- `encode` is not GPT-2 tokenization; use `encode_ordinary` (`ojas-data/src/bpe.rs:230-236`). Text over the HF text cap is refused. Run `check_gpt2_pre_tokenizer` on a Hugging Face `tokenizer.json` before trusting a vocab pair.

## 8. IO: safetensors, JSON, NPY and checkpoint v1

**For.** Hardened readers and writers shared by ojas and tessl ([ojas-io README](../../ojas-io/README.md); ownership in [io-ownership.md](../io-ownership.md)).

| What | Where |
| :--- | :--- |
| `SafeTensors`, `open`, `parse`, `names`, `metadata`, `info`, `read_bytes`, `read_f32` | `ojas-io/src/safetensors.rs:340`, `:408`, `:352`, `:504`, `:508`, `:512`, `:600`, `:620` |
| `write_safetensors`, `encode_safetensors`, `SafeTensorsWriter` (streaming) | `ojas-io/src/safetensors.rs:1224`, `:1241`, `:1420` |
| `StDtype`, `TensorOut`, `MAX_HEADER_BYTES` | `ojas-io/src/safetensors.rs:43`, `:226`, `:26` |
| `read_npy`, `write_npy_f32` | `ojas-io/src/npy.rs:54`, `:246` |
| `parse_json`, `JsonLimits`, `JsonValue` | `ojas-io/src/json.rs:105`, `:51`, `:95` |
| `write_checkpoint`, `read_checkpoint` (checkpoint v1) | `ojas-io/src/checkpoint.rs:18`, `:55` |
| `CHECKPOINT_MAGIC` (`OJAS0001`), `CHECKPOINT_VERSION` | `ojas-core/src/checkpoint.rs:11`, `:13` |
| `open_nofollow` | `ojas-io/src/open.rs:245` |

From `ojas-examples/src/bin/io_safetensors.rs`:

<!--snippet:ojas-examples/src/bin/io_safetensors.rs#using_ojas_io_safetensors:rust-->
```rust
use ojas_io::{encode_f32_as, encode_safetensors, SafeTensors, StDtype, TensorOut};

let values = [1.0f32, -2.5, 0.1, 65504.0];
let bf = encode_f32_as(StDtype::BF16, &values).unwrap();
let hf = encode_f32_as(StDtype::F16, &values).unwrap();
let f = encode_f32_as(StDtype::F32, &values).unwrap();

let file = encode_safetensors(
    &[
        TensorOut {
            name: "b",
            dtype: StDtype::BF16,
            shape: &[2, 2],
            data: &bf,
        },
        TensorOut {
            name: "h",
            dtype: StDtype::F16,
            shape: &[4],
            data: &hf,
        },
        TensorOut {
            name: "f",
            dtype: StDtype::F32,
            shape: &[4],
            data: &f,
        },
    ],
    &[], // no metadata
)
.unwrap();

let st = SafeTensors::parse(&file).unwrap();
assert_eq!(st.info("b").unwrap().dtype, StDtype::BF16);
assert_eq!(st.info("h").unwrap().dtype, StDtype::F16);
let (shape, _) = st.read_f32_widened("b").unwrap();
assert_eq!(shape, vec![2, 2]);
```
<!--/snippet-->

**Gotchas.**

- Headers are capped (`MAX_HEADER_BYTES` is 100,000,000, `ojas-io/src/safetensors.rs:26`), duplicate keys and overlapping spans are refused, and JSON has a depth limit (README "Safety Invariants").
- Writers replace by rename, so a failed write leaves the previous file intact (`ojas-io/src/safetensors.rs:1218-1222`).
- bf16 and f16 decode exactly and encode with round-to-nearest-even; a quiet NaN round-trips bit for bit (`ojas-io/tests/half_float.rs:1-7`).
- `ojas-oracle` has its own, different `SafeTensors` type (`ojas-oracle/src/safetensors.rs:44`). Import from `ojas_io` unless you are writing a fixture loader.
- Checkpoint v1 is the on-disk schema for weights, moments, cursor and RNG; its field layout is in [checkpoint-v1.md](../checkpoint-v1.md). The schema is shared with other repos; for what that means for a change, see [specifications.md](specifications.md) and [for-ai-agents.md](for-ai-agents.md) (I did not verify their wording).

## 9. The C ABI and the Go API

**For.** Running the nanolab GPT from a Go process, in process: Go sends paths, ids and option records; the Rust engine holds each model on its device ([go/README.md](../../go/README.md), [ojas-capi README](../../ojas-capi/README.md), [ojas-gusset-engine README](../../ojas-gusset-engine/README.md)).

Shape of the boundary (verified): the Go package does not call a C function per operation. It submits **opcodes** with option records through gusset; `ojas-capi` decodes and dispatches them (`ojas-capi/src/engine.rs:44-73` defines `OP_LOAD` = 1 through `OP_SYSTEM_PROFILE` = 16, with op 2 retired as `OP_STEP_RETIRED`, and `OPCODES` at `:75` lists the 15 registered ones). The only `extern "C"` exports are in the staticlib crate: `ojas_set_heap_ceiling`, `ojas_set_model_root`, `ojas_engine_init`, `ojas_engine_reset`, `ojas_last_error_len`, `ojas_copy_last_error` (`ojas-gusset-engine/src/lib.rs:105`, `:113`, `:160`, `:185`, `:197`, `:208`; `rg` over `ojas-capi/src` and `ojas-gusset-engine/src` found no others). `ojas-gusset-engine` builds the `libgusset.a` archive (`ojas-gusset-engine/src/lib.rs:1-4`).

| Go entry point (`go/api.go`) | Line |
| :--- | :--- |
| `SetModelRoot`, `SetMemoryCeiling`, `SetHeapCeiling` | `:67`, `:726`, `:745` |
| `LoadModel`, `NewModel`, `Inspect`, `Free`, `Close` | `:249`, `:290`, `:267`, `:751`, `:762` |
| `NanolabTrainConfig`, `OpenTrainer`, `TrainStep`, `TrainStepTokens` | `:386`, `:415`, `:449`, `:458` |
| `SaveCheckpoint`, `Resume` | `:535`, `:549` |
| `LoadTokenizer`, `Tokenize`, `Detokenize`, `TokenID` | `:565`, `:573`, `:585`, `:618` |
| `GenerateIDs`, `GenerateGreedy`, `Generate` | `:649`, `:670`, `:683` |
| `SystemProfile` | `go/profile.go:157` |

From `go/example_test.go` (`Example_trainStep`):

<!--snippet:go/example_test.go#using_ojas_go_train:go-->
```go
cfg := ojas.NanolabTrainConfig("tokens.bin", 2, 8, 2, 7,
	ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 2, Total: 40})
id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{})
if err != nil {
	log.Fatal(err)
}
if err := ojas.OpenTrainer(ctx, id, cfg); err != nil {
	log.Fatal(err)
}
got, err := ojas.TrainStep(ctx, id) // StepResult{Loss, GradNorm, MatrixLR, AdamLR, Step, Tokens}
if err != nil {
	log.Fatal(err)
}
if err := ojas.Free(ctx, id); err != nil {
	log.Fatal(err)
}
if err := ojas.Close(ctx); err != nil {
	log.Fatal(err)
}
fmt.Printf("step %d tokens %d\n", got.Step, got.Tokens)
```
<!--/snippet-->

**Gotchas.**

- Every path is relative to the directory given to `SetModelRoot`; `..`, absolute paths and a symlinked final component are refused (ojas-capi README "Security invariants").
- Memory: each session draws from one process-wide ceiling (1 GiB unless `SetMemoryCeiling` raises it while no model is open); a `BudgetBytes` above it is `ErrCapacity`. `SystemProfile` (`go/profile.go:157`) suggests a figure from host RAM and cgroup limits.
- Metal and wgpu fail closed: a device that cannot open is the load's error, never a silent CPU session. CUDA (device 5) is refused (`go/api.go:96-107`, `ojas-capi/src/load.rs:54`).
- Errors are sentinels (`ErrCapacity`, `ErrNonFinite`, `ErrDeviceLost`, `ErrBusy`, `ErrPoisoned`, ...); a `ErrPoisoned` model needs `Resume` (go/README "Errors").
- The module pins Go 1.27 and gusset v0.0.2 (`go/go.mod:3`, `:5`). The Go tests need the Rust staticlib built first and `PKG_CONFIG_PATH` set (`.github/workflows/test.yml:226`).
- `catch_unwind` cannot catch aborts from infallible allocations or stack overflows (ojas-capi README "Security invariants"), so keep inputs bounded.

## 10. Clustering

**For.** Scaling-law e-means (`canonical_v1`) and a full-pass Lloyd k-means baseline on CPU SIMD/BLAS or Metal ([ojas-cluster README](../../ojas-cluster/README.md); the generic policy lives here per [modular-extensions.md](../modular-extensions.md)).

| What | Where |
| :--- | :--- |
| `emeans_fit`, `emeans_assign` (one-shot wrappers) | `ojas-cluster/src/session.rs:635`, `:647` |
| `EmeansEngine`, `EmeansSession` (streaming) | `ojas-cluster/src/session.rs:43`, `:183` |
| `EmeansConfig`, `ClusterDevice`, `CpuMath`, `BatchLaw` | `ojas-cluster/src/lib.rs:86`, `:65`, `:41`, `:53` |
| `lloyd_fit`, `LloydConfig` | `ojas-cluster/src/lloyd.rs:75`, `:15` |
| `fit_cpu`, `CpuPool` | `ojas-cluster/src/cpu.rs:2638`, `:616` |

From `ojas-examples/src/bin/extras.rs`:

<!--snippet:ojas-examples/src/bin/extras.rs#using_ojas_cluster_cpu:rust-->
```rust
use ojas_cluster::{fit_cpu, CpuMath, CpuPool, EmeansConfig};
use ojas_core::{Budget, Tensor};

let budget = Budget::new(1 << 24);
let rows = [
    0.0f32, 0.0, 0.1, -0.1, -0.1, 0.1, 5.0, 5.0, 5.1, 4.9, 4.9, 5.1,
];
let x_f32 = Tensor::from_f32(&rows, &[6, 2], &budget).unwrap();
let cfg = EmeansConfig::new(2);

let pool_pinned = CpuPool::new(Some(2)).unwrap();
let fit = fit_cpu(&pool_pinned, &x_f32, None, &cfg, CpuMath::Fast, &budget).unwrap();
assert_eq!(fit.centroids.shape(), &[2, 2]);
```
<!--/snippet-->

**Gotchas.**

- `ClusterDevice` never falls back across devices (`ojas-cluster/src/lib.rs:63-64`). The default is CPU with `CpuMath::Fast` (`ojas-cluster/src/lib.rs:76-83`).
- With an explicit thread count, `CpuMath::Fast` bypasses Accelerate and matches `CpuMath::DeterministicFma` bit for bit; unpinned Fast may use Accelerate on macOS (test comment at `ojas-cluster/tests/cpu_and_lloyd.rs:398-399`, which states only the pinned case; the unpinned-Accelerate half is inferred).
- `EmeansConfig::new(k)` defaults to 2.6 epochs, seed 42 and captured assignments (`ojas-cluster/src/lib.rs:107-124`). Pass an explicit `Budget`; clustering allocates from it.
- The Metal path needs macOS with the `metal` feature; its tests are in `ojas-cluster/tests/metal_and_session.rs`, which also checks that a streaming session equals `emeans_fit` (DevMap: line 469).

## 11. The oracle and parity fixtures

**For.** Golden numbers ojas is checked against with no Python or PyTorch at test time. Fixtures were exported from torch once and are committed; the generator scripts live in `ojas-oracle/python/` ([ojas-oracle README](../../ojas-oracle/README.md)).

| What | Where |
| :--- | :--- |
| `ParityModel` trait (`configure`, `forward`, `grads`, `train`) | `ojas-oracle/src/parity.rs:254-298` |
| `check_tensors`, `check_curve`, `check_curve_with`, `check_autocast_divergence` | `ojas-oracle/src/parity.rs:204`, `:574`, `:579`, `:665` |
| `tiny_init`, `tiny_forward`, `tiny_grads` | `ojas-oracle/src/golden.rs:371`, `:443`, `:512` |
| Fixtures: tiny GPT, GQA/sliding-window variants, sampler goldens, encoder backward, SAM and Gemma ops | `ojas-oracle/fixtures/`, `ojas-oracle/src/variants.rs`, `sam_fixtures.rs`, `gemma_golden.rs` |

To run a model against the gates you implement `ParityModel` and pass it to the gate functions in `parity.rs` (the exact runner entry point I did not trace, inferred); the real adapter is `impl<B: Backend> ParityModel for Device<B>` in `ojas-model/tests/oracle_parity.rs:252`, and the oracle's own tests use replay doubles (`ojas-oracle/tests/parity_gates.rs:116`, `ojas-oracle/tests/variants.rs:146`). A new adapter must override `configure` for any spec other than the tiny one: the default refuses it (`ojas-oracle/src/parity.rs:260-269`).

**Gotchas.**

- A fixture is evidence only for the shape and settings it was exported at. The tiny fixtures are MHA with full causal attention, which is why the GQA and sliding-window variants exist (README).
- Several suites read optional large fixtures through environment variables (`OJAS_SAM_FIXTURES`, `OJAS_SAM_WEIGHTS`, README); a missing fixture is a skip or a refusal depending on the test, so read the output, not just the exit code.
- The golden tests use pinned tolerances, not bit equality, for cross-framework comparisons; the tolerance and measured error belong to the test and its dated report ([status.md](../status.md)).

## 12. SIMD and device crates

**ojas-simd** is the Fast-tier f32 GEMM (NEON, AVX2+FMA, a portable fallback, and Accelerate on macOS). `ojas-cpu` is the Exact tier and the reference ([README](../../ojas-simd/README.md)).

| What | Where |
| :--- | :--- |
| `sgemm_tile` (strided tile GEMM), `sgemm_tile_with`, `sgemm_tile_scratch` | `ojas-simd/src/lib.rs:361`, `:417`, `:400` |
| `sgemm_accelerate`, `ssyrk_accelerate` | `ojas-simd/src/lib.rs:473`, `:519` |
| `Backend` (detected kernel), `backend_name` | `ojas-simd/src/lib.rs:260`, `:322` |
| `SimdError` | `ojas-simd/src/lib.rs:109` |

From `ojas-examples/src/bin/extras.rs` (C = 10 + 3 x 4 accumulates; without accumulate it overwrites):

<!--snippet:ojas-examples/src/bin/extras.rs#using_ojas_simd_gemm:rust-->
```rust
use ojas_simd::sgemm_tile;

let mut c = [10.0f32];
sgemm_tile(1, 1, 1, &[3.0], 1, 1, &[4.0], 1, 1, &mut c, 1, true).unwrap();
assert_eq!(c, [22.0]);
sgemm_tile(1, 1, 1, &[3.0], 1, 1, &[4.0], 1, 1, &mut c, 1, false).unwrap();
assert_eq!(c, [12.0]);
```
<!--/snippet-->

The bits of an output element depend only on that element's inputs and `k`, so splitting M and N across threads does not change results provided every tile passes the full `k` (`ojas-simd/src/lib.rs:345-348`). The scratch buffer is per thread and sized to the largest call that thread made (`ojas-simd/src/lib.rs:350-355`).

**ojas-device** enumerates devices, probes the host, and plans memory ([README](../../ojas-device/README.md)).

| What | Where |
| :--- | :--- |
| `Device`, `DeviceInfo`, `DeviceError`, `probe` | `ojas-device/src/lib.rs:46`, `:56`, `:64`, `:140` |
| `probe_system`, `SystemProfile`, `probe_pressure` | `ojas-device/src/system.rs:58`, `:36`, `:197` |
| `ResourcePolicy`, `ResourcePlan::derive` | `ojas-device/src/plan.rs:17`, `:65`, test usage at `:432-436` |
| `available_disk_bytes`, `measure_bandwidth` | re-exported at `ojas-device/src/lib.rs:27-32` |

<!--snippet:ojas-examples/src/bin/extras.rs#using_ojas_device_plan:rust-->
```rust
use ojas_device::{
    Device, HostMemory, MemoryArchitecture, MemoryProbe, MemoryReport, ResourcePlan,
    ResourcePolicy, SystemProfile,
};

struct NoGpu;
impl MemoryProbe for NoGpu {
    fn kind(&self) -> Device {
        Device::Cpu
    }
    fn memory_bytes(&self) -> MemoryReport {
        MemoryReport::Unknown
    }
}

let mut profile = SystemProfile::from_memory(HostMemory::all_unknown());
profile.architecture = MemoryArchitecture::Unified;
let plan = ResourcePlan::derive(&ResourcePolicy::new(10), &profile, &[] as &[NoGpu]);
assert!(!plan.shared_budget);
```
<!--/snippet-->

**Gotchas.**

- A probe returns `Known(n)` or `Unknown`; nothing is filled from a table (ojas-device README). Treat `Unknown` as unknown, not zero.
- `DeviceError` distinguishes "feature not compiled", "no device" and "device present but a step failed"; there is no silent fallback (README; `ojas-device/src/lib.rs:64`).
- The plan's thread counts are advice, not spawn caps (`ojas-device/src/plan.rs:63`). Critical memory pressure plans a budget of 0 (`ojas-device/src/plan.rs:66-70`).
- Fast-tier results are compared to Exact at a stated tolerance, never bitwise (section 2).

## Where to go next

- Something fails or looks unsupported: [limitations-and-known-issues.md](limitations-and-known-issues.md).
- The contracts behind these APIs (checkpoint v1, adapter layout, error kinds, determinism): [specifications.md](specifications.md).
- Working in the repo as an agent (navigation, gates, what not to touch): [for-ai-agents.md](for-ai-agents.md).
- Why the pieces are shaped this way: [why-ojas.md](why-ojas.md).
