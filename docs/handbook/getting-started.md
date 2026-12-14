# Getting started with ojas

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page takes a developer from an empty directory to a built workspace, a first test, a selected backend, a first tensor op, a first training step in Rust and in Go, and a troubleshooting table. It links to the other guides instead of repeating them: [guide index](README.md), [why ojas](why-ojas.md), [using ojas](using-ojas.md), [specifications](specifications.md), [limitations and known issues](limitations-and-known-issues.md), [for AI agents](for-ai-agents.md).

Sibling repositories were read at tessl fba6fc0 (4 dirty files) and sparsl 27f0500 (clean). gusset is the local checkout at ../../devtools/gusset; its HEAD was not recorded.

The starter Rust and Go examples on this page are compiled and executed in CI (`ojas-cpu/examples/hello_tensor.rs`, `ojas-autograd/examples/landing_quickstart.rs`, `ojas-autograd/examples/handbook_autograd.rs`, `ojas-nn/examples/regression_mlp.rs`, `ojas-nn/examples/image_classifier.rs`, `ojas-model/examples/first_training_step.rs`, and `go/example_test.go`).

## 1. Prerequisites

| Need | Version or condition | Evidence |
| :--- | :--- | :--- |
| Rust | stable, at least 1.100, with `clippy` and `rustfmt` | `Cargo.toml:35` (`rust-version = "1.100"`); CI installs stable with those components (`.github/workflows/test.yml:63-65`) |
| Go | at least 1.27; CI uses the latest 1.27.x | `go/go.mod:3`; `.github/workflows/test.yml:42` (`GO_VERSION: "1.27.x"`) |
| macOS, for Metal | Apple silicon, macOS 26 or later, Xcode 26 with the Metal Toolchain component so that `xcrun -f metal` resolves; kernels compile with `-std=metal4.0` | `README.md:466`; `ojas-metal/build.rs:55`, `:60`; `../tessl/build.rs:8` names `xcodebuild -downloadComponent MetalToolchain` |
| Linux, wgpu without a GPU | `mesa-vulkan-drivers` and `libvulkan1` (lavapipe), plus `OJAS_WGPU_ALLOW_CPU_ADAPTER=1` | `README.md:467`; `ojas-wgpu/src/context.rs:227-229` |
| HIP (optional) | `hip` feature, off by default because the `hip-runtime-sys` build script panics without the HIP headers | `ojas-hip/src/lib.rs:11-12` |
| cargo-deny (optional) | only for `cargo deny check` | `README.md:468` |

- The Rust floor was 1.97 and the owner raised it to 1.100 on 2026-11-12, for ojas and tessl together (`AGENTS.md:166-169`, `Cargo.toml:30-35`).
- The Metal backend is macOS-only. Off macOS, or with the `metal` feature off, `ojas-metal` builds a stub whose `MetalBackend::new` returns `OjasError::Unsupported` (`ojas-metal/Cargo.toml:11-14`). `ojas-qwen35` is empty off macOS (`ojas-qwen35/Cargo.toml:18`).
- The versions above are read from manifests and CI, not from an installed compiler.

## 2. Quick start: standalone core (single repository)

Most contributors can clone **only `ojas`** into any directory and build and test all 15 portable core crates (`ojas-core`, `ojas-cpu`, `ojas-simd`, `ojas-autograd`, `ojas-oracle`, `ojas-data`, `ojas-io`, `ojas-infer`, `ojas-device`, `ojas-kernels`, `ojas-wgpu`, `ojas-hip`, `ojas-model`, `ojas-train`, `ojas-test-support`) immediately without `tessl` or `gusset` (`Cargo.toml:3-29`):

```bash
git clone https://github.com/bharathvbcr/ojas.git
cd ojas
./scripts/check_siblings.sh --core
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

- **Linked git worktrees work for standalone core crates.** Because none of the 15 default workspace members path-depends outside the repository, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `./scripts/check_siblings.sh --core` all work cleanly inside a linked git worktree (`scripts/check_siblings.sh:53-140`).
- **No silent CPU fallbacks.** Excluding `ojas-metal` and `tessl` from the default workspace never introduces a silent CPU fallback; portable GPU execution uses `ojas-wgpu`.

## 2a. Optional extensions: sibling workspace (`tessl` and `gusset`)

The five sibling-coupled crates (`ojas-metal`, `ojas-qwen35`, `ojas-cluster`, `ojas-capi`, `ojas-gusset-engine`) live in a separate workspace manifest at `siblings/Cargo.toml` and are listed in root `Cargo.toml`'s `exclude`. You only need sibling checkouts when working on Apple Silicon Metal 4 (`tessl`) or the C/Go FFI surface (`gusset`).

The sibling directories must keep these relative positions and names (`siblings/Cargo.toml`; CI reproduces the shape in `.github/workflows/test.yml:3-14`):

```text
$BASE/research/ojas        required   github.com/bharathvbcr/ojas
$BASE/research/tessl       optional   github.com/bharathvbcr/tessl    (Metal 4: ojas-metal, ojas-qwen35, ojas-cluster)
$BASE/devtools/gusset      optional   github.com/bharathvbcr/gusset   (C/Go FFI: ojas-capi, ojas-gusset-engine, go/)
$BASE/research/sparsl      optional   github.com/bharathvbcr/sparsl   (no ojas manifest depends on it)
```

### One-command sibling bootstrap

From a primary checkout placed at `$BASE/research/ojas`, run the idempotent bootstrapper to clone or update `tessl` and `gusset` at the pinned commits in `scripts/siblings.env` and verify the sibling workspace (`scripts/bootstrap_siblings.sh`):

```bash
./scripts/bootstrap_siblings.sh        # provisions ../tessl and ../../devtools/gusset, then runs check_siblings.sh --siblings
```

Then build or test the sibling workspace with `--manifest-path siblings/Cargo.toml`:

```bash
cargo clippy --manifest-path siblings/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path siblings/Cargo.toml --workspace --release -- --test-threads=1
```

What `./scripts/check_siblings.sh` checks:

1. `--core`: allows linked git worktrees, verifies every core workspace path dependency stays inside the repository, and runs `cargo metadata --locked --offline` on `Cargo.toml`.
2. `--siblings` (default): refuses a linked git worktree (detected as a `.git` file), resolves every `path = "..."` dependency across tracked manifests, reports each sibling's branch/HEAD/dirty state, and runs `cargo metadata --manifest-path siblings/Cargo.toml --locked --offline`.

### Why sibling-coupled crates cannot build from a git worktree

Linked git worktrees remain unsupported **only for sibling-workspace builds** (`siblings/Cargo.toml`), because `ojas-metal/Cargo.toml` path-depends on `../../tessl` and `tessl/Cargo.toml` path-depends back on `../ojas/ojas-core` (`scripts/check_siblings.sh:58-82`):

- From a nested worktree path, `../../tessl` resolves to nothing.
- Moved to a sibling depth where it does resolve, `tessl` pulls the primary checkout's `ojas-core` alongside the worktree's own `ojas-core`, causing a Cargo lockfile collision.
- Build and test sibling-coupled crates from the primary checkout; use linked worktrees freely for the 15 standalone core crates.

## 3. First build and first test

`AGENTS.md` "Commands" (`AGENTS.md:113-174`) is the source for this section. `npm test`-style guesses are not used.

### Set-up gate

```bash
./scripts/check_siblings.sh --core
cargo clippy --workspace --all-targets -- -D warnings
```

For the optional sibling workspace after `./scripts/bootstrap_siblings.sh`:

```bash
./scripts/check_siblings.sh --siblings
cargo clippy --manifest-path siblings/Cargo.toml --workspace --all-targets -- -D warnings
```

### Inner loop: `scripts/dev_fast_check.sh`

```bash
./scripts/dev_fast_check.sh                  # defaults to ojas-core
./scripts/dev_fast_check.sh ojas-cpu         # one or more crates
./scripts/dev_fast_check.sh --all            # whole workspace
./scripts/dev_fast_check.sh --skip-clippy ojas-core
```

The examples are the script's own header (`scripts/dev_fast_check.sh:6-15`). It runs `cargo check`, then `cargo clippy -D warnings`, then `cargo test --lib -- --nocapture` (`:99-125`). The flags are `--all`, `--check-only`, `--skip-clippy`, `--skip-tests` (`:40-65`, `:20-32`). The "< 15s" in its banner is the script's own claim for a small crate; it was not timed here (unverified).

### Full test commands

| Goal | Command | Source |
| :--- | :--- | :--- |
| One crate, as the status counts are taken | `cargo test -p ojas-model --release --no-fail-fast -- --test-threads=1` | `README.md:567` |
| Whole workspace | `cargo test --workspace --release --no-fail-fast -- --test-threads=1` | `AGENTS.md:120` |
| macOS without a Metal 4 GPU (what the macOS CI job runs) | `OJAS_ALLOW_NO_GPU=1 cargo test --workspace --release --exclude ojas-metal --no-fail-fast -- --test-threads=1` | `README.md:534` |
| Linux without a GPU (what the Linux CI job runs) | `OJAS_WGPU_ALLOW_CPU_ADAPTER=1 cargo test --workspace --release --no-fail-fast -- --test-threads=1` | `README.md:536` |
| Format | `./scripts/fmt_check.sh` (`--fix` to apply); never `cargo fmt --all`, which also formats tessl and gusset | `scripts/fmt_check.sh:6`, `:21`; `AGENTS.md:149`, `:157-158` |
| Other guards | `./scripts/check_tracked_targets.sh`, `./scripts/check_ignore_reasons.sh` | `AGENTS.md:150-151` |

The full suites take tens of minutes; the README says CI gives them 60 to 90 minutes (`README.md:489`). Do not copy pass counts from this page: [../status.md](../status.md) and [../data/test-runs.json](../data/test-runs.json) carry counts measured at stated commits.

### `scripts/ci_local.sh`: the local approximation of CI

`./scripts/ci_local.sh` is "a local approximation of [CI], not a copy" (`AGENTS.md:115-116`). Pass `--core-only` to run only the standalone core workspace gates without `tessl`, `gusset`, Go FFI, or `ojas-metal`. Before you start it:

- On macOS it looks for `mac_heavy.sh` at `OJAS_MAC_HEAVY`, then `../Lappi-decision/tools/mac_heavy.sh`, then `$HOME/Code/research/Lappi-decision/tools/mac_heavy.sh` (`scripts/ci_local.sh`). If `OJAS_MAC_HEAVY` is unset and no `Lappi-decision` wrapper is present, it prints an explicit `==> lock: UNLOCKED` notice and runs without a machine lock instead of exiting 1. If `OJAS_MAC_HEAVY` is explicitly set, it must be an absolute path to an executable file (exit 64 otherwise).
- `MAC_HEAVY_MAX_LOAD` defaults to 12 and the lock's wait is 4 h, after which it exits 76.
- Exit 0 means every gate ran and passed. **Exit 3 means a gate could not run** (gotip, the dated nightly or the MSRV toolchain is absent) and is not a pass. 64 is bad usage; otherwise a failed gate's own code. The waiver variable is `OJAS_CI_LOCAL_ALLOW_NOT_RUN`, with exact names `gotip`, `nightly`, `msrv`.
- On a Mac with a Metal 4 GPU (full mode, without `--core-only`) it also runs the real `ojas-metal` tests in `siblings/Cargo.toml`, which no CI job runs (`AGENTS.md:144-146`).
- Its MSRV step adds a second artifact set to the target directory; check free disk first.

For a quick check use `dev_fast_check.sh` instead.

## 4. Selecting a backend

A backend is a value implementing `ojas_core::Backend`. You choose by constructing it; there is no global switch. The rule everywhere: a GPU backend that cannot open returns an error and never falls back to the CPU (`README.md:37`; for Go, `go/api.go:79-81`).

| Backend | Crate | Constructor | Needs | Stands as |
| :--- | :--- | :--- | :--- | :--- |
| CPU, serial | `ojas-cpu` | `CpuBackend::new(budget)` (`ojas-cpu/src/backend.rs:116`) | nothing | reference backend |
| CPU, parallel | `ojas-cpu` | `CpuBackend::with_threads(budget, n)` (`:126`); 0 and over 1024 are refused | nothing | workers spawn on the first op large enough to split |
| Metal | `ojas-metal` | `MetalBackend::new(budget)` (`ojas-metal/src/backend.rs:283`) | macOS, a Metal 4 GPU, the Metal Toolchain at build | stub off macOS |
| wgpu | `ojas-wgpu` | `WgpuBackend::open(budget)` (`ojas-wgpu/src/backend.rs:587`) | a Vulkan, Metal or DX12 adapter | refuses a CPU adapter unless opted in |
| HIP | `ojas-hip` | `HipDevice::open` | the `hip` feature and ROCm | a copy probe, not a `Backend` (`ojas-hip/src/lib.rs:14-15`) |

The "needs" and "stands as" columns come from the cited doc comments; no backend was run for this page.

Through the `ojas` umbrella crate, host probing and memory planning are exposed under `ojas::device` (and re-exported in `ojas::prelude`):

```rust
use ojas::device::{probe, probe_system, ResourcePolicy};

let devices = probe();
let profile = probe_system();
let policy = ResourcePolicy::new(1 << 30);
```

**CUDA.** A private CUDA extension exists outside this repository and is not part of it; ojas never depends on it. CUDA is **not** reachable from Go: `DeviceCUDA` exists but every load refuses it by name (`go/ffi.go:73`, `go/api.go:96-100`, test `go/model_test.go:121`).

### Go device selectors

`LoadOptions.Device` takes `DeviceCPU` (the zero value), `DeviceCPUParallel` (reads `Threads`), `DeviceMetal`, `DeviceWgpu` and `DeviceCPUAuto` (the engine picks `Threads` from usable CPUs and any cgroup quota) (`go/api.go:76-91`, `:102-106`, `:194-198`).

### Environment variables that matter

Found with `RIPGREP_CONFIG_PATH= rg -uu` over `*.rs`, `*.go`, `*.sh`, excluding build output and `site/`.

| Variable | Read by | Effect | Evidence |
| :--- | :--- | :--- | :--- |
| `OJAS_ALLOW_NO_GPU` | **tests only**, not the library | If set (to anything, even empty), a test whose GPU backend fails to open prints one `SKIP:` line and passes; unset, it panics with "did not open (set OJAS_ALLOW_NO_GPU=1 to skip)". Do not set it on a machine whose GPU results you are reporting | `ojas-model/tests/common/mod.rs:38-58`; `README.md:485` |
| `OJAS_WGPU_ALLOW_CPU_ADAPTER` | `WgpuContext::open` (library) | Exactly `1` lets wgpu take a CPU adapter (lavapipe, SwiftShader). Unset or any other value refuses one. For GPU-less CI only | `ojas-wgpu/src/context.rs:228-230`, `:701-703`, `:1088-1095` |
| `OJAS_MAC_HEAVY`, `MAC_HEAVY_MAX_LOAD`, `OJAS_CI_LOCAL_ALLOW_NOT_RUN` | `scripts/ci_local.sh` | see section 3 | `scripts/ci_local.sh:26-37` |
| `TESSL_EVENT_WAIT_MS` | tessl's Metal wait budget (30 s by default) | surfaces in Go as `ErrTimeout` | `go/api.go:140-143` (quoted from that comment; tessl's code was not read, unverified) |
| `TESSL_SKIP_AOT`, `TESSL_PREBUILT_METALLIB`, `TESSL_METAL_WERROR` | tessl's build script | offline escape hatch for the Metal ahead-of-time compile, and a strict-warnings mode | `../tessl/build.rs:16-24` |

The other `OJAS_*` variables found (`OJAS_BENCH_*`, `OJAS_SAM_*`, `OJAS_GPT2_DIR`, `OJAS_BLESS_FIXTURE`, ...) are benchmark and fixture inputs for individual tests; they are not needed for set-up. See [using-ojas.md](using-ojas.md) and the bench docs.

## 5. Hello tensor (Rust)

Tensors are made against a `Budget`: an allocation over the cap returns an error instead of growing. `Budget::new(cap_bytes)` is at `ojas-core/src/budget.rs:81` and `Tensor::from_f32(data, shape, &budget)` at `ojas-core/src/tensor.rs:506`.

Through the `ojas` facade crate, one `use ojas::prelude::*;` brings all backend traits, `Tensor`, `Budget`, and `CpuBackend` into scope (callers depending directly on individual crates can use `ojas_core::prelude::*` and `ojas_cpu::prelude::*`):

```rust
use ojas::prelude::*;

let cpu = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
// y = x @ W^T, W is [out, in].
let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget()).unwrap();
let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget()).unwrap();
let y = cpu.linear_forward(&x, &w).unwrap();
assert_eq!(y.shape(), &[2, 2]);
assert_eq!(y.to_f32_vec().unwrap(), vec![1.0, 2.0, 4.0, 5.0]);
```

This snippet is compiled and run by `cargo test -p ojas --test facade` and `cargo run -p ojas --example quickstart` (and mirrors `ojas-cpu/tests/ops.rs:100-106`, run via `cargo test -p ojas-cpu --test ops --release`).

The same op is also a standalone example, `ojas-cpu/examples/hello_tensor.rs`: run it with `cargo run --release -p ojas-cpu --example hello_tensor`.

To run the same op elsewhere, construct another backend (section 4) with a `Budget` and call the same trait method. `ojas-model/tests/device.rs:75-87` shows the open-or-skip pattern for wgpu and Metal. What each backend implements is tabulated, with a read-at provenance, in [../op-coverage.md](../op-coverage.md).

## 6. First training step (Rust)

The entry point is `ojas_model::Trainer` (re-exported in `ojas::prelude`). `Trainer::new(backend, spec, &params, bin, cfg)` builds it and `step()` returns a `StepReport` with a `loss` (`ojas-model/src/trainer.rs:496` for `new`, `:744` for `step`; `ojas-model/tests/oracle_parity.rs:470` reads `.loss`). The tiny spec is `ModelSpec::tiny()` and its parameters come from `init_params(&spec, seed, &budget)`.

Through `ojas::prelude::*`, semantic aliases (`GptLrSchedule`, `GptTrainConfig`) avoid collisions with the step-loop trainer (`StepLoopLrSchedule`, `StepLoopTrainConfig` via `ojas::train::step_loop`) without manual `as` renames. Backend-neutral schedules are also re-exported under `ojas::schedule`. `token_bin` is a test helper (`ojas-model/tests/common/mod.rs:1216`) that writes a deterministic headerless token file and opens it:

```rust
use ojas::prelude::*;

let schedule = GptLrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
let cfg = GptTrainConfig::nanolab(2, 32, 2, 1337, schedule);   // batch, seq, accum, data seed, schedule
let params = init_params(&ModelSpec::tiny(), 7, &Budget::new(1 << 30)).unwrap();
let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
let (_tmp, bin) = token_bin(20_000, 256);                   // test helper
let mut t = Trainer::new(backend, ModelSpec::tiny(), &params, bin, cfg).unwrap();
let report = t.step().unwrap();                             // one step; report.loss
```

Without the test helper, a self-contained starter loop from `ojas-model/examples/first_training_step.rs` (generates a temporary synthetic headerless `u16` token file and cleans it up):

```rust
use ojas_core::{Budget, Numerics};
use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
use ojas_data::TokenBin;
use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

let spec = ModelSpec::tiny();
let params = init_params(&spec, 7, &Budget::new(1 << 30)).unwrap();
let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);

// Write a temporary synthetic headerless u16 token file.
let mut bytes = Vec::with_capacity(4_096 * 2);
let mut tok = 1u32;
for i in 0..4_096 {
    tok = if i % 97 == 0 { (i as u32 / 97 * 31 + 7) % 256 } else { (5 * tok + 3) % 256 };
    bytes.extend_from_slice(&(tok as u16).to_le_bytes());
}
let path = std::env::temp_dir().join(format!("ojas-starter-{}.bin", std::process::id()));
std::fs::write(&path, &bytes).unwrap();
let bin = TokenBin::open_headerless(&path).unwrap();

let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
let cfg = TrainConfig::nanolab(2, 32, 2, 1337, schedule);   // batch, seq, accum, data seed, schedule
let mut trainer = Trainer::new(backend, spec, &params, bin, cfg).unwrap();
let report = trainer.step().unwrap();                       // one step; report.loss
let _ = std::fs::remove_file(&path);
assert!(report.loss.is_finite());
```

- In `checkpoint.rs` the config also sets `tokenizer_hash` and `git_sha` by struct update (`checkpoint.rs:33-39`) because that test writes checkpoints. `ojas-model/src/trainer.rs:1341-1357` builds the same trainer from `TrainConfig::nanolab(2, 32, 1, 1337, schedule)` without them. `nanolab` is at `ojas-model/src/trainer.rs:157`.
- For your own data, `TokenBin::open_headerless(path)` reads a headerless `u16` file (`ojas-model/src/trainer.rs:1352`).
- `Numerics::Exact` is the reproducible contract: bits do not depend on thread count, tiling or machine; `Numerics::Fast` is the CPU default (`ojas-cpu/src/backend.rs:97-107`, doc block of `CpuBackend`).
- Verified by `cargo test -p ojas --test facade` and `cargo test -p ojas-model --release --test checkpoint -- --test-threads=1`.
- Run it directly with `cargo run --release -p ojas-model --example first_training_step` (or run the checkpoint suite with `cargo test -p ojas-model --release --test checkpoint -- --test-threads=1`).
- Save, drop and resume bit for bit is the subject of `ojas-model/tests/checkpoint.rs:1-4` and [../checkpoint-v1.md](../checkpoint-v1.md).

What trains on which backend is in the README's "Model coverage by backend" table (`README.md:59-66`, read at bfc24e5 per the README, tests not re-run there).

### Composable models with `ojas-nn`

For custom PyTorch-style architectures (MLPs, CNNs, or any `Module` written once for both `Tape` training and `Eval` inference), use [`ojas-nn`](../../ojas-nn/README.md). `ojas-nn` ships composable layers (`Linear`, `Conv2d`, `LayerNorm`, `RmsNorm`, `GroupNorm`, `BatchNorm2d`, `Sequential`), named parameter storage (`ParamStore`), stateful optimizers (`AdamW`, `Sgd`, `Muon`), and a generic `Trainer`.

Run the two CPU examples directly (both run in CI):

```bash
cargo run --release -p ojas-nn --example regression_mlp
cargo run --release -p ojas-nn --example image_classifier
```

See [`ojas-nn/examples/regression_mlp.rs`](../../ojas-nn/examples/regression_mlp.rs), [`ojas-nn/examples/image_classifier.rs`](../../ojas-nn/examples/image_classifier.rs), and [using-ojas.md](using-ojas.md) for the full `ojas-nn` API tour.

### First inference step (Rust)

KV-cached decoding and sampling are re-exported from the umbrella crate under `ojas::infer` (and `ojas::prelude`). Verified by `cargo test -p ojas --test facade`:

```rust
use ojas::infer::{CpuGpt, GenerateConfig, KvCache, SamplingConfig};
use ojas::prelude::*;

let budget = Budget::new(1 << 28);
let spec = ModelSpec::tiny();
let params = init_params(&spec, 7, &budget).unwrap();
let mut eval = Eval::new(CpuBackend::new(budget.clone()));
let weights = ojas::model::bind(&mut eval, &spec, &params).unwrap();
let model = CpuGpt::new(&spec, &weights).unwrap();
let mut cache = KvCache::for_model(&model, spec.max_seq, &budget).unwrap();
let cfg = GenerateConfig {
    sampling: SamplingConfig::greedy(),
    seed: 77,
    max_new_tokens: 8,
    stop_tokens: Vec::new(),
};
let tokens = model.generate(&[1, 2, 3, 4], &mut cache, &cfg).unwrap();
```

## 7. Go: build libgusset.a, then train

The Go package `github.com/bharathvbcr/ojas/go` links the Rust engine in process. `ojas-gusset-engine` builds a static library named `gusset` (`ojas-gusset-engine/Cargo.toml:10-14`), and cgo links `-lgusset` through pkg-config (`go/gusset.pc`).

### Build and test

Requires `./scripts/bootstrap_siblings.sh` first (section 2a).

```bash
# 1. Build the umbrella Rust static library archive (debug profile, writes to target/debug/libgusset.a)
cargo build --manifest-path siblings/Cargo.toml -p ojas-gusset-engine

# 2. Run the Go tests with pkg-config linking against target/debug/libgusset.a
cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...
```

Source: `README.md:577-580` and `go/README.md:174-177`. What the code confirms:

- `-a` is mandatory because Go's build cache does not track `libgusset.a` (`README.md:584`). Not reproduced here (unverified as an experiment).
- `go/gusset.pc` sets its `libdir` to `<prefix>/target/debug` and links Apple frameworks, so it assumes the debug profile and macOS. On Linux use `PKG_CONFIG_PATH="$PWD/linux"`: `go/linux/gusset.pc` links glibc libraries and also reads `target/debug`.
- The build tag is `gusset_pkgconfig` (`go/api.go:55`).

### Hello Go

Mirrors `ExampleTrainStep` in `go/example_test.go`. Register `defer ojas.Close(ctx)` before `defer ojas.Free(ctx, id)` so Go's LIFO defer order frees the model before shutting down the engine:

```go
ctx := context.Background()
if err := ojas.SetModelRoot(ctx, "./models"); err != nil { log.Fatal(err) }
defer func() { _ = ojas.Close(ctx) }()

// A nanolab safetensors file. DeviceMetal and DeviceWgpu fail closed: no device
// means an error, never a CPU model. The zero value of Device is DeviceCPU.
id, err := ojas.LoadModel(ctx, "init.safetensors", ojas.LoadOptions{Device: ojas.DeviceCPU})
if err != nil { log.Fatal(err) }
defer func() { _ = ojas.Free(ctx, id) }()

cfg := ojas.NanolabTrainConfig("tokens.bin", 2, 8, 2, 7,
	ojas.Schedule{Kind: ojas.ScheduleCosine, Warmup: 2, Total: 40})
if err := ojas.OpenTrainer(ctx, id, cfg); err != nil { log.Fatal(err) }
res, err := ojas.TrainStep(ctx, id)
if err != nil { log.Fatal(err) } // errors.Is(err, ojas.ErrNonFinite), ErrCapacity, ...
fmt.Printf("step %d loss %.4f\n", res.Step, res.Loss)
```

Verified by `go/example_test.go` (`ExampleTrainStep`), which copies the checked-in fixture model (2 layers, d 16, vocab 64; `go/api_test.go:22-27`) and a synthetic `tokens.bin` under a temporary model root.

Before a real run:

- **Paths are relative to the model root** and may not escape it; `../x` and absolute paths are refused (`go/api_test.go:143-151`).
- **Memory.** `BudgetBytes` defaults to 1 GiB, and every model's budget draws from a process-wide ceiling (1 GiB by default, `SetMemoryCeiling`). A budget above the ceiling is `ErrCapacity` at load; raise the ceiling first, which is refused while a model is open (`go/api.go:198-203`, `:711-714`; `go/README.md:45-70`).
- **Devices.** The README example uses `DeviceMetal`. Choose from section 4.
- The C ABI is `ojas-capi` ([../../ojas-capi/README.md](../../ojas-capi/README.md)). The wire format and error mapping belong in [specifications.md](specifications.md).

## 8. Troubleshooting

Each row names where the message or behavior comes from. Rows marked (inferred) are a reading of the code and were not reproduced.

| Symptom | Cause | Fix | Evidence |
| :--- | :--- | :--- | :--- |
| `MISSING  <manifest> -> <path>` from `check_siblings.sh --siblings`, or cargo reports a missing manifest | A sibling is absent or misplaced | Run `./scripts/bootstrap_siblings.sh` from `$BASE/research/ojas` (or use standalone core crates with `cargo test --workspace`) | `scripts/bootstrap_siblings.sh`; `scripts/check_siblings.sh` |
| "parsed N path dependencies but NONE of them leaves this repository" | The script's parser stopped matching the sibling paths | Fix the parser; do not ignore it | `scripts/check_siblings.sh` |
| "This is a linked git worktree" | You ran `--siblings` from a worktree | Use `./scripts/check_siblings.sh --core` for core crates, or use the primary checkout for `siblings/Cargo.toml` | `scripts/check_siblings.sh` |
| `package collision in the lockfile: packages ojas-core ...` | tessl pulls the primary's `ojas-core` beside the worktree's own | same | `scripts/check_siblings.sh:70-72` |
| "cargo cannot resolve this workspace. The layout checks above passed" | A dependency version mismatch, not layout | Read the cargo error printed above that line | `scripts/check_siblings.sh:219-225` |
| Build errors on an older compiler | The workspace needs Rust 1.100 or newer | Update stable (inferred); compare `rustc --version` with `Cargo.toml:35` | `Cargo.toml:30-35`; CI's msrv job reads that field (`.github/workflows/test.yml:293-298`) |
| A script or tool finds no test binary under `target/<profile>/deps/` | Rust 1.100 moved cargo's build-dir layout: test and bench binaries are `target/<profile>/build/<pkg>/<hash>/out/<name>-<hash>` with no `deps/`; build-script output is `build/<pkg>/<hash>/run/{stdout,stderr}` | Find binaries with `--message-format=json` or the `Executable ... (path)` lines, never a `deps/` glob | `AGENTS.md:170-173` |
| The tessl or ojas-metal build fails at the Metal compile | The Metal Toolchain component is missing, or `xcrun -sdk macosx metal` was used | `xcodebuild -downloadComponent MetalToolchain`; use `xcrun metal` with an explicit `-isysroot` | `../tessl/build.rs:8-12`; `ojas-metal/build.rs:6-7`, `:54-56` |
| A test panics "Metal device did not open (set OJAS_ALLOW_NO_GPU=1 to skip)" | No Metal device (a VM or hosted runner) | Run on a GPU Mac, or set the variable only if you are not claiming GPU results | `ojas-model/tests/common/mod.rs:57`, `:66-68` |
| wgpu: "refusing CPU adapter <name>; set OJAS_WGPU_ALLOW_CPU_ADAPTER=1 to allow one (GPU-less CI only)" | The only adapter is software (lavapipe, SwiftShader) | Install a real driver, or set the variable to exactly `1` in CI | `ojas-wgpu/src/context.rs:1088-1095`; rule at `:701-703` |
| wgpu: `request_adapter: ...` | No adapter at all | `WgpuBackend::open` returns `DeviceError::NoDevice` (`kind: Vulkan`); on Linux install `mesa-vulkan-drivers` and `libvulkan1` | `ojas-wgpu/src/lib.rs:91-96`; `ojas-wgpu/src/context.rs:1086`; `README.md:467` |
| `DeviceError::NotCompiled` from `HipDevice::open`, or a build panic with `--features hip` | The `hip` feature is off; with it on, `hip-runtime-sys`'s build script panics without HIP headers | Leave it off unless ROCm and its headers are installed | `ojas-hip/src/lib.rs:3-12` |
| Go: stale behavior after a Rust change | cgo links `target/debug/libgusset.a` and the build cache does not see it change | `cargo build -p ojas-gusset-engine` then `go test -a` | `README.md:584`; `go/gusset.pc` |
| Go: pkg-config cannot find `gusset` | `PKG_CONFIG_PATH` does not name the directory with the `.pc` file | `PKG_CONFIG_PATH="$PWD"` from `go/` (macOS), `"$PWD/linux"` (Linux) | `README.md:580`, `:584` |
| Go: `LoadModel` error naming CUDA | `DeviceCUDA` is refused by name | Use CPU, CPUParallel, Metal or wgpu | `go/api.go:96-100`; `go/model_test.go:121` |
| Go: `ErrCapacity` at load | `BudgetBytes` is above the process memory ceiling (1 GiB default) | `SetMemoryCeiling` before any model is open | `go/api.go:198-203` |
| Go: `ErrTimeout` | A device wait ran out of its budget; the model is usable | Retry the call, but do not re-issue work the device already accepted | `go/api.go:140-151` |
| `ci:local INCOMPLETE`, exit 3 | gotip, the dated nightly or the MSRV toolchain is missing | Install it, or name it in `OJAS_CI_LOCAL_ALLOW_NOT_RUN` if you accept the gap | `scripts/ci_local.sh:10-13`, `:26-28` |
| `ci_local.sh` on a Mac prints `==> lock: UNLOCKED` | No `mac_heavy.sh` found in `Lappi-decision` | Expected on machines without `Lappi-decision`; set `OJAS_MAC_HEAVY` to an absolute path to opt into a machine lock | `scripts/ci_local.sh` |

## 9. Where to go next

- Feature tour and API usage: [using-ojas.md](using-ojas.md).
- Contracts (numerics, budgets, errors, checkpoint): [specifications.md](specifications.md), [../checkpoint-v1.md](../checkpoint-v1.md), [../dtype-policy.md](../dtype-policy.md).
- What does not work yet: [limitations-and-known-issues.md](limitations-and-known-issues.md).
- Per-backend op coverage: [../op-coverage.md](../op-coverage.md); test status: [../status.md](../status.md).
- Rules for agents working in the repo: [for-ai-agents.md](for-ai-agents.md), [../../AGENTS.md](../../AGENTS.md).

## Doc drift noticed

| Doc | Says | Code says |
| :--- | :--- | :--- |
| `go/README.md:177`, `README.md:580`, `go/api.go:55` | `go test` with `-v` and no timeout; `-timeout 15m`; `-timeout 10m` | Three spellings of one command, not a bug; `ci_local.sh` uses 20 minutes (`AGENTS.md:135`) |

## Claims not verified

- `TESSL_EVENT_WAIT_MS` semantics and the gusset checkout's HEAD were not read.
- "< 15s" for `dev_fast_check.sh` and "60 to 90 minutes" for CI are the script's and README's own statements.
- `Lappi-decision` being absent on a plain clone is inferred from the lookup list.
- DevMap was not used: the symbols were checked with `rg` (with `-uu` for the env-var search), and an absence of any variable is not claimed.
