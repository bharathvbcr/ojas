# ojas guide

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

ojas is a training-first Rust framework with an in-process Go API: tensors, a reverse-mode autograd tape, optimizers, training loops, data, checkpoints and IO, behind one `Backend` trait with in-tree CPU reference and wgpu backends plus an external Metal backend (`ojas-metal` in `github.com/bharathvbcr/tessl`; HIP is a copy probe, not a `Backend`) (`AGENTS.md:6-43`, `ojas-core/src/backend.rs:2935`). `gusset` (`ffi/gusset`, in-process Go/Rust FFI bridge) lives inside this repository as a workspace member, while `tessl` (`github.com/bharathvbcr/tessl`, Apple Silicon Metal 4 extension and Mac inference engine, home of `ojas-metal`, `ojas-cluster-metal`, and `ojas-qwen35-metal`) and `sparsl` (`github.com/bharathvbcr/sparsl`, sparse and scan compute extension) are external repositories with a strict one-way dependency graph (`gusset <- ojas <- tessl`; `AGENTS.md:29-43`, `docs/modular-extensions.md`). A private CUDA extension exists outside this repository and is not part of it; ojas never depends on it. This directory is the guide set; the per-topic reference docs it points at live one level up in `docs/`.

## The guide set

| Page | Covers |
| :--- | :--- |
| [why-ojas.md](why-ojas.md) | Why ojas exists, its principles, scope and non-goals, the ecosystem and where it stands |
| [getting-started.md](getting-started.md) | Checkout layout, toolchains, first build and first run |
| [using-ojas.md](using-ojas.md) | Feature guide for Rust and Go callers |
| [specifications.md](specifications.md) | The contracts: errors, budgets, shapes, numerics, checkpoints |
| [limitations-and-known-issues.md](limitations-and-known-issues.md) | What does not work, what is unverified, known red gates |
| [for-ai-agents.md](for-ai-agents.md) | How a coding agent should navigate, change and verify this repo |

`docs/handbook/` is collected by `scripts/sitegen` under the `handbook` category and published under `site/reference/`. (`docs/guide/` is gitignored, `.gitignore:175`; the Apple silicon survey `docs/guide/apple-ml-stack.md` lives there as a local, untracked page.)

## Reading paths

### (a) Application developers using ojas from Rust or Go

1. [why-ojas.md](why-ojas.md): what the guarantees are (no silent fallback, Exact numerics, refusing budgets) so you know what to rely on.
2. [getting-started.md](getting-started.md): single-clone repository layout (`ffi/gusset` is a workspace member; `tessl` and `ojas-metal` live in external `github.com/bharathvbcr/tessl`; `git worktree` works natively), toolchains, first build, and first run (`README.md:477`, `AGENTS.md:29-43`).
3. [using-ojas.md](using-ojas.md), then the Go client page [go/README.md](../../go/README.md) (the in-process API: `LoadModel`, `OpenTrainer`, `TrainStep`, `SaveCheckpoint`, `go/api.go:249,415,449,535`).
4. [specifications.md](specifications.md) for the error variants you must handle, and [limitations-and-known-issues.md](limitations-and-known-issues.md) before you depend on a backend.
5. Reference: [backends.md](../backends.md) (which device selector does what), [checkpoint-v1.md](../checkpoint-v1.md), [data-formats.md](../data-formats.md), [dtype-policy.md](../dtype-policy.md).

### (b) ML and systems engineers extending ojas (backends, kernels, models)

1. [why-ojas.md](why-ojas.md) and [modular-extensions.md](../modular-extensions.md): who owns what, and why an extension must not duplicate generic logic.
2. [architecture.md](../architecture.md), [shape-contract.md](../shape-contract.md), [framework-design.md](../framework-design.md): the `Backend` trait, the `*_dims` validators and the one-block-two-executors model design.
3. [op-coverage.md](../op-coverage.md): one row per `Backend` method and backend, the map to extend.
4. The "Adding a `Backend` method" section of [AGENTS.md](../../AGENTS.md) (`AGENTS.md:94`) and the crate READMEs below.
5. Verification: [pytorch-parity-plan.md](../pytorch-parity-plan.md) and [ojas-oracle](../../ojas-oracle/README.md) for the parity gates, [WORKFLOWS.md](../WORKFLOWS.md) for the fast loops.
6. For Metal work, [tessl's docs index](https://github.com/bharathvbcr/tessl/blob/main/docs/README.md); for sparse work, [sparsl's README](https://github.com/bharathvbcr/sparsl/blob/main/README.md).

### (c) AI coding agents

1. [for-ai-agents.md](for-ai-agents.md) first, then [AGENTS.md](../../AGENTS.md) in full: its "Invariants a change must keep" section (`AGENTS.md:45`) is the contract a change is judged against.
2. [limitations-and-known-issues.md](limitations-and-known-issues.md): do not claim a feature that this page lists as refused or unverified.
3. Treat every doc in `docs/` as a claim and the code as the source. Several docs carry a "Historical" banner; the index below repeats each banner.

## Map of the docs

Groups follow the `docCategory` map in `scripts/sitegen/main.go:59-72`. A "Historical" or "Superseded" note is the doc's own banner, copied from its opening. Counts and benchmark numbers are deliberately not repeated here; follow the link.

### Design and contracts

| Doc | What it is |
| :--- | :--- |
| [architecture.md](../architecture.md) | Technical architecture, memory model, execution graphs and invariants; opens with the ojas, tessl, sparsl ecosystem section |
| [framework-design.md](../framework-design.md) | Approved design of the framework layer (`ojas-model`, device trainer, checkpoint, Go/C API), items 1-13 landed |
| [shape-contract.md](../shape-contract.md) | The pure `*_dims` validators in `ojas_core::shapes` that every backend calls before reserving budget; status dated 2026-10-01 |
| [dtype-policy.md](../dtype-policy.md) | Dtype v1: f32 default storage and compute, precision transitions, epsilon constants |
| [op-coverage.md](../op-coverage.md) | Op coverage for the nanolab default GPT, with one row per `Backend` method and a model-by-backend table (cell contents read at c172510 and bfc24e5 per its own notes) |
| [backends.md](../backends.md) | Device architecture: who selects the device, the per-backend table, the Go device selectors; survey date 2026-10-01 with later edits |
| [checkpoint-v1.md](../checkpoint-v1.md) | Little-endian binary format for training state, parameters and optimizer moments |
| [adaptive-resources.md](../adaptive-resources.md) | Audit of host probing and resource planning, recorded 2026-10-02 on an M5 Pro, with verified/inferred/unverified labels |
| [data-formats.md](../data-formats.md) | The image dataset formats `ojas-data` reads (MNIST idx, CIFAR-10), std-only; PNG and JPEG are not supported |
| [adapter-checkpoint.md](../adapter-checkpoint.md) | Layout version 1 of the Qwen3.5 Tape LoRA adapter checkpoint that Lappi's converter reads |
| [modular-extensions.md](../modular-extensions.md) | Roles of ojas, tessl and sparsl, why separate checkouts, integration contracts, invariants across extensions (§3 sparse interop is not backed by code, see drift) |
| [io-ownership.md](../io-ownership.md) | Owner decision of 2026-11-01: ojas owns safetensors, JSON and NPY IO and checkpoints; tessl re-exports it |

### Status and plans

| Doc | What it is |
| :--- | :--- |
| [status.md](../status.md) | Status and verification matrix; recorded 2026-10-01, dated change tables extended to 2026-11-16, each table saying whether its suites were re-run |
| [status-archive-2026-10-05.md](../status-archive-2026-10-05.md) | Older test runs moved out of status.md; historical, not current counts |
| [baseline.md](../baseline.md) | The p0-env baseline recorded 2026-09-30: machine, toolchain and first suite results |
| [typed-storage-plan.md](../typed-storage-plan.md) | Plan and migration record for typed host storage (`HostData`); steps 1-3 landed, step 4 checked 2026-10-31 |
| [pytorch-parity-plan.md](../pytorch-parity-plan.md) | Which PyTorch features training needs and the work queue; rows 20-24 re-derived 2026-11-01, the rest as recorded 2026-10-01 |
| [unification-plan.md](../unification-plan.md) | Plan for ojas as the training framework and tessl as the Metal extension; banner: historical record dated 2026-11-16, parts since landed |
| [metal-deferred-faults.md](../metal-deferred-faults.md) | Metal deferred-fault contract, implemented in round 5; citations inside sections 1-8 have drifted (its own dated note) |
| [lappi-lora-mac-runbook.md](../lappi-lora-mac-runbook.md) | Runbook for the Lappi decision-model LoRA on the M5 Pro, dated 2026-10-17; its dated note lists what now exists |

### Benchmarks

| Doc | What it is |
| :--- | :--- |
| [bench-cpu-vs-torch.md](../bench-cpu-vs-torch.md) | Wall time of one forward, backward and AdamW step on CPU versus PyTorch CPU, on the `ojas-cpu/tests/torch_ref.rs` graph |
| [bench-gpu-vs-torch.md](../bench-gpu-vs-torch.md) | Paired A/B of the Metal and wgpu backends against PyTorch MPS; banner: a series of dated rounds, historical (2026-11-16) |
| [bench-plots.md](../bench-plots.md) | Generated charts for every `bench/results` folder; regenerate with `scripts/benchreport`; read each folder's own README before quoting a number |

### Audits

| Doc | What it is |
| :--- | :--- |
| [audit.md](../audit.md) | Structural defects found in peer codebases and the defenses codified in ojas |
| [audit-phase2.md](../audit-phase2.md), [audit-phase3.md](../audit-phase3.md), [audit-close.md](../audit-close.md) | Phase 2, Phase 3 and close audits recorded 2026-10-01; each carries a banner: historical, superseded |
| [audit-cpu-hot.md](../audit-cpu-hot.md) | CPU hot path for one step, read 2026-10-01; banner: superseded in part the same day |
| [audit-larger-step.md](../audit-larger-step.md) | Section times for a larger step (B=2, T=32, d=64); DevMap was stale when it was written |
| [audit-resources.md](../audit-resources.md) | Resource governor audit recorded 2026-10-01 with verified/reported/unverified rows |

### In `docs/` but not published by sitegen

| Doc | What it is |
| :--- | :--- |
| [WORKFLOWS.md](../WORKFLOWS.md) | Layered, fast-feedback development and verification loops (in `docSkip`, `scripts/sitegen/main.go:72`) |
| [web-and-domain.md](../web-and-domain.md) | The web portal, visual identity and domain layout, surveyed 2026-10-01 (in `docSkip`) |
| [docs/data/](../data/) | Machine-read data: `test-runs.json` carries the test counts that README, status.md and backends.md render |
| [docs/brand/](../brand/) | Brand assets, not markdown docs (not read for this index) |

### Reports

Session reports sit at the repository root: `BUILD_REPORT-g22-2026-11-22.md` (a local session report at the repo root; gitignored, `.gitignore:166-170`, so not in a clone) and `BUILD_REPORT-kw-2026-11-22.md` (a local session report at the repo root; gitignored, `.gitignore:166-170`, so not in a clone) (peer sessions may overwrite or rename root reports).

### Crates and other READMEs

Sitegen's "crates" category is one README per workspace member plus the project README, and it does not collect `bench` or `go`, whose READMEs are reached through GitHub links (`scripts/sitegen/main.go:266-298`). `ojas-train` and `ojas-test-support` are workspace members with no README (`Cargo.toml` members list; `ls` of both directories); `ojas-train/LAPPI-IMPORT.md` records the Lappi import instead.

| README | What it is |
| :--- | :--- |
| [README.md](../../README.md) | Project README: guarantees, what runs, model-by-backend table, quick start |
| [ojas-core](../../ojas-core/README.md) | Tensors, `OjasError`, budgets, dtypes, the checkpoint schema; std-only, `forbid(unsafe_code)` |
| [ojas-cpu](../../ojas-cpu/README.md) | CPU reference backend, both the Exact and Fast tiers |
| [ojas-simd](../../ojas-simd/README.md) | Fast-tier f32 GEMM (NEON, AVX2+FMA, optional Accelerate) |
| [ojas-autograd](../../ojas-autograd/README.md) | The reverse-mode tape and the f64 gradient-check oracle |
| [ojas-metal](https://github.com/bharathvbcr/tessl/blob/main/ojas-metal/README.md) | Metal 4 backend adapter over tessl (in `bharathvbcr/tessl`) |
| [ojas-wgpu](../../ojas-wgpu/README.md) | Portable WGSL backend through wgpu (Metal HAL on macOS, Vulkan elsewhere) |
| [ojas-hip](../../ojas-hip/README.md) | Optional ROCm/HIP memory and execution probe, feature-gated, not a `Backend` |
| [ojas-device](../../ojas-device/README.md) | Device kinds, host probing, memory planning, no silent CPU fallback |
| [ojas-kernels](../../ojas-kernels/README.md) | Backend-neutral kernel sources, launch geometry and a parity harness |
| [ojas-oracle](../../ojas-oracle/README.md) | Golden fixtures (fp64 rows, torch exports) that tests compare against, with no Python at test time |
| [ojas-io](../../ojas-io/README.md) | Hardened safetensors, checkpoint, strict JSON and NPY readers and writers, shared with tessl |
| [ojas-data](../../ojas-data/README.md) | Token streaming, image datasets, counter-based RNG, GPT-2 BPE |
| [ojas-model](../../ojas-model/README.md) | The nanolab GPT, init, execution graph, device trainer, checkpoint persistence |
| [ojas-infer](../../ojas-infer/README.md) | KV-cached decoding (`CpuGpt`, `DeviceDecoder`) and sampling |
| [ojas-qwen35](../../ojas-qwen35/README.md) | Host-neutral half of the Qwen3.5 route: config, names, groups, state format; no training step |
| [ojas-cluster](../../ojas-cluster/README.md) | Scaling-law e-means and Lloyd k-means on CPU SIMD and Metal |
| [ojas-capi](../../ojas-capi/README.md) | The opcode layer the Go API reaches through gusset |
| [ojas-gusset-engine](../../ojas-gusset-engine/README.md) | Builds the `libgusset.a` static library the Go client links |
| [go](../../go/README.md) | The Go client package `github.com/bharathvbcr/ojas/go` |
| [bench](../../bench/README.md) | Paired A/B benchmark of Metal and wgpu against PyTorch MPS |

## Extension & companion docs

`ffi/gusset` lives inside this repository; `tessl` (`github.com/bharathvbcr/tessl`) and `sparsl` (`github.com/bharathvbcr/sparsl`, optional) are external repositories (`AGENTS.md:29-43`):

- `tessl` docs index: [tessl/docs/README.md](https://github.com/bharathvbcr/tessl/blob/main/docs/README.md)
- `sparsl` README: [sparsl/README.md](https://github.com/bharathvbcr/sparsl/blob/main/README.md)

## Doc drift noticed

| Doc | Says | Code says |
| :--- | :--- | :--- |
| `docs/modular-extensions.md:98-101` | sparsl masks gate ojas recompute and prune ojas-autograd gradients | no `.rs` or `.go` file in ojas mentions sparsl, no ojas manifest depends on it, and sparsl's `src` does not mention ojas (`rg -uu`, build dirs excluded); these are aspirational |
