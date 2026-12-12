# Why ojas

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page says what problem ojas targets, the rules it holds itself to and where the code enforces each one, what it deliberately does not do, how it splits work with tessl, sparsl and gusset, and what is true today. Where a statement comes from a doc rather than code it is marked. The other guide pages are listed in [README.md](README.md).

## The problems it targets

ojas states its goal in one sentence: a Go or Rust caller can train and serve the nanolab GPT without Python (`docs/framework-design.md:9`). The rest follows from what that needs.

| Problem | What ojas does about it | Evidence |
| :--- | :--- | :--- |
| A training run that gives different bits on a different machine or thread count cannot be debugged or compared | `Numerics::Exact` fixes the order of every reduction; the CPU backend's result does not depend on thread count | `AGENTS.md:50-54`; test `the_thread_count_does_not_change_a_bit`, `ojas-cpu/tests/spatial.rs:733` |
| A GPU backend that quietly runs on the CPU invalidates every benchmark and every claim about the GPU | A backend that cannot run an op returns an error; device probing never turns "no GPU" into a CPU device | `AGENTS.md:47-49`; `ojas-device/src/lib.rs:133-140` |
| Out-of-memory kills the process, often mid-step | Allocations are charged to a `Budget` first and refused, not clamped | `ojas-core/src/budget.rs:289`; `AGENTS.md:55-57` |
| Each backend validates shapes differently, so a malformed call fails differently per device | Pure `*_dims` validators run before a backend reserves memory or dispatches | `ojas-core/src/shapes.rs:1-7` |
| A Go service wants to train and serve a model without a Python runtime or IPC | The Rust engine runs in the Go process through gusset; Go sends paths, token ids and options | `go/README.md:3` |
| "It matches PyTorch" is usually asserted, not tested | Golden fixtures exported from torch gate the model and the backward passes, with no Python at test time | `ojas-oracle/README.md:1-3` |

## Design principles, and where each is enforced

Each principle below is a rule a change must keep (`AGENTS.md:45`). The "Enforced by" column names code; the "Caveat" column names where the claim is narrower than the slogan.

| Principle | Enforced by | Caveat |
| :--- | :--- | :--- |
| No silent fallback | `OjasError::Unsupported { op, detail }` (`ojas-core/src/error.rs:98`); wire device ID 5 (CUDA) is internally reserved and `LoadModel`, `NewModel` and `Resume` refuse it (`go/ffi.go`, `ojas-capi/src/load.rs`); `require_kind` returns `DeviceMismatch` when kinds differ (`ojas-device/src/lib.rs:127`) | The rule is stated for GPU backends. It is a convention each backend follows, not a type-level guarantee (inferred) |
| Exact numerics are bit-identical | `Numerics` has `Exact` as its enum default (`ojas-core/src/backend.rs:40-45`); parallel passes split whole rows, never a sum (`AGENTS.md:50-54`) | `Exact` is the enum default, not every backend's default: `MetalBackend` is constructed with `Numerics::Fast` (`ojas-metal/src/backend.rs:301`, documented at `:51`). On Metal, Exact bit-identity with the CPU holds only when no value is subnormal, because the Apple GPU path flushes subnormals to zero (`ojas-core/src/backend.rs:59-65`, citing tessl card ft-02eec315), and Metal `Exact` covers only a listed set of GEMMs while still reporting `Exact` (`ojas-metal/src/backend.rs:305-339`). On the CPU, cross-entropy's `ln` comes from the platform libm, so loss bits match across thread counts, not across platforms (`ojas-core/src/backend.rs:31-35`). See [specifications.md](specifications.md#3-numerics) for the full scope |
| Budgets refuse, they never clamp | `Budget::try_reserve` charges the whole ancestor chain and returns `OjasError::CapacityExceeded { requested, cap, live }` (`ojas-core/src/budget.rs:289`, `ojas-core/src/error.rs:43`) | Before refusing, and only when the request could ever fit, `try_reserve` asks each registered trim handler to free cache and retries the charge after each handler that freed something (`ojas-core/src/budget.rs:296-310`). Allocations outside the budget are not covered: `docs/architecture.md:103` notes `vec!`, `format!` and `thread::spawn` can still abort |
| Validate at the boundary | `ojas_core::shapes` validators read only dtype and shape and are called before budget or dispatch (`ojas-core/src/shapes.rs:1-7`); `ojas-wgpu` calls them (`ojas-wgpu/src/backend.rs:798`); the CPU refuses non-finite operands with `OjasError::NonFinite` (`ojas-cpu/src/validate.rs:25`) | Validators do not check placement, NaN, token-id ranges or device limits; those stay with each backend (`ojas-core/src/shapes.rs:27-30`) |
| Safe Rust | `#![forbid(unsafe_code)]` in `ojas-core` (`lib.rs:9`), `ojas-cpu` (`:67`), `ojas-autograd` (`:11`), `ojas-metal` (`:18`), `ojas-wgpu` (`:14`), `ojas-capi` (`:13`), `ojas-model` (`:20`) and others | `ojas-simd` and `ojas-device` use `deny` and allow `unsafe` blocks (`ojas-simd/src/lib.rs:69`, `ojas-device/src/lib.rs:10`); `ojas-hip` lifts `forbid` when its device feature is on (`ojas-hip/src/lib.rs:16`); `ojas-gusset-engine` is the C ABI and holds `unsafe` (`AGENTS.md:74-82`; the crate sets no lint, `rg` of its `lib.rs` finds neither). Release builds keep `overflow-checks = true` (`Cargo.toml`, `[profile.release]`) |
| Evidence-backed claims | Docs label claims verified, reported, inferred or unverified (`docs/status.md:5-9`); `AGENTS.md:175` has a "Claims and evidence" section; `docs/data/test-runs.json` labels its own counts "UNVERIFIED PROVENANCE" (`docs/data/test-runs.json:7`) | A convention for authors; nothing mechanical stops an unlabelled claim. Several docs are stale, see [README.md](README.md#doc-drift-noticed) |

`OjasError` is `#[non_exhaustive]` and says why: a `match` outside `ojas-core` needs a wildcard arm that fails closed, so an unknown error is never success (`ojas-core/src/error.rs:12-17`). The variants (`ojas-core/src/error.rs:18-110`) are `Shape`, `Dtype`, `OutOfRange`, `NonFinite`, `UnsupportedHeadDim`, `CapacityExceeded`, `Poisoned`, `DeviceLost`, `WaitTimeout`, `Backend`, `Unsupported` and `Placement`; their contracts are on [specifications.md](specifications.md).

## What a violation looks like to a caller

| You see | It means | Where it is defined |
| :--- | :--- | :--- |
| `OjasError::CapacityExceeded { requested, cap, live }` | The request would pass a configured cap, or the allocator refused it; the cap is not lowered to fit | `ojas-core/src/error.rs:41-47` |
| `OjasError::Unsupported { op, detail }` | This backend does not run the op; nothing ran on the host instead | `ojas-core/src/error.rs:98` |
| `OjasError::DeviceLost { backend, detail }` | The device can no longer run work; loss is permanent, open a new backend | `ojas-core/src/error.rs:49-60` |
| `OjasError::WaitTimeout { .. }` | A bounded wait ran out; the work is slow, not faulted, and the call is retryable only at the next sync point | `ojas-core/src/error.rs:61-88` |
| `OjasError::Shape` or `Dtype` with the op name | A validator refused the call before any budget was taken, with the same variant on every backend | `ojas-core/src/shapes.rs:1-7` |

The `WaitTimeout` rule matters in practice: if the work was already committed, do not run the closure again, call `sync` until it returns `Ok` (`ojas-core/src/error.rs:61-73`).

## Scope: training first

ojas is "the universal, training-first framework" (`AGENTS.md:29-34`). What that means in the code:

- **One model definition, two executors.** `ojas-model` defines the nanolab GPT once; it is recorded on the autograd tape for training and run eagerly for decoding (`ojas-infer/README.md`, `docs/framework-design.md:35`).
- **Training loop pieces live in ojas, not in extensions.** Shape validation, autocast, budget accounting, optimizer scalar formation, the `Tape` and the loop live once in `ojas-core` and the crates above it (`AGENTS.md:63-73`). tessl says the same from its side (`../tessl/AGENTS.md:28`).
- **One provider seam for fine-tuning.** `StepProvider` in `ojas-core/src/step.rs:292` is what a training loop drives; the Qwen3.5 route trains through `TapeStepProvider` on CPU and Metal (`AGENTS.md:26`, `docs/status.md:90`).
- **Inference is supported but is not the product.** ojas does sampling and eval; Mac inference engines (prefill, decode, ICB, quantization, KV caches) are tessl's product (`AGENTS.md:63-73`).

### Non-goals and not-yet

The repository has no section titled "non-goals". The list below is built from explicit statements, and each line says whether the source calls it a decision or only says it is absent.

| Item | Status | Evidence |
| :--- | :--- | :--- |
| Mac inference engines inside ojas | Decision: they belong in tessl | `AGENTS.md:63-73` |
| A second kernel source for ops tessl already has | Decision: call tessl's kernel, do not add an ojas `.metal` file | `AGENTS.md:63-73` |
| Dense tensors or autograd inside sparsl | Decision | `../sparsl/AGENTS.md`, "No Dense Framework Duplication" |
| PNG and JPEG decoding | Decision E4: std-only readers, no decoder crate | `docs/data-formats.md:3-4` |
| Python at test time | Stated property of `ojas-oracle` (inferred as a goal) | `ojas-oracle/README.md:1-3` |
| A Windows build | Absent: no CI job builds Windows (inferred non-goal) | `README.md:25` |
| A HIP `Backend` | Planned, not done (owner record of 2026-10-08) | `docs/backends.md:165` |
| CUDA from the Go API | Reserved and refused | `go/api.go:96-100` |
| Training CNNs and ViTs | Not yet; vision cards are open | `README.md:66` (the "CNN, ViT" row of the model table) |

## The ecosystem and who owns what

```
ojas  (this repo)   tensors, Budget, OjasError, Backend trait, shape validators, autocast,
                    Tape, optimizers, training loops, IO, CPU reference, wgpu, HIP, Go API
  |-- tessl         Metal 4 runtime, SharedBuf allocator, Metal kernels, Mac inference engines
  |-- sparsl        sparse formats, SpMV, affine scans, event-driven simulation (no ojas link in code)
  `-- gusset        in-process Go/Rust FFI bridge (separate repo, used by ojas-capi and the Go client)
```

| Project | Owns | Does not own | Evidence |
| :--- | :--- | :--- | :--- |
| ojas | Tensors, `Budget`, `OjasError`, the `Backend` trait, validators, the tape, training loops, safetensors/JSON/NPY IO and checkpoints | Metal kernels, Mac inference engines, sparse formats | `docs/architecture.md:13`, `docs/modular-extensions.md` (role matrix, §1), `docs/io-ownership.md:11` |
| tessl | Metal 4 runtime, `SharedBuf` unified-memory allocator, canonical Metal kernels (`DEP_TESSL_KERNELS`), hand-tuned Qwen3.5 and other Mac inference | Optimizer scalars, gradient clipping policy, LR schedules, tape, checkpoint and IO schemas | `../tessl/AGENTS.md:1-30`, `ojas-metal/build.rs:46` |
| sparsl | Deterministic CSR/CSC, SpMV, affine prefix scans, LIF updates, fail-closed device selection | Dense tensors, autograd, optimizer state, model parameters | `../sparsl/AGENTS.md:13-30` |
| gusset | The runtime contract for running a Rust engine inside a Go service | Anything model-specific | `../../devtools/gusset/README.md`, `../../devtools/gusset/docs/choosing.md:1` |

### How the pieces link, as the manifests say

- **tessl to ojas, both directions.** `ojas-metal`, `ojas-qwen35` and `ojas-cluster` take tessl as a path dependency (`ojas-metal/Cargo.toml:22`, `ojas-cluster/Cargo.toml:21`), optional behind a `metal` feature in `ojas-metal` (`ojas-metal/Cargo.toml:14`). tessl depends back on `ojas-core` and `ojas-io` (`../tessl/Cargo.toml:126-127`). `AGENTS.md:36-43` adds that cargo reads tessl's manifest even off macOS, so the checkout is needed on every OS.
- **IO is ojas's.** tessl re-exports `ojas_io::npy` and `ojas_io::safetensors` (`../tessl/src/lib.rs:272,285`) and deleted its own parsers (`docs/io-ownership.md:13-17`, the line counts there are a doc claim, unverified here).
- **sparsl is not linked.** No ojas manifest depends on sparsl (`rg -uu` over `Cargo.toml` files, build and backup directories excluded, found no match), and sparsl's `Cargo.toml` has no ojas dependency (it names ojas only in its description and keywords, `../sparsl/Cargo.toml:6,11`). `docs/modular-extensions.md:98-101` describes sparse recompute masks and gradient pruning against ojas; no code in either repository implements that (inferred from the same search). Treat it as a plan.
- **gusset.** `ojas-capi` depends on gusset by path (`ojas-capi/Cargo.toml:11`); `go/go.mod` and `go/gusset.pc` point at it (`AGENTS.md:38`).
- **Memory.** On Apple silicon the two share memory through `ojas_core::MappedBuffer` (`ojas-core/src/hal.rs:419`), which tessl's `SharedBuf` implements (`../tessl/AGENTS.md:1-30`); the zero-copy upload path is described in `docs/modular-extensions.md` §3 (not re-verified here).

### Why separate checkouts

`docs/modular-extensions.md` §2 gives four reasons: independent compile cycles (tessl needs the Xcode Metal toolchain, ojas builds on Linux and macOS), different hardware targets, separate benchmarking, and separate release cadence. Those are the repo's stated rationale, not something measured here. The cost is real: ojas cannot build from a git worktree because its path dependencies break (`AGENTS.md:41-42`), and `scripts/check_siblings.sh` exists to check the layout.

## The Rust and Go split

- **Rust owns the engine**: numerics, memory, autograd, kernels. The engine crates are mostly `forbid(unsafe_code)` (table above).
- **Go owns the host application**: the `github.com/bharathvbcr/ojas/go` package sends model paths, token ids and options and gets losses and ids back; the Rust side holds weights, trainer and tokenizer per model id (`go/README.md:3`, `ojas-capi/README.md:3`).
- **The seam is a C ABI over gusset.** `ojas-gusset-engine` builds `libgusset.a` that cgo links (`ojas-gusset-engine/README.md:3`); the Go module targets Go 1.27 (`go/go.mod:3`) and the workspace Rust 1.100 (`Cargo.toml`, `rust-version`).
- **Gusset caps overhead; it does not remove it.** Its own adoption guide says so, and says that for calls doing very little work plain Go or cgo is the better choice (`../../devtools/gusset/docs/choosing.md:20-25` and the work-per-call crossover at `:55-59`; read the guide before putting a tiny op behind it). For ojas the calls are whole training steps, so the crossing cost is amortised (inferred).
- **Panics do not cross.** The README claims panic-isolation boundaries (`README.md`, "Zero-IPC Multi-Language Bindings"); the profile pins `panic = "unwind"` so the libraries cannot abort (`Cargo.toml`, `[profile.dev]`). `ojas-gusset-engine/src/lib.rs` wraps its entry points in `catch_unwind` (for example `:114`, `:162`), but whether every opcode is covered was not verified here.

## Relationship to PyTorch

ojas does not wrap or replace PyTorch's whole surface. It targets the subset training and inference of its model needs (`docs/pytorch-parity-plan.md:40`, "The PyTorch features that training and inference actually need") and treats PyTorch as an oracle, not a dependency.

- **Oracle fixtures.** `ojas-oracle` holds the tiny nanolab GPT exported from torch on CPU in fp32, GQA and sliding-window variants, sampler goldens and 31 encoder-backward golden cases (`ojas-oracle/README.md:4-30`). Tests read them without Python (`ojas-oracle/README.md:1-3`); the generating scripts are in `ojas-oracle/python/`.
- **Gates by trait.** A model under test implements `ParityModel`; the runners fix the fixture, batch and tolerance so a caller cannot loosen a gate (`ojas-oracle/src/parity.rs:3-6`). The CPU gates assume sequential sums like torch's CPU kernels; a device backend sums in another order and is held to a looser stated tolerance (`ojas-oracle/src/parity.rs:11-13`).
- **Where it is exercised.** Forward, loss and logits on CPU (`ojas-model/tests/oracle_parity.rs:364`), and trainer parity on Metal (`:705`) and wgpu (`:720`). I did not run these.
- **Throughput comparisons.** The CPU and GPU benchmarks against torch are [bench-cpu-vs-torch.md](../bench-cpu-vs-torch.md) and [bench-gpu-vs-torch.md](../bench-gpu-vs-torch.md); the latter says it is a series of dated rounds and that the code and `bench/results/` supersede it (`docs/bench-gpu-vs-torch.md:3`). This page quotes no timing.
- **Honest limit.** The parity plan's rows are mostly as recorded 2026-10-01 and only rows 20-24 were re-derived on 2026-11-01 (`docs/pytorch-parity-plan.md:3-4`).

## Questions this page does not settle

- Whether every backend honours each principle for every op. That is per-op and lives in [op-coverage.md](../op-coverage.md), which dates its own cells; this page checked only the enforcement points cited above.
- Whether Exact is bit-identical across machines in practice. The only thread-count test cited here is one CPU test (`ojas-cpu/tests/spatial.rs:733`); I did not run it, and I did not look for a cross-machine test.
- Whether the Go API's panic isolation covers every opcode (see the Rust and Go section).
- How fast any of it is. This page quotes no timing; use [bench-plots.md](../bench-plots.md) and read each result folder's own README.

## Where it stands today

Everything here is a pointer with its provenance; the pages named are the canonical sources.

- **What runs.** [README.md](../../README.md) lists what runs and what does not (`README.md:68` onward) and has a model-by-backend table that says "yes" only where a test constructs that backend and runs that model, read at bfc24e5 and not re-run (`README.md:59`). Per-op coverage is [op-coverage.md](../op-coverage.md), read at c172510 with later re-checks (`docs/op-coverage.md:181`).
- **CUDA.** A private CUDA extension exists outside this repository and is not part of it; ojas never depends on it.
- **Test counts.** [docs/data/test-runs.json](../data/test-runs.json) is the single source for counts; its counts come from one recorded run at one commit, whose logs are kept outside the repository. [status.md](../status.md) was recorded 2026-10-01, its change tables were extended to 2026-11-16, and its test counts were re-recorded 2026-12-05 (`docs/status.md:3`).
- **Benchmarks.** [bench-plots.md](../bench-plots.md) charts every result folder; it warns several runs were taken under heavy load and show direction, not a verdict (`docs/bench-plots.md:7`).
- **Gates at HEAD (reported, not re-run by me).** The root report `BUILD_REPORT-g22-2026-11-22.md` (a local session report at the repo root; gitignored, `.gitignore:166` (`/BUILD_REPORT*`), so not in a clone) says main d405669 fails its own `ci_local` bench-charts check (and a site gate) because a merge added a `bench/results/` folder without regenerating `docs/bench-plots.md`, and that a fix is on branch `gp/g22-postland` (c9393da), unmerged, with a green run on it that waived skipped toolchains. See [limitations-and-known-issues.md](limitations-and-known-issues.md).
- **Working tree.** This page was read against HEAD plus the uncommitted edits present on 2026-11-22; anything those edits change may differ in a clean clone.

## Doc drift noticed

| Doc | Says | Code says |
| :--- | :--- | :--- |
| `docs/modular-extensions.md:98-101` | sparsl masks gate ojas recompute and prune gradients | no code links the two repos (above) |
| `AGENTS.md:37` | ojas needs tessl on every OS | consistent (no drift): `ojas-metal/Cargo.toml:22` makes it optional only behind the `metal` feature, but cargo still reads the manifest to resolve the workspace, as `AGENTS.md` says (the off-macOS resolution claim was not tested here) |
