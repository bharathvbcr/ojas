# AGENTS.md

Guidance for coding agents (and people) changing ojas. The README says what
ojas is; this file says how to change it without breaking what it promises.

## Layout

ojas is a Cargo workspace (`Cargo.toml` lists the members) plus a Go module
in `go/`.

| Crate | Role |
|---|---|
| `ojas-core` | The API: `Tensor`, `OjasError`, `Budget`, the `Backend` trait, the shape validators (`*_dims`), autocast, the checkpoint schema |
| `ojas-cpu` | CPU reference backend; the `Numerics::Exact` contract lives here |
| `ojas-simd` | Fast-tier f32 GEMM micro-kernels (NEON, AVX2+FMA, optional Accelerate) |
| `ojas-autograd` | The reverse-mode `Tape` and the gradcheck helpers (`central_diff`, `gradients_match`) |
| `ojas-metal` | The Metal extension adapter over tessl: it maps `Backend` ops onto tessl's runtime, allocator and kernels (GPU code is macOS-only; a stub elsewhere). New Mac inference engines belong in tessl, not here |
| `ojas-wgpu` | Portable GPU backend (WGSL through wgpu) |
| `ojas-hip` | A copy probe, not a `Backend`; its device feature is off unless requested |
| `ojas-device` | Explicit device selection, never a silent CPU fallback |
| `ojas-kernels` | Shared launch geometry, kernel sources and a backend parity harness |
| `ojas-oracle` | Reference fixtures (f64 rows, torch goldens) and the parity gates |
| `ojas-io`, `ojas-data` | Safetensors and checkpoint IO; token loaders and the BPE tokenizer |
| `ojas-model`, `ojas-train`, `ojas-infer` | The nanolab GPT, its trainer and recipes (`ojas-train` re-exports the `StepProvider` contract that `ojas-core/src/step.rs` defines), and decoding (`CpuGpt` on the CPU, `DeviceDecoder` on any `Backend`) |
| `ojas-capi`, `ojas-gusset-engine` | The in-process C/Go surface; the static library cgo links |
| `ojas-qwen35` | Host-neutral Qwen3.5 route: config reader, tensor names, optimizer groups, state-directory format (no step; Metal training is the Tape via `TapeStepProvider`) |
| `ojas-cluster` | Scaling-law e-means and Lloyd's k-means on CPU SIMD/Accelerate, and on Metal through tessl behind the default `metal` feature (macOS only) |

Direction & Modular Extensions: ojas is the universal, training-first framework,
and tessl and sparsl are its canonical modular extensions:
- `tessl`: dedicated Apple Silicon Metal 4 extension and Mac inference engine (unified memory allocator, MPP TensorOps, and Metal compute kernels for `ojas-metal`).
- `sparsl`: dedicated Sparse Computing extension (deterministic SpMV, CSR/CSC matrix representations, affine prefix scans, event-driven simulation, and sparse recompute masks).
See `docs/modular-extensions.md` and `docs/architecture.md` for full rationale and contracts.

External dependencies:
- `tessl` (github.com/bharathvbcr/tessl): Apple Silicon Metal 4 extension. Pinned by Git revision in `[workspace.dependencies]` (`Cargo.toml`) and scoped to `[target.'cfg(target_os = "macos")'.dependencies]` in `ojas-metal`, `ojas-qwen35`, and `ojas-cluster`. `[patch.crates-io]` maps `ojas-core` and `ojas-io` to the active checkout or linked git worktree.
- `gusset` (github.com/bharathvbcr/gusset): in-process FFI bridge. Pinned by Git revision in `[workspace.dependencies]` (`Cargo.toml`) for `ojas-capi` and `ojas-gusset-engine`, synchronized with the Go module version in `go/go.mod`.
- `sparsl` (github.com/bharathvbcr/sparsl): Sparse computing extension. Optional: no ojas manifest depends on it.
- `ojas-cuda` (private repository): an optional CUDA extension that builds on this workspace from outside. ojas never depends on it: no manifest, test, script or doc here may require it, and CUDA code, kernels and reports stay there.
No sibling checkouts are required on any OS, and linked git worktrees are supported. `./scripts/check_siblings.sh` validates tracked path dependencies and locked Cargo resolution. For local co-development across repositories, use an untracked `.cargo/config.toml` patch override or `go.work` rather than editing tracked manifests.

## Invariants a change must keep

- **No silent fallback.** A GPU backend that cannot run an op returns
  `OjasError::Unsupported` (or another explicit error). It never computes on
  the host behind the caller's back.
- **Exact means bit-identical.** Under `Numerics::Exact`, every reduction
  runs in a fixed, documented order, and the bits do not depend on the
  thread count, the tiling or the machine. Parallel passes split whole rows
  and never split a sum. Write gathers, not scatters: no atomics, and no two
  threads writing one value.
- **Budgets refuse, they never clamp.** Outputs and scratch are charged to
  the `Budget` before they are allocated. Going over is
  `OjasError::CapacityExceeded`.
- **Validate at the boundary.** Shapes and dtypes are checked by the pure
  `ojas_core::*_dims` validators before a backend reserves or dispatches, so
  every backend refuses a malformed call with the same variant and op name.
  The CPU backend refuses non-finite operands with `OjasError::NonFinite`
  instead of propagating them; new ops follow it.
- **No generic logic in an extension; no duplicate kernels.** Extensions provide
  dedicated compute substrates (`tessl` for Metal 4, `sparsl` for sparse
  computing). Shape and dtype validation, autocast, budget accounting, optimizer
  scalar formation, the `Tape` and the training loop live once, in ojas-core and
  the crates above it. A backend extension (`ojas-metal`, `ojas-wgpu`, `ojas-hip`)
  only maps a `Backend` op onto its device. Do not add an ojas
  `.metal` kernel where tessl already has one: call tessl's. Where both repos
  already carry the same op, converging them is a numerics decision (math mode,
  reduction order, fault word) that needs its own parity gate. Mac inference
  engines (prefill/decode, ICB, quantization, KV caches) are tessl's product;
  ojas does sampling and eval only.
- **Safe Rust.** Most library crates set `#![forbid(unsafe_code)]` in
  `lib.rs`. `ojas-hip` lifts it only under its device feature. `ojas-simd` and `ojas-device` set `#![deny(unsafe_code)]` and
  allow `unsafe` blocks where they need them; `ojas-gusset-engine` (the C
  ABI) and `ojas-qwen35` set neither lint, and `ojas-gusset-engine` contains
  `unsafe` blocks. Keep new code safe, and keep `unsafe` inside those
  crates. Release builds keep `overflow-checks = true`, so size
  arithmetic should be checked and refuse, not panic.
  The one sanctioned exception outside these crates is in the sibling tessl
  checkout, not in this workspace: tessl's `SharedBuf` (`src/shared_buf.rs`)
  carries a single audited `unsafe impl Send + Sync` over a pooled
  `StorageModeShared` Metal buffer (host pointer, length, retained
  `MTLBuffer`), so CPU threads can read and write the bytes a Metal kernel
  uses without a copy. It is guarded by per-buffer fences on tessl's commit
  timeline (`last_use` / `last_write` stamps set at bind time, whole-buffer
  leases, poison checked on every fence). ojas code reaches shared memory only
  through tessl's safe `SharedBuf` API; `ojas-core` and `ojas-metal` stay
  `#![forbid(unsafe_code)]` and must not add their own `unsafe impl Send` or
  `Sync` for a device buffer.

## Adding a `Backend` method

1. Add it to the `Backend` trait in `ojas-core/src/backend.rs`, with a
   default that refuses with `OjasError::Unsupported`.
2. Add it to `with_backend_methods!` in the same file. Every forwarding
   wrapper is generated from that list. The `the_method_list_names_every_trait_method`
   test fails if the list and the trait disagree.
3. Add it to the test harness lists in that file (`every_call_reaches`, and
   `default_framework_ops_refuse_and_sync_succeeds` if the default refuses),
   and to the call table in `ojas-model/tests/reach/mod.rs`.
4. Give `ojas-core/src/autocast.rs` an override that states its bf16 policy
   (rounded operands, f32-kept gradients, or passed through).
5. Put the shape validator in `ojas-core` and the CPU implementation in
   `ojas-cpu`. Check it against an independent f64 reference or a torch
   fixture, and check that the thread count does not change a bit.
6. If the op has a gradient, add the `Tape` record and op in
   `ojas-autograd/src/tape.rs`, plus a test that the tape's gradients equal
   the backward calls chained by hand.

## Commands

`.github/workflows/test.yml` is what CI runs; `./scripts/ci_local.sh` is a
local approximation of it, not a copy. They share the tracked-targets and
sibling-layout self-tests, fmt (`fmt_check.sh`), the tracked-targets guard,
the `#[ignore]`-reason check (`check_ignore_reasons.sh`),
`cargo clippy --workspace --all-targets`,
`cargo test --workspace --release --no-fail-fast -- --test-threads=1`,
`cargo deny check`, the MSRV check, `cargo check -p ojas-hip --all-targets`
(not on macOS locally), the `sitegen` and `benchreport plots` `-check` runs
(CI on Linux only, `test.yml:233-240`; `ci_local.sh:317-321` on whichever OS
it runs on), and `go test` against `libgusset.a`.

`ci_local.sh` runs, and CI does not: `check_siblings.sh` itself
(`ci_local.sh:237`; CI runs only its self-test, `test.yml:89-99`), the
`parity_check`, `gotip_simd` and `ci_local` self-tests and, on macOS,
`bench/run_paired_test.sh` (`:245-249`), `ojas-simd` tests and clippy,
with Accelerate on macOS (`:288-295`), `simd_bench.sh` on the dated nightly
(`:298`), the `benchreport` unit test (`:320`), `gotip.sh` (`:329`),
`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` (`:350`) and
`cargo clippy -p ojas-metal --no-default-features --all-targets` (`:360`).
It runs `go test` once, with a 20 minute timeout, on the local OS (`:325`).
`gotip`, the nightly and the MSRV toolchain are optional there: a missing one
makes the run end `ci:local INCOMPLETE` (exit 3), not pass.

`test.yml` runs, and `ci_local.sh` does not: software Vulkan and
`OJAS_WGPU_ALLOW_CPU_ADAPTER=1` for the wgpu tests (`:67-72`, `:127`); the
whole `macos` job (`:133-192`: clippy, tests with `--exclude ojas-metal` and
`OJAS_ALLOW_NO_GPU=1`, and an `ojas-metal` `--no-run` build); `go test` on
both Linux and macOS (`:194-248`); and the cargo-deny action (`:329-352`,
where `ci_local.sh` runs the installed `cargo deny`). On a Mac with a Metal 4
GPU `ci_local.sh` also runs the real `ojas-metal` tests, which no CI job runs
(Linux builds a stub, macOS excludes it).

```sh
./scripts/fmt_check.sh            # rustfmt over the ojas packages only (--fix to apply)
./scripts/check_tracked_targets.sh
./scripts/check_ignore_reasons.sh   # every #[ignore] carries a reason
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release -- --test-threads=1
cargo deny check                  # deny.toml: licenses, advisories, bans, sources
go run scripts/sitegen/main.go -check            # after editing any docs/*.md or crate README
go run scripts/benchreport/main.go plots -check  # after adding bench/results
```

- Don't use `cargo fmt --all`: it also formats the tessl and gusset path
  dependencies.
- The site under `site/` is generated from the markdown. Edit the markdown,
  then run `go run scripts/sitegen/main.go` to regenerate it; never edit the
  HTML by hand.
- Test counts quoted in `README.md` and `docs/status.md` come from
  `docs/data/test-runs.json`. Update the data, not the prose.
- The MSRV is `rust-version` in `Cargo.toml`: 1.100. It was 1.97, gusset's
  floor; on 2026-11-12 the owner set it to 1.100 for this repository and
  tessl, and gusset's own floor moved there too. CI's `msrv` job reads the
  field and builds every target with that toolchain.
- Rust 1.100 moved Cargo's build-dir layout: test and bench binaries are
  `target/<profile>/build/<pkg>/<hash>/out/<name>-<hash>` (no `deps/`), build
  script output is `build/<pkg>/<hash>/run/{stdout,stderr}`. Find binaries with
  `--message-format=json` or the `Executable ... (path)` lines, never a `deps/` glob.

## Unverified commits

- A commit whose message says `UNVERIFIED`, or that says it was committed
  without compiling or running, names the GitPulse task that tracks that run:
  put the task id (`ft-…` or `gp-…`) in the message body. That task records
  the command and the result; a later commit that lands the run drops the
  `UNVERIFIED` mark and cites the task.
- Do not rewrite history to remove an unverified commit. Fix it forward on the
  tracking task, or record on that task why the commit stays.

## Claims and evidence

- A performance claim needs a committed benchmark under `bench/results/`
  that shows it, against the strongest baseline (for example torch MPS or
  Accelerate), with the noise across repeated runs reported.
- A correctness claim needs a test that fails without the change.
- Docs follow the code. When they disagree, fix the doc.
