# Field guide for AI coding agents

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page is for an AI coding agent that has been asked to change ojas, and for the person briefing it. It does not replace [`AGENTS.md`](../../AGENTS.md), which is the binding rule file: read that first, and read it again when it changes. This page adds the working detail that file leaves out (which seams a change must touch, which gates run in what order, which mistakes recur) and corrects the places where `AGENTS.md` has fallen behind the code. For the product, start with the [guide index](README.md) and [why ojas](why-ojas.md); the contracts are in [specifications](specifications.md) and the open problems in [limitations and known issues](limitations-and-known-issues.md).

Sibling repositories are covered in a short section near the end: tessl (`../tessl`, read at fba6fc0) and sparsl (`../sparsl`, read at 27f0500, always spelled "sparsl").

## 1. Ground rules in one screen

| Rule | Where it is binding |
|---|---|
| A GPU backend that cannot run an op returns `OjasError::Unsupported`; it never computes on the host. | `AGENTS.md:47` |
| Under `Numerics::Exact` the bits do not depend on thread count or tiling: no atomics, no scatters. | `AGENTS.md:50` |
| Budgets refuse (`OjasError::CapacityExceeded`), they never clamp. | `AGENTS.md:55` |
| Shape and dtype validation is the pure `ojas_core::*_dims` functions, called before any backend reserves memory. | `AGENTS.md:58` |
| Generic logic lives once in `ojas-core` and the crates above it. Extensions only map a `Backend` op onto a device. | `AGENTS.md:63` |
| Safe Rust. `unsafe` stays in `ojas-simd`, `ojas-device`, `ojas-gusset-engine` and the `ojas-hip` device feature. | `AGENTS.md:74` |
| A correctness claim needs a test that fails without the change; a performance claim needs a committed benchmark under `bench/results/`. | `AGENTS.md:177-180` |
| Docs follow code. If they disagree, fix the doc. | `AGENTS.md:181` |

Three rules from the wider engineering defaults that bite in this repo (these are the owner's defaults, not repo files, so the repo does not enforce them): do not add a dependency without asking; do not delete or weaken a test to make a change pass; do not commit unless asked. A commit message that says `UNVERIFIED` must name the tracking task id (`CONTRIBUTING.md:3-9`).

## 2. Repo map

ojas is a Cargo workspace plus a Go module in `go/`. `Cargo.toml:3` lists 20 members. The table groups them by what they own; the role text comes from `AGENTS.md:11-27` and was checked against the crate sources where noted.

| Crate | Owns | Notes |
|---|---|---|
| `ojas-core` | `Tensor`, `OjasError`, `Budget`, the `Backend` trait family, the `*_dims` validators (`ojas-core/src/shapes.rs`), autocast (`ojas-core/src/autocast.rs`), the `StepProvider` contract (`ojas-core/src/step.rs:292`), checkpoint schema | The one place for shared logic |
| `ojas-cpu` | CPU reference backend; the `Numerics::Exact` contract | The oracle every other backend is compared with |
| `ojas-simd` | Fast-tier f32 GEMM micro-kernels | Contains audited `unsafe` |
| `ojas-autograd` | The reverse-mode `Tape` (`ojas-autograd/src/tape.rs:596`), `central_diff` (`src/lib.rs:22`) and `gradients_match` (`src/lib.rs:55`) | |
| `ojas-metal` | Adapter from `Backend` ops to tessl's runtime and kernels (macOS only; a stub elsewhere) | Own `.metal` files in `ojas-metal/kernels/`; `ojas-metal/build.rs:46` reads `DEP_TESSL_KERNELS` |
| `ojas-wgpu` | Portable GPU backend (WGSL) | Kernel text and grid geometry come from `ojas-kernels` |
| `ojas-hip` | A copy probe, not a `Backend` | Device feature off by default. CUDA is out of tree (section 10) |
| `ojas-device` | Explicit device selection, never a silent CPU fallback | |
| `ojas-kernels` | Shared launch geometry, kernel sources, a parity harness | Depends only on `ojas-core` (`ojas-kernels/README.md`) |
| `ojas-oracle` | Reference fixtures (f64 rows, torch goldens) and parity gates | |
| `ojas-io`, `ojas-data` | Safetensors and checkpoint IO; token loaders and the BPE tokenizer | |
| `ojas-model`, `ojas-train`, `ojas-infer` | The nanolab GPT, its trainer and recipes, decoding. `TapeStepProvider` is defined in `ojas-model/src/qwen35/step_provider.rs:627` | |
| `ojas-capi`, `ojas-gusset-engine` | The in-process C and Go surface; the static library cgo links | `go/` is the Go module |
| `ojas-qwen35` | Host-neutral Qwen3.5 route: config reader, tensor names, optimizer groups, state directory | No step of its own; training is the `Tape` via `TapeStepProvider` |
| `ojas-cluster` | Scaling-law e-means and Lloyd's k-means on CPU SIMD, and on Metal through tessl | |
| `ojas-test-support` | Dev-only helpers for test binaries: counting allocators, splitmix64, seeded generators, a comparator that refuses NaN (`ojas-test-support/src/lib.rs:1-12`) | Missing from the `AGENTS.md` table; use it as a `[dev-dependencies]` path dependency only |

Directories that are not workspace members: `backups/`, `tmp/`, `tools/`, `site/` (generated). Treat `backups/` as scratch from other sessions: it holds copies of older files, and a search that lands there is reading stale code.

Where tests and docs live: each crate's `tests/` for integration tests; `docs/` for design, status and benchmark pages; `bench/` for the paired benchmark harness and `bench/results/<date>-<label>/` for committed measurements.

## 3. Navigating the code

### 3.1 DevMap first

The repo carries a DevMap index. Ask the graph before opening files. The CLI, version 0.2.5 here (`devmap --version`), takes `--root` as a global option:

```sh
devmap --root "$PWD" status
devmap --root "$PWD" search l2_normalize
devmap --root "$PWD" explore l2_normalize_forward
devmap --root "$PWD" affected <symbol-or-file>
devmap --root "$PWD" doc-drift docs/handbook
```

All of these subcommands exist (`devmap --help`): `search`, `ask`, `explore`, `neighbors`, `deps`, `impact`, `trace`, `dead`, `clones`, `affected`, `preview`, `blast`, `skeleton`, `doc-drift`, `status`, `build`. The MCP tools of the same names are `devmap_search`, `devmap_explore`, `devmap_neighbors`, `devmap_dependencies`, `devmap_impact`, `devmap_trace`, `devmap_affected_tests`, `devmap_dead_symbols`, `devmap_clones`, `devmap_preview`, `devmap_doc_drift`, `devmap_ask_evidence` and `devmap_status`. Pass the absolute `repo_path` on every MCP call and check `repository.root` in the answer.

Limits you must read before trusting an answer:

- **Truncation.** `devmap search l2_normalize` printed `shown 14 of 50 (36 hidden)` when this page was written. A short list is not the whole list. Check `truncated` and `walk_incomplete` in MCP envelopes and the "shown N of M" line in the CLI.
- **Stale artifacts.** `devmap status` can report `artifacts.current: false` (seen on 2026-11-22: written from generation 7676, store at 7693). The graph answers from the store, but the `repo_map.json` artifacts lag; `devmap build --manifest` rewrites them. Rebuild before asking about files with uncommitted edits.
- **Empty is not absent.** On a degraded index every question can answer "nothing". `docs/WORKFLOWS.md:67-74` records the same lesson: a missing test target was confirmed with four independent signals, not one.
- **Macro-generated code.** The `Backend` forwarding wrappers are generated by `with_backend_methods!` (`ojas-core/src/backend.rs:2956`), so a graph query for callers of a method will not see the generated forwards (inferred; confirm with `rg`).

### 3.2 Ripgrep, and what it hides

`rg` honours `.gitignore`, so an empty result is evidence about tracked source only. Before you write "X does not exist" or "nothing calls X", re-run with `-uu` and say which you ran. On this machine an unrestricted `-uu` over the repo root reads `target*/`, `backups/` and `site/` and can exhaust memory, so exclude them:

```sh
RIPGREP_CONFIG_PATH= rg -uu -n --max-filesize 1M -g '!target*' -g '!backups' -g '!site' 'Symbol' .
```

### 3.3 Other orientation points

- `docs/status.md` is the status page, `docs/op-coverage.md` the op-by-backend table, `docs/backends.md` the backend notes, `docs/shape-contract.md` and `docs/dtype-policy.md` the contracts. Link to them rather than copying numbers (they drift).
- `docs/WORKFLOWS.md` is the existing tiered-testing page. Its Tier 3 row was corrected on 2026-11-01 after naming a test target that never existed (`docs/WORKFLOWS.md:67-83`): confirm any test name with `cargo metadata --no-deps` or `rg` before you run it.
- Before editing a shared interface (`ojas-core/src/backend.rs`, tessl's `src/runtime.rs`), look for other sessions' in-flight edits to the same file. `docs/WORKFLOWS.md:180-181` asks for GitPulse collision checks across the three repos; `git status` here showed 142 uncommitted owner edits when this page was read, so assume the tree is shared.

## 4. Invariants, with what they mean in practice

`AGENTS.md:45-92` is authoritative. The practical readings:

- **No silent fallback.** A new trait method's default must be `Err(unsupported_op(self.id(), "name"))` (the helper is `ojas-core/src/backend.rs:836`; the pattern is at `:1213-1216`). Do not make a GPU backend compute on the host to "make a test pass".
- **Exact means bit-identical.** A new CPU op must give the same bits at one thread and at several. The reference test pattern builds the backend with `CpuBackend::with_threads(Budget::new(1 << 24), 2)` and `.with_numerics(Numerics::Exact)` (`ojas-autograd/tests/l2_normalize_tape.rs:42-46`) and compares `f32::to_bits` (`:48-53`).
- **Budgets refuse.** Charge outputs and scratch to the `Budget` before allocating.
- **Validate at the boundary.** Add the `*_dims` function and its `*_dims_rules` table in `ojas-core/src/shapes.rs` (for example `l2_normalize_dims` at `:1761` with rules at `:5423`). The CPU backend refuses non-finite operands with `OjasError::NonFinite`; new ops follow it.
- **Extensions stay thin.** Do not add an ojas `.metal` kernel where tessl has one (see section 6.3). Mac inference engines (prefill, decode, ICB, quantization, KV caches) are tessl's; ojas does sampling and eval only (`AGENTS.md:63-73`).
- **Overflow checks stay on.** `Cargo.toml:45` sets `overflow-checks = true` for release, so size arithmetic should be checked and refuse rather than panic.
- **Never edit generated output.** `site/` is generated from markdown (`AGENTS.md:161-163`).

## 5. Gates and the verification ladder

Work up the ladder from the cheapest gate. Do not run the next rung until the one below it is clean (`docs/WORKFLOWS.md:85-86`).

| Rung | Command | Source | Cost and caveats |
|---|---|---|---|
| 1. Inner loop | `./scripts/dev_fast_check.sh [crate...]` (default `ojas-core`; flags `--all`, `--check-only`, `--skip-clippy`, `--skip-tests`) | `scripts/dev_fast_check.sh:7-47` | Runs `cargo check`, `cargo clippy -p <crate> -- -D warnings`, `cargo test -p <crate> --lib` (`docs/WORKFLOWS.md:48-51`) |
| 2. Format | `./scripts/fmt_check.sh` (`--fix` applies) | `scripts/fmt_check.sh:6,21-25` | Formats ojas packages only, with the package list taken from `cargo metadata` |
| 3. Repo hygiene | `./scripts/check_tracked_targets.sh`, `./scripts/check_ignore_reasons.sh` | the scripts, and `.github/workflows/test.yml:73-83` | First fails when a Cargo target source is untracked; second fails on a bare `#[ignore]` (write `#[ignore = "why, and how to run it"]`) |
| 4. Lint | `cargo clippy --workspace --all-targets -- -D warnings` | `AGENTS.md:152`, `test.yml:105` | |
| 5. Targeted tests | `cargo test -p <crate> --release -- --test-threads=1` | `AGENTS.md:153`, `docs/WORKFLOWS.md:159-160` | GPU tests must be serialized (section 8) |
| 6. Docs generated output | `go run scripts/sitegen/main.go -check`; `go run scripts/benchreport/main.go plots -check` | `test.yml:236,240`, `ci_local.sh:318,321` | Read-only; see section 7.4 |
| 7. Everything | `./scripts/ci_local.sh` | `scripts/ci_local.sh:1-40` | Heavy; on macOS it takes the machine-wide lock |

### 5.1 What ci_local.sh can say

`./scripts/ci_local.sh` is a local approximation of CI, not a copy (`AGENTS.md:115-116`). `AGENTS.md:115-146` lists which gates each side runs and the other does not; do not restate that list from memory. Its exit codes (`scripts/ci_local.sh:6-17`):

| Exit | Last line | Meaning |
|---|---|---|
| 0 | `ci:local OK` or `ci:local OK WITH WAIVED SKIPS (...)` | Every gate ran and passed, or each one that could not run is named in `OJAS_CI_LOCAL_ALLOW_NOT_RUN` |
| 3 | `ci:local INCOMPLETE (...)` | Everything that ran passed, but a gate could not run because `gotip`, the dated nightly or the MSRV toolchain is missing. **Not a pass.** |
| 64 | | Bad usage: an unknown waiver name, or an `OJAS_MAC_HEAVY` that is not an absolute executable path |
| 75, 76, ... | none | The lock wrapper's own codes pass through with no `ci:local` line (76 is its wait limit) |
| other | `ci:local FAILED (...)` | A failed gate: a hard gate that returns 3 is reported as 1, never as INCOMPLETE (`ci_local.sh:18-20`) |

Report the exit code and the last line, not "CI passed". An INCOMPLETE run names what was not run; carry that name into your report.

On macOS the whole run takes the machine-wide `mac_heavy` lock and fails closed when no wrapper exists (`ci_local.sh:32-40`). Set `OJAS_MAC_HEAVY` to an absolute path, and `MAC_HEAVY_MAX_LOAD` on a busy host. Heavy GPU tests and benchmarks go under that lock too (`docs/WORKFLOWS.md:152-158`). If your session cannot reach the lock wrapper, hand the commands to the owner instead of working around the lock.

### 5.2 What "done" means

A change is done when all of these hold, and the report says which were run:

1. A test that fails on the pre-change code and passes now (`AGENTS.md:180`). Run it against the unmodified code first and quote the failure.
2. Rungs 1 to 5 pass for every crate the change touches, plus the crates that depend on it. Use `devmap affected` to find candidate tests, then confirm with `rg`.
3. For a change to `ojas-core`'s trait surface, the rung-6 and `ci_local.sh` runs that cover the whole workspace. A single-crate green says nothing about the wrappers.
4. Cross-target lints for code behind a `cfg`: the CI log shows only the first failing target, so run the clippy variants `ci_local.sh` runs (`ci_local.sh:259-276,339`) rather than one.
5. Docs and counts updated with the code (section 7). `sitegen -check` exits 0.
6. Anything that could not run (no GPU, no sibling, no toolchain) is named as not run. A check that could not run must not read as a check that passed; the `OJAS_ALLOW_NO_GPU=1` skip path exists for hosts without a GPU, and `scripts/parity_check.sh` then exits 0 but ends with an INCOMPLETE line (`docs/WORKFLOWS.md:161-162`).

## 6. Recipes

### 6.1 Add a `Backend` method

`AGENTS.md:94-111` has six steps. The code has moved on since it was written: the trait is now split into capability traits, and two more lists must agree. Verified against the current code, the steps for a method `foo_forward` are:

1. **Declare it on one capability trait** in `ojas-core/src/backend.rs`, with a default of `Err(unsupported_op(self.id(), "foo_forward"))`. The traits are `BackendCore` (residency, numerics, casts; `:889`), `BackendFloat` (elementwise and reductions; `:1114`), `BackendInt` (row reductions to ids; `:1513`) and `BackendModule` (layers and optimizers; `:1609`). `Backend` is their aggregate with a blanket impl (`:2634-2638`). A worked example is `l2_normalize_forward` on `BackendFloat` (`:1433-1436`).
2. **List it in `with_backend_methods!`** (`:2655`), as `op fn ...` for a computation an admission hook may gate, or `pure fn ...` for an accessor. Every forwarding wrapper (`&B`, `Arc<B>`, `Gated`, the test `Probe`) is generated from this list (doc comment `:2640-2644`); example entries at `:2743-2744`. `BACKEND_METHODS` (`:2771`) is derived from it.
3. **Add a row to `emit_in_group!`** (`:2807`) naming the capability group, for example `(float, l2_normalize_forward, ...)` at `:2848`. The doc comment says a listed method with no row would run the trait default on every wrapper (doc comment `:2800-2804`). `AGENTS.md` does not mention this step.
4. **Update the harness lists** in the same file: the call table that `every_call_reaches` drives (the `op(backend.l2_normalize_forward(...))` rows at `:3882-3883`), and the name lists (`:3987-3988` and the per-trait source check at `:4095-4096`). The tests that fail if you forget are `the_method_list_names_every_trait_method` (`:4044`) and `default_framework_ops_refuse_and_sync_succeeds` (`:4308`, relevant when the default refuses). `every_call_reaches` asserts `checked == BACKEND_METHODS.len()` (`:4304`).
5. **Add it to the call table in `ojas-model/tests/reach/mod.rs`** (rows at `:250-251`).
6. **Give `Autocast` an override** in `ojas-core/src/autocast.rs` that states the bf16 policy (the `l2_normalize_*` pair at `:929-946` keeps f32 because it is a reduction). The `SAM_AUTOCAST_POLICY` table (`:162`) is the specification for the SAM and EmbeddingGemma 2 encoder ops, and `ojas-cpu/tests/autocast_sam_policy.rs` checks it (doc comment `ojas-core/src/autocast.rs:158-160`). Whether a new op outside that family needs a table row is (unverified); `ojas-core/src/autocast.rs:3270-3280` shows a separate test that every method but the region reaches the inner backend.
7. **Put the validator in `ojas-core`** (`shapes.rs`) and **the CPU implementation in `ojas-cpu`** (for example `ojas-cpu/src/backend.rs:846-872`). Check it against an independent f64 reference or a torch fixture, and check that the thread count does not change a bit.
8. **If the op has a gradient**, add the Tape op (next recipe).
9. **Tell the other backends the truth.** A backend that does not implement the method keeps the refusing default; `ojas-metal` and `ojas-wgpu` each need their own implementation or an explicit refusal, and `docs/op-coverage.md` is where coverage is recorded (do not paste its counts elsewhere). CUDA is out of tree (section 10).

To find every place that names an existing method, use it as a template: `RIPGREP_CONFIG_PATH= rg -uu -n -g '!target*' -g '!backups' 'l2_normalize_forward' .`.

### 6.2 Add a `Tape` op

`Tape<B: Backend = CpuBackend>` (`ojas-autograd/src/tape.rs:596`) records ops into a private `Rec` enum (`:35`). Taking `l2_normalize` as the worked example, a new op touches five places in `tape.rs`:

1. A variant in `enum Rec` (`L2Norm` at `:312`).
2. The public method, which resolves each `Var` with `self.index(x, "Tape::name")` so a variable not on the tape is refused and pushes nothing, then calls `self.record(Rec::...)` (`l2_normalize` at `:1212-1215`).
3. The tensor-remapping arm used when a checkpointed segment is rebuilt (`:561`). If the record carries tensors its forward returned beside the value (a saved log-sum-exp, say), also strip them in `stripped` (`:568-577`).
4. The forward replay arm (`:1708`).
5. The backward arm, which calls the backend's backward method and accumulates with `self.acc` (`:2342-2346`).

The test that goes with it checks three things, per `ojas-autograd/tests/l2_normalize_tape.rs:1-17`: the tape's gradients equal the backend backward calls chained by hand, bit for bit, both recorded directly and inside a checkpointed segment; they match central differences of an f64 forward (`central_diff` and `gradients_match`, imported at `:18`), including on both sides of any clamp; and an off-tape `Var` is refused. The same file is the template for the edge-case rows (a branch that a finite difference cannot cross is pinned exactly).

### 6.3 Add a kernel, and when to call tessl's instead

First decide whose kernel it is. `AGENTS.md:63-73`: ojas does not add a `.metal` kernel where tessl already has one; where both already carry an op, converging them is a numerics decision (math mode, reduction order, fault word) that needs its own parity gate.

| Target | Where the kernel goes | Evidence |
|---|---|---|
| Metal (Mac) | tessl first. Look in `../tessl/kernels/`. ojas-metal compiles only its own overlay (`ojas-metal/build.rs` lists seven sources in `SOURCES`, `:13-21`) and includes tessl's shared headers through `DEP_TESSL_KERNELS` (`ojas-metal/kernels/ojas_backend.metal:30-31`) | tessl owns GEMM, RMSNorm, AdamW and residual add (`ojas-metal/build.rs:3`) |
| wgpu | WGSL text and grid geometry in `ojas-kernels` (`ojas-kernels/README.md`), dispatched from `ojas-wgpu` | |
| CUDA | Out of tree (section 10) | |
| Sparse or scan | sparsl, not ojas | `AGENTS.md:29-34` |
| CPU | `ojas-cpu` (reference, exact) or `ojas-simd` (fast-tier f32 GEMM only) | |

Whatever the target, a kernel ships with a reference oracle (an independent f64 computation or a torch golden in `ojas-oracle`), a parity test that proves the new path ran (a dispatch count or a labelled profile entry, not just matching numbers), and, if it is a speed claim, a committed benchmark (section 9). A fast kernel without a parity gate is not accepted.

### 6.4 Add a doc

1. Write the page under `docs/` (or a crate `README.md`). `scripts/sitegen` collects `docs/*.md` only (`scripts/sitegen/main.go:273`), tracked files only, plus each member's `README.md`.
2. **Register it.** Add the slug to `docCategory` in `scripts/sitegen/main.go` (the map starts at `:59`; categories are `design`, `status`, `bench`, `audit`, `crates`, from `:49`). A tracked `docs/<slug>.md` with no entry makes sitegen fail with "has no category: add it to docCategory" (`:285-287`). Pages that describe the site rather than the library go in `docSkip` instead (`:72`).
3. Regenerate in write mode (this rewrites tracked files under `site/`, so run it only when the task is a docs change): `go run scripts/sitegen/main.go`. Then run `go run scripts/sitegen/main.go -check`; CI runs the check on Linux (`test.yml:211-218`).
4. `docs/handbook/` (these pages) is not collected: the glob is `docs/*.md`, so they live only in the repo and need no category. `docs/guide/` is gitignored (`.gitignore:175`), so nothing written there is committed.
5. Relative links must resolve against a clean checkout; sitegen validates links against `git ls-files`, not the working tree (`scripts/sitegen/main.go:464-472`). A new file must be tracked before `-check` can see it.
6. For any page that cites code, run `devmap --root <root> doc-drift <path>` to find references to symbols that have moved or vanished (it reports and exits 0 even with findings, so read the output).

### 6.5 Update test counts

Counts in `README.md` and `docs/status.md` come from `docs/data/test-runs.json` (`AGENTS.md:164-165`). Edit the data, not the prose, then run `go run scripts/sitegen/main.go` and `-check`. The JSON carries a `recorded` date, `commit`, `host`, `command` and a `source` provenance string per block. At the time of reading its two blocks were dated 2026-11-01 at 51825fd and their `source` fields say "UNVERIFIED PROVENANCE" (`docs/data/test-runs.json:2-18`). That means a number from this file is old and unproven; quote its date with it, and prefer a fresh run's own output when you have one. Do not hand-edit a count into prose.

## 7. Evidence and claims

- **Performance.** A committed benchmark under `bench/results/<date>-<label>/`, against the strongest baseline (torch MPS or Accelerate), with the spread across repeated runs. The paired harness is `bench/run_paired.sh` (usage in `bench/README.md`; it builds the release examples first and records the toolchain). Summaries and charts come from `go run scripts/benchreport/main.go aggregate OUT_DIR` and `... plots`; after adding results, run `go run scripts/benchreport/main.go plots -check` (`test.yml:218`). Use a new output directory per run.
- **Correctness.** A test that fails without the change. Show the failing output from the unmodified code.
- **Citations.** Cite `path:line` and re-read the line before you cite it. Mark each claim verified, inferred or unverified; "could not verify" is an acceptable answer.
- **Docs are claims.** READMEs, `docs/*.md`, commit messages and prior reports go stale. When a doc and the code disagree, the code wins, and you fix the doc in the same change.
- **Newest report wins.** A dated report supersedes older prose on the same subject.

## 8. Pitfalls

| Pitfall | What happens | Evidence |
|---|---|---|
| `cargo fmt --all` | Also formats the tessl and gusset path dependencies, so a sibling's formatting changes land in your diff. Use `./scripts/fmt_check.sh --fix`. | `AGENTS.md:159-160`, `scripts/fmt_check.sh:2-5` |
| Searching for `target/<profile>/deps/` | Since Rust 1.100 test binaries are `target/<profile>/build/<pkg>/<hash>/out/<name>-<hash>`. Find them with `--message-format=json` or the `Executable ... (path)` lines, never a `deps/` glob. | `AGENTS.md:170-173` |
| Assuming an older toolchain | MSRV is `rust-version = "1.100"` (owner override 2026-11-12). | `Cargo.toml:35` |
| Parallel GPU tests | Tests that read the process-wide device allocation gauge or the shared buffer pool fail under concurrent threads. Always pass `--test-threads=1`; CI does for the workspace run. | `docs/WORKFLOWS.md:159-160`, `test.yml:116` |
| No GPU on the host | `OJAS_ALLOW_NO_GPU=1` allows clean skips, and the run is then incomplete, not a pass. On Apple Silicon leave it unset. | `docs/WORKFLOWS.md:161-162` |
| Siblings missing | `ojas-metal`, `ojas-qwen35` and `ojas-cluster` path-depend on `../../tessl`; `ojas-capi` and `ojas-gusset-engine` on gusset. Cargo resolves them on every OS before building anything, so a missing sibling fails first with a manifest error. Run `./scripts/check_siblings.sh` from the primary checkout. | `AGENTS.md:36-43`, `scripts/check_siblings.sh:1-12` |
| Building from a git worktree | Impossible at any path: `ojas-metal` needs `../../tessl` while tessl needs `../ojas/ojas-core`, so a worktree either misses tessl or makes cargo see two `ojas-core` packages. The error says "missing manifest", which tells you nothing about MSRV or your change. `check_siblings.sh` stops with this explanation when `.git` is a file. Work in the primary checkout. | `scripts/check_siblings.sh:46-53` |
| Sharing a `CARGO_TARGET_DIR` between worktrees or lanes | Stale binaries and baked-in paths. Use one target directory per lane, preferably outside the repo (the root session reports use per-lane or out-of-repo target dirs). This is a team convention seen in reports, not enforced by a script (inferred). | `BUILD_REPORT-kw-2026-11-22.md:34`, `BUILD_REPORT-bl-2026-11-20.md:68` (local session reports at the repo root; gitignored, `.gitignore:166-170`, so not in a clone) |
| An in-repo `target*` disappearing mid-run | Another process may remove it during a long test run; put long verifies on an out-of-repo target dir (inferred from owner notes, not a repo file). | unverified in the repo |
| Overwriting `BUILD_REPORT.md` | Peer runs overwrite it. The repo root holds one report per run, named `BUILD_REPORT-<lane>[-<date>].md` and `BRANCH_REPORT-<date>.md`; `ls` first, rename an old one, write yours under a new name. | `ls` of the repo root |
| Running sitegen in write mode by accident | It rewrites tracked `docs/` and `site/` files. Use `-check` unless regenerating is the task. | `scripts/sitegen/main.go:87` |
| Unreported dirty tree | The working tree carried 142 owner edits when read. Do not `git checkout --`, stash or reformat files you were not asked to touch; copy a file aside before an experiment on it. | `git status` |
| Doc and code numbers | Copying a count or benchmark number from a doc into a new doc spreads drift. Link to the source, with its date. | section 6.5 |

## 9. Task cards and handoff

- `tasks/` holds one brief per file, named `gp-<topic>.md` (65 files when read). Each starts with YAML frontmatter (`id`, `title`, `status`, `priority`, `severity`, `type`, `owner`, `due`, `labels`, `repositories`, `planned_files`, `acceptance_criteria`) followed by a "Task brief" body; see `tasks/gp-ci-main-green.md:1-40`. Read the card's acceptance criteria before you start, and check them against the code, because a brief records the state on the day it was written.
- The live task board is a separate tool (GitPulse); this page does not document it. When the board is not loaded in your session, say so rather than guessing a card's status (inferred: cards are referred to in commits as `gp-...` and `ft-...` ids, `CONTRIBUTING.md:3-5`).
- Reports for a run go in a new file per run (section 8).
- An unverified commit names its tracking task id in the body and is fixed forward, not by rewriting history (`CONTRIBUTING.md:3-9`).

## 10. tessl, sparsl and CUDA in brief

| | tessl (read at fba6fc0) | sparsl (read at 27f0500) |
|---|---|---|
| Role | Apple Silicon Metal 4 extension and Mac inference engine (`../tessl/AGENTS.md:5-10`) | Sparse computing extension: CSR/CSC, SpMV, affine prefix scans, event-driven simulation (`../sparsl/AGENTS.md:5-9`) |
| Siblings required | `../ojas` (for `ojas-core` and `ojas-io`); `./scripts/check_siblings.sh` (`../tessl/AGENTS.md:12-13`) | None of ojas's manifests depend on it (`AGENTS.md:39`) |
| Key invariants | Metal 4 only; `SharedBuf` leases over GPU completion stamps; no generic training or IO logic; entry points validate before encoding (`../tessl/AGENTS.md:25-29`) | The reported device is the one that executed (no silent fallback); bit-identical within a backend and a tolerance across backends; no dense framework duplication (`../sparsl/AGENTS.md:11-30`) |
| Fast check | `./scripts/dev_fast_check.sh`; `cargo test --release -- --test-threads=1` (`../tessl/AGENTS.md:34-35`) | See `../sparsl/AGENTS.md` (not read in full here) |
| Rule of thumb | New Mac kernel or inference path: do it in tessl, then map it in `ojas-metal` | New sparse or scan kernel: do it in sparsl; never compare a GPU result to a CPU one with `==` |

Editing tessl changes what ojas builds against: tessl path-depends on `ojas-core` and `ojas-io`, and `ojas-metal` depends on tessl, so a signature change in one repo breaks the other's build. Test both sides before reporting a cross-repo change done.

**CUDA.** A private CUDA extension outside this repository depends on the public crates, so keep public signatures stable; nothing here depends on it.

## Doc drift noticed

| Doc | Says | The code says |
|---|---|---|
| `AGENTS.md:96-111` "Adding a `Backend` method" | Add to "the `Backend` trait", then `with_backend_methods!`, harness lists and autocast | The trait is split into `BackendCore`/`BackendFloat`/`BackendInt`/`BackendModule`; a new method also needs an `emit_in_group!` row (`ojas-core/src/backend.rs:3121`). Section 6.1 has the current steps. |
| `AGENTS.md:11-27` crate table | Lists the crates | Omits `ojas-test-support`, which is a workspace member (`Cargo.toml:3-25`) |

## What this page did not verify

- No command here was executed except `devmap --version`, `devmap status`, `devmap search`, `devmap --help` and read-only `rg`/`sed`/`ls`. The gates in section 5 were read from their scripts, not run (the task forbade builds and tests).
- Whether a new op outside the SAM and EmbeddingGemma 2 family needs a `SAM_AUTOCAST_POLICY` row (section 6.1, step 6).
- The cargo-deny, MSRV and gotip steps of `ci_local.sh` were not read in detail; `AGENTS.md:115-146` is the only source cited for them.
- Team conventions drawn from owner notes rather than repo files (per-lane `CARGO_TARGET_DIR`, in-repo `target` deletion, the `mac_heavy` wrapper path) are labelled (inferred) or (unverified) where they appear.
