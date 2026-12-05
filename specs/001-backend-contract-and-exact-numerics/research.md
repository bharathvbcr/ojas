# Technical Research & Alternatives

## 1. Options Evaluated

These are the design choices the repository records; this spec did not re-decide them.

- **Refuse versus fall back.** A GPU backend that cannot run an op returns `OjasError::Unsupported`; computing on the host instead would hide where time and memory go and make device results depend on which ops happen to be implemented (`AGENTS.md` "Invariants a change must keep"; `README.md` "Key Architectural Guarantees").
- **One trait with refusing defaults versus per-backend capability flags.** New methods are added to the trait with a refusing default and to one macro list from which every wrapper is generated, so a missing implementation is an error rather than a missing method (`AGENTS.md` "Adding a Backend method").
- **Exact and Fast as separate tiers.** Exact fixes the reduction order and avoids atomics and scatters; Fast (SIMD micro-kernels, Accelerate) is compared to Exact by tolerance. Keeping the tiers separate lets Exact stay the reference while Fast is tuned.
- **libm-independent exact functions.** `exp`, `tanh` and `erf` are implemented in `ojas-core` with committed pins so their bits do not depend on the platform libm.
- **Budgets that refuse.** A `Budget` is charged before allocation and returns `CapacityExceeded`; it never clamps, swaps or shrinks.
- **Extensions only map ops.** tessl (Metal 4) and sparsl (sparse) are separate repositories; generic logic (validation, autocast, budgets, optimizer scalars, the Tape, the loop) stays in ojas, and duplicate kernels are not added (`docs/modular-extensions.md`, `docs/architecture.md`).
- **Spec gate placement.** `devcouncil spec validate --all --strict` runs as a step in `scripts/ci_local.sh`, the existing local entry point, and not in GitHub Actions, whose runners do not have the binary.

## 2. Evidence Gathered While Writing This Spec

- Read in this session at `4a0d65b`: `AGENTS.md` (working-tree copy, which has uncommitted edits), the `OjasError` variants in `ojas-core/src/error.rs`, `Numerics` and `GemmProvider` in `ojas-core/src/backend.rs`, the `Budget` constructor and readback counter in `ojas-core/src/budget.rs`, `Cargo.toml` profiles and members (21), and the spec-gate step in `scripts/ci_local.sh`.
- Every path cited in `tasks.md` was checked with `test -e` (all exist; `specs/README.md` was created by this work).
- DevMap: `devmap status` reported the store fresh at `4a0d65b`, query-ready, and partial (57 files recovered by pattern with no calls extracted, all HTML, CSS and similar; Rust and Go eligible for the confident tier). `devmap search` was used for symbol lookups; file headers were read with `sed` and `rg`.

## 3. Conflicts Found

- **Test counts.** `README.md` quotes workspace counts from `docs/data/test-runs.json` and itself flags the latest as stale. This spec quotes no workspace count.

## 4. Unverified

- No Rust build or test was run while writing this spec (the host was under memory pressure). Every `[x]` task rests on the code and tests existing, not on a run.
- An earlier session recorded `scripts/ci_local_test.sh` passing with 66 `ok:` lines after the spec-gate step was added (SC-001 in `spec.md`); it was not re-run here.
- The current state of GitHub Actions on `main` was not checked; `tasks/gp-ci-main-green.md` records it as red.
- The statuses of the `tasks/gp-*.md` files cited in Phase 6 of `tasks.md` were read from their front matter and not re-checked against the code.
