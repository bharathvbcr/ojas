# Quickstart: 001 - Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices

ojas builds only from its primary checkout with the sibling layout in place (`../tessl`, `../../devtools/gusset`); check it first:

```bash
scripts/check_siblings.sh
```

## Verification Commands

Validate the spec set (needs the `devcouncil` binary on `PATH`; run from the repository root):

```bash
devcouncil spec validate --all --strict
```

Focused checks for this spec (run from the repository root; release mode, as CI runs them):

```bash
cargo test -p ojas-core --release
cargo test -p ojas-cpu --release -- --test-threads=1
cargo test -p ojas-oracle --release
./scripts/check_ignore_reasons.sh
./scripts/check_skips.sh guard
./scripts/ci_local_test.sh
```

The whole local gate (long; it builds the workspace, runs clippy, deny, the Go tests and the spec gate, and ends `ci:local OK` or `ci:local INCOMPLETE`):

```bash
./scripts/ci_local.sh
```

`AGENTS.md` "Commands" lists which steps CI runs and which only the local gate runs.
