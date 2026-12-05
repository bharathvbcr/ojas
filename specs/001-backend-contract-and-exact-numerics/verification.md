# Verification Plan: 001 - Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate --all --strict --json --project-root .` | `valid: true`, no blocking findings | yes, passed (2026-11-28) |
| Cited paths exist | `test -e` over every backticked path in `tasks.md` | all exist | yes |
| Spec gate in the local entry point | `rg -n 'devcouncil spec validate --all --strict' scripts/ci_local.sh` | one step, not wrapped in a fallback | yes |
| Local-gate self-test | `./scripts/ci_local_test.sh` | last line `ci_local_test OK` | earlier session only (66 `ok:` lines); not re-run, host under memory pressure |
| Core contract tests | `cargo test -p ojas-core --release` | passes, including `the_method_list_names_every_trait_method` | no |
| CPU exact numerics | `cargo test -p ojas-cpu --release -- --test-threads=1` | passes | no |
| Oracle parity | `cargo test -p ojas-oracle --release` | passes | no |
| Ignore reasons and skips | `./scripts/check_ignore_reasons.sh` and `./scripts/check_skips.sh guard` | exit 0 | no |
| Full local gate | `./scripts/ci_local.sh` | `ci:local OK` (exit 0); `ci:local INCOMPLETE` (exit 3) is not a pass | no |

## Not Verified Here

- No Rust build or test ran in this session; the host was under memory pressure.
- The real `ojas-metal` tests run only on a Mac with a Metal 4 GPU through `scripts/ci_local.sh`; no CI job runs them.
- The HIP device feature is off by default and needs its toolchain; nothing about it was run.
- The state of GitHub Actions on `main` (recorded as red in `tasks/gp-ci-main-green.md`) was not checked.
