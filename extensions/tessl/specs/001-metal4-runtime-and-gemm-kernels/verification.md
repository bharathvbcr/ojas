# Verification Plan: 001 - Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring (2026-11-28) |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate --all --strict` (from the repo root) | all specifications valid | yes, see `specs/README.md` |
| Sibling preflight (SC-001) | `./scripts/check_siblings.sh` | `siblings ok` | yes: `siblings ok` |
| Device-free tile audit and API errors (SC-002) | `cargo test --release --test audit_gemm_tiles --test public_api_errors` | pass | no |
| Hosted, device-hidden selection (SC-003) | `./scripts/hosted_tests.sh` | every manifest entry runs exactly its recorded count | no |
| Kernel IR check | `./scripts/check_kernel_ir.sh` | pass | no |
| Serialized GPU tests | `cargo test --release -- --test-threads=1` | pass on an Apple-silicon Metal 4 device | no |
| Kernel coverage gate | `cargo run --release --bin kernel_coverage -- --check` | pass | no |
| Full local gate (SC-004) | `./scripts/ci_local.sh` | `ci:local OK` or `ci:local OK WITH SKIPS (not run: ...)` | no |

## Parity and Benchmark Evidence

- **Reference oracles**: device tests compare against CPU references written in the tests, for example `rms_norm_ref` in `tests/nn_kernels.rs` and `common::Reference` in `tests/gemm_ragged_shapes.rs`; the tile audit (`tests/audit_gemm_tiles.rs`) runs without a device.
- **Committed benchmarks**: result files under `bench/results/`, with imported files listed in `bench/results/PROVENANCE.md` as unverified for this tree. No number from them is a requirement of this specification (SC-006).

## Not Verified Here

- No cargo build or test ran during authoring; only the sibling preflight and the spec validator.
- The GPU tests need an Apple-silicon machine with Metal 4 and were not run.
- The Go and Python stages of `scripts/ci_local.sh` run only under the machine heavy-job lock (`MAC_HEAVY_LABEL`).
- The latest GitHub CI results were not queried.
