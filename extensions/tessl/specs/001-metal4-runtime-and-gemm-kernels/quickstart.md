# Quickstart: 001 - Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder

Requirements: Apple silicon, macOS 26 or newer, Xcode 26 with the Metal Toolchain, and the ojas repository checked out beside tessl (`../ojas`). All commands run from the tessl repository root.

## Verification Commands

Validate the specifications (needs the `devcouncil` binary on `PATH`; run from the repository root, no `--project-root`):

```bash
devcouncil spec validate --all --strict
```

Preflight and the fast inner loop:

```bash
./scripts/check_siblings.sh
./scripts/dev_fast_check.sh
```

Device-free layers (no Metal device needed to run the tests):

```bash
cargo test --release --test audit_gemm_tiles
./scripts/hosted_tests.sh
./scripts/check_kernel_ir.sh
```

Serialized GPU tests (one at a time, to avoid GPU memory and queue contention):

```bash
cargo test --release -- --test-threads=1
```

The full local gate. Without `MAC_HEAVY_LABEL` the GPU-dependent Python and Go stages are skipped and named on the last line:

```bash
./scripts/ci_local.sh
```

## Minimal Program

`examples/gemm.rs` is the README quickstart as a build target:

```bash
cargo run --release --example gemm
cargo run --release --example nn_layer
```

## Benchmarks

Read `docs/benchmarking.md` for the paired-round protocol first. The kernel coverage gate:

```bash
cargo run --release --bin kernel_coverage -- --check
```
