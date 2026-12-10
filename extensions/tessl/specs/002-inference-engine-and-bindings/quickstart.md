# Quickstart: 002 - Mac Inference Engine, C ABI 14 and the Python and Go Bindings

Requirements: Apple silicon, macOS 26+, Xcode 26 with the Metal Toolchain, ojas checked out at `../ojas`. For the Go binding add Go 1.27 and a Rust 1.100 toolchain; for the Python host tests add an environment with torch. All commands run from the tessl repository root.

## Verification Commands

Validate the specifications (needs the `devcouncil` binary; run from the repository root, no `--project-root`):

```bash
devcouncil spec validate --all --strict
```

Model unit and tiny-fixture tests (device required; serialize them):

```bash
cargo test --release --test qwen35_config --test qwen35_mlx_q4_layout --test bert_tiny -- --test-threads=1
cargo test --release --test capi_contract --test capi_oversized -- --test-threads=1
```

Emulator host contract (no GPU; needs torch):

```bash
python3 tools/msl_emu/check_qwen35.py -k host_contract
```

Python binding host tests (no GPU, uses a recording stand-in for the library):

```bash
python3 -m unittest python/tests/test_binding_host.py python/tests/test_embedgemma2_host.py -v
```

Go binding:

```bash
make -C go unit      # no GPU, no checkpoint
make -C go device    # Metal device; run under the machine heavy-job lock
```

Real-checkpoint parity (opt-in; needs the snapshots and reference directories named in each test):

```bash
cargo test --release --test qwen35_model -- --ignored --test-threads=1
```

## Minimal Programs

The TimesFM 3 command line is `timesfm3_forecast --model DIR --horizon H [--input FILE] [--output FILE]` (usage text in `src/bin/timesfm3_forecast.rs`). The Python and Go examples are the top blocks of `python/README.md` and `go/README.md`.
