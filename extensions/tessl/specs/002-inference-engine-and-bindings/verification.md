# Verification Plan: 002 - Mac Inference Engine, C ABI 14 and the Python and Go Bindings

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate --all --strict` (from the repo root) | all specifications valid | yes, see `specs/README.md` |
| ABI number agrees | `rg -n 'TESSL_ABI_VERSION: u32 = 14' src/capi.rs` and `rg -n '_ABI_VERSION = 14' python/tessl_torch/__init__.py` | one hit each | yes, both read |
| Config refusals | `cargo test --release --test qwen35_config` | pass | no |
| MLX Q4 layout and adversarial | `cargo test --release --test qwen35_mlx_q4_layout --test qwen35_mlx_q4_adversarial -- --test-threads=1` | pass | no |
| C ABI contract | `cargo test --release --test capi_contract --test capi_oversized -- --test-threads=1` | pass | no |
| Emulator host contract | `python3 tools/msl_emu/check_qwen35.py -k host_contract` | pass | no |
| Python binding host tests | `python3 -m unittest python/tests/test_binding_host.py python/tests/test_embedgemma2_host.py` | pass | no |
| Go unit tests | `make -C go unit` | pass | no |
| Go device tests | `make -C go device` | pass on a Metal device | no |
| Real-checkpoint parity | `cargo test --release --test qwen35_model -- --ignored --test-threads=1` | pass with snapshots present | no |
| Full local gate | `./scripts/ci_local.sh` | `ci:local OK` or `ci:local OK WITH SKIPS (not run: ...)` | no |

## Parity and Benchmark Evidence

- **Reference oracles**: transformers, mlx-lm, sentence-transformers and upstream TimesFM code generate the reference fixtures through `tools/qwen35_ref`, `tools/embedgemma2_ref`, `tools/timesfm3_ref` and `scripts/gen_*.py`; the tests compare against them. The tiny-fixture tests need no downloaded checkpoint.
- **Committed benchmarks**: result files under `bench/results/` (for example `embedgemma2_go_m5pro.json`). Imported files are listed in `bench/results/PROVENANCE.md` and are unverified for this tree. No number from them is restated in this specification.

## Not Verified Here

- No model, binding or ABI test was run during authoring; only source reads and the ABI-number check above.
- The real-checkpoint tests are `#[ignore]`d and need weights and reference directories that may be absent on this machine.
- The Go and Python stages of `scripts/ci_local.sh` run only under the machine heavy-job lock (`MAC_HEAVY_LABEL`).
- The latest GitHub CI results were not queried.
