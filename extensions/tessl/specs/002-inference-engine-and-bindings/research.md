# Technical Research & Alternatives

## 1. Options Evaluated

- **Retire training from tessl (owner decision D5, ABI 13 to 14).** ojas owns Metal training through its tape over `ojas-metal`; tessl keeps per-op kernels. The cost is a breaking ABI change recorded in `CHANGELOG.md` (Unreleased, "Removed") and in the banner of `python/README.md`.
- **IO owned by ojas.** safetensors, JSON and NPY parsing moved to `ojas-io` (owner decision 2026-11-01, completed 2026-11-02): `docs/io-ownership.md`.
- **MLX affine 4-bit only.** The loader accepts affine, 4 bits, group size 64, uniform; decode uses GEMV, prefill uses a small-batch kernel for up to 8 rows and the TensorOps kernel above (`docs/developer-guide.md` section 5.7). The native Int4 `MTLTensor` prefill route stays unwired (`QUANT_PREFILL_GEMM_WIRED` false).
- **Decode ICB opt-in.** Indirect command buffer capture exists for mini and layer-level graphs but is off by default and not used by `Decode::step`; classic freeze-binds, range-batch and coarse-range modes were removed because product tokens-per-second was lost to the prebuilt-table path (`src/decode_icb.rs` header).
- **Go through gusset.** The Go binding runs the engine in-process behind gusset's panic firewall and bounded pool rather than out of process; the trade-off is that only a Rust panic is contained (`go/README.md`, "What it does not contain").
- **Python as a thin ctypes binding.** The binding refuses a library of another ABI version and keeps only cross-entropy, clip coefficient and checkpoint load/parameter access after the training retirement (`python/README.md`).

## 2. Benchmarks & Memory Impact

No figure is restated. Evidence files exist for several models in `bench/results/` (for example `embedgemma2_*_m5pro.json`, `embedgemma2_go_m5pro.json`, `embedgemma2_memory_m5pro.json`, and Qwen3.5 files such as `qwen35_fused_swiglu_gemm_m5pro.txt`). The per-model documents hold the tables and their conditions: `docs/embedgemma2.md`, `docs/qwen35.md`, `docs/bert.md`, `docs/timesfm3.md`, `docs/whisper.md`, `docs/embedgemma2_audit.md`. `bench/results/PROVENANCE.md` names 29 imported files that are unverified for this tree; whether a given model file is among them must be checked there before it is cited. `CHANGELOG.md` records that `bench_timesfm3` was added but not yet timed.

## 3. Test Evidence Gathered While Authoring

- Read from source on 2026-11-28: `TESSL_ABI_VERSION = 14` (`src/capi.rs`), `_ABI_VERSION = 14` and the mismatch check (`python/tessl_torch/__init__.py`), `go 1.27` and `gusset v0.0.3` (`go/go.mod`), the `unit`, `device`, `test`, `real`, `bench` and `serve` targets (`go/Makefile`).
- No model test, Python test or Go test was run.

## 4. Unverified

- Everything about runtime behaviour: no device test, parity test or binding test ran during authoring.
- That the Python and Go bindings pass their host tests at this commit.
- Real-checkpoint parity (`#[ignore]`d tests) and the state of the checkpoints and Hugging Face cache on the owner's machine.
- Whether `docs/qwen35.md` and `python/README.md` have since been corrected: they describe retired ABI 13 behaviour in sections the code no longer implements, and were read only through `docs/limitations-and-known-issues.md` section 5.
- Parity of Qwen3.8-27B decode with mlx-lm (an open brief in the ignored `tasks/` directory, status unverified).
- The `gp/*` branches (40 recorded by `BRANCH_REPORT.md`, a git-ignored file) hold unmerged work, including `gp/timesfm3-bf16`, which has an uncommitted worktree; none of it is described here.
- `go/engine/Cargo.toml` pins gusset by git revision; whether that revision matches the `go.mod` tag `v0.0.3` was not checked.
