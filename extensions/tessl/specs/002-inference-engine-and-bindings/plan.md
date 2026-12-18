# Implementation Plan: 002 - Mac Inference Engine, C ABI 14 and the Python and Go Bindings

## 1. Technical Context

- **Languages**: Rust for the engines and the C ABI (`src/qwen35*.rs`, `src/embedgemma2*.rs`, `src/bert.rs`, `src/timesfm3*.rs`, `src/whisper*.rs`, `src/capi.rs`, `src/capi_embedgemma2.rs`); Metal Shading Language kernels in `kernels/` (`qwen35_*.metal`, `embedgemma2_*.metal`, `bert.metal`, `timesfm3.metal`, `whisper.metal`, `gemv_q4_mlx*.metal`, `gemm_q4_mlx_tensorops.metal`); Python only as the `ctypes` binding `python/tessl_torch` and as reference oracles and fixture generators (`tools/qwen35_ref`, `tools/embedgemma2_ref`, `tools/timesfm3_ref`, `scripts/gen_*.py`), consistent with the policy of keeping Python to oracles and thin bindings; Go in `go/` for the EmbeddingGemma 2 binding, the `tessl-embed` server and benchmarks.
- **Boundary**: the `cdylib` `libtessl.dylib` exports the C ABI at version 14 (`TESSL_ABI_VERSION`, `src/capi.rs`). The Go binding does not call it directly: `go/engine` is an umbrella staticlib of gusset plus tessl, and `go/go.mod` requires `github.com/bharathvbcr/gusset v0.0.3` (Go 1.27). gusset is not a path dependency of tessl.
- **Models**: Qwen3.5 prefill, decode, scoring and MLX Q4/Q8 (`src/qwen35_model.rs`, `src/qwen35.rs`, `src/qwen35_q4.rs`); EmbeddingGemma 2 text and multimodal towers with media preprocessing under `src/media/`; BERT/DistilBERT learned sparse encoders; TimesFM 3 with a CSV command line (`src/bin/timesfm3_forecast.rs`); Whisper (`src/whisper*.rs`, `src/bin/tessl_whisper.rs`).
- **Retired to ojas**: whole-step training, the AdamW object, IO parsers. `src/lib.rs` re-exports `ojas_io::{npy, safetensors}`.
- **Verification**: tiny-fixture and unit tests under `tests/` (device-free where the hosted manifest lists them), generated fixtures from `scripts/gen_*.py` and `tests/fixtures`, host-contract emulator checks (`tools/msl_emu`), `python/tests`, `go/Makefile` targets (`unit`, `device`, `test`, `real`, `bench`, `serve`), and `#[ignore]`d real-checkpoint parity tests.
- **Persistence**: none; checkpoints are read through `ojas-io` and `src/loader.rs`, `src/bounded_file.rs`.

## 2. Constitution Check & Complexity Tracking

Judged against the nine articles of DevCouncil's `constitution.md`; tessl has no repo-local constitution.

| Article | Status | Compliance Details / Justification |
| :--- | :--- | :--- |
| **I: Library-First** | PASSED | Engines are library modules; the Go package and Python module wrap a C ABI. |
| **II: CLI as First-Class Consumer** | PASSED | `timesfm3_forecast`, `tessl_whisper` and `tessl-embed` are command-line consumers over the library or binding; not exercised here. |
| **III: Test-First** | PASSED | Each model has tiny-fixture tests and adversarial or reader-bounds tests; the history of test-before-fix was not re-verified. |
| **IV: Fail-Closed Gates** | PASSED | Config and quantisation refusals by name, ABI version refusal in the Python binding, bounded audio and series sizes refused before allocation. |
| **V: Single Source of Truth** | PASSED | `src/capi.rs` owns the ABI number; the Python binding duplicates it and refuses a mismatch; IO parsing is owned by ojas-io. |
| **VI: Memory & Allocator Symmetry** | PASSED | The C ABI frees only memory it allocated; `docs/embedgemma2.md` and `python/README.md` ("Handle ownership, closing and errors") describe ownership; gusset's panic firewall covers Rust panics for Go. Not independently audited here. |
| **VII: Simplicity Limit (<= 3 modules)** | N/A | Describes an existing engine; no new module is proposed. |
| **VIII: Anti-Abstraction** | PASSED | The retirement of training and IO parsing removed a second copy rather than abstracting it. |
| **IX: Observability & Auditability** | PASSED | Per-model benchmark outputs under `bench/results/`, `src/infer_trace.rs`, and the `ci_local.sh` skip report. |

## 3. Complexity Tracking

*None for shipped work.* Open tasks correct documentation and add evidence; none adds a module or dependency.
