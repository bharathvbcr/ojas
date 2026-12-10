# Feature: 002 - Mac Inference Engine, C ABI 14 and the Python and Go Bindings

**Status**: Active Specification | **Canonical Owner**: tessl (`github.com/bharathvbcr/tessl`) | **Implementation State**: Shipped for Qwen3.5 inference, MLX Q4/Q8 quantisation, EmbeddingGemma 2, BERT/DistilBERT sparse encoders, TimesFM 3 and Whisper; C ABI version 14; `tessl_torch` and a Go binding. Real-checkpoint parity tests are `#[ignore]`d and were not run for this specification.

## 1. Problem Statement & Motivation

tessl is the Mac inference engine as well as the Metal runtime that ojas drives (`AGENTS.md`). Model engines sit on the runtime and kernels specified in `specs/001-metal4-runtime-and-gemm-kernels`. They must refuse what they cannot run, by name, instead of guessing; they must cross language boundaries without letting a mismatched library, a leaked buffer or a retired entry point silently misbehave; and the training surface that moved to ojas must stay gone.

Failure modes this specification prevents:

- A model config the forward pass cannot honour (attention bias, MoE, `mlp_only_layers`, a non-default RoPE, an unsupported head dimension) being run anyway; `Qwen35Config::from_config_json` refuses these by name (`src/qwen35_model.rs`).
- A quantized checkpoint other than MLX affine 4-bit, group 64, uniform being loaded (`src/qwen35_q4.rs`).
- A binding loading a library of a different ABI version: `tessl_torch` refuses a library whose `tessl_abi_version()` differs from its expected 14 (`python/tessl_torch/__init__.py`).
- Retired ABI 13 behaviour (whole-step Qwen3.5 training, the host AdamW object, 13 training C-ABI symbols) reappearing in tessl instead of in ojas (`CHANGELOG.md`, `docs/limitations-and-known-issues.md` section 3).
- A Go service losing its process to an engine panic: the Go binding is carried by gusset, which contains Rust panics, but an abort, a SIGSEGV or a GPU driver fault still ends the process (`go/README.md`).
- Documentation that still describes the retired training surface (open drift, Phase 6).

The specification describes the repository at commit `e599169` plus open work in `docs/limitations-and-known-issues.md`. Per-model numerical tolerances and measured errors are documented in `docs/qwen35.md`, `docs/embedgemma2.md`, `docs/embedgemma2_audit.md`, `docs/bert.md`, `docs/timesfm3.md` and `docs/whisper.md` and are not restated here.

## 2. User Stories & Acceptance Scenarios

### US1: Qwen3.5 loads, prefills and decodes on Metal and refuses what it cannot run (Priority: P1)

As an application author, I load a supported Qwen3.5 checkpoint, run prefill and token-by-token decode, and get a named error for an unsupported config instead of wrong output.

**Acceptance Scenarios**:
- **Scenario 1: Config refusals are by name**
  - **Given** a config with attention bias, `mlp_only_layers`, a non-SiLU activation, a missing `tie_word_embeddings`, a non-default RoPE or an unsupported head dimension
  - **When** `Qwen35Config::from_config_json` parses it
  - **Then** it returns an error naming the unsupported field (`src/qwen35_model.rs`, `tests/qwen35_config.rs`).
- **Scenario 2: Decode obeys its session contract**
  - **Given** a `Decode` session from `Qwen35Model::prefill(ids, max_new)`
  - **When** `step` is called after `max_new` tokens, after a weight write since prefill, or after a failed step
  - **Then** the session refuses and the K/V and GDN state it holds are released on drop (`src/qwen35_model.rs`, `tests/kv_safety.rs`, `tests/qwen35_weights_release.rs`, `tests/qwen35_decode_fusion.rs`).
- **Scenario 3: Kernels agree with oracles**
  - **Given** the GDN and attention kernels
  - **When** their tests run on a device
  - **Then** they match their references (`tests/qwen35_kernels.rs`, `tests/gdn_state.rs`, `tests/gdn_gates.rs`, `tests/gdn_fixtures.rs`), and the emulator host-contract check passes off-device (`tools/msl_emu/check_qwen35.py -k host_contract`).

### US2: Quantised weights are accepted only in the supported layout (Priority: P1)

As a user of MLX 4-bit checkpoints, I get a loader that accepts only affine, 4-bit, group-64, uniform quantisation and refuses training, parameter access and the optimizer on such a model.

**Acceptance Scenarios**:
- **Scenario 1: Layout and adversarial inputs**
  - **Given** well-formed and hostile MLX Q4 tensors
  - **When** `Qwen35Model::load_mlx_q4` and the Q4 kernels run
  - **Then** the supported layout loads and hostile or mismatched ones are refused (`src/qwen35_q4.rs`, `tests/qwen35_mlx_q4_layout.rs`, `tests/qwen35_mlx_q4_adversarial.rs`, `tests/q4_shape_domain.rs`).

### US3: Embedding, sparse-encoder, forecasting and speech models run from their native checkpoints (Priority: P2)

As an application author, I run EmbeddingGemma 2 (text, image, audio, video, mixed), BERT/DistilBERT learned sparse encoders, TimesFM 3 and Whisper on Metal, with each model's own tests holding it to references.

**Acceptance Scenarios**:
- **Scenario 1: Tiny-fixture tests run without a downloaded checkpoint**
  - **Given** the committed or generated tiny fixtures
  - **When** the tiny-model tests run
  - **Then** each model's forward matches its reference (`tests/embedgemma2_tiny.rs`, `tests/embedgemma2_mm_tiny.rs`, `tests/bert_tiny.rs`, `tests/timesfm3_tiny.rs`, `tests/whisper_frontend.rs`, `tests/whisper_kernels.rs`).
- **Scenario 2: Bounded inputs are refused by name before allocation**
  - **Given** audio, video, batch or series sizes beyond a documented bound
  - **When** the model is called
  - **Then** the call is refused with the bound named (`docs/limitations-and-known-issues.md` section 2; `tests/adv_readers_attack.rs`, `tests/reader_bounds.rs`).
- **Scenario 3: Real-checkpoint parity is opt-in**
  - **Given** an environment with the real snapshot and reference directories
  - **When** the `#[ignore]`d tests are run with `--ignored`
  - **Then** they compare against sentence-transformers, transformers or upstream references (`tests/embedgemma2_model.rs`, `tests/qwen35_model.rs`, `tests/timesfm3_real.rs`); a plain `cargo test` does not cover them.

### US4: The C ABI is versioned, bounded and free of retired symbols (Priority: P1)

As a binding author, I link against a C ABI whose version I can query, whose oversized or malformed arguments are refused, and from which the training symbols are gone.

**Acceptance Scenarios**:
- **Scenario 1: Version and contract**
  - **Given** `libtessl.dylib` built from the `cdylib`
  - **When** a binding calls `tessl_abi_version()`
  - **Then** it returns 14 (`TESSL_ABI_VERSION` in `src/capi.rs`), and the contract tests check the exported surface (`tests/capi.rs`, `tests/capi_contract.rs`, `tests/capi_oversized.rs`).
- **Scenario 2: EmbeddingGemma 2 surface**
  - **Given** the embedding C ABI
  - **When** text, media, raw and multimodal entries are called
  - **Then** they behave per their tests (`src/capi_embedgemma2.rs`, `tests/capi_embedgemma2.rs`, `tests/capi_embedgemma2_media.rs`, `tests/capi_embedgemma2_raw.rs`, `tests/capi_embedgemma2_multimodal.rs`).

### US5: The Python and Go bindings refuse a mismatched library and run their host tests without a GPU (Priority: P2)

As a Python or Go caller, I get a loud failure for an ABI mismatch, and I can run the host-only tests without a device.

**Acceptance Scenarios**:
- **Scenario 1: Python**
  - **Given** `python/tessl_torch/__init__.py` loading `libtessl.dylib` with ctypes
  - **When** the library reports a version other than 14
  - **Then** a `TesslError` is raised; the host tests run with a recording stand-in and no GPU (`python/tests/test_binding_host.py`, `python/tests/test_embedgemma2_host.py`).
- **Scenario 2: Go**
  - **Given** the `go/` module (Go 1.27, darwin/arm64) over the gusset-carried engine archive
  - **When** `make -C go unit` runs
  - **Then** the engine archive's tests, gofmt, `go vet` and the unit tests pass without a GPU or checkpoint; `make -C go device` additionally needs the Metal device and runs under the heavy-job lock (`go/Makefile`, `go/embedgemma2/unit_test.go`).

## 3. Success Metrics & Testability Criteria

- **SC-001**: `TESSL_ABI_VERSION` in `src/capi.rs` is 14 and `_ABI_VERSION` in `python/tessl_torch/__init__.py` is 14 (read from both files during authoring on 2026-11-28).
- **SC-002**: `make -C go unit` passes (not run during authoring).
- **SC-003**: `python3 -m unittest python/tests/test_binding_host.py python/tests/test_embedgemma2_host.py` passes in an environment with torch (not run during authoring; `scripts/ci_local.sh` runs the host tests with the oracle python and fails loudly if torch is missing).
- **SC-004**: `scripts/ci_local.sh` ends in a verdict line that names every skipped stage (see spec 001 SC-004).
- **SC-005**: No measured speed, accuracy or memory number is a requirement of this specification. Per-model figures live in the model docs and `bench/results/`, and the imported ones are labelled unverified for this tree by `bench/results/PROVENANCE.md`.
- **SC-006**: `devcouncil spec validate --all --strict`, run from the repository root, exits zero.

## 4. Edge Cases & Exclusions

- **Exclusion**: Whole-step Qwen3.5 training, the host AdamW object, `tessl_torch` training methods and 13 training C-ABI symbols were retired at ABI 14 (owner decision D5); ojas owns training. tessl keeps per-op kernels only (`src/qwen35_bwd.rs`, `src/gdn_train.rs`, `src/attn_train.rs`, `src/cross_entropy.rs`).
- **Exclusion**: TimesFM 3 has no C ABI and no Go binding, and no bf16 operands (`docs/timesfm3.md`).
- **Exclusion**: Full decode-graph ICB replay is not wired: `PingPongCbReplay::try_replay` returns `CbReplayError::NotWired` outside dry runs, and `Decode::step` encodes live; `DecodeIcb` is opt-in and off by default (`src/decode_icb.rs`, `src/cb_replay.rs`).
- **Exclusion**: The native Int4 `MTLTensor` prefill path is not wired (`QUANT_PREFILL_GEMM_WIRED` is false in `src/mtl_tensor.rs`).
- **Edge case**: The Go binding is in-process; a Rust panic is contained, an abort or a GPU driver fault ends the Go process. A call a worker has begun runs to completion; cancellation releases the caller at its deadline and discards the result.
- **Edge case**: Other Qwen3.5 sizes than the 2B were parsed, not validated against transformers with real weights (`docs/qwen35.md` "Not done").
- **Edge case**: Real-checkpoint tests skip or fail on a machine without the weights; this checkout's reports note the Hugging Face cache was lost in a machine restore (`docs/limitations-and-known-issues.md` section 4.2, not re-checked).
