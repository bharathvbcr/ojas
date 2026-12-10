# Tasks: 002 - Mac Inference Engine, C ABI 14 and the Python and Go Bindings

## Phase 1: Qwen3.5 Inference (Shipped)
- [x] [T-001] [US1] Parse Qwen3.5 configs and refuse unsupported features by name `src/qwen35_model.rs` `tests/qwen35_config.rs` tests: cargo test --release --test qwen35_config
- [x] [T-002] [P] [US1] Provide the GDN and attention kernels for prefill and decode `src/qwen35.rs` `kernels/qwen35_gdn.metal` `kernels/qwen35_attn.metal` `tests/qwen35_kernels.rs` `tests/gdn_state.rs`
- [x] [T-003] [P] [US1] Provide prefill, scoring and a decode session that releases its state on drop `src/qwen35_model.rs` `tests/kv_safety.rs` `tests/qwen35_weights_release.rs` `tests/qwen35_staged.rs`
- [x] [T-004] [P] [US1] Provide opt-in fused decode `tests/qwen35_decode_fusion.rs`
- [x] [T-005] [P] [US1] Check the Qwen3.5 kernels off-device with the emulator host contract and kernel cases `tools/msl_emu/check_qwen35.py` `tools/msl_emu/check_qwen35_model.py`

## Phase 2: Quantisation (Shipped)
- [x] [T-006] [US2] Load MLX affine 4-bit group-64 checkpoints and refuse other layouts `src/qwen35_q4.rs` `tests/qwen35_mlx_q4_layout.rs` `tests/qwen35_mlx_q4_adversarial.rs`
- [x] [T-007] [P] [US2] Provide Q4 and Q8 GEMV kernels with shape-domain and layout tests `kernels/gemv_q4_mlx.metal` `kernels/gemv_q8.metal` `tests/q4_shape_domain.rs` `tests/q4_interleaved.rs`

## Phase 3: Other Models (Shipped)
- [x] [T-008] [US3] Provide EmbeddingGemma 2 text, vision and audio towers with tiny-fixture tests `src/embedgemma2.rs` `src/embedgemma2_vision.rs` `src/embedgemma2_audio.rs` `tests/embedgemma2_tiny.rs` `tests/embedgemma2_vision_tiny.rs` `tests/embedgemma2_audio_tiny.rs`
- [x] [T-009] [P] [US3] Provide the multimodal facade and media preprocessing with bounded readers `src/embedgemma2_mm.rs` `src/embedgemma2_media.rs` `tests/embedgemma2_mm_tiny.rs` `tests/reader_bounds.rs` `tests/adv_readers_attack.rs`
- [x] [T-010] [P] [US3] Provide BERT and DistilBERT learned sparse encoders `src/bert.rs` `kernels/bert.metal` `tests/bert_tiny.rs` `tests/bert_kernels.rs`
- [x] [T-011] [P] [US3] Provide TimesFM 3 with host steps and a CSV command line `src/timesfm3.rs` `src/timesfm3_host.rs` `src/bin/timesfm3_forecast.rs` `tests/timesfm3_tiny.rs` `tests/timesfm3_host.rs`
- [x] [T-012] [P] [US3] Provide Whisper log-mel, Conv1d, alignment and tokenizer `src/whisper.rs` `src/whisper_mel.rs` `kernels/whisper.metal` `tests/whisper_frontend.rs` `tests/whisper_kernels.rs`

## Phase 4: C ABI and Bindings (Shipped)
- [x] [T-013] [US4] Export the versioned C ABI with an oversized-argument refusal and a contract test `src/capi.rs` `tests/capi.rs` `tests/capi_contract.rs` `tests/capi_oversized.rs`
- [x] [T-014] [P] [US4] Export the EmbeddingGemma 2 C ABI for text, media, raw and multimodal inputs `src/capi_embedgemma2.rs` `tests/capi_embedgemma2.rs` `tests/capi_embedgemma2_media.rs` `tests/capi_embedgemma2_raw.rs` `tests/capi_embedgemma2_multimodal.rs`
- [x] [T-015] [US5] Refuse a mismatched ABI in the Python binding and run host tests with a recording stand-in `python/tessl_torch/__init__.py` `python/tests/test_binding_host.py` `python/tests/test_embedgemma2_host.py`
- [x] [T-016] [P] [US5] Provide the Go EmbeddingGemma 2 binding over gusset with unit, device and adversarial `SetMaxTokens` tests `go/embedgemma2/model.go` `go/embedgemma2/unit_test.go` `go/embedgemma2/setmaxtokens_adversarial_test.go` tests: make -C go unit
- [x] [T-017] [P] [US5] Serve Ollama's `/api/embed` on loopback from `tessl-embed` `go/cmd/tessl-embed/main.go` `go/cmd/tessl-embed/server.go`

## Phase 5: Retirement of Training (Shipped)
- [x] [T-018] [US4] Remove whole-step training, the AdamW object and 13 training symbols at ABI 14, keeping per-op kernels `src/qwen35_bwd.rs` `src/gdn_train.rs` `src/attn_train.rs` `src/cross_entropy.rs` `src/qwen35_adamw.rs` `CHANGELOG.md`

## Phase 6: Open Work Recorded in docs/limitations-and-known-issues.md
- [ ] [T-019] [P] [US5] Remove the retired training descriptions that survive in `docs/README.md`, `docs/qwen35.md` and `python/README.md`, and correct the `Qwen35` class docstring `docs/README.md` `docs/qwen35.md` `python/README.md` `python/tessl_torch/__init__.py`
- [ ] [T-020] [P] [US1] Validate Qwen3.5 sizes other than the 2B against transformers with real weights (parsed, not yet run) `docs/qwen35.md` `tools/qwen35_ref/make_reference.py` `tests/qwen35_model.rs`
- [ ] [T-021] [P] [US3] Time `bench_timesfm3` and record the result `src/bin/bench_timesfm3.rs` `CHANGELOG.md`
- [ ] [T-022] [P] [US1] Wire a native Int4 prefill route through a host `MTLTensor` descriptor, or retire `QUANT_PREFILL_GEMM_WIRED` `src/mtl_tensor.rs` `kernels/gemm_q4_mlx_tensorops.metal`
