# Data Model

No database. State is in-process model handles, GPU buffers and per-session decode state. Persistence is none; checkpoints are read-only inputs.

## 1. Entities & Types

| Entity | Defined in | Role |
| :--- | :--- | :--- |
| `Qwen35Config` | `src/qwen35_model.rs` | Parsed from `config.json` by `from_config_json`; refuses unsupported features by name. |
| `Qwen35Model` | `src/qwen35_model.rs` | Loaded weights; `load`, `load_tower` (no LM head), `load_mlx_q4`; `forward`, `forward_rows`, `begin` (returns `Staged`), `prefill(ids, max_new)` (returns a `Decode` session and first-token logits). |
| `Staged` | `src/qwen35_model.rs` | Prefill snapshot; `score_answers`. |
| `Decode` | `src/qwen35_model.rs` | One sequence: per-layer carried state (attention K/V for `ids.len() + max_new` positions, GDN recurrent and conv state) until dropped; `step(id)` returns `[vocab]` f32 logits; `set_fusion` selects fused add+RMSNorm and gate/up+SiLU. |
| `MlxQuant` | `src/qwen35_q4.rs` | The accepted quantisation description: affine, 4 bits, group size 64, uniform. |
| `EmbedGemma2Model`, `EmbedGemma2Multimodal`, `MmItem` | `src/embedgemma2.rs`, `src/embedgemma2_mm.rs` | Text encoder and multimodal facade over text, image, audio, video, timestamped video and mixed items; vision and audio towers in `src/embedgemma2_vision.rs`, `src/embedgemma2_audio.rs`. |
| `BertSparseModel`, `BertConfig` | `src/bert.rs` | Learned sparse document encoders (`BertForMaskedLM`, `DistilBertForMaskedLM`). |
| `Timesfm3Model` | `src/timesfm3.rs` | `load`, `decode`, `predict_batch`, `forward`; host steps in `src/timesfm3_host.rs`. |
| Whisper modules | `src/whisper.rs`, `src/whisper_mel.rs`, `src/whisper_kernels.rs`, `src/whisper_align.rs`, `src/whisper_tok.rs` | GPU log-mel, Conv1d, alignment and tokenizer. |
| `TESSL_ABI_VERSION` and C symbols | `src/capi.rs`, `src/capi_embedgemma2.rs` | C ABI at version 14; `TESSL_MAX_DIMS = 6` bounds tensor rank across the ABI. |
| `tessl_torch` | `python/tessl_torch/__init__.py`, `python/tessl_torch/embedgemma2.py` | ctypes binding: `cross_entropy`, `cross_entropy_rows`, `clip_coef`, `Qwen35` (load and parameter access), EmbeddingGemma 2. |
| Go package `embedgemma2` | `go/embedgemma2/` | `Load`, `Options`, `Model.EmbedTexts` and media/mixed entry points, `Segment`, `*embedgemma2.Error`. |
| `tessl-embed` | `go/cmd/tessl-embed/` | HTTP server implementing Ollama's `/api/embed` on `127.0.0.1`. |

## 2. Invariants

1. A config or checkpoint the engine cannot run is refused by name at load; nothing is guessed.
2. A `Decode` session refuses `step` after `max_new` tokens, after a weight write since prefill, and after a failed step.
3. An MLX Q4 model refuses training, parameter access, the optimizer and `score_answers`; a `load_tower` model refuses forward, `prefill` and `Staged::logits` because it has no LM head.
4. The C ABI version is a single number (14); a binding built for another number refuses to load the library.
5. The retired training symbols are absent from the ABI and the Python module; tessl holds per-op training kernels only.
6. Embedding rows returned by the Go binding are L2-normalised `[]float32` of width `EmbeddingDim()`.
7. Bounded inputs (audio clips and frames, TimesFM patch rows and variates) are refused with the bound named before allocation.
