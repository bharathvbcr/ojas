# Whisper (Metal 4 GPU & Word-Level Timestamps)

`tessl::whisper` runs OpenAI Whisper (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`, `large-v3-turbo`, and `distil-whisper` checkpoints with `head_dim = 64`) natively on Apple Silicon GPUs through Metal 4 and MPP TensorOps — replacing CPU-only `ctranslate2` (`--device cpu --compute_type int8`) on macOS, with zero Python or `ffmpeg` on the path.

It is structured across five modules and two binaries:

| Layer | Module / Binary | Responsibility |
|---|---|---|
| Audio frontend | `tessl::whisper_mel` | 16 kHz mono decoding via `tessl::media::audio` (AudioToolbox: WAV, MP3, M4A, MP4, MOV), 30 s zero/reflect-padded chunking, periodic Hann window, Slaney mel filterbank (80 / 128 bins), and `f64` reference `log_mel_spectrogram_f64`. |
| Tokenizer | `tessl::whisper_tok` | Pure-Rust GPT-2 byte-level BPE loaded from HuggingFace `tokenizer.json`, special/language/timestamp (`0.00`..`30.00`) tokens, non-speech suppression IDs, and Unicode/space word splitting. |
| Aligner & captions | `tessl::whisper_align` | Built-in alignment-head tables (`tiny`..`large-v3-turbo`, or `generation_config.json`), exact DTW (`dtw`), punctuation merging & pause clamping (`align_words`), and HyperFrames `caption-skin.html` / JSON / SRT / VTT formatters. |
| GPU kernels | `tessl::whisper_kernels` + `kernels/whisper.metal` | Shape-validated Metal 4 launchers for Conv1d `k=3` im2col, GPU 400-pt STFT + Slaney log-mel, fused `D=64` cross-attention with selective alignment-head capture, GPU alignment z-score + width-7 median + head mean, token+pos embedding, and bias+erf GELU. |
| Inference engine | `tessl::whisper` | HuggingFace single-file or sharded `.safetensors` loader (`F32`, `F16`, `BF16` storage), GPU encoder + precomputed cross-attention K/V cache + causal self-attention decoder in `F32`, `Bf16`, `F16`, and `Int8`, timestamp logit rules, and 30 s seek loop. |
| CLI & bench | `tessl_whisper`, `bench_whisper` | Production transcription/caption CLI and multi-round GPU latency benchmark across `tiny`, `small`, and `large-v3-turbo`. |

---

## Metal 4 Kernels & Zero-Transpose `f16` TensorOps GEMM

`kernels/whisper.metal` adds 19 Metal 4 kernel entry points (and `kernels/matmul_tensorops.metal` adds 2 `f16` NT GEMM entry points, bringing `tessl` to 49 Metal sources and 414 kernel entry points):

- **GPU Log-Mel Spectrogram (`whisper_stft_power_f32`, `whisper_mel_proj_log10_f32`, `whisper_mel_global_max_f32`, `whisper_mel_clamp_norm_f32`):** Computes the 400-pt periodic Hann DFT power spectrum (`201` frequency bins, `hop = 160`, `3000` frames per 30 s chunk), projects onto the `[n_mels, 201]` Slaney mel filterbank, computes `log10(max(x, 1e-10))`, reduces the global max, and applies `max(x, global_max - 8.0)` and `(x + 4.0) / 4.0`.
- **Conv1d `k=3` im2col (`whisper_conv1d_im2col_k3_{f32,bf16,f16}`):** Converts `[C_in, T_in]` or `[T_in, C_in]` activations (`padding = 1`, `stride = 1` or `2`) into `[T_out, 3 * C_in]` ready for zero-transpose NT GEMM against PyTorch `[C_out, C_in, 3]` weights.
- **Zero-Transpose IEEE `f16` NT TensorOps GEMM (`matmul2d_tensorops_nt_f16_f32`, `matmul2d_tensorops_nt_f16_f32_bias`):** Cooperative-destination 128×64 `sg4` MPP `matmul2d` kernels in `kernels/matmul_tensorops.metal` exposed via `tessl::gemm::gemm_nt_f16` and `gemm_nt_f16_bias`, matching the existing `bf16` NT path without host or device weight transposes.
- **Fused `D=64` Cross-Attention (`whisper_cross_attn_h64_{f32,bf16,f16}`):** Full non-causal attention for both prefill (`T_q >= 1`) and single-token decode (`T_q == 1`). Takes an optional `CrossAttnAlign` head-slot map (`WHISPER_ALIGN_SKIP_HEAD` for non-alignment heads) and writes post-softmax alignment probabilities `P[slot, t_q, t_k]` directly in the same pass without a second `QK^T` pass.
- **Alignment Post-Processing (`whisper_align_zscore_median_mean_f32`):** Per-`(head, token)` z-score normalization, width-7 1D median filtering, and head averaging on GPU before DTW.
- **Layer Helpers (`whisper_bias_gelu_erf_{f32,cast_bf16,cast_f16}`, `whisper_add_pos_f32`, `whisper_embed_token_pos_f32`, `whisper_residual_add_f32`, `whisper_layer_norm_cast_{bf16,f16}`):** Exact `erf` GELU (reusing `bert.metal`'s Chebyshev `erfc`), fused bf16/f16 store casts for the next linear layer, and OOB-clamped embedding lookup (writing NaN bit-pattern `0x7fc00000u` on out-of-vocab IDs).
- **Reused `tessl` Kernels:** Bidirectional `D=64` encoder attention uses `tessl::embedgemma2::encoder_attn` / `encoder_attn_bf16_out`; causal decoder self-attention uses `nn::kv_store_timestep_pair`, `nn::flash_attn_rows` (`h64_r8_g8`), and `nn::flash_attn_decode_values` (`h64_c256_r8`); LayerNorm uses `bert_layer_norm_f32`; `Int8` linear layers use `crate::i8_pipeline`.

---

## Command Line (`tessl_whisper`)

```sh
cargo run --release --bin tessl_whisper -- \
  --model /path/to/whisper-large-v3-turbo \
  --audio /path/to/video_or_audio.mp4 \
  --precision bf16 \
  --language en \
  --word-timestamps \
  --format hyperframes-html \
  --caption-skin /Users/bharath/Code/content/brand/caption-skin.html \
  --width 1920 --height 1080 \
  -o compositions/captions.html
```

Supported flags (see `src/bin/tessl_whisper.rs`):

- `--model <dir>`: HuggingFace Whisper snapshot directory (`config.json`, `model.safetensors` or sharded index, `tokenizer.json`, optional `generation_config.json`).
- `--audio <file>`: Input audio or video file (`WAV`, `MP3`, `M4A`, `MP4`, `MOV`), decoded natively via AudioToolbox.
- `--precision <mode>`: `f32`, `bf16`, `f16` (default), or `i8`.
- `--language <code>`: Language code (`en`, `es`, `fr`, etc.; default auto-detect).
- `--task <task>`: `transcribe` (default) or `translate`.
- `--word-timestamps`: Extract GPU cross-attention alignment weights + DTW word-level timestamps.
- `--format <fmt>`: `json` (default), `srt`, `vtt`, `hyperframes-json`, or `hyperframes-html`.
- `--caption-skin <path>`: HyperFrames HTML template (required for `--format hyperframes-html`).
- `--width <px>`, `--height <px>`: Canvas dimensions injected into `hyperframes-html` (defaults: `1920` × `1080`).
- `-o, --output <path>`: Output file path (default: stdout).

---

## Verification & M5 Pro GPU Benchmarks

### Verification status (2026-11-26)

- **Strict Metal 4 `-Werror` + clippy:** `TESSL_METAL_WERROR=1 CARGO_BUILD_JOBS=2 cargo clippy --all-targets -- -D warnings` — 0 warnings.
- **Kernel & frontend parity:** `tests/whisper_kernels.rs` (10/10 against `f64` references with sentinel-filled outputs and zero-dispatch adversarial checks), `tests/whisper_frontend.rs` (15/15 device-free, including inside `sandbox-exec` IOKit-deny), and `tests/whisper_e2e.rs` (5/5 seeded synthetic Whisper `f64` parity across `F32`, `Bf16`, `F16`, and `Int8` plus GPU cross-attention DTW word-timestamp recovery).
- **Repo audit & hosted CI gates:** `audit_gemm_tiles` (18/18), `f16` (6/6), `kernel_fast_math` (15/15), `shader_index_arithmetic` (38/38), `host_access_ban` (6/6), `kernel_coverage` (64/64), `promoted_kernels` (5/5), `docs_name_real_tools` (7/7), `scripts/hosted_tests.sh` (`132 invocations, 1871 tests ran`), and `scripts/hosted_tests.sh --outside` (`hosted_completeness` passed).
- **Real checkpoint gap:** No HuggingFace Whisper safetensors checkpoint was cached locally at the time of verification, so end-to-end transcription against a downloaded real checkpoint has not been run yet; all model parity checks ran against seeded synthetic Whisper weights and an independent `f64` reference.

### M5 Pro latency (`bench_whisper`, synthetic weights)

Measured on Apple M5 Pro (`CARGO_BUILD_JOBS=2 cargo run --release --bin bench_whisper`, `BENCH_WARMUP=2`, `BENCH_ITERS=5`, 30 s chunk + 32 decode tokens, 2026-11-26):

| Model | Precision | Weights | Mel (30s) | Encoder median `[min..max]` | Dec/tok median `[min..max]` | 30s (32t) median `[min..max]` | RTFx |
|---|---|---:|---:|---:|---:|---:|---:|
| `tiny` | `f32` | 220.1 MiB | 3.78 ms | 9.63 ms `[9.52..9.99]` | 2.93 ms `[2.74..3.13]` | 104.84 ms `[102.44..109.43]` | 286.2x |
| `tiny` | `bf16` | 149.6 MiB | 1.81 ms | 5.38 ms `[3.89..5.56]` | 2.18 ms `[2.17..2.25]` | 79.77 ms `[79.30..80.87]` | **376.1x** |
| `tiny` | `f16` | 149.6 MiB | 2.06 ms | 6.94 ms `[5.39..7.12]` | 2.13 ms `[2.11..2.21]` | 81.11 ms `[80.16..93.77]` | 369.9x |
| `tiny` | `i8` | 114.7 MiB | 1.95 ms | 17.18 ms `[15.72..17.40]` | 25.23 ms `[22.75..26.86]` | 615.12 ms `[524.31..754.21]` | 48.8x |
| `small` | `f32` | 1074.2 MiB | 1.79 ms | 74.86 ms `[74.22..75.31]` | 10.65 ms `[10.39..11.55]` | 510.86 ms `[448.31..552.87]` | 58.7x |
| `small` | `bf16` | 616.5 MiB | 1.83 ms | 29.74 ms `[26.30..31.56]` | 7.48 ms `[7.24..11.94]` | 272.98 ms `[270.19..276.74]` | 109.9x |
| `small` | `f16` | 616.5 MiB | 1.88 ms | 42.20 ms `[41.29..42.55]` | 7.26 ms `[7.15..7.36]` | 270.88 ms `[258.56..284.45]` | **110.8x** |
| `small` | `i8` | 388.6 MiB | 1.83 ms | 68.01 ms `[64.46..70.59]` | 70.81 ms `[65.57..71.64]` | 2333.43 ms `[2132.78..2768.84]` | 12.9x |
| `large-v3-turbo` | `f32` | 3339.0 MiB | 2.73 ms | 578.92 ms `[536.19..597.69]` | 7.35 ms `[7.29..7.82]` | 782.36 ms `[750.74..839.54]` | 38.3x |
| `large-v3-turbo` | `bf16` | 1802.0 MiB | 1.90 ms | 162.05 ms `[153.51..184.76]` | 4.70 ms `[4.46..4.83]` | 327.31 ms `[325.03..337.02]` | **91.7x** |
| `large-v3-turbo` | `f16` | 1802.0 MiB | 1.78 ms | 199.29 ms `[191.06..205.10]` | 4.43 ms `[4.34..4.62]` | 358.43 ms `[347.58..367.52]` | 83.7x |
| `large-v3-turbo` | `i8` | 1035.4 MiB | 1.91 ms | 278.47 ms `[252.07..1080.94]` | 29.68 ms `[27.70..30.78]` | 920.50 ms `[897.70..985.21]` | 32.6x |
