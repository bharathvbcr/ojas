//! Metal 4 GEMM, encode runtime, and neural-network kernel library for Apple
//! silicon, built on Metal Performance Primitives (MPP) TensorOps `matmul2d`.
//!
//! # Platform
//!
//! This crate is Apple-silicon only, and it does not degrade gracefully.
//! `objc2-metal` is an unconditional dependency and `build.rs` drives the Metal
//! shader compiler, so the crate **does not build at all** on Linux or on Intel
//! Macs. That is deliberate: a silent CPU fallback would make every "GPU"
//! benchmark here meaningless, so there isn't one.
//!
//! | Requirement | |
//! |---|---|
//! | OS | macOS 26 or newer |
//! | Hardware | Apple M-series with neural accelerators, for the TensorOps path |
//! | Toolchain | Xcode 26 with the Metal Toolchain component |
//! | Rust | 1.100+ (the floor of this crate and of the ojas workspace; see `Cargo.toml`) |
//!
//! The Metal compiler is **not** part of Xcode. It is a separately downloaded
//! component, and without it `build.rs` fails at the shader compile step:
//!
//! ```sh
//! xcodebuild -downloadComponent MetalToolchain
//! ```
//!
//! # Quickstart
//!
//! ```no_run
//! # #[cfg(target_os = "macos")]
//! # fn main() -> Result<(), String> {
//! use tessl::{gemm, GemmBackend, GpuRuntime};
//!
//! let rt = GpuRuntime::new()?;
//!
//! let a = rt.alloc_tensor_f32(&[4096, 2304])?;
//! let b = rt.alloc_tensor_f32(&[2304, 768])?;
//! let c = rt.alloc_tensor_f32(&[4096, 768])?;
//!
//! gemm(&a, &b, &c, GemmBackend::TensorOps)?;   // C = A @ B
//! rt.synchronize()?;
//! # Ok(())
//! # }
//! # #[cfg(not(target_os = "macos"))]
//! # fn main() {}
//! ```
//!
//! Neural-network kernels go through [`nn`], which validates every operand
//! before encoding anything:
//!
//! ```no_run
//! # #[cfg(target_os = "macos")]
//! # fn main() -> Result<(), String> {
//! use tessl::{nn, GpuRuntime};
//!
//! let rt = GpuRuntime::new()?;
//! let (rows, dim) = (512u32, 4096u32);
//!
//! let x = rt.alloc_buffer(rows as usize * dim as usize * 4)?;
//! let weight = rt.alloc_buffer(dim as usize * 4)?;
//! let out = rt.alloc_buffer(rows as usize * dim as usize * 4)?;
//!
//! nn::rms_norm_f32(&rt, &x, &weight, &out, rows, dim, 1e-6)?;
//! rt.synchronize()?;
//! # Ok(())
//! # }
//! # #[cfg(not(target_os = "macos"))]
//! # fn main() {}
//! ```
//!
//! # Module map
//!
//! | Module | What it holds |
//! |---|---|
//! | [`runtime`] | [`GpuRuntime`], buffer pools, residency sets, the encoder lease |
//! | [`gemm`](mod@gemm) | GEMM entry points, layout and precision selection, the fused epilogue |
//! | [`nn`] | Typed, shape-checked API over the promoted kernel library |
//! | [`tensor`] | [`Tensor`], [`GpuBuffer`], [`DType`], and the f16/bf16 conversions |
//! | [`dispatch`] | `Binder`, argument-table encoding, threadgroup dispatch helpers |
//! | [`decode_icb`], [`cb_replay`] | Indirect Command Buffer capture and ping-pong replay |
//! | [`kv_paged`] | Typed KV cache writes (`Bf16`/`Fp8E4M3`), split cached attention, paged KV cache writes, and paged grouped-query causal attention |
//! | [`ops`] | Elementwise helpers that are not part of a larger kernel family |
//! | `mtl_tensor` | Quantized `MTLTensor` prep, behind the `quant-prep` feature |
//! | [`ab_flags`], [`infer_trace`], [`icb_smoke`], [`npy`] | Tuning switches, tracing, smoke tests, and `.npy` I/O for benchmark parity |
//! | [`safetensors`] | A strict `.safetensors` reader, to load checkpoints straight from the Hugging Face cache |
//! | [`cross_entropy`] | LM-head cross-entropy and its gradients over the supervised rows, in vocabulary chunks |
//! | [`qwen35_bwd`] | Backward of the Qwen3.5 row-local ops: RMSNorm, gated RMSNorm, SwiGLU, output gate, causal conv + SiLU, GDN gates, Q/K norm + RoPE, embedding |
//! | [`gdn_train`] | The gated delta rule for training: forward and backward at transformers' op seam |
//! | [`attn_train`] | Full attention for training: the forward with its log-sum-exp, and the backward |
//! | [`attn_prefill_bf16`] | Qwen3.5 prefill attention with bf16 Q/K/V tiles (opt-in; the f32 path stays the default) |
//! | [`qwen35_adamw`] | One AdamW step on device-resident f32 tensors, in place (the launcher of `qwen35_adamw.metal`'s f32 kernel) |
//! | [`embedgemma2_tok`] | EmbeddingGemma 2's tokenizer in Rust: the snapshot's BPE `tokenizer.json`, the ids sentence-transformers feeds the model, decode |
//! | [`media`] | Native image, audio and video decoding for EmbeddingGemma 2 through ImageIO, AudioToolbox and AVFoundation: a file or its bytes to the raw inputs `embedgemma2_pre` takes |
//! | [`embedgemma2_media`] | An image, audio or video file (or its bytes) to the towers' inputs: `media` decoding then `embedgemma2_pre` preprocessing, one medium at a time |
//! | [`capi`] | The C ABI (`libtessl.dylib`) that `python/tessl_torch` calls through `ctypes` |
//! | [`capi_embedgemma2`] | The C ABI's EmbeddingGemma 2 entries: load a snapshot, embed text, token ids, raw media, files and bytes, and text interleaved with media |
//! | [`whisper`] | Native Metal 4 GPU Whisper inference engine (`tiny`..`large-v3-turbo` in `f32`, `bf16`, `f16`, `i8`) and 30 s seek transcription loop |
//! | [`whisper_kernels`] | Shape-validated Metal 4 GPU launchers for `kernels/whisper.metal` (Conv1d im2col, STFT/log-mel, `D=64` cross-attention alignment, median/z-score post-proc) |
//! | [`whisper_mel`] | Native AudioToolbox 16 kHz audio loading, 30 s chunking, periodic Hann window, Slaney mel filterbanks, and `f64` reference log-mel |
//! | [`whisper_tok`] | Pure-Rust GPT-2 byte-level BPE Whisper tokenizer (`tokenizer.json`), special/timestamp tokens, and word splitting |
//! | [`whisper_align`] | Alignment-head tables, DTW word-level timestamp alignment, and HyperFrames `caption-skin.html` / SRT / VTT / JSON formatters |
//!
//! # Encode model
//!
//! Encoding is **Metal 4 only**: `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`,
//! `MTL4ArgumentTable`, `MTLResidencySet`. The legacy `MTLCommandQueue` path is
//! deliberately absent rather than merely unused.
//!
//! By default each dispatch gets its own command buffer and commits. That is
//! the safe shape for a caller who synchronizes after every step, and it is
//! also the expensive one: a submit-and-wait round trip is roughly 0.25 ms, so
//! a small kernel measures the driver rather than the shader. Call
//! [`runtime::GpuRuntime::set_async_encode`] with `true` and dispatches
//! accumulate into one command buffer until [`runtime::GpuRuntime::synchronize`].
//! On an elementwise kernel at n=4096 that is 203 µs against 4.1 µs, a factor
//! of about 49. A library call that owns its wait opens
//! [`runtime::GpuRuntime::async_scope`] instead, which batches the same way
//! without changing the caller's flag; the model `encode` calls
//! (`embedgemma2`, `bert`) do.
//!
//! # Kernels
//!
//! 52 Metal sources compile to 445 kernel entry points: RMSNorm, gated MLP
//! activations, flash attention (sliding-window and global), fused
//! RMSNorm+QKV+RoPE, MLX-format Q4 GEMV/GEMM, Q8 GEMV and a per-group matmul2d
//! GEMM, an exact int8×int8 GEMM, W4A8, decode-only GQA, a fixed-order f32
//! GEMM, KV cache stores, embedding lookup, row-wise
//! softmax/sum/max, and softcap sampling. [`nn`] exposes them through 95
//! shape-checked functions. The
//! Qwen3.5 layer kernels — the gated delta net (chunked prefill and
//! snapshot-reading decode), its causal conv and gated norm, the attention
//! extras, and answer-row scoring — are in [`qwen35`], and the whole
//! Qwen3.5 text forward and decode built from them in [`qwen35_model`]. The LM-head
//! cross-entropy and its gradients are in [`cross_entropy`], and the gated
//! delta rule's training forward and backward in [`gdn_train`], and the
//! backward of the layer's row-local ops in [`qwen35_bwd`], and full
//! attention's training forward and backward in [`attn_train`]. A whole
//! training step is not here: it retired with ABI 14, and ojas (the Tape over
//! `ojas-metal`) owns Metal training on these kernels. One AdamW step over
//! device tensors is [`qwen35_adamw`]. The EmbeddingGemma 2
//! text encoder (bidirectional windowed attention, row-range mean pooling and
//! normalization) is [`embedgemma2`], and its vision tower and multimodal
//! embedder (image patches to soft tokens) are [`embedgemma2_vision`], and the
//! text encoder and both towers behind one snapshot and one call are
//! [`embedgemma2_mm`]. The towers' inputs from raw data (an image, 16 kHz audio,
//! decoded video frames) are made on the CPU, with no Python processor, by
//! [`embedgemma2_pre`], and the tokenizer that turns a text into the encoder's
//! ids (no Python) is [`embedgemma2_tok`].
//!
//! 45 of these were promoted out of `gemma-metal`, where they were reachable
//! only as raw pipeline-name strings through an overlay metallib. All 45 now
//! carry a numeric test against an independent reference rather than a name
//! check; see the crate's `tests/` directory and `docs/verification.md`.
//!
//! Gemma-specific kernels stayed behind: Per-Layer Embeddings (`ple_lookup*`)
//! and the persistent-interpreter prototype (`persistent_interp*`).
//!
//! # Feature flags
//!
//! | Feature | Default | |
//! |---|---|---|
//! | `quant-prep` | off | Compiles `mtl_tensor`'s host-side `MTLTensor` helpers (size, allocate, wrap a buffer, bind; Int8 only). Nothing in tessl calls them and no quantized GEMM uses them, so they stay behind a flag. Quantized TensorOps does not need them: `nn::gemm_i8_dequant` is in the default build. |
//!
//! # Performance
//!
//! Apple M5 Pro, paired interleaved rounds against torch 2.13 (MPS) and MLX,
//! geomean of per-shape medians over an eight-shape ladder:
//!
//! | Comparison | Geomean | Shapes below 1.0 |
//! |---|---|---|
//! | tf32-relaxed vs. MPS f32 | 2.11× | 0 of 8 |
//! | bf16 vs. MLX bf16 | 2.55× | 0 of 8 |
//! | f32 exact vs. MPS f32 | 1.12× | 2 of 8 |
//! | bf16 vs. MPS bf16 | 1.03× | 4 of 8 |
//!
//! bf16 against Apple's own bf16 GEMM is **parity, not a win**. The result
//! worth quoting is the tf32 lane. Peak observed throughput is 26,642 GFLOP/s
//! (bf16, 4096³), 16,293 (tf32) and 6,431 (f32 exact).
//!
//! Reproduce with `cargo run --release --bin bench_gemm_sweep` and
//! `bench_paired --format rows:shape,backend,gflops` (recipe in
//! `docs/benchmarking.md`). Single
//! runs on this hardware fluctuate 15–20% as the power governor moves, so
//! cross-runtime claims come from paired sweeps only.
//!
//! # Notes for contributors
//!
//! **Tests need `--test-threads=1`.** GPU tests share default command encoders
//! across threads and are not safe to run concurrently. The integration suite
//! serializes itself with a mutex regardless, because a suite that only passes
//! when the caller remembers a flag is a suite that fails in CI.
//!
//! **A `.metal` edit must reach the build.** Kernel sources are compiled
//! ahead-of-time by `build.rs` into a metallib, and shader files reach that
//! build through a path Cargo does not infer. `build.rs` therefore emits
//! `rerun-if-changed` for every `.metal` **and `.h`** individually — not for the
//! directory, whose mtime does not move when a file is edited in place. Without
//! that, an edited kernel silently stays stale while the tests report a pass.
//!
//! **Name checks are not correctness tests.** `tests/promoted_kernels.rs`
//! asserts each promoted entry point resolves from this crate's own metallib.
//! That gates the migration, not the arithmetic: a kernel can resolve, dispatch,
//! and return wrong numbers, and one of them wrote 4 output rows out of 512
//! while passing that test and an adversarial error-path test. New kernels need
//! a numeric test against an independent reference.
//!
//! **Seed outputs with a sentinel when testing.** Zero-filling makes "never
//! written" indistinguishable from "written correctly", because zero is a
//! plausible result. Several tests here fill the output with an implausible
//! value first and assert none of it survives.
//!
//! **Where a kernel family is selected by an enum or a bool, test every arm.**
//! Two dispatch-geometry bugs lived in non-default arms of families whose
//! default arm was tested and correct.
//!
//! # Unsafe code
//!
//! The `unsafe` in this crate falls into two classes, and only one of them
//! carries an obligation worth writing down per call site.
//!
//! **Objective-C message sends.** `objc2` marks every Metal protocol method
//! `unsafe`, because the bindings cannot prove the receiver is live or that the
//! arguments satisfy a contract stated only in Apple's documentation. These are
//! the large majority. The obligation each one discharges is the same: the
//! receiver is a `Retained` handle this crate owns, so it is alive for the
//! call; the arguments are bounds-checked before the send wherever Metal states
//! a range; and encoder methods run inside [`runtime::GpuRuntime::with_binder`],
//! which holds the encoder lease that makes concurrent encoding impossible.
//! They are not individually annotated — 48 copies of that paragraph would bury
//! the ones that matter.
//!
//! **Raw pointer and slice construction.** Reinterpreting a Metal buffer's
//! `contents()` as a typed slice, or a `Vec`'s storage as bytes. These carry
//! real, site-specific obligations — pointer validity, length, alignment,
//! aliasing, and whether the GPU could be writing the same bytes — and every
//! one of them has a `// SAFETY:` comment stating which invariant makes it
//! sound and where that invariant is established.
//!
//! **The `Binder` is the raw-kernel escape hatch.** [`runtime::GpuRuntime::with_binder`]
//! is safe and hands out a [`dispatch::Binder`] that runs any pipeline; the
//! scalars it binds are not checked against the buffers a kernel indexes, so a
//! bad count can make a kernel run past a buffer. That is a deliberate
//! trade-off (`unsafe fn with_binder` would break every raw-kernel caller), not
//! an oversight; see the `Binder` docs. Operations that take a raw address
//! (`Binder::bind_addr`, `Binder::bind_resource_id`) are `unsafe`, and
//! `Binder::bind_bytes` only ever copies into the runtime-owned const arena.
//!
//! If you add an `unsafe` block that is not a bare message send, it belongs in
//! the second class: write the comment.

#![cfg_attr(not(target_os = "macos"), allow(rustdoc::broken_intra_doc_links))]
#![cfg(target_os = "macos")]

pub mod ab_flags;
pub mod attn_prefill_bf16;
pub mod attn_train;
pub mod bert;
mod bounded_file;
pub mod capi;
pub mod capi_embedgemma2;
pub mod cb_replay;
mod config_json;
pub mod conv;
pub mod cross_entropy;
pub mod decode_icb;
pub mod dequant;
pub mod dispatch;
pub mod dispatch_stamps;
pub mod embedgemma2;
pub mod embedgemma2_audio;
pub mod embedgemma2_media;
pub mod embedgemma2_mm;
pub mod embedgemma2_pre;
pub mod embedgemma2_tok;
pub mod embedgemma2_vision;
pub mod emeans;
mod encode_batch;
pub mod gdn_train;
pub mod gemm;
mod i8_pipeline;
pub mod icb_smoke;
pub mod infer_trace;
pub mod kv_paged;
mod loader;
pub mod media;
#[cfg(feature = "quant-prep")]
pub mod mtl_tensor;
pub mod nn;
pub use ojas_io::npy;
pub mod exact_ops;
pub mod ops;
mod par_batch;
#[cfg(test)]
mod parser_mutation;
pub mod pool_ledger;
pub mod qwen35;
pub mod qwen35_adamw;
pub mod qwen35_bwd;
pub mod qwen35_model;
pub mod qwen35_params;
pub mod qwen35_q4;
pub mod runtime;
pub use ojas_io::safetensors;
pub mod shared;
pub mod shared_buf;
pub mod sq_norm;
pub mod tensor;
pub mod timesfm3;
pub mod timesfm3_forecast;
pub mod timesfm3_host;
pub mod whisper;
pub mod whisper_align;
pub mod whisper_kernels;
pub mod whisper_mel;
pub mod whisper_tok;

pub use cb_replay::{
    cb_replay_api_gap_summary, survey_cb_replay_api_gaps, CbReplayApiGap, CbReplayError, CbReplayPhase, CbSlot,
    PingPongCbReplay,
};
pub use decode_icb::{
    begin_decode_icb_capture, binder_encode_nop, clear_binder_encode_nop, decode_icb_capture_active,
    decode_icb_enabled, end_decode_icb_capture, icb_execute_enabled, icb_pipelines_enabled, icb_triage_enabled,
    pipeline_icb, set_decode_icb, set_icb_execute, set_icb_pipelines, set_icb_triage, take_decode_icb_capture,
    BinderEncodeNopGuard, DecodeIcb, DecodeIcbBind, DecodeIcbCapture, DecodeIcbCommand,
};
pub use gemm::{
    cast_f16_to_f32, cast_f32_to_f16, gemm, gemm_batched, gemm_epilogue, gemm_f32, Activation, BatchStrides,
    BatchedGemm, Epilogue, GemmBackend,
};
pub use icb_smoke::{icb_smoke_enabled, run_copy_f32_smoke, set_icb_smoke, IcbBindBridge, IcbCopySmoke};
#[cfg(feature = "quant-prep")]
pub use mtl_tensor::{nax_verify_readiness, NaxVerifyReadiness, QuantDType, QUANT_PREFILL_GEMM_WIRED};
pub use ops::softcap_f32;
pub use pool_ledger::{LedgerClass, LedgerRefused, OjasBudgetLedger, PoolLedger, PoolResident};
pub use runtime::{
    is_allocation_failure, AllocFailure, BufferKind, DeviceMemoryInfo, GpuRuntime, ParamsBuffer, PrecisionMode,
};
pub use shared::{Shared, Timeline};
pub use tensor::{DType, GpuBuffer, Tensor};

/// Metallib produced by `build.rs`.
///
/// The path is the on-disk artifact (`DEP_TESSL_METALLIB` publishes the same
/// string). [`GpuRuntime::new`] does not open it: the bytes are embedded with
/// `include_bytes!` and loaded through `newLibraryWithData`. Tooling that
/// inspects the shader binary, such as `metal-nm`, still reads this path.
pub fn metallib_path() -> &'static str {
    env!("TESSL_METALLIB")
}
