# PyTorch parity plan

Recorded 2026-10-01 on an Apple M5 Pro running macOS 27. **Rows 20–24 of the section 1 table were
re-derived from the code on 2026-11-01 at `dac0b5b`** and no longer carry the 2026-10-01 reading;
every other row in this document is still as recorded on 2026-10-01 and is a month stale. The
re-derivation method and what it could not establish are stated above that table.

Each claim carries a label:

- **verified**: a command was run, or a line was read, in this session (file:line given).
- **inferred**: reasoned from evidence.
- **unverified**: taken from a document and not re-checked.

The research behind this plan came from six read-only agents plus a per-crate test baseline. Their findings are summarized here, and the load-bearing ones were spot-checked against source.

## 0. Baseline of the working tree before any edit (verified)

`run_baseline.sh` (a gitignored lane file, not kept) ran `cargo test -p <crate> --release -- --test-threads=1` on the uncommitted tree as it stood.

| crate | passed | failed | ignored |
| :--- | ---: | ---: | ---: |
| ojas-core | 37 | 0 | 0 |
| ojas-cpu | 89 | 0 | 3 |
| ojas-simd | 20 | 0 | 0 |
| ojas-autograd | 28 | 0 | 0 |
| ojas-io | 36 | 0 | 0 |
| ojas-data | 21 | 0 | 0 |
| ojas-infer | 14 | 0 | 0 |
| ojas-oracle | 6 | 0 | 0 |
| ojas-device | 18 | 0 | 0 |
| ojas-kernels | 8 | 0 | 0 |
| ojas-capi | 41 | 0 | 0 |
| ojas-gusset-engine | 0 | 0 | 0 |
| ojas-metal | 66 | 0 | 0 |
| ojas-wgpu | 45 | 0 | 1 |
| **total** | **429** | **0** | **4** |

`docs/status.md` records 24 for `ojas-simd`. That count is from a `--workspace` run, where feature unification enables `accelerate`; run per crate, as here, it is 20. Both are correct.

## 1. The PyTorch features that training and inference actually need

The ranking comes from the call sites in the user's own code (nanolab, the Rust_MLKit sprint trainer, Lappi `qd_train`, tessl_torch). Upstream modded-nanogpt is excluded.

> **Rows 20–24 re-derived 2026-11-01 at `dac0b5b`.** Method: the `impl Backend` block of each
> backend was extracted whole and its method list read — `ojas-cpu/src/backend.rs:516-1930`,
> `ojas-metal/src/backend.rs:2090-4191`, `ojas-wgpu/src/backend.rs:1689-3191` (at `dac0b5b`; the same blocks at the 2026-11-16 working tree are `ojas-cpu/src/backend.rs:517-1986`, `ojas-metal/src/backend.rs:2456-4687` and `ojas-wgpu/src/backend.rs:1742-3296`) — then cross-checked
> with `rg -uu` and with DevMap (index generation 7168, same HEAD). DevMap and `rg` **agreed** on
> every op re-derived here; where DevMap could not answer it is said so in the row. An op absent
> from a backend's `impl` block inherits the refusing default in `ojas-core/src/backend.rs`, which
> returns `OjasError::Unsupported` (for example `attention_backward` at `ojas-core/src/backend.rs:2029-2042`, which was `:1096-1109` at `dac0b5b`), so
> "not overridden" and "refuses `Unsupported`" are the same fact.
>
> **Two limits on what this re-derivation proves.** First, an override whose body contains no
> `Unsupported` return is evidence that the method is *implemented*, not that it *computes
> correctly*; the gate tests named per row were **not run in this session**. Second,
> `ojas-hip` were not re-read at `dac0b5b`. *Dated note (2026-11-16):* the rows below now say what the 2026-11-16 name match shows (`ojas-hip` has no `Backend` impl); no device kernel of that crate was run.
>
> **The headline correction:** the 2026-10-01 rows said Metal backward was unsupported for the
> encoder, spatial and general-attention ops. That is **no longer true** — Metal now overrides every
> one of those backwards. wgpu, by contrast, overrides **none** of rows 20–24's ops, forward or
> backward, so it refuses all of them through the default.

| # | PyTorch feature | Used by | ojas today |
| :--- | :--- | :--- | :--- |
| 1 | Linear / GEMM | all | Has: no-bias `x @ W^T` on CPU, Metal and wgpu |
| 2 | Embedding, tied to LM head | all | Has |
| 3 | RMSNorm (also used as QK-norm) | nanolab, sprint | Has |
| 4 | Causal SDPA with GQA, sliding window, head_dim 64/128/256 | all | Has, for the causal `Tq = Tk` case: `Backend::causal_sdpa_forward`/`_backward` take grouped-query head counts (`Hkv` dividing `Hq`, K/V read in place) and an optional sliding window on CPU, Metal and wgpu; Metal and wgpu reach D ≤ 256 (Metal's causal forward also D ≤ 512, `METAL_MAX_HEAD_DIM`; its backward stays at 256, `METAL_MAX_GENERAL_HEAD_DIM`), and Metal is tiled (flash-style) both ways (`docs/op-coverage.md`, Causal SDPA row; verified here only that all three backends take `window` in `causal_sdpa_forward` and that `causal_sdpa_forward_dims` accepts `Hkv` dividing `Hq`, so native-kernel GQA per backend is inferred from op-coverage and was not re-run). `Tq != Tk`, a bias and key lengths are the general-attention row (22) |
| 5 | RoPE | all | Has. `Backend::permute` moves `[B,T,H,D]` ↔ `[B,H,T,D]` (F1 closed) |
| 6 | Fused or chunked linear + cross-entropy | nanolab, Lappi | Has: `Backend::linear_cross_entropy_mean` tiles rows/vocab without materializing full logits on CPU, Metal and wgpu. Target-excluded cross-entropy form on collapsed rows (where standard $p_t - 1$ rounds to 0) across all backends |
| 7 | Activations: SiLU/SwiGLU, GELU, ReLU², sigmoid | nanolab | Partial. SiLU, sigmoid and erf GELU have forward and backward on CPU (`Backend::silu_forward`/`_backward`, `sigmoid_forward`/`_backward`, `gelu_erf_forward`/`_backward`) and `Tape` ops (`Tape::silu`, `Tape::sigmoid`, `Tape::gelu_erf`). SiLU: CPU (`ojas-cpu/src/pointwise.rs`), Metal and wgpu. Sigmoid: CPU (`ojas-cpu/src/hybrid.rs`), Metal and wgpu (`pointwise.wgsl`, a tolerance match). Erf GELU backward on CPU (`ojas-cpu/src/encoder_ops.rs`) uses exact f64 derivative `gelu_erf_backward_exact`; Metal GELU forward is tessl `bert::bias_gelu_erf`, and its backward is `MetalBackend::gelu_erf_backward` (`ojas-metal/src/backend.rs:3171-3173`, which dispatches `Cmd::GeluErfBwd`, `ojas-metal/src/backend/enc_bwd_host.rs:139-147`). ReLU: `relu_forward` on CPU and Metal; `relu_backward` on CPU only (`ojas-cpu/src/backend.rs:698`), and Metal's is the trait default, which refuses (read at bfc24e5; ft-4f11ce5a must re-read this row). tanh GELU (`gelu_tanh_forward`/`_backward`, with `Tape::gelu_tanh`) is on CPU and Metal and refused by wgpu; ReLU² and a plain tanh exist on no backend |
| 8 | AdamW (fused, fp32 master) | all | Has, one tensor per call |
| 9 | Muon NS5 in bf16, batched | nanolab, sprint | f32 by default on CPU, Metal and wgpu; bf16 (`Ns5Precision::Bf16`) on CPU, Metal and wgpu (wgpu since 2026-10-10); one matrix per call, not batched |
| 10 | Hand-written LR schedules (cosine, WSD) | all; `lr_scheduler` has 0 sites | Has: `CosineSchedule`, `WsdSchedule`, `LrSchedule` in `ojas-cpu/src/schedule.rs` |
| 11 | `clip_grad_norm_` | all | Has |
| 12 | bf16 autocast / bf16 weights | sprint, Lappi | Partial: bf16 operands, an optional rounding region, and full bf16 accumulation on Metal GPU (`MetalBackend::with_bf16_accumulation(true)` / `set_bf16_accumulation(true)`), with f32 accumulation by default and on CPU/wgpu. (1) `Autocast` region, off by default (`TrainConfig::autocast`, the Go `Autocast` option, capi value 1): matmul-class ops round f32 operands and their activation outputs to bf16 values held in f32 storage; norms, embeddings, the loss, AdamW and the GDN state stay f32 (`ojas-core/src/autocast.rs`). (2) `Bf16` storage exists (`DType::Bf16`): linear, causal SDPA, general attention, and `conv2d_forward` take `Bf16` operands on CPU, Metal and wgpu (`bf16_operands()`), widened into f32 (or bf16 on Metal when `bf16_accumulation` is enabled), and CPU and Metal also take a `Bf16` tied table; the Qwen3.5 step provider can store its linears and table as `Bf16`. On a Metal device with TensorOps, a linear whose two operands are bf16-exact runs a bf16 GEMM lane (f32 sums by default, or `ojas_gemm_bf16_accum` when `bf16_accumulation` is enabled). (3) On Metal GPU, `with_bf16_accumulation(true)` accumulates step by step in bf16 across linear/GEMM (`ojas_gemm_bf16_accum`), `conv2d`/`conv_transpose2d`/`causal_conv1d_silu` (im2col, pointwise, depthwise, forward and backward), `causal_sdpa`, general/cross/flash/split-K/scalar `attention`, `cached_attention`, per-head sigmoid gate, all normalization forwards and backwards (`rms_norm`, `layer_norm`, `channel_layer_norm`, `group_norm`, `gated_rms_norm`), `softmax_forward`/`_backward`, `cross_entropy_mean`, `linear_cross_entropy_mean`, `seq_mean_forward`, `l2_normalize_forward`/`_backward`, `max_pool2d_backward`, `interpolate_bilinear_forward`, `embedding_backward`, broadcast/bias/residual/value-residual/GDN-decay reductions and sums, `accumulate_grad`, and `muon_ns5_step` (`ojas-metal/tests/bf16_accumulation.rs`). (4) Muon NS5 runs in bf16 when `Ns5Precision::Bf16` is set (default f32), on CPU, Metal and wgpu. The nanolab `Trainer`'s checkpoints stay f32 (a `Bf16` weight in one is refused). Not built: bf16 accumulation on CPU/wgpu and a bf16 nanolab checkpoint |
| 13 | Activation checkpointing | nanolab, Lappi | Has, per block. `Tape::checkpoint` (`ojas-autograd/src/tape.rs`) keeps a segment's outputs and records, drops its other values, and recomputes them in the backward; `ActivationCheckpoint::Blocks` (`ojas-model/src/block.rs`) makes each block one segment, selected by `TrainConfig::activations` (default `Off`) and the Qwen3.5 step provider. Gradients are the same bits as without it wherever a backend gives the same bits for the same inputs (the CPU under either numerics, every backend under `Exact`); tests in `ojas-autograd/tests/checkpoint.rs` (bit equality, lower peak) and `ojas-model/tests/activation_checkpoint.rs` (T > 2048 fits only checkpointed). Limits: the unit is a block, a segment cannot nest or record a leaf, and each segment's forward runs twice |
| 14 | `torch.save` / safetensors | all | Has: Checkpoint v1, streaming `SafeTensorsWriter`, `replace_dir_with`, `Trainer` checkpoint save and resume |
| 15 | Token-bin data loading (memmap u16/u32) | all; DataLoader has 0 sites | `TokenBin` plus a seeded, epoch-shuffled, resumable `BatchSampler` (`DataCursor`). Supports `u16` and `u32` streams (headerless and FineWeb), so vocabularies > 65536 (Qwen, LLaMA 3) are supported (tracked in Task `gp-data-and-checkpoint-robustness`) |
| 16 | KV cache, temperature/top-k sampling | nanolab | Has: CPU `forward_token`, `Backend::kv_cache_write`, wgpu KV cache, `ojas-infer` greedy and temperature/top-k/top-p sampler |
| 17 | `torch.cuda/mps` synchronize, memory stats, seeding | about 330 sites | Has: `Backend::sync`, `Budget::peak_bytes()`, `Budget::reset_peak()`, `ResourcePlan`, `ojas-device` profiling, Go `SYSTEM_PROFILE` (opcode 16) |
| 18 | Distributed collectives | sprint only | Missing; not needed on one device |
| 19 | GDN chunk rule + causal conv1d (Qwen3.5) | Lappi | GDN: `Backend::chunked_gdn_forward` / `_backward` on CPU and Metal (tessl `gdn_train`), `Tape::chunked_gdn`, checked against transformers' f64 goldens (`ojas-oracle/tests/gdn.rs`); wgpu runs it as WGSL (`gdn.wgsl`, Dk and Dv up to 256, a 2e-4 tolerance match to the CPU and to an f64 port in `ojas-wgpu/tests/gdn.rs`); HIP is not a `Backend`. Causal conv1d + SiLU, gated RMSNorm and partial RoPE (text-only MRoPE tables): trait ops on the CPU and Metal (tessl `qwen35` conv and gated-norm kernels, `ojas_rope` for the partial turn; `ojas-metal/tests/hybrid.rs`), and on the tape (`ojas-autograd/tests/hybrid_tape.rs`, the Metal layer in `ojas-model/tests/metal_hybrid_tape.rs`), and on wgpu as WGSL (`hybrid.wgsl`, the layer in `ojas-model/tests/wgpu_hybrid_tape.rs`); HIP is not a `Backend`. The GDN gates are present in code: `sigmoid_forward`/`_backward` and `gdn_log_decay_forward`/`_backward` are trait ops on CPU, Metal and wgpu (`docs/op-coverage.md`), recorded on the tape by `Tape::sigmoid` and `Tape::gdn_log_decay` (`ojas-autograd/src/tape.rs:1114`, `:1122`) and exercised in `ojas-autograd/tests/hybrid_tape.rs`. Task `gp-autograd-and-model-primitives` still lists "the GDN gates" as open in Phase 3 (`tasks/gp-autograd-and-model-primitives.md:101-102`); that listing predates these ops and is the task file's to close |
| 20 | Encoder ops for SAM port: LayerNorm with bias, channel LayerNorm (`LayerNorm2d`), erf GELU, linear with bias, broadcast add/mul, scalar scale, softmax | SAM | Has: forward and backward on CPU (`Backend::{layer_norm_forward, layer_norm_backward, channel_layer_norm_forward, channel_layer_norm_backward, gelu_erf_forward, gelu_erf_backward, linear_bias_forward, linear_bias_backward, broadcast_add_forward, broadcast_add_backward, broadcast_mul_forward, broadcast_mul_backward, scale_forward, softmax_forward, softmax_backward}`) with two-pass f64 sums against PyTorch 2.15 goldens (`fixtures/encoder_bwd/`), and `Tape` ops (`Tape::{layer_norm, channel_layer_norm, gelu_erf, linear_bias, broadcast_add, broadcast_mul, scale, softmax}`). **Re-derived 2026-11-01:** CPU has forward and backward for all of them. **Metal now has forward *and* backward for all of them** — `layer_norm_backward`, `channel_layer_norm_backward`, `gelu_erf_backward`, `linear_bias_backward`, `broadcast_add_backward`, `broadcast_mul_backward` and `softmax_backward` are all overridden in `ojas-metal/src/backend.rs`, with the host-side geometry in `ojas-metal/src/backend/enc_bwd_host.rs` and the kernels in `ojas-metal/kernels/encoder_bwd.metal`; forward is tessl `bert` kernels plus `ojas_backend.metal`. The earlier "Metal backward … refuse Unsupported" is **false**. Metal's refusals on this path are bounds and preconditions, not absences — two of them: `enc_bwd_host.rs:38-48` refuses any normalized extent ≥ 2^24 with `Unsupported`, because beyond that a `float` mean no longer divides exactly (backward); and `layer_norm_forward` refuses `eps <= 0` with `Unsupported` ("tessl's LayerNorm needs eps > 0"), which is the forward direction. `scale_forward` exists on CPU and Metal and the trait has no `scale_backward`. wgpu overrides **none** of these ops, forward or backward, so all of them refuse through the default. HIP is not a `Backend`. Gate tests, **not run here**: `ojas-metal/tests/{encoder_backward,encoder_ops,encoder_ops_edges}.rs`, `ojas-autograd/tests/{encoder_tape,metal_encoder_tape}.rs`, and the `ojas-oracle/fixtures/encoder_bwd/` PyTorch 2.15 goldens |
| 21 | Spatial ops for vision (SAM 3.1): Conv2d, ConvTranspose2d, MaxPool2d, bilinear interpolation, 2D interleaved RoPE, window partition/merge, pixel shuffle/unshuffle | SAM | Has: `conv2d_forward` (CPU with stride, pad, dilation, groups, depthwise, bias; Metal arbitrary stride/padding im2col+GEMM, fast 1x1 stride 1 pad 0 NN GEMM skipping im2col, bf16 GEMM lane selection on bf16-exact operands, and direct depthwise `ojas_dwconv`), `conv2d_backward` (CPU only), `conv_transpose2d_forward` (kernel == stride on CPU and Metal), `conv_transpose2d_backward`, `max_pool2d_forward`/`_backward`, `interpolate_bilinear_forward` (CPU and Metal `ojas_bilinear`, both `align_corners` modes), `rope_interleaved_forward`/`_backward` (CPU and Metal `ojas_rope` mode 2 with `axial_rope_2d_tables`), window partition/merge (with zero padding and crop back for non-multiples) and pixel shuffle/unshuffle via planned `permute` (`ojas_permute_runs`, `ojas_permute_tile`). **Re-derived 2026-11-01: the "CPU only" labels on `conv2d_backward`, `conv_transpose2d_backward` and `max_pool2d_backward` are false.** All three are overridden on Metal (`ojas-metal/src/backend.rs`, host geometry in `ojas-metal/src/backend/spatial_bwd.rs`, kernels `spatial_bwd.metal` and `max_pool.metal`). Metal's spatial coverage is bounded by geometry, not by direction — both directions take the same refusal gates: `refuse_unsupported_conv2d` (`ojas-metal/src/backend.rs:2036-2051`) admits dilation `[1,1]` with either `groups == 1` or true depthwise (`groups == in_channels == out_channels`) at any stride and padding, and refuses every other grouped or dilated convolution with `Unsupported`; `refuse_unsupported_conv_transpose2d` (`ojas-metal/src/backend.rs:2093-2106`) admits **only** `stride == kernel` with zero padding and zero output padding — the SAM neck's 2×2 stride 2 — and refuses all else. `interpolate_bilinear_backward` and `group_norm_backward` **are** CPU-only: they exist on CPU and are overridden on neither Metal nor wgpu, so both refuse `Unsupported` on every GPU backend. wgpu overrides none of this row's ops. HIP is not a `Backend`. Gate tests, **not run here**: `ojas-metal/tests/{conv_backward,conv2d_depthwise,conv2d_gemm,conv2d_pointwise,conv2d_via_im2col,conv_transpose2d_gemm,max_pool,bilinear}.rs`, `ojas-autograd/tests/spatial_tape.rs` |
| 22 | General attention: bidirectional, cross-attention ($T_q \ne T_k$), score bias, key-length masks | SAM | Has: `Backend::attention_forward`, `attention_forward_saving`, and `attention_backward` with `AttentionOpts { causal, window, bias, key_lens }`. CPU reference reuses causal row kernels (bit-equal on overlap). Metal: plain D=32/64 routed to `tessl encoder_attn`, pad-q route for $T_q < T_k \le 2.25 T_q$, split-K tiled attention (`ojas_xattn_part_dD`/`combine`) for D=16/32 with bias, scalar fallback `ojas_attn_gen_fwd`. Backward on CPU passes gradcheck. **Re-derived 2026-11-01: "Metal backward unsupported" is false.** `MetalBackend::attention_backward` is overridden (`ojas-metal/src/backend.rs:4009-4021`) and delegates to `attn_backward` in `ojas-metal/src/backend/attn_bwd.rs`, with the kernels in `ojas-metal/kernels/attn_gen_bwd.metal`. It takes the full `AttentionOpts` surface and the optional bias gradient, and `ojas-metal/tests/attention_backward_general.rs` exercises bias, `causal`/`window`, `key_lens` and GQA (`hkv < h`) cases. Metal's backward has **one** refusal the forward does not: it is matrix-unit code only, so on a device without TensorOps it returns `Unsupported` ("Metal's attention backward runs on the TensorOps matrix units, which this device lacks", `attn_bwd.rs:62-67`) rather than falling back to the host — the forward's scalar fallbacks have no backward twin. The head-dim cap is checked before that device test, so an over-cap call fails the same way on every device. wgpu overrides neither `attention_forward` nor `attention_backward`. HIP is not a `Backend`. Gate tests, **not run here**: `ojas-metal/tests/{attention_backward,attention_backward_general}.rs`, `ojas-autograd/tests/{attention_general,sam_tape}.rs` |
| 23 | GroupNorm, Concat, Slice, Fill (SAM pixel decoder and memory assembly) | SAM | Has: `group_norm_forward` (CPU exact two-pass f64; Metal 3-pass GPU kernel with large-mean residual correction), `concat`, `slice` (whole-input finite check), `fill` (torch.full equivalent with U32 `Ids::Below` bound on CPU and Metal). **Re-derived 2026-11-01:** `group_norm_forward`, `concat`, `slice` and `fill` are overridden on CPU and Metal; `group_norm_backward` exists on CPU **only** and refuses `Unsupported` on Metal and wgpu, so the GroupNorm gradient has no GPU path. wgpu overrides none of this row's ops. HIP is not a `Backend`. Gate test, **not run here**: `ojas-metal/tests/group_norm.rs` |
| 24 | Real-weights and activation fixture parity for vision models | SAM | Has: `ojas-oracle::sam_fixtures` gates CPU and Metal against SpikeTrack SAM 3.1 activation fixtures and real safetensors weights (`sam3.1_multiplex.safetensors`). **2026-11-01: the gate's existence is re-read, its result is not.** This row asserts a parity *outcome*, and no recorded run of it was located; treat the parity claim as **unverified** until a run is committed. Note also that the gate does not cover every op it loads: `ojas_oracle::sam_fixtures::skipped_ops` (`sam_fixtures.rs:1268`) returns a list of ops deliberately excluded from the torch comparison, so "gates CPU and Metal" is narrower than it reads. How the gate behaves when the fixture and weight artifacts are absent was **not checked** |
| 25 | Single-model LoRA-toggled Direct Preference Optimization (DPO) | Lappi, alignment | Has: single-model LoRA-toggled DPO without duplicating base weights or adding new GPU kernels. `StepProvider::score_forward` (`AdapterMode::{Enabled, Disabled}`) and `StepProvider::accumulate_signed` (`SequenceJob::validate_signed`) live in `ojas-core/src/step.rs` (defaulting to `StepError::Unsupported` so unimplemented providers fail closed, while keeping default SFT `SequenceJob::validate` non-negative); `Tape::backward_seeded_signed` in `ojas-autograd/src/tape.rs` accepts non-zero normal signed `f32` seeds; `TapeStepProvider` (`ojas-model/src/qwen35/step_provider.rs`) binds `Trainable::Lora` frozen base weights with `lora: None` into `forward_hidden_lora_base` for reference scoring (refusing `AdapterMode::Disabled` on `Trainable::Full` with `StepError::Unsupported`) and routes negative row scales through `backward_seeded_signed`; `PreferencePairDataset` (`ojas-data/src/dataset.rs`) stores `Budget`-charged validated `(prompt, chosen, rejected)` sequences with optional cached reference log-probabilities; `DpoTrainer` and `DpoConfig` (`ojas-train/src/dpo.rs`) evaluate DPO margins, `softplus(-margin)` loss, and exact signed scales (`±beta * sigmoid(-margin) / accum`) in deterministic no-libm host `f64` math (`ojas_core::exp_exact`), accumulate chosen and rejected gradients sequentially (peak activation memory bounded to one sequence pass), and reuse `grad_sq_norm` clipping, `adamw_step`, and adapter checkpointing. **Deferred:** online GRPO, online rollout sampling, and reward model training remain explicitly deferred until offline DPO plateaus |

**The framework layer is landed (verified).**
- `ojas-model` defines the nanolab GPT once (spec, `state_dict` names, order-independent init, the block over `Graph`) with `Trainer<B>` and checkpoint save/resume.
- The Go/C API (`ojas-capi`) drives real weights: `LoadModel`, `OpenTrainer`, `TrainStep`, `SaveCheckpoint`, `Resume`, `GenerateIDs`, `SystemProfile`, `SetMemoryCeiling`.
- Metal and wgpu maintain device-resident activations and report deferred faults at sync.

## 2. Which packages are pure Rust/Go and cross-platform

| Package | Language | Cross-platform today | Notes |
| :--- | :--- | :--- | :--- |
| ojas-core, -cpu, -simd, -autograd, -io, -data, -infer, -device, -kernels, -oracle | Rust (`forbid(unsafe)` except simd/device) | macOS and Linux have CI run history; Windows has never been run, and no CI job builds it (the only local check on record is an x86_64 Windows `cargo check --all-targets` and clippy of `ojas-device` alone, compile only: `docs/adaptive-resources.md:50`, `:124`). Linux: the CI `linux` job's `test (release, serialized)` step passed on main at `dc21254` (run 40353740226, 2026-10-26), `032e015` (40383651696, 2026-10-26) and `170b22d` (40549291500, 2026-10-27), and failed at `dac0b5b` (41316251502, 2026-11-01) and `09e5ea9` (41395371279, 2026-11-02). At `9aafcdc` (41929585000, 2026-11-04, the latest run) `clippy` failed and the test step was skipped. The `go (ubuntu-24.04)` job's `go test` passed at `dc21254` (40353740226) and at `59adac6` (41730398045, 2026-11-03) and was skipped at `032e015` and `170b22d` (an earlier step failed); at `9aafcdc` it was skipped because the "site is generated from the markdown" step failed. No CI run exists for `bfc24e5`. Windows is planned, not checked: `.github/workflows/test.yml` has no Windows job, and a compile-only check is planned (ft-3902a4b3). Off unix, `ojas-io` refuses `open_nofollow` ("no O_NOFOLLOW off unix", `ojas-io/src/open.rs:271-278`), and off macOS and Linux there is no disk probe (`ojas-device/src/disk.rs:76-87` returns `ErrorKind::Unsupported`; `docs/checkpoint-v1.md:128` says saves are refused there) | Accelerate is a macOS-only feature |
| ojas-wgpu | Rust + WGSL | Metal HAL on macOS and iOS, Vulkan elsewhere (`hal_backends`, `ojas-wgpu/src/lib.rs:64-75`; DX12 is never requested); run on the Metal HAL, and in CI on Vulkan through lavapipe (the `linux` job's "Software Vulkan for the wgpu tests" step) | The portable GPU backend |
| ojas-metal, tessl | Rust + MSL | Apple silicon only | ojas-metal builds as a stub elsewhere |
| ojas-capi, ojas-gusset-engine, go/, gusset | Rust + Go/cgo | Unix only. gusset builds on Linux and macOS only and refuses every other target, Windows and the other unix systems included, with `compile_error!` (gusset `crates/gusset/src/lib.rs:30-36`) | |
| ojas-hip | Rust | `ojas-hip` is a copy probe (`ojas-hip/src/lib.rs:84`); it has not been executed on a device in this repository's CI | |
| Rust_MLKit gemma-metal, metal-native, Lappi qd-metal | Rust + MSL | Apple only. Lappi qd-metal names tessl by the relative path `../../../tessl` (Lappi `crates/qd-metal/Cargo.toml:60`); the absolute-path claim for the Rust_MLKit crates was not re-checked | |
| Rust_MLKit `crates/tessl` | — | — | Dead vendored copy. Nothing depends on it, and it has drifted |

**Duplication to converge.** The canonical owner is listed first in each row.

| Capability | Owner, then duplicates |
| :--- | :--- |
| safetensors | ojas-io, then qd-export (Lappi qd-metal's `src/safetensors.rs` is an adapter over it, `crates/qd-metal/Cargo.toml:44-46`). tessl's copy is gone: since tessl `9790770` it re-exports `ojas_io::safetensors` (`src/lib.rs:290`) |
| Muon | ojas-cpu/ojas-metal, then metal-native (the most complete GPU version) and burn-port |
| Sampling / KV designs | ojas-infer, then gemma-metal |

## 3. Where PyTorch is the bottleneck: evidence from the user's own records

| Rank | Where | Evidence | Applies to ojas target |
| :--- | :--- | :--- | :--- |
| 1 | GDN chunked delta rule, pure-torch fallback on MPS | About 64% of the Qwen3.5-2B forward at T=1k (`Lappi-decision/HANDOFF/mac-gpu-lane-2026-09-29.md:114-120`) | Lappi only |
| 2 | Attention backward: long-context grad on MPS | MPS crashes at INT_MAX for T=34,522 (`HANDOFF/realft-2026-09-20.md:774-800`) | All |
| 3 | Dispatch-bound small models on MPS | MPS 3.8× slower than CPU on a 172K-parameter model (`HANDOFF/trainer-2026-09-20.md:71`) | All |
| 4 | Full-vocabulary LM head + CE | 16–19% of the forward. The bf16 CE saving once quoted here (4042 → 1114 ms in tessl) has no committed measurement in tessl or Lappi, so it is unverified | All |
| 5 | bf16 correctness | MPS bf16 logits off by up to 0.83. bf16 AdamW `exp_avg_sq` freezes | All |
| 6 | MPS allocator / missing peak-memory API | Cache reached 30 GiB with 16 GiB live (Lappi `docs/train-plan-2026-09-28.md:393-394`) | All |
| — | GEMM | **Not** a torch bottleneck: tessl bf16 vs MPS geomean is 0.98–1.03× across three runs (tessl `docs/benchmarking.md:631-632`) | — |

**Where ojas stood against torch MPS before this session's lanes.** These were the first optimization targets.
- Metal attention backward at B4 H8 T2048 D64: 306 ms for ojas against 60 ms for torch. That measurement was single-run, under load, and not like-for-like.
- Metal per-op fixed cost was quoted as about 1.4 ms. The Metal lane later measured the device wait's floor at 0.19–0.23 ms; the 1.4 ms is a second mode it attributes to GPU contention.
- Linear forward 2048³: 3.86 ms against 2.81 ms.

**After the lanes:** see §8 and [`bench-gpu-vs-torch.md`](bench-gpu-vs-torch.md). The new tiled attention backward measures 16.5–19.4 ms against torch's 25–26 ms at that shape. ojas was faster in 15 of 15 paired rounds.

**Torch MPS profile of one nanolab-default step on this machine (verified, under heavy load).**

The run imported the real `nanolab.model.GPT` and `build_optimizers` (123.7M parameters, 12 layers, d768, 12×64, V50304). nanolab itself never selects MPS (`nanolab/utils.py:29`). Other processes held 50–68% of the GPU throughout, at load average 25–88, so the shares below are the result and the absolute times are pessimistic. Every step was fp32 eager with B=4 and T=1024: B=8 fp32 thrashes memory, while bf16 fits at B=8. The step median was 1531 ms, about 2675 tok/s.

| Share of fp32 step | Component | Why torch is slow there |
| ---: | :--- | :--- |
| 24.6% | Causal SDPA forward and backward (12×) | With grad, MPS runs `_scaled_dot_product_attention_math` and stores the full T×T scores (480 MiB at B8). Under bf16 autocast, q and k arrive as fp32, so the share rises to 37.9% |
| 25.1% | Linear layers (768→768 ×48, 768→2048 ×24, 2048→768 ×12) | GEMM is near peak. Fusing QKV saves about 30% of the q/k/v share |
| 13.8% | Tied lm_head + cross-entropy | The full `[B·T, 50304]` logits are materialized |
| 11.2% | Muon NS5 | 1.69 TFLOP of bf16 at about 8 TFLOP/s, against 20–25 for large GEMM: batched 768-size GEMM efficiency |
| 9.5% | `clip_grad_norm_` | Up to torch 2.14, `linalg.vector_norm` on MPS ran each full reduction on one threadgroup: 12× slower than `square().sum().sqrt()` in fp32 and 25× in bf16 (2.14.1, 2026-10-05). torch 2.15 fixes it (pytorch/pytorch#198611), which cuts this row from 137 ms to 8.5 ms. `foreach` is still refused on MPS |
| ~20% | RMSNorm, QK-norm, RoPE, SwiGLU, gate, value residual | `rms_norm` is fused only for fp32 with no grad. Training splits it into 5 ops |
| 1.0% | AdamW | A per-parameter Python loop, because MPS has no foreach path |

**Decode** at B=1 (prompt 128, generate 128, KV cache) runs about 9 ms/token fp32, or 111 tok/s. Each token issues 783 aten ops, so dispatch overhead is the limit, not compute (inferred). No CPU fallback warnings appeared.

The scripts are in `research/mps_profile/` (a gitignored lane file, not kept) (`mps_profile.py`, `run_all.sh`, plus probes). The benchmark lane moves the torch side into the repo.

**Targets this sets for ojas, in order:**
1. Flash-style attention forward and backward with no T×T materialization.
2. A one-pass gradient norm (about 3 ms where torch takes 150).
3. Fused chunked linear + CE.
4. Fused elementwise chains.
5. Batched Muon GEMMs.
6. A decode path with few dispatches per token.

GEMM itself is not a target.

## 4. Audit findings: DevMap plus source reads, new beyond docs/audit*.md

| id | sev | where | defect | status |
| :--- | :--- | :--- | :--- | :--- |
| F1 | high | `ojas-core/src/backend.rs`, `ojas-autograd/src/tape.rs` | No transpose/permute op. RoPE `[B,T,H,D]` cannot reach SDPA `[B,H,T,D]`, so multi-head training is impossible through `Tape` | verified |
| F2 | med | `ojas-cpu/src/backend.rs:608-610,636-638,669-670` | AdamW, Muon and clip write outputs one at a time with no up-front ownership check. A partial failure leaves the parameter moved and the moments stale | verified |
| F3 | med | `ojas-wgpu/src/backend.rs:17-27,1672-1749` | Non-finite input returns `Ok` and is reported later. AdamW rolls back silently. This breaks the trait contract and CPU/Metal parity | verified by the auditor |
| F4 | med | `ojas-metal/src/gpu.rs:1586`, `ojas-kernels/src/harness.rs:17-23`, `ojas-wgpu/src/backend.rs:1774` | `fold(0, max)` ignores NaN, so an all-NaN kernel output passes parity | verified |
| F5 | med | `.github/workflows/test.yml:79-83` vs `ojas-wgpu/src/context.rs:189-194` | CI installs lavapipe, but the context refuses CPU adapters | inferred |
| F6 | med | `ojas-autograd/tests/wgpu_tape.rs:125-147` | With no adapter the test prints SKIP and passes | verified by the auditor |
| F7 | med | `ojas-cpu/src/validate.rs:34` | Input host copies are not charged to `Budget`. Peak is about 1.5× the reported amount on CE | verified by the auditor |
| F8, F9 | med | docs | bf16 Muon and tessl kernels are claimed "Verified" but are not what runs. Chunked CE is claimed for the trait, but only the tiny step has it | verified by the auditor |
| F10 | low | `ojas-capi/src/lib.rs:32-56` | Error kind is picked by substring over text that includes user paths, so `busy_model.safetensors` maps to `ErrBusy` | verified by the auditor |
| F11, F12 | low | `ojas-wgpu` | Fault names the lowest bit, not the first op. The fault word can be lost on a poll error | verified / inferred |
| F13, F15 | low | `ojas-kernels/src/harness.rs`, `ojas-wgpu/src/host.rs` | Unwired parity harness and host-slice API. Two signals each: no callers in `rg -uu`, 0 DevMap callers | verified by the auditor |
| F14 | low | `pow_u64`, `clip_scale`, `check_adam` ×3 | Copied per backend; should be one owner in ojas-core | verified by the auditor |
| F16–F18 | low | stale docs | `metal_head_dim_policy`, the greedy extra forward, the scoped-threads comment | verified by the auditor |
| F19 | low | `.gitignore` | `target-*` lanes are not ignored, and DevMap indexes build output | verified |

### Resolution status (2026-10-01, after the lanes)

**Provenance.**
- "Fail → pass" evidence (the test failed on the pre-fix code and passes after) comes from the lane reports. That evidence is not verified independently.
- The coordinator's integration run (`logs-integration/` (a gitignored lane file, not kept)) verified only the final state: every named test below passes in it.
- Go 27 is lane-reported, against a debug `libgusset`.

| id | resolution | gating test(s) |
| :--- | :--- | :--- |
| F1 | **Closed.** `Backend::permute` on CPU/Metal/wgpu; `Tape::permute` with backward | `ojas-autograd/tests/multihead.rs` (H=3 block gradcheck; it fails when permute is replaced by reshape), `*/tests/permute.rs` on each backend |
| F2 | **Closed.** Every target is checked with `Tensor::ensure_writable_f32` before the first write | `ojas-cpu/tests/optim_atomic.rs` (4) |
| F3 | **Kept by design.** Deferral avoids a sync per op. The contract is now documented in the `ojas-wgpu/src/backend.rs` module docs: the next `sync`, `download` or `clip_grad_norm` returns `NonFinite` naming the first faulting op, and the optimizers write nothing on a non-finite call. A trainer must `sync` before advancing its step counter | `ojas-wgpu/tests/faults.rs` (characterization; it passed before the change too) |
| F4 | **Closed.** Comparators return ∞ on any non-finite value | `ojas-kernels` `non_finite_values_never_pass_parity`, `ojas-metal` `max_abs_does_not_hide_non_finite_outputs` |
| F5 | **Fixed, unverified on Linux.** A CPU adapter is allowed only with `OJAS_WGPU_ALLOW_CPU_ADAPTER=1`, which CI sets | `context::tests::a_cpu_adapter_needs_the_explicit_opt_in`. Linux CI has run since this row was written (see the platform row above: the `linux` job's `test (release, serialized)` step passed at `dc21254`, run 40353740226, 2026-10-26; no run exists for `bfc24e5`) |
| F6 | **Closed.** A missing adapter fails unless `OJAS_ALLOW_NO_GPU=1` | `a_missing_adapter_fails_unless_explicitly_allowed` |
| F7 | **Closed.** Operands are read in place and never copied or charged (since 2026-10-02; `ojas-cpu/tests/budget_inputs.rs` pins each op's exact peak at output plus its own scratch), and since 2026-10-01 the optimizer temporaries: Muon charges its temporaries, and AdamW updates in place with no buffer and charges nothing, so it succeeds on an exhausted budget | `ojas-cpu/tests/budget_inputs.rs`; `ojas-cpu/tests/redteam_ops_heap.rs` (heap peak ≤ charged peak + 64 KiB for `adamw_step` and both `muon_ns5_step` shapes; AdamW peaks under 1 KiB at a 1 MiB parameter); `adamw_charges_nothing`. The capi planner `part_limit_bytes` was corrected too |
| F8, F9 | **Docs corrected** (`op-coverage.md`, README). **F8 measured by the oracle lane:** nanolab's stock bf16 NS5 and an f32 NS5 differ by up to 1.8e-4 nats over steps 1–5 and 1.1e-3 over 40 steps, so parity runs patch nanolab to f32 NS5 | `ojas-oracle/fixtures/tiny/trace_ns5_{f32,bf16}.safetensors` |
| F10 | **Closed in Rust.** Error kinds come from the typed variant. **Go: closed since.** `inBandSentinel` (`go/ffi.go:674-681`) now selects a sentinel by `strings.HasPrefix` over the engine message only, so a prefix inside a user path selects nothing | `a_user_path_never_selects_an_error_kind`, `error_kinds_follow_the_ojas_error_variant` |
| F11 | **Closed.** The first faulting op is recorded | `the_first_faulting_op_is_named_not_the_lowest_bit` |
| F12 | **Closed.** A failed read keeps the fault; device-lost is never dropped | `a_failed_read_keeps_the_fault_for_the_next_sync`, `device_lost_is_reported_even_past_the_error_cap` |
| F13, F15 | **Closed.** The host-slice API, `math.wgsl`, a CUDA GEMM source, `reduce_sum_wgsl` and `ParityOp` were deleted, about 1,090 lines removed, each with two signals of no use. `linear_close` was fixed and wired in | `parity.rs::shared_parity_harness_runs_the_device_kernel` |
| F14 | **Closed.** One owner in ojas-core: `pow_u64`, `clip_scale`, `check_adamw`. The CPU, Metal, wgpu and tiny-step copies were deleted | `ojas-core` `check_adamw_refuses_before_any_update`, `tiny_adamw_refuses_the_configs_the_trait_refuses` |
| F16 | **Closed.** `metal_head_dim_policy` was removed; the test calls the core rule | `ojas-cpu/tests/ops.rs::metal_policy_refuses_above_its_limit_and_cpu_does_not_truncate` |
| F17 | **Closed.** No forward after the last emitted token | `greedy_decode_fits_prompt_plus_n_minus_one_slots` |
| F18 | **Closed** (comments) | — |
| F19 | **Closed.** `/target-*/` is ignored | — |

**Open residue, recorded rather than fixed:**
- **Permute on an empty tensor:** Closed (verified at bfc24e5). `permute_dims` refuses a zero axis as `"empty tensor"` on every backend (`ojas-core/src/shapes.rs:2243-2251`; shape-contract D17, `docs/shape-contract.md:69`). Originally: CPU accepted a zero-length axis while Metal refused it with `Shape`, reachable only through a zero-extent view.
- **Permute with NaN:** wgpu moves the bits and raises the `permute` fault bit, so the error is deferred. CPU and Metal refuse synchronously. Each follows its backend's non-finite contract.
- **Metal i32 plane cap:** `t·d > i32::MAX` returns `Unsupported`. That is tested by a construction check, not at real size.
- **No start-up check that MPP pipelines accept 128 threads per threadgroup.** That would need objc2-metal. It works on the M5 Pro.
- **Linux: partly superseded (dated 2026-11-12, read at bfc24e5).** The CI `linux` job has run on main since this bullet was written; see the platform row above for the run ids and which steps passed or failed. No CI run exists for `bfc24e5`. Windows is planned (ft-3902a4b3), not checked. Original text: **Linux builds and links, but has never run.** No binary has run on Linux. Windows has never been built, and gusset refuses it.
- A private CUDA extension exists outside this repository; ojas never depends on it.
- **Typed device-lost variant: Closed (verified at bfc24e5).** `OjasError::DeviceLost` is at `ojas-core/src/error.rs:57`, and `kind_of` matches it (`ojas-capi/src/lib.rs:112-119`). Original text: ojas-core has no typed device-lost variant; `kind_of` still reads backend detail text.
- **Readback-count race (found by the ojas-cpu session, scoped in Task `gp-ci-and-repo-hygiene`).** `device_readbacks()` is process-wide, so "no readback" assertions fail under parallel `cargo test` when sibling tests download (wgpu `muon.rs` 3, `permute.rs` 2). The CI gates pass `--test-threads=1` and are unaffected. **Class fix landed in ojas-core:** `Budget::device_readbacks()` counts per budget tree, from any thread (`budget_readbacks_count_only_their_own_tree_across_threads`). **Done (wave 8 Lane 4, 2026-10-30):** every GPU test counts on its own budget, the last site (capi `readbacks_during`) included, and the process-wide `device_readbacks()` is removed.
- **`CpuBackend` now defaults to `Numerics::Fast`.** A concurrent session made this change with the user's approval. Under Fast, `ojas-infer`'s "cached decode equals full forward" is bit-identical only while every GEMM is below 2^21 multiply-adds; above that the full forward goes to Accelerate. **Since resolved** by the ojas-cpu session (lane-reported; ojas-infer 35 passed):
- `CpuGpt::with_numerics` sets the numerics. Under Exact, cached decode equals the full forward bit for bit, now asserted.
- Under Fast the gap is 3.5e-7.
- One test covers the 2^21-MAC Accelerate cutoff.
- **Attention LSE: landed (checked 2026-11-16).** The trait change this bullet asked for exists: `causal_sdpa_forward` returns `(output, lse)` and `causal_sdpa_backward` takes both and does not recompute the softmax statistics (`ojas-core/src/backend.rs:1937-1964`; `causal_sdpa_backward_recompute` is the one default that still reruns the forward). The estimates below are from before it; the measured effect is in `bench/results/2026-10-08-attn-lse-ab` (`docs/status.md`).
  - wgpu round 5 timed each backward dispatch: `attn_bwd_prep` reruns the forward, 11.5 of 52.1 ms at [4,12,1024,64] and 30.3 of 141.4 ms at [4,8,2048,64]. LSE from the forward would save about 21% of the wgpu backward (inferred).
  - The driver for attention backward latency and scratch bytes is [`ojas-model/examples/attn_bwd_bench.rs`](../ojas-model/examples/attn_bwd_bench.rs) (`cargo run -p ojas-model --release --example attn_bwd_bench [iters] [metal|wgpu]`): per `[B, H, Hkv, T, D]` row it reports forward and backward scratch bytes and the min and median backward time.
  - Measured and reverted: register-blocked score dots (1.4–1.6× slower), dropping dkv's Q reload (≤ 7% of dkv), and a shared P/dS tile (no gain).
- **wgpu `Queue::drop` blocks without bound inside wgpu (wgpu-core 30.0.1 `queue.rs:275-289`; Metal `waitUntilCompleted`).** ojas now drops the queue on a helper thread and waits at most `DROP_WAIT` (2 s). On timeout the queue, its device and one parked thread stay held until the GPU finishes. `tests/drop.rs` was still waiting at 1.0 s before the fix and returns at 0.31 s after. That hold is now bounded, counted and reported: `ojas_wgpu::drop_stats()` counts drops parked now and drops that ever timed out, `WgpuContext::open` refuses (`DeviceError::Capacity`) while `MAX_PARKED_DROPS` (4) are parked, and the Go `Profile` carries both counts (`WgpuDropsParked`, `WgpuDropsTimedOut`).
- **capi demo paths over- or under-charge (found by the ojas-cpu budget lane).** Both are scheduled for removal in framework items 11–12, which replace these demo paths.
  - `generate.rs` greedy (the embedding-output double charge): Closed (checked 2026-11-16). `ojas-capi/src/generate.rs` no longer has a `greedy` function; it holds `argmax` and `sample_request`, and SAMPLE runs `ojas_infer::DeviceDecoder`, which reserves nothing of its own there. Original text: greedy held its own embedding-output reservation, double-charging P bytes during `embedding_forward`.
  - `step.rs` `run_part`: Closed (verified at bfc24e5). There is no `ojas-capi/src/step.rs`, and `rg -uu run_part ojas-capi` finds nothing. Original text: `run_part` returns the gradient as an uncharged `Vec` (within the 3Y bound).
- **Process-wide memory ceiling restored (capi, after item 12).** Item 12's per-session budgets had no shared cap, so 64 sessions could account 64 GiB. Every session budget is now a child of one root `Budget` (`ojas-capi/src/session.rs` `session_budget`; default 1 GiB). A budget above the ceiling is `E_CAPACITY` at load. The ceiling is raised only by opcode 15 / Go `SetMemoryCeiling`, which refuses 0 and refuses while any model is open. Tests: `sessions_together_cannot_pass_the_process_ceiling`, `the_ceiling_changes_only_with_no_model_open`, `load_refuses_a_session_budget_above_the_process_ceiling`, and Go `TestMemoryCeilingRoundTripsAndRefusesWhileAModelIsOpen`.
- **wgpu round 2 (lane-reported timings at load 16–20; tests re-verified):**
  - **SDPA:** tiled FlashAttention-2 in WGSL, 4.7–6.6× over the scalar kernel. It is still about 8× behind torch MPS on forward at [4,12,1024,64]: 11.7 ms vs about 1.4 ms.
  - **GEMM:** a 128×128 register-blocked tile, 1.26–1.56× faster, at about 2.6–3.2 TFLOP/s vs torch's 5.2.
  - **Two real bugs fixed:**
    - `Backend::sync` was not overridden, so trait callers dropped deferred faults. It is now the one owner, at `ojas-wgpu/src/backend.rs:1964` (it was `:1035` when this was written).
    - A lost device was not named after `destroy()`. `WgpuContext::failure` now polls for up to 5 s for the lost callback, and only on the error path. **Behaviour change:** a failing wait or map can take up to 5 s longer to return.
- **Symlinks were followed on aarch64, arm and powerpc Linux and on the BSDs (fixed, io round 4; security).**
  - **The bug:** ojas-capi and ojas-model each hard-coded `0x20000` as `O_NOFOLLOW` for every Linux target. That is the x86 value; on aarch64, arm and powerpc it is a different flag, so a symlinked model or checkpoint file was opened through the link. The BSDs got no flag at all.
  - **The fix:** a single `ojas_io::open_nofollow`, which does three things:
    - lstat-refuses symlinks and non-regular files before opening;
    - opens with the per-target flag, and refuses any target outside its table;
    - checks that the opened file's (dev, ino) matches the lstat.
  - **Test:** `the_flag_makes_the_kernel_refuse_a_symlink` checks for ELOOP from the kernel. It is verified on macOS aarch64; the Linux values come from libc source and were compile-checked, not run.
  - **Security impact:** this only narrows access; nothing that was refused before is now accepted.
- **A capi call that returned early leaked a deferred fault into the session's next call (fixed).** Found while reviewing the Metal deferred-fault contract.
  - **Failure (verified on a live wgpu session):** a step cancelled after the cross-entropy forward had recorded a NaN returned `E_CANCELLED`. The session's next, clean step then failed with `E_NONFINITE: step: cross_entropy_mean_forward`.
  - **Fix:** `ojas_capi::settled` drains `Backend::sync` at the end of every device step and generate call. A deferred fault outranks the later error, because it was recorded first.
  - **Test:** `an_early_return_never_leaks_a_deferred_fault_into_the_next_call` failed before the fix and passes after; `ojas-capi` passes 45 of 45 serially.
- **wgpu matrix units: unsafe exemption approved by the user (2026-10-08), not yet implemented.**
  - **What exists (verified from the registry source):** wgpu 30 exposes `Features::EXPERIMENTAL_COOPERATIVE_MATRIX`. On this M5 Pro, Metal reports 8×8×8 configurations for f32, f16, and f16 inputs with an f32 accumulator.
  - **The blocker:** the feature is gated behind `unsafe ExperimentalFeatures::enabled()`, and `ojas-wgpu` is `#![forbid(unsafe_code)]`.
  - **Decision:** a narrow exemption. `ojas-wgpu` moves from `forbid(unsafe_code)` to `deny(unsafe_code)`, with one `#[allow(unsafe_code)]` on the single `ExperimentalFeatures::enabled()` call in `context.rs`, behind an opt-in cargo feature that is off by default. No other unsafe is permitted in the crate; the portable scalar-FMA GEMM stays the default and the fallback when the adapter lacks the feature.
  - **Rationale:** GEMM is about 1.6–3.2 TFLOP/s against torch's 5.2 on this machine, and the gap is matrix units the portable path cannot reach (item 5 below). The unsafe is an opt-in to an experimental API surface, one call site, not unsafe memory access in ojas code, so `deny` plus a single audited allow keeps the crate's guarantee checkable by the compiler.
  - **Follow-up:** [`tasks/gp-wgpu-coop-matrix-gemm.md`](../tasks/gp-wgpu-coop-matrix-gemm.md), with a throughput target of at least 4.5 TFLOP/s GPU-resident on the `linear fwd 2048x2048x2048` row of the `ojas-wgpu` release bench (`tests/bench.rs`).
  - **Design:** a GEMM and SDPA design exists in the wgpu lane's round-4 report, but nothing is implemented.
  - **Subgroups, measured and dropped:** a subgroup SDPA path was 0.98–1.02× of the portable kernel and was removed. A barrier-ceiling probe (dropping the tree reductions' sub-32 barriers outright) found under 10% possible in the CE and norm reductions; it is recorded only as prose from 2026-10-01 (c686bb0), with no artifact, run count or noise floor, and `ojas-wgpu/README.md` words the same probe as "no more than the noise".
- **wgpu fault words hold 64 ops (Task `gp-gpu-runtime-hardening`).** The single u32 mask was full at 32 ops, and `cast_bf16` ran with fault mask 0. The mask is now two u32 words (ops 0–31, 32–63) plus a first-op word. Kernels take the op's fault id (index + 1) in parameter word 15, and `cast_bf16` has its own bit at index 32. The host refuses an id past 64 before recording, and the build refuses more than 64 op names. The per-call fault words that `kv_write` and `muon_commit` read check both mask words. Tests in `ojas-wgpu/src/backend.rs` cover ids 1, 31, 32, 33, 63 and 64, first-fault precedence across the words in both orders (and through a failed read), and the high-word gate of `kv_write` and `muon_commit`.
- **wgpu `clip_grad_norm` returned another caller's norm under concurrency (fixed, wgpu round 3).** Job scratch went back to the pool before the read. The status buffer is now held until after the read. `clip_norms_stay_correct_while_other_threads_submit` failed 5/5 before the fix and passes 5/5 after.
- **Fused linear CE tolerance (Metal round 4).** A chunk that splits the problem changes the order the gradients are summed in. Against an f64 reference, Metal's fused result is as close as, or closer than, the unfused composition, but it differs from the composition by up to 4.8e-6 of the largest entry. The gate compares both against f64: the fused error may be at most 1.25 × the composition's error + 1e-7, and the fused result must be within 1e-5 normwise of the composition. When the chunk covers the whole problem, the result is bitwise equal to the composition. wgpu's fused result is within 2.35e-7 of the composition, after its GEMM accumulate was changed to start from C.
- **kv-cache limits on wgpu.** `cached_attention_forward` refuses Tq·H > 65535 rather than folding the grid. `kv_cache_write` refuses a uniquely owned cache view with a non-zero byte offset, which is stricter than the trait requires.
- **io:** the single-file `replace_with` still replaces a symlink as a link (documented). Only `replace_dir_with` refuses symlinks. The `ojas-io/README.md` naming claim: Closed (verified at bfc24e5). The README now names `MAX_HEADER_BYTES` (`ojas-io/README.md:70`, `ojas-io/src/lib.rs:3`), and `rg -uu "InvalidSafetensors|MAX_HEADER_SIZE" ojas-io ojas-core/src` finds nothing.
- **autograd (done, wave 8 Lane 4, 2026-10-30):** ojas-autograd has a macOS-only ojas-metal dev-dependency, and `tests/metal_tape.rs` runs G6 (seeded backward) on a real Metal device. `Resident`, `Rng`, `lin`, `ce`, the G6 graph and its gate have one owner, `tests/common/mod.rs`. Other per-file helper copies (`bits` in the checkpoint, gdn, hybrid, spatial and parallel tapes, and `vals`, `t`, `peak_of`, `cpu`, `sigmoid`) remain.
- **Metal deferred faults landed (Metal round 5).** Approved by the user; contract in [`metal-deferred-faults.md`](metal-deferred-faults.md).
  - **Waits per training step:** about 3,358 before, 71–72 after, for an `ojas-model` 124M step with K=4. The before figure is inferred as one wait per op; the after figure is verified. Most of the remaining waits are 28 host uploads and about 41 memory-cap commits.
  - **Interleaved A/B** (lane-reported):
    - `adamw_full`: 183→22.6 ms min;
    - `block_fwd_bwd`: 125.9→82.6 ms min;
    - one tiny op: 0.37→0.007 ms.
  - **Tests:** ojas-metal 149/149 and ojas-capi 46/46, both verified, including a Metal early-return leak test that fails without `settled`.
  - **Remaining:** upload waits. tessl has no unwaited host write for a fresh buffer.
- **Metal per-op wait was the floor before round 5 (Metal round 3).** AdamW over 170 tensors is about 1 ms per tensor of synchronous waits. Removing them means adopting wgpu's deferred-fault contract, which needs user sign-off because it changes C/Go error timing.

**DevMap gaps recorded during the audit:**
- The index went stale mid-session.
- `dead_symbols` returned `walk_incomplete` with every row at 0.40.
- `clones` missed the renamed near-copies in F14.
- Metal/WGSL kernels are launched by string name, so host-to-kernel edges do not exist; C++/Metal net resolution is 36/1000.

## 5. Work queue

The order follows the user's sequence: correctness and framework gaps that block training a real model first, then the measured ojas-vs-torch gaps, then breadth.

**Lanes share the checkout.** Each owns its crates and uses its own `CARGO_TARGET_DIR=target-<lane>`. Edits to `ojas-core/src/backend.rs`, `Cargo.toml` and `Cargo.lock` are serialized through the coordinator.

| Lane | Owns | Work |
| :--- | :--- | :--- |
| L1 layout | ojas-core trait, ojas-autograd, plus the matching op in cpu/metal/wgpu | F1: `permute`/`transpose` + `contiguous` with backward on all three backends and on `Tape`; a multi-head gradcheck. Hoist the F14 helpers into ojas-core |
| L2 cpu-harden | ojas-cpu | F2: validate every output target before the first write. F7: charge input copies |
| L3 wgpu-harden | ojas-wgpu, ojas-kernels, CI | F3: decide sync vs deferred non-finite and make the contract say which. F4 (wgpu and kernels). F5/F6. F11/F12. Muon on wgpu (f32 NS5 to match CPU/Metal) |
| L4 metal-perf | ojas-metal | F4 (metal). Attention backward from 306 ms toward torch's 60 ms. Per-op fixed cost. head_dim 128. **Done:** tiled forward and backward, D ≤ 128 (§8; since raised: `METAL_MAX_HEAD_DIM` is 512 for the causal forward and `METAL_MAX_GENERAL_HEAD_DIM` 256 for every other attention kernel, `ojas-core/src/backend.rs:148` and `:156`) |
| L5 infer/io/data | ojas-infer, ojas-io, ojas-data | Sampling (temperature/top-k/top-p, seeded). RoPE with position offset in the infer model. BF16/F16 safetensors decode. Batch sampler over `TokenBin` |
| L6 bench | `ojas-metal/benches`, `ojas-wgpu/tests/bench*`, `scripts/` | Paired, interleaved A/B harness: ojas Metal and wgpu against torch MPS at nanolab shapes, per kernel plus full step, min-of-N, using tessl's `paired_cross_runtime.py` protocol. Runs serialized after the other lanes, so timings are not taken under GPU contention |

The next phase is the framework layer: a multi-layer, multi-head GPT on `Tape` with device-resident optimizer state, wired to checkpointing and to a Go `Load`/`Step`/`Generate` that uses real weights. It depends on L1.

## 6. Done-gate

1. Every crate is green in release with `--test-threads=1`, and the total is at least the 429 baseline. No test is deleted or weakened.
2. Every fix ships with a test that fails on the pre-fix code.
3. Each F-finding is closed with a test, or recorded here with the reason it stays open.
4. Each benchmarked kernel reports an ojas-vs-torch-MPS ratio from the paired protocol, with spread. A row with spread above 10% is flagged rather than quoted.
5. `docs/status.md` counts are replaced with this run's counts.

## 8. GPU benchmark verdict against torch MPS (2026-10-01)

The full tables, method and raw data are in [`bench-gpu-vs-torch.md`](bench-gpu-vs-torch.md) and `bench/results/2026-10-01/`. The harness is `bench/run_paired.sh`.

The paired protocol ran 5 rounds × 3 runs, alternating which runtime went first, and every row passed parity against torch. **But the GPU was 84–100% busy with unrelated work** (ollama `llama-server`, Chrome), so the 10% spread rule flagged 83 of 88 rows in run A and 88 of 88 in runs B and C. Done-gate item 4 is therefore **not met**:
- **Direction** is verified only where all 15 per-round ratios agree.
- **Magnitudes** below are run A medians, with the 15-round range as the uncertainty.
- A quiet-GPU re-run is required before any ratio is quoted as a number.

> **Audit 2026-10-20:** the table below is round 1 (`bench/results/2026-10-01/`), run under a saturated GPU, so it is kept for history and is superseded by rounds 2-5 in [`bench-gpu-vs-torch.md`](bench-gpu-vs-torch.md). Metal `block_fwd_bwd` (torch median / ojas median, torch 2.13.0 per each folder's `env_torch.json`): 0.59x in round 2 (`bench/results/2026-10-01-r2/summary.md:69`, no noisy flag), 0.92x in round 3 (`bench/results/2026-10-01-r3b/summary.md:69`, flagged "noisy - not quoted"), 1.07x [0.96-1.16] in round 5 (`bench/results/2026-10-02-r5/summary.md:69`, flagged noisy, GPU 100% busy). Metal `adamw_full` was 1.55x in round 3 (`bench-gpu-vs-torch.md:683`, noisy, unpaired). The `clip_grad_norm` rows are against torch 2.13, whose MPS norm ran on one threadgroup, and do not hold against torch 2.15: round 5's 18.96 ms path was about 0.45x of the 2.15 nightly, while the Metal path measured after `0e3254f` (7.07-7.45 ms) is about 1.13x, unpaired (`bench-gpu-vs-torch.md:83`).

In this table, a ratio is torch time / ojas time, so below 1 means ojas is slower.

| | Metal | wgpu |
| :--- | :--- | :--- |
| **One nanolab block, forward + backward** | **0.37×** [0.34–0.60], slower 15/15 | **0.18×** [0.15–0.21], slower 15/15 |
| Linear (4 shapes) | 0.46–0.78× | 0.29–0.38×, slower 15/15 |
| SDPA forward | 0.50–0.61× | 0.01–0.02× |
| SDPA backward, T1024 and T2048 | **1.24× and 1.38×, faster 15/15** | 0.04× |
| Cross-entropy forward / backward | 0.97× / 0.35× | **2.79×** / 0.53× |
| `clip_grad_norm`, 123.7M params | **4.58× faster** against torch 2.13; about 0.45× against the 2.15 nightly (unpaired) | **6.36× faster** against torch 2.13; about 0.44× against the 2.15 nightly |
| AdamW, full parameter set | 0.09× | 0.70× |
| Muon against torch fp32 / bf16 NS5 | 0.71–0.77× / 0.44–0.45× | 0.41–0.44× / 0.25–0.27× |
| RoPE forward / backward | mixed | **3.67× / 4.73× faster** |

**Worst rows and their causes.** The bench lane read these from source.

1. **wgpu SDPA.** One query row per lane with scalar dot products (`attention.wgsl`). The fix is tractable: port the tiled design that sped up Metal.
2. **Metal AdamW.** Per tensor: 4 input checks, 3 copies out, 3 output checks, 2 device waits, 3 copies back. The fix is tractable: fused multi-tensor step, fewer copies.
3. **Metal QK-norm weight gradient.** `ojas_rms_bwd_w` runs 64 threads over 49,152 rows in series. The fix is tractable: a two-stage reduction, as wgpu does.
4. **Metal per-op cost.** A status buffer, finite-check passes and a device wait on every op; the block issues 53 synchronous ops. Fixing this is a contract decision: defer faults to `sync` as wgpu does (`framework-design.md` §9).
5. **wgpu GEMM.** Scalar vec4 FMA tiles with no matrix units, about 1.6 TFLOP/s against torch's 5.2. WGSL has no portable cooperative-matrix path today, so this is largely a ceiling of the portable backend rather than a bug (inferred). The opt-in cooperative-matrix path is approved; see "wgpu matrix units" above.

`residual_add_bwd` scores 0.01× only because the API returns two gradient copies where torch returns the input tensor. It is an artefact of the API, not a slow kernel.

## 7. Framework layer (completed)

The design is in [`framework-design.md`](framework-design.md).
- `ojas-model` crate implemented: nanolab GPT architecture written once (spec, init, Graph block, Eval, and `Trainer<B>`).
- Five `Backend` additions landed across CPU, Metal, and wgpu: `sync`, `accumulate_grad`, fused chunked `linear_cross_entropy_mean`, `cached_attention_forward` and `kv_cache_write`, plus blanket impls for `&B` and `Arc<B>`.
- `Tape` extensions landed.
- Device-resident `Trainer<B>` with checkpoint directory save/resume verified.
- In-process Go API implemented via `ojas-capi`: `LoadModel`/`NewModel`, `OpenTrainer`, `TrainStep`, `SaveCheckpoint`, `Resume`, GPT-2 tokenizer, and `GenerateIDs`.
- Follow-up prioritized work was consolidated into 9 unified GitPulse task briefs in `tasks/` (a month later `tasks/` holds 66 files) (`gp-bf16-compute-tier`, `gp-attention-kernels`, `gp-gpu-runtime-hardening`, `gp-autograd-and-model-primitives`, `gp-data-and-checkpoint-robustness`, `gp-backend-architecture-decisions`, `gp-ci-and-repo-hygiene`, `gp-docs-and-bench-parity`).

## 9. Training-semantics decisions (ft-9c13f472)

Where the nanolab `Trainer` and its ops differ from PyTorch or from nanolab itself, each difference has one recorded ruling. Rulings D2 to D10 are Fable's (2026-11-12); the rows say which tests pin them. Scope: the nanolab `Trainer`. The LoRA-2B `StepProvider` path (`ojas-train`, `ojas-core/src/step.rs`) is untouched and out of scope (criterion 12). Criteria 5, 7 and the rest apply to the nanolab `Trainer` only.

| Item | ojas now | PyTorch / nanolab | Ruling | Tests |
|---|---|---|---|---|
| Uneven micro-batches (D2) | Each micro-batch is weighted by its share of the step's valid targets, `n_i / N`. Equal counts keep the `1/K` seed and the loss sum divided by `K` bit for bit (`MicroWeights` in `ojas-model/src/trainer.rs`). | nanolab divides every micro-batch loss by `grad_accum` (`train.py:342`) and so weights by batch, with each loss a mean over `clamp(n_valid, 1)` (`model.py:142`). HF's `num_items_in_batch` fix weights by token. | Weight by valid-token share. **Departs from nanolab** when `ignore_index` leaves unequal counts; no oracle fixture uses `ignore_index`, and equal counts agree with nanolab. | `uneven_micro_batches_weight_tokens_equally`, `ignored_targets_weight_by_valid_share`, `equal_counts_keep_the_one_over_k_seed` |
| All-ignored micro-batch (D4) | Weight 0 and not run; its ids are still checked (`OutOfRange`). A step whose every target is ignored stays `NonFinite`. | `F.cross_entropy` returns NaN for an all-ignored mean; nanolab returns 0 (`clamp(min=1)`) and still divides that micro-batch's 0 by `grad_accum`, so its gradient scale is `valid / grad_accum`; ojas drops the empty batch and renormalises the others over the batches that ran, so the gradient differs from nanolab's by `run / K` there. | The op-level refusal stays (`ce_valid`, `fused_ce.rs::valid_rows`) with its ~20 pinning tests; only the Trainer changes. A `-inf` logit stays `NonFinite`: recorded, no change. | `an_all_ignored_micro_batch_contributes_nothing`, `a_skipped_batch_still_refuses_an_out_of_vocab_id`, `a_step_of_only_ignored_micro_batches_is_non_finite`, `an_all_ignored_batch_is_non_finite_and_changes_nothing` (unchanged) |
| `warmup_steps = 0` (D3a) | Accepted: no warmup, multiplier 1.0 at step 0 (`CosineSchedule`, `WsdSchedule`). | nanolab `_warmup_mult` returns 1.0 for `warmup <= 0` (`schedules.py:53-56`). | Match nanolab. The three tests that pinned the refusal are inverted with this reason. | `warmup_zero_is_no_warmup_and_step_overflow_is_an_error`, `wsd_warmup_zero_runs_flat_then_decays`, `kernel_harden.rs` one-step case, `warmup_zero_trains_at_the_peak_from_step_zero` |
| Infinite `max_norm` (D3b) | `clip_scale(+inf, finite)` and a coefficient that overflows `f32` both give 1. NaN, `-inf`, a non-finite norm and a negative `max_norm` or `total_norm` stay refused. `TrainConfig::validate` still refuses `inf` and says why (`f32::MAX` clips nothing). | `clip_coef = max_norm / (total_norm + 1e-6)`, then `clamp(max=1.0)` (`torch/nn/utils/clip_grad.py:164-168`, torch 2.15.0). | `clip_scale` matches torch. `TrainConfig` keeps refusing `inf`: `to_json` prints `{:?}`, which is not JSON, and the config is saved in every checkpoint. Accepting it there changes the checkpoint config: **owner item**. | `clip_scale_matches_torch_for_infinite_max_norm_and_overflow`, `clip_scale_refuses_nonfinite_and_negative`, `a_huge_grad_clip_clips_nothing_and_inf_is_refused_naming_torch` |
| AdamW `lerp` coefficient (D5) | CPU `Fast` and wgpu form the high-branch coefficient as `1f - f32(1 - beta1)` and take the branch on the f32 weight (`AdamWScalars::lerp_high_f32`, `lerp_low_f32`); CPU `Exact` uses `1.0 - (1 - beta1)` in f64 (`lerp_high`). Metal already did. | torch `Lerp.h:24-34`: `opmath_t(1) - weight`, branch `abs(weight) < 0.5` on that f32 weight. | Metal's form is the fixed point (tessl is off-limits). Only `beta1 <= 0.5` changes: `beta1 > 0.5`, including nanolab's 0.9 and every oracle fixture, takes the low branch, whose arithmetic is untouched. Caveat: torch's vectorized CPU lerp may fuse (`fmadd`); the claim is Metal's scalar form (against torch 2.12.1, 35 of 36 oracle rows agree with it; one differs by the fused op). **wgpu:** the same words and branch as CPU Fast, but its Metal HAL may contract the high branch (`ojas-wgpu/src/backend.rs` header), so each `m` element must equal CPU Fast or the contracted `(-(g - m)).mul_add(c, g)` exactly (set membership, not a tolerance; `adamw_first_moment_is_cpu_fast_or_its_contracted_form_for_every_beta1`). The maximum measured gap to CPU Fast is 948 ulp, measured once on this Mac's adapter (`sem-gap-1794510696.log`: 13851 elements, 12871 equal CPU Fast, 980 equal only the contracted form); it is not shown for any other adapter. CPU Fast and Exact and Metal are pinned bit for bit. | `the_f32_lerp_coefficient_is_one_minus_the_f32_weight`, `adamw_scalars.rs` word and flag checks, `adamw_first_moment_is_cpu_fast_or_its_contracted_form_for_every_beta1` (wgpu), `the_first_moment_is_bit_equal_to_cpu_fast_for_every_beta1` (Metal), `adamw_harden.rs` configs |
| `grad_clip = 0` (crits 6 and 11) | Refused by `TrainConfig::validate`, naming torch. `clip_scale(0, n)` is 0, as torch. Done in 5aa04db. | torch and nanolab (`train.py:347`) zero every gradient at `max_norm = 0`; there is no "off". | Recorded only. The Go-side default belongs to gp-capi-go-surface. | `a_zero_grad_clip_is_refused_at_validation` (5aa04db) |
| Cosine vs HF (D7) | `CosineSchedule` is nanolab's: `(step + 1) / warmup`, floor 0.1 of the peak. | HF `get_cosine_schedule_with_warmup`: `step / max(1, warmup)` (so step 0 runs at lr 0), then `max(0, 0.5 * (1 + cos(pi * cycles * 2 * progress)))` down to 0 (transformers **5.17.0** `optimization.py:134-140`). The `get_cosine_with_min_lr` lambda is a different function. | Documented difference, no code. transformers 5.19.0 was not found on this machine (5.17.0 and 5.14.1 were); installing it is an **owner item**. The fine-tune track's schedule is Lappi's `LRSchedule`, which also uses `(step + 1) / warmup`. | none (doc only) |
| Trainable slot with no gradient (D8) | The step is refused with `Shape` before any optimizer call and changes nothing (`a_trainable_slot_without_a_gradient_fails_the_step_and_changes_nothing`, ft-e15ee76a crit 3, 5aa04db). | torch skips parameters whose `.grad` is `None`, and its `state['step']` is per parameter. | **Pending owner.** ft-e15ee76a crit 3 pinned the refusal; this card's criterion 8 asks for the opposite. Options: keep the refusal, skip with per-slot step counts (torch-exact; changes `optim.safetensors`), or skip with the global step. `StepProvider` and `ojas-core/src/step.rs` keep their contract and are not changed here. | none (no code change) |
| Consecutive `SkipBatch` skips (D9) | After `MAX_CONSECUTIVE_SKIPS` = 8 skipped non-finite steps in a row, the next returns `OutOfRange` (not a new variant) and keeps the cursor. Any committed step (`step` or `step_tokens`) clears the count; the count is in memory, so a save and resume restarts it at 0. | nanolab has no skip policy. | Const, not a `TrainConfig` field (a field would change `to_json`, every run id and every checkpoint compare). | `skip_batch_stops_skipping_after_eight_in_a_row`, `a_committed_step_resets_the_skip_count`, `abort_never_escalates`, `skip_batch_advances_the_cursor_and_abort_keeps_it` (unchanged) |
| Resume scan (D9) | `Trainer::resume_from` refuses a non-finite model weight or optimizer moment with `NonFinite` before any trainer exists (`OjasError::NonFinite` carries only a `&'static str` op, so naming the tensor needs a new error variant, which is an owner item). `load_params` still does not scan: its tests load such files on purpose (`load.rs` header). | torch `load_state_dict` does not scan. | Scan on resume, record beside `load.rs`. | `a_non_finite_weight_or_moment_is_refused_on_resume` |
| `label_smoothing` and class `weight` on CE (crit 10) | Not implemented. | `F.cross_entropy(weight=, label_smoothing=)`. | **Split into its own card** (Fable D10): it changes nine `cross_entropy_mean_*` impls, needs Metal kernels and torch goldens, and collides with the fused path in `image_mlp.rs` and the W2 macro rows. | none |

## 10. Native Tape DPO ops & integration with `DpoTrainer`

Direct Preference Optimization (DPO) combines native backend/Tape math primitives with the single-model LoRA-toggled trainer (`DpoTrainer` + `PreferencePairDataset` from #280):

- **Backend & Tape ops (`ojas-core`, `ojas-cpu`, `ojas-metal`, `ojas-wgpu`, `ojas-cuda`, `ojas-autograd`)**:
  - `softplus_forward` / `softplus_backward` and `sequence_log_probs_forward` / `sequence_log_probs_backward` (with `ignore_index` masking and `ln(1+S)` collapsed-row stability) are first-class `BackendFloat` methods (complementing `BackendModule::log_sigmoid_forward` / `log_sigmoid_backward` from #298) with fail-closed `OjasError::Unsupported` defaults, `AutocastClass::Reduction` f32 policy, pure `*_dims` validators, and deterministic no-libm `Numerics::Exact` CPU implementations.
  - Exposed on `Tape` as `Tape::softplus` and `Tape::sequence_log_probs` alongside `Tape::log_sigmoid` (#298), with backward rules and `Tape::checkpoint` replay support.
- **Integration with existing `DpoTrainer` & `PreferencePairDataset` (`ojas-core`, `ojas-data`, `ojas-nn`, `ojas-train`, `ojas-model`)**:
  - `ojas-train::dpo` exposes deterministic no-libm `log_sigmoid_f64` (used by `dpo_eval_pair` for `-log_sigmoid_f64(margin)`) alongside composable Tape DPO loss builders (`dpo_margin_loss_on_tape`, `dpo_logits_loss_on_tape`) backed by `Tape::log_sigmoid` and `Tape::sequence_log_probs`.
  - `StepProvider` (`ojas-core/src/step.rs`) provides an optional on-device preference-pair accumulation hook (`supports_device_dpo`, `accumulate_preference_pair`, `finish_preference_step`) wired into `DpoTrainer::step` to eliminate per-pair `backend.sync()` host readbacks while preserving single-sequence peak activation memory and `PreferencePairDataset` cached `ref_logps` reuse (defaulting to the `score_forward` + `accumulate_signed` fallback for providers that do not opt in).
  - `DenseCausalLm` (`ojas-nn`) supports in-place LoRA attachment (`attach_lora` over `q/k/v/o/gate/up/down_proj`, freezing base weights without cloning) and `AdapterMode::{Enabled, Disabled}` toggling, backed by `DenseLmStepProvider` (`ojas-nn/src/dense_step_provider.rs`) implementing `StepProvider` and the zero-per-pair-sync on-device preference-pair hook for Llama, Qwen2, and Mistral (refusing `AdapterMode::Disabled` with `StepError::Unsupported` in full-parameter mode). `qwen35::TapeStepProvider` (`ojas-model`) implements the same on-device hook.
  - `PreferencePair::{chosen,rejected}_inputs_and_targets(ignore_index)` bridge validated `PreferencePairDataset` rows directly to `Tape::sequence_log_probs` prompt masking while keeping `DpoTrainer`'s `AdapterMode::Disabled` reference scoring, reference log-prob caching, and sequential `accumulate_signed` memory-bounded training contract intact.
- **Online RL / GRPO scope boundary**:
  - Online rollout-based RL (GRPO / PPO with on-policy generation and verifier loops) remains **explicitly deferred** until offline DPO alignment plateaus on target benchmarks.

