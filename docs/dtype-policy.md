# Dtype Policy (v1)

This document formalizes numeric types, precision transitions, and epsilon constants across **ojas**.

---

## Numeric Precision Topology

```mermaid
flowchart TD
    accTitle: Numeric precision domains and data flow across ojas
    accDescr: Maps f32 default storage and compute, optional bf16 autocast, Muon NS5, and Metal accumulation modes, u32 token IDs and shape metadata, and f64 offline verification oracles and AdamW step scalars.
    subgraph F32Domain["f32 Single Precision (Default Engine Storage & Compute)"]
        Params["Model Parameters (Weights & Biases)"]
        Acts["Layer Activations & Hidden States"]
        Grads["Analytic Gradients (Backward Pass)"]
        AdamWStates["AdamW 1st & 2nd Moments"]
        MuonMom["Muon Momentum Buffers"]
    end

    subgraph BF16Domain["optional bf16: autocast region, Bf16 operands, Muon NS5, Metal bf16 accumulation"]
        NSIterate["Matmul-class copies\n- Off by default; storage stays f32\n- Rounded operands and activation outputs only"]
        NS5Bf16["Muon Newton-Schulz iterate\n- Ns5Precision::Bf16, off by default\n- Every intermediate rounded, f32 GEMM accumulation"]
        MetalBF16Accum["Metal GPU bf16 accumulation\n- MetalBackend::with_bf16_accumulation(true), off by default\n- Step-by-step RNE bf16 sums across Metal ops (attention backward refuses)"]
    end

    subgraph U32Domain["u32 Integer Domain"]
        TokenIDs["Input Token IDs & Vocabulary Targets\n- ignore_index is Option<u32>\n- Some(id) drops that class; None drops nothing"]
        Dimensions["Tensor Shape & Stride Metadata"]
    end

    subgraph F64Domain["f64 Double Precision"]
        Oracles["Offline Oracle Fixtures (ojas-oracle)\n- RMSNorm f64 reference\n- Central difference gradcheck (ojas-autograd)"]
        Scalars["AdamW Moment Scaling Factors (Internal Step Scalars)"]
    end

    Params --> Grads
    Grads --> AdamWStates
    Grads --> MuonMom
    Params -->|region on| NSIterate
    Acts -->|with_bf16_accumulation| MetalBF16Accum
    NSIterate -->|f32 master grads| MuonMom
    MuonMom -->|ns5 Bf16| NS5Bf16
    TokenIDs --> Acts
    Oracles -.->|Verification Reference| Acts
```

---

## Tensor Data Type Matrix

| Category | Storage DType | Compute DType | Rationale & Specification |
| :--- | :--- | :--- | :--- |
| **Model Parameters** | `f32` | `f32` | Stored f32. An autocast region rounds a copy for a matmul-class op and does not rewrite the parameter. |
| **Activations** | `f32` | `f32`, or bf16-rounded inside a region | Outside a region every activation stays f32. Inside `AutocastMode::Bf16`, matmul-class outputs are rounded and tagged; RoPE, pointwise ops (GELU, ReLU, scale, broadcast add and mul, max pooling, bilinear resampling) and the residual stream stay f32 unless every counted input is already tagged; norms, softmax and embeddings stay f32 always. The SAM ops' class is listed per op in `SAM_AUTOCAST_POLICY` (`ojas-core/src/autocast.rs`) and enforced by `ojas-cpu/tests/autocast_sam_policy.rs`. |
| **Gradients** | `f32` | `f32` for master weights | Weight and bias gradients stay untagged f32. Activation gradients of matmul-class ops are rounded inside a region. |
| **Muon Momentum** | `f32` | `f32` | Standard first-moment buffer for matrix parameters. |
| **Muon Newton-Schulz** | — | `f32` by default; `bf16` with `Ns5Precision::Bf16` | `MuonNs5Config.ns5` (`TrainConfig.muon_ns5`) picks it. `F32` is nanolab with `X = G.float()`. `Bf16` is stock nanolab's `X = G.bfloat16()` as torch's eager bf16 ops run it: every intermediate rounded to bf16, GEMMs on bf16 operands accumulating in f32. CPU, Metal and wgpu implement it (wgpu since 2026-10-10, f32 GEMMs on the rounded values, held to stock nanolab's step at `TRACE_BF16_PARAM_NORMWISE_REL_TOL`). The momentum buffer and the parameter stay f32. |
| **AdamW Moments** | `f32` | `f64` (internal) | First and second moments stored as `f32`; step updates computed with `f64` scalars before casting. |
| **Tokens & Labels** | `u32` | `u32` | Ids are `u32`, so any vocabulary below 2^32 fits; nanolab's default is 50,304 (`docs/op-coverage.md:3`). `ignore_index: Option<u32>` drops rows whose target equals `Some(id)`. `None` drops nothing. |
| **Oracle Fixtures** | `f64` | `f64` | Golden reference files stored on disk; verified against CPU kernels. |

The `DType` enumeration in [`ojas-core`](../ojas-core/src/dtype.rs) defines <!--xtask:dtype.code_list-->`F32`, `Bf16`, `F16`, `U32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `Bool`, `Fp8E4M3`, and `Fp8E5M2`<!--/xtask-->. `AutocastMode` supports <!--xtask:autocast_mode.code_list-->`Off`, `Bf16`, `F16`, and `Fp8`<!--/xtask--> for matmul-class ops (following PyTorch `torch.amp.autocast`), while norms, residual/pointwise ops, softmax, the loss, and optimizer states stay `F32`. `DType::F16` is accepted by matmul-class and tied-table validators alongside `DType::Bf16`, and backends with native 2-byte compute (`native_bf16_compute()` / `native_f16_compute()`) allocate 2-byte `DType::Bf16` or `DType::F16` matmul-class activations under `Autocast` via `to_bf16` / `to_f16` instead of 4-byte `F32` copies. `TrainConfig.autocast` defaults to off, and an off config omits the key from `to_json`, so existing run ids stay valid. `Bf16`, `F16`, and `Fp8` enter an `Autocast` region around the forward, the backward and `take_grad` only. The optimizer, the loss sum and `accumulate_grad` stay outside that region. A device tensor is not downloaded to round it.

**bf16 operands (decided 2026-10-10, gp-bf16-compute-tier, updated 2026-11-02).** `Bf16` storage is a kernel input on the matmul-class ops: `linear_forward`, `linear_backward`, `causal_sdpa_forward`, `causal_sdpa_backward` (its `lse` stays `F32`), `attention_forward`, `attention_forward_saving`, `attention_backward` (its `lse` stays `F32`), and `conv2d_forward` (which selects the bf16 GEMM lane via `Link::lane` on bf16-exact operands without intermediate layout passes). The norms, RoPE, SwiGLU/SiLU and the data-movement ops also take homogeneous `Bf16` (see the half-precision paragraph below); every other op refuses `Bf16` with `OjasError::Dtype`, and the loss, the residual stream and the optimizers stay `f32` (except the tied table below). A `Bf16` operand is widened (`bits << 16`) and accumulates in `f32` by default (or step-by-step in `bf16` on Metal when `MetalBackend::with_bf16_accumulation(true)` is enabled), so for bf16-exact values it gives the bits of its `F32` twin under the same `Numerics`; `ojas_oracle::bf16_operands` checks that on every backend that reports `bf16_operands()`. The CPU and wgpu widen into charged scratch and run their `f32` kernels: bf16 storage over `f32` compute (Accelerate has no bf16 GEMM, WGSL has no bf16 type). Metal does the same on the device: each `Bf16` operand of those ops is widened into an `F32` copy charged to the budget for that call (`MetalBackend::widened`), or passed directly to the bf16 GEMM / `ojas_gemm_bf16_accum` lane. The tied table is the exception (`bf16_operands` doc): the gather and the fused head read it in place. The committed LoRA step rows (`bench/results/2026-10-17-lora-step/rows.jsonl`) report the exact device peak and host footprint but have no column for the widening transient, so it is not separately measured. An `Autocast` region rounds its operand copies in `f32` storage on every backend (since 2026-10-11): a `Bf16` copy would only be widened back, costing 2 + 4 bytes per element instead of 4. `Bf16` reaches a kernel only when the caller holds a `Bf16` tensor. The tape keeps `f32` activations, so the tier shrinks resident `Bf16` tensors (a frozen base), not a from-scratch run's activations.

**Metal GPU bf16 accumulation (2026-11-02).** Every backend accumulates in `f32` by default. On Apple Silicon Metal, `MetalBackend::with_bf16_accumulation(true)` and `MetalBackend::set_bf16_accumulation(true)` (inspected via `MetalBackend::bf16_accumulation()` and inherited across `MetalBackend::with_budget`) opt into step-by-step IEEE-754 round-to-nearest-even `bf16` accumulation (`ojas_bf16`) across the entire GPU backend:
- **GEMM & Linear:** `ojas_gemm_bf16_accum` (`linear_forward`, `linear_backward`, `linear_backward_input`, `linear_bias_forward`, `linear_bias_backward`, `muon_ns5_step`, `linear_cross_entropy_mean`, `per_head_sigmoid_gate_*`, and `conv2d` im2col/pointwise and `conv_transpose2d` GEMM stages).
- **Spatial & Hybrid Convolutions:** `ojas_dwconv`, `ojas_conv_nchw`, `ojas_convt_nchw`, `ojas_col2im`, `ojas_dwconv_bwd_x`, `ojas_dwconv_bwd_w`, `ojas_chan_sum`, and `ojas_conv1d_silu_{fwd,bwd_dx,bwd_dw}` (`CONV1D_BWD_ROWS = 256` partial chunks summed by `ojas_rms_bwd_w_sum`).
- **Attention & Per-Head Gate:** `ojas_attn_fwd_d{16,32,64,128,256}`, `ojas_attn_gen_fwd`, `ojas_xattn_part_d{16,32}`, `ojas_xattn_combine_d{16,32}`, `ojas_cached_attn`, `ojas_cached_attn_merge`, `ojas_per_head_gate_bwd`, `ojas_per_head_gate_bwd_saved`, and `ojas_per_head_gate_dbias` (`attention_forward` bypasses `tessl::embedgemma2::encoder_attn` when `bf16_accumulation()` is true). The attention backward kernels have bf16-accumulation arms, but they are not reachable: `causal_sdpa_backward`, `attention_backward` and the default `causal_sdpa_backward_recompute` refuse under this mode with `OjasError::Unsupported`. P, dS and the `rowsum(dO . O)` delta are bf16 there, so the score-gradient rows do not sum to zero. Run the backward with `set_bf16_accumulation(false)` on a forward that was also run in `f32`. Pinned by `attention_backward_is_refused_under_bf16_accumulation` (ft-4e2e0193; deleting the arms and a Bf16-output rule in the shared validator stay owner decisions).
- **Normalization (Forward & Backward):** `ojas_rms_fwd`, `ojas_rms_bwd_rows`, `ojas_rms_bwd_w_part`, `ojas_rms_bwd_w_sum`, `ojas_ln_fwd`, `ojas_ln_bwd_rows`, `ojas_ln_bwd_cols_part`, `ojas_cln_bwd_pos`, `ojas_cln_bwd_ch_part`, `ojas_cols_fin4`, `ojas_gn_sum`, `ojas_gn_sq`, `ojas_gn_apply`, `ojas_gated_rms_fwd`, `ojas_gated_rms_bwd_rows`, and `ojas_gated_rms_bwd_part` (`GATED_RMS_BWD_ROWS = 64`).
- **Reductions, Softmax, Cross-Entropy, Pooling, Interpolate & Elementwise Sums:** `ojas_reduce_partial` and `ojas_reduce_final` (`value_residual_blend_backward`, `cross_entropy_mean_forward`, `linear_cross_entropy_mean`, `muon_ns5_step`), `ojas_seq_mean_fwd`, `ojas_l2_normalize_fwd`, `ojas_l2_normalize_bwd`, `ojas_softmax_rows`, `ojas_softmax_bwd_rows`, `ojas_ce_fused`, `ojas_lce_stats`, `ojas_max_pool2d_bwd`, `ojas_bilinear`, `ojas_embed_gather`, `ojas_bcast_grad_part`, `ojas_bcast_grad_fin`, `ojas_bcast_binary`, `ojas_add_fwd`, `ojas_add_into`, `ojas_acc_check`, `ojas_acc_apply`, and `ojas_gdn_decay_bwd_sum`.
`ojas-metal/tests/bf16_accumulation.rs` gates all paths against step-by-step `round_f32_to_bf16` reference models, `Bf16` storage operands, `AutocastMode::Bf16`, multi-chunk reductions (`rows > 256`), and deferred `OjasError::NonFinite` fault checks.

**bf16 tied table (decided 2026-10-14, ft-69744e54).** The tied embedding takes the same operand rule: the `table` of `embedding_forward` and `embedding_backward` and the `weight` of `linear_cross_entropy_mean` may be `Bf16`; their other operands stay `F32` (`U32` for ids and targets) and every output is `F32`. The lane reads the table in place: the gather widens each picked row as it copies it, `embedding_backward` reads only the table's shape (and scans its bits), and the fused head widens one `[chunk.cols, d]` vocabulary block at a time into scratch charged with its tile, never a whole-table `f32` copy (a per-call widen would put a 2.03 GB transient at the LM head at 2B, where activations peak). The CPU and Metal take it. wgpu takes it too (since 2026-12-26), but stages it: the table is widened into `F32` scratch charged to the budget for the call (`WgpuBackend::operand`), so on wgpu the whole-table transient the in-place lane avoids is paid, or refused with `CapacityExceeded`. `ojas_oracle::bf16_operands` checks the table's bits, packed and at an odd element offset, over one vocabulary chunk and several, and reports `table_lane`. `qwen35::load_hf` takes the table's storage beside the linears'.

**Half-precision pointwise, norms and FP8 (decided 2026-12-26).** One policy across the core, the backends and `Autocast`:

- *F16 on the pointwise ops.* `silu_backward`, `swiglu_forward`, `swiglu_backward`, `gelu_erf_backward`, `gelu_tanh_backward`, `relu_backward`, the six RoPE ops (`cos`/`sin` stay `F32`), `permute`, `slice`, `slice_backward` and `concat` accept homogeneous `F32`, `Bf16` or `F16` in their validators. The CPU runs `F16` natively (`f32` math, one rounding to `F16`, non-finite refused). A backend without an `F16` kernel refuses it with `OjasError::Dtype` (`refuse_f16_pointwise`, `refuse_half_pointwise`); wgpu does. `Autocast` passes matching `F16` through unwidened, exactly as it does `Bf16`, and widens only a mixed-dtype call: a backend that reports `native_f16_compute()` must run these ops in `F16` or refuse them, never have `Autocast` widen behind it.
- *Bf16 norms and transformer ops.* `rms_norm_*`, `rms_qk(v)_norm_*`, `gated_rms_norm_*` and `layer_norm_*` accept homogeneous `F32` or `Bf16` (not `F16`). Every `Bf16` path widens to `f32`, runs the one `f32` implementation and rounds once: the CPU calls its `f32` reference, wgpu runs its `f32` shaders between `widen_bf16` and `narrow_bf16` with the scratch charged to the budget. There is no second copy of a formula, so where wgpu has an `Exact` `f32` kernel the `Bf16` result under `Numerics::Exact` has the CPU's bits, and where it has none the op refuses.
- *FP8.* The matmul-class validators admit `Fp8E4M3` so a backend with `native_fp8_compute()` (with `to_fp8_e4m3_scaled` and its device-resident delayed scaling) can run them; the CPU and wgpu refuse an `Fp8E4M3` matmul operand with `OjasError::Dtype`. `Autocast::autocast_region(AutocastMode::Fp8)` fails closed with `Unsupported` unless the backend reports `native_fp8_compute()` or advertises `cast_fp8_e4m3` (the emulated path).

**bf16 NaN rule.** Every bf16 conversion keeps a NaN's sign and top payload bits and sets the quiet bit (`ojas_core::f32_to_bf16`, the same integer sequence in the Metal and wgpu kernels). torch 2.13 on arm64 writes `0x7FC0` for every NaN instead; ojas keeps the payload on purpose, since the matmul-class ops refuse a NaN operand and the bits reach only casts and checkpoint writes. f16 keeps sign and payload in both. `ojas-io/tests/half_float.rs` pins it.

---

## Epsilon Constants: Never Interchangeable

ojas defines three distinct epsilon constants for numerical stability. They represent different physical quantities and must **never** be substituted for one another:

```mermaid
flowchart LR
    accTitle: Distinct epsilon constants across ojas operators
    accDescr: Separates RMS_NORM_EPS at 1e-6, ADAMW_EPS at 1e-8 outside the square root, and CLIP_GRAD_NORM_EPS at 1e-6 to emphasize that each constant has a distinct physical role and is never interchangeable.
    E1["RMS_NORM_EPS = 1e-6\n(Denominator Variance Regularizer)"]
    E2["ADAMW_EPS = 1e-8\n(Second Moment Floor, Outside Sqrt)"]
    E3["CLIP_GRAD_NORM_EPS = 1e-6\n(Gradient Norm Denominator Offset)"]

    E1 -.->|Different Physical Meaning| E2
    E2 -.->|Different Physical Meaning| E3
```

> [!IMPORTANT]
> 1. **`RMS_NORM_EPS = 1e-6`**
>    * **Formula:** $y = \frac{x}{\sqrt{\frac{1}{D}\sum x_i^2 + \varepsilon_{\text{RMS}}}} \odot w$
>    * **Source:** Matches `nanolab/mixers.py` default. Using machine epsilon (`f32::EPSILON` $\approx 1.19 \times 10^{-7}$) produces divergent activations on low-variance inputs.
> 2. **`ADAMW_EPS = 1e-8`**
>    * **Formula:** $\Delta \theta = \frac{\hat{m}}{\sqrt{\hat{v}} + \varepsilon_{\text{AdamW}}}$
>    * **Source:** Added **outside** the square root following PyTorch's single-tensor implementation (as seen in upstream tessl's `qwen35_adamw.metal`).
> 3. **`CLIP_GRAD_NORM_EPS = 1e-6`**
>    * **Formula:** $\text{scale} = \min\left(1.0, \frac{\text{max\_norm}}{\|\mathbf{g}\|_2 + \varepsilon_{\text{clip}}}\right)$
>    * **Source:** Prevents division by zero when gradients vanish without biasing positive norms.
