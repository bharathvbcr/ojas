# Op Coverage — nanolab Default GPT

The v1 model is the nanolab default GPT architecture: 12 layers, hidden width $d_{\text{model}} = 768$, 12 attention heads, head dimension $d_{\text{head}} = 64$, vocabulary size 50,304, causal attention with per-head output gating and value residual connection, SwiGLU MLP, tied embedding weights, and a dual `muon_ns5_adamw` optimizer.

**Verified** at `nanolab/config.py` (`n_layer=12`, `d_model=768`, `n_head=12`, `head_dim=64`, `vocab_size=50304`, `optimizer="muon_ns5_adamw"`, `gated_attention=True`, `value_residual=True`).

---

## Transformer Block Execution Flow

```mermaid
flowchart TD
    accTitle: nanolab GPT transformer layer operator execution flow
    accDescr: Traces activations through pre-RMSNorm, QKV projections, QK-norm, half-split RoPE, value residual blending, causal SDPA, per-head sigmoid gating, output projection, residual addition, post-RMSNorm, SwiGLU MLP, and final residual addition.
    subgraph TransformerBlock["nanolab GPT Layer Execution"]
        X["Input Activations x [B, T, D]"] --> Norm1["Pre-RMSNorm (eps = 1e-6)"]
        
        subgraph AttentionMixer["Attention Mixer"]
            Norm1 --> QProj["Linear Q: [B, T, D] -> [B, T, H, d]"]
            Norm1 --> KProj["Linear K: [B, T, D] -> [B, T, H, d]"]
            Norm1 --> VProj["Linear V: [B, T, D] -> [B, T, H, d]"]
            
            QProj --> NormQ["RMS Q-Norm"]
            KProj --> NormK["RMS K-Norm"]
            
            NormQ --> RoPEQ["Half-Split RoPE (Q)"]
            NormK --> RoPEK["Half-Split RoPE (K)"]
            
            VProj --> VR["Value Residual Blend\nv = (1 - s) v + s v0, s = sigmoid(vr_lambda)\n(layer 0 publishes v0)"]
            
            RoPEQ --> SDPA["Causal Scaled Dot-Product Attn\nscale = 1/sqrt(d_head) = 1/8"]
            RoPEK --> SDPA
            VR --> SDPA
            
            Norm1 --> Gate["Linear Gate: [B, T, D] -> [B, T, H] + Bias\nGate = sigmoid(x W_g + b_g)"]
            
            SDPA --> GatedAttn["Per-Head Gated Attention\nAttn = SDPA * Gate"]
            Gate --> GatedAttn
            
            GatedAttn --> OutProj["Linear Output Projection: [B, T, D]"]
        end
        
        OutProj --> Res1["Residual Add (+)"]
        X --> Res1
        
        subgraph MLPMixer["SwiGLU MLP Mixer"]
            Res1 --> Norm2["RMSNorm (eps = 1e-6)"]
            Norm2 --> GateUp["Linear Gate & Up Projections"]
            GateUp --> Swish["SwiGLU: silu(x W_gate) * (x W_up)"]
            Swish --> Down["Linear Down Projection"]
        end
        
        Down --> Res2["Residual Add (+)"]
        Res1 --> Res2
        
        Res2 --> NextX["Next Layer Activations [B, T, D]"]
    end
```

---

## Dual Optimizer Partitioning

```mermaid
flowchart TD
    accTitle: Dual optimizer parameter partitioning between Muon and AdamW
    accDescr: Routes rank-2 and higher hidden weight matrices to the Muon NS5 optimizer with Newton-Schulz orthogonalization and routes rank-1 parameters, embeddings, norms, biases, and value residual lambdas to AdamW.
    subgraph ModelWeights["Model Parameters"]
        HiddenMat["Hidden 2D Weight Matrices (Rank >= 2)\n- Q, K, V Projections\n- Attention Out Projection\n- SwiGLU Gate, Up, Down Projections\n- Attention Gate Weight"]
        OneD["1D Parameters & Embeddings (Rank < 2)\n- Token / LM Head Embedding\n- RMSNorm Scale Weights\n- Attention Gate Biases\n- Value Residual Lambdas (vr_lambda)"]
    end

    subgraph Optimizers["Dual Optimizers"]
        Muon["Muon NS5 Optimizer\n- LR = 0.025, Momentum = 0.99, Nesterov = True\n- 5th-order Newton-Schulz iterate (nanolab: bf16; ojas: f32, or bf16 by config)\n- Zeropower orthogonalization"]
        AdamW["AdamW Optimizer\n- PyTorch single-tensor order (decay first)\n- eps = 1e-8 outside sqrt: sqrt(v)/sqrt(bc2) + eps\n- Weight decay = 0.0 on Muon hybrid"]
    end

    HiddenMat --> Muon
    OneD --> AdamW
```

> [!NOTE]
> * **Muon NS5:** nanolab runs the quintic Newton-Schulz iteration in `bf16` (`X = G.bfloat16()`). ojas runs it in `f32` by default on CPU, Metal and wgpu. With `MuonNs5Config.ns5 = Ns5Precision::Bf16` (`TrainConfig.muon_ns5`), CPU, Metal and wgpu run stock nanolab's bf16 iteration, rounding every intermediate as torch's eager bf16 ops do (wgpu since 2026-10-10, held to the same fixture at `TRACE_BF16_PARAM_NORMWISE_REL_TOL`). The CPU path is checked against one stock nanolab `Muon.step` per case (`ojas-oracle` `muon_step_bf16`) and against the stock bf16 training trace.
> * **Value residual:** nanolab blends `v` with layer 0's `v0` *before* attention: `v = (1 - s) * v + s * v0`, `s = sigmoid(vr_lambda)` (`nanolab/mixers.py`). It is not applied to the attention output.
> * **AdamW:** Follows PyTorch single-tensor order (weight decay applied before gradient update; bias correction computed; $\varepsilon = 10^{-8}$ added **outside** the square root).

---

## Op Implementation Matrix

Dtypes follow [`docs/dtype-policy.md`](dtype-policy.md). Every backend sums in `f32` by default; on Metal, `MetalBackend::with_bf16_accumulation(true)` / `set_bf16_accumulation(true)` opts into step-by-step IEEE-754 RNE `bf16` accumulation (`ojas_bf16`) across all GEMMs, convolutions, attention forward paths (attention backward refuses with `OjasError::Unsupported`), norms, reductions, pooling/interpolation sums, and gradient accumulations (`ojas-metal/tests/bf16_accumulation.rs`).

Each row below is an op family, not one trait method. `Backend` is the blanket aggregate (`ojas-core/src/backend.rs:2935-2939`) of four sub-traits: `BackendCore` (`:933`), `BackendFloat` (`:1196`), `BackendInt` (`:1670`) and `BackendModule` (`:1766`). The per-method table after this one has one row for each of their methods. The Metal column names what `MetalBackend` (`ojas-metal/src/device.rs`) runs, and `ojas_*` kernels live in `ojas-metal/kernels/{ojas_backend,encoder_bwd,gemma_ops,max_pool,per_head_gate}.metal`. wgpu kernels live in `ojas-kernels/src/wgsl/`. Read from source 2026-10-01 (updated 2026-11-02); each backend's parity suite against the CPU passed in the run recorded in `docs/status.md`.

| Operation | CPU (`ojas-cpu`) | Metal (`ojas-metal`) | wgpu (`ojas-wgpu`) | DType | Specification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Embedding** | Table lookup / scatter-add; ARM64 NEON `gather_embedding_rows_768` in `ojas-simd` | `ojas_embed_*` | WGSL | `f32` (`bf16` table on CPU/Metal), ids `u32` | $y_t = W[x_t]$ |
| **Linear** | Packed GEMM (Exact) or SIMD/Accelerate (Fast) | `Numerics::Fast`: tessl GEMM (`ExactF32` or `Bf16` lane), or `ojas_gemm_bf16_accum` under `bf16_accumulation`. `Numerics::Exact`: tessl `gemm_fixed_order_*` (one thread per output, ascending `k`); bf16 accumulation does not take this path | WGSL GEMM | `f32`, `bf16` | $y = x W^T$, no bias |
| **RMSNorm** | Exact reduction | `ojas_rms_*` | WGSL | `f32` | $y = x / \sqrt{\overline{x^2} + 10^{-6}} \odot w$ |
| **Half-split RoPE** | Split last axis | `ojas_rope` | WGSL | `f32` | Rotate halves $(-x_2, x_1)$; layout `[B, T, H, D]` |
| **RMS QK-Norm** | Head-wise RMSNorm | `ojas_rms_*` per head | WGSL | `f32` | Applied to Q and K before RoPE (nanolab order) |
| **Permute** | Byte moves | three kernels, picked by `src/permute.rs` from the shape and the input strides after it drops size-1 axes and merges neighbouring axes that are contiguous on both sides. `ojas_permute_runs`: the innermost contiguous run is a whole number of 16-float spans (four `uint4` per thread), views 16-byte aligned, outer strides whole `uint4`s: attention head swaps at head dim 16, 32 and 64, the window split and merge when `window * C` is a multiple of 16, the identity. `ojas_permute_tile`: the input-contiguous axis is not the last one and both extents are at least 8 (a 32 x 32 shared-memory tile): NCHW to NHWC and back, `[0, 2, 1]` token moves, 2-D transposes. `ojas_permute`: everything else | WGSL `layout` | `f32` | `torch.permute(x, dims).contiguous()`; rank ≤ 8. `Backend::permute` on the first two kernels is one dispatch, the finite test being made by the kernel as it reads; on `ojas_permute` it is a scan and a kernel. `permute_into` callers (the `conv_transpose2d` NHWC move and the attention pad route) scan their operands themselves and run the same planner. At the SpikeTrack shapes the head swaps and window moves run at the identity-copy floor (0.31 to 0.34 ms for 42 MB behind the bench's per-call sync, against 0.46 to 0.55 ms), `bench/results/2026-10-27-permute` |
| **Causal SDPA** | Exact softmax; blocked above 256 positions in Fast; grouped-query; sliding window | Tiled TensorOps forward (D ≤ 512, `ojas_attn_fwd_d512` on 8 simdgroups for 257 to 512) and FlashAttention-2 backward (D ≤ 256: no 512 backward kernel, it refuses naming 256), native grouped-query, sliding window | WGSL, D ≤ 256, native grouped-query, sliding window | `f32` | $\mathrm{softmax}(QK^T/\sqrt{d} + M)V$; layout `[B, Hq, T, D]` query and `[B, Hkv, T, D]` KV; $T_q = T_k$. The forward returns the output and the row log-sum-exp `[B, Hq, T]`; the backward takes both and does not recompute the softmax. Optional window `W`: query `t` sees keys `t - W < j <= t`. Grouped-query heads read their KV head in place (no repeated K/V or summed-back gradients) |
| **Per-Head Gate** | Sigmoid broadcast | `ojas_per_head_gate_*` | WGSL | `f32` | $\sigma(x W_g^T + b_g) \odot \text{attn}$ |
| **General attention** | Exact f32 reference, row kernels shared with causal SDPA (bit-equal where the layouts overlap); deterministic across thread counts; bias gradient is its own fixed-order pass | scalar `ojas_attn_gen_fwd` (forward only; one simdgroup per query row, f32, D ≤ 256) for causal, windowed and other head dims; a non-causal, unwindowed call at head dim 32, 64, 128 or 256 (`FLASH_CROSS_HEAD_DIMS`) with no key lengths and at least `FLASH_MIN_GROUPS` threadgroups (ceil(Tq/32)·B·H, 32 query rows each; 56 when it has an additive bias) on a TensorOps device runs the native decoupled TensorOps flash kernel (`ojas_attn_fwd_dD`, D the head dim) in `cross` mode ($T_q \ne T_k$ without $O(m^2)$ pad-q zero-padding: every key visible, no window, a masked ragged last 64-key block, and optional broadcastable additive score bias `[Bb, Hb, Tqb, Tk]` accumulated directly into tile registers via buffers `13..18` before online softmax; one kernel and no scratch, so its bits do not depend on the budget; earlier timings for this route, 6.06 ms vs 209.28 ms scalar at `[1, 8, 5184, 32] x [1, 8, 5200, 32]` memory cross-attention and 0.85 ms vs 11.98 ms scalar at `[1, 8, 201, 32] x [1, 8, 5184, 32]` biased DETR cross-attention, have no `bench/results` row and are unsourced; the scalar arms are recorded at `bench/results/2026-10-27-attention-spiketrack/summary.md:47` and `:64`, which have no flash-kernel arm); any other non-causal call at head dim 16 or 32 (key lengths, head dim 16, or fewer than `FLASH_MIN_GROUPS` threadgroups) runs the split-K tiled kernels `ojas_xattn_part_dD` and `ojas_xattn_combine_dD` (one thread per query row, K/V tiles in threadgroup memory, key ranges split so a short Q fills the GPU) and, when the budget cannot hold their partials, the saving form is refused with `CapacityExceeded` (nothing charged or enqueued) instead of running the scalar kernel, so the saving form's bits do not depend on the budget; the inference form `attention_forward` still falls back to the scalar kernel there, so its bits can depend on the budget (the values agree to rounding); `attention_forward` (not `_saving`) of plain self-attention (non-causal, no window, bias or key lengths, `Tq == Tk`, equal head counts) at D = 32, 64, 256 or 512 (`ENCODER_ATTN_HEAD_DIMS`) on a TensorOps device runs tessl's tiled `encoder_attn` between permutes instead (22.8 vs 606 ms at `[1, 16, 5184, 64]`; a refused scratch reservation runs the general kernel) | WGSL `general_attention.wgsl` (`gen_attn_fwd`, `gen_attn_bwd_d`, `gen_attn_bwd_dq`, `gen_attn_bwd_dkv`, `gen_attn_bwd_dbias`), D ≤ 256, causal/window/radius/GQA/cross-attention/bias/`key_lens`, gather-only backward | `f32`, `bf16` | `Backend::attention_forward`, `attention_forward_saving`, `attention_backward` with `AttentionOpts { causal, window, bias, key_lens }`. $\mathrm{softmax}(QK^T/\sqrt{d} + \text{bias})V$ on `[B, Hq, Tq, D]` query and `[B, Hkv, Tk, D]` KV; $T_q \ne T_k$ is allowed (cross-attention). `causal` aligns bottom-right (query `i` sits at position `i + Tk - Tq`) and composes with `window`. `bias` is `[Bb, Hb, Tqb, Tk]`, each leading extent either full or 1 (broadcast); its gradient is returned when asked for. `key_lens` is U32 `[B]`: keys `j >= lens[b]` are hidden (clamped to `Tk`; 0 hides all). A row that sees no key writes zeros and `lse = 0`. Autocast rounds q/k/v/bias to the compute dtype and leaves `lse` unrounded. `Tape::attention` records it (bias differentiable unless frozen; checkpoint replay is bit-exact on the CPU; Metal's `attention_backward` exists but runs on TensorOps devices only (`ojas-metal/src/backend/attn_bwd.rs:62`), and the saving form it replays picks its kernel from the shape, the device and the accumulation mode, never from the budget (a tight budget refuses it), so a recompute of that one op reproduces the saved output and `lse`; this does not claim Metal checkpoint replay is bit-exact end to end, which no test here shows) |
| **Value Residual** | Linear blend | `ojas_vres_*` | WGSL | `f32` | $(1 - s) v + s v_0$, $s = \sigma(\lambda)$, on `v` before attention |
| **SiLU, Mul** (SwiGLU) | Pointwise parallel over scoped worker threads | `ojas_silu_*`, `ojas_mul_*` | WGSL | `f32` | $\mathrm{silu}(x W_{gate}) \odot (x W_{up})$ |
| **Residual Add** | Pointwise | tessl `residual_add` | WGSL | `f32` | $x + f(x)$ |
| **Causal Conv1d + SiLU** (Qwen3.5) | Exact scalar, `ojas-cpu/src/hybrid.rs` | tessl `qwen35::conv1d_silu` / `conv1d_silu_bwd` (or `ojas_conv1d_silu_{fwd,bwd_dx,bwd_dw}` under `bf16_accumulation`), widths 2 to 8 | WGSL `conv1d_fwd`, `conv1d_dpre`, `conv1d_dx`, `conv1d_dw` (`ojas-kernels/src/wgsl/hybrid.wgsl`), any width; `dw` is one lane per tap and channel, serial over `B * T` in the CPU's order; a tolerance match to the CPU (FMA contraction, WGSL `exp`), not bit for bit | `f32` | Depthwise, zero state: $y_{b,t,c} = \mathrm{silu}(\sum_{j<K} w_{c,j}\, x_{b,t+j-K+1,c})$; `[B, T, C]`, weight `[C, K]` |
| **Gated RMSNorm** (Qwen3.5) | Exact scalar, `hybrid.rs` | tessl `qwen35::gated_rms_norm` / `gated_rms_norm_bwd` (or `ojas_gated_rms_{fwd,bwd_rows,bwd_part}` under `bf16_accumulation`; backward rows ≤ 512) | WGSL `gated_rms_fwd`, `gated_rms_bwd`, `gated_dw_term` (`hybrid.wgsl`): one workgroup a row, any row width; `dweight` on the chunked column reduction; a tolerance match to the CPU (tree sums, FMA contraction), not bit for bit | `f32` | $(w \odot x/\sqrt{\overline{x^2}+\epsilon}) \odot \mathrm{silu}(z)$ over the last axis (`Qwen3_5RMSNormGated`) |
| **Partial RoPE** (Qwen3.5) | Exact, `hybrid.rs`; `R = D` is Half-split RoPE bit for bit | `ojas_rope` with a rotary width | WGSL `rope_partial` (`hybrid.wgsl`), one lane per element, the tail copied; a tolerance match to the CPU (1e-6), not bit for bit | `f32` | Half-split rotation of the leading `R` of each head, the rest passed through; `[B, T, H, D]`, tables `[T, R]`. Text-only MRoPE tables from `ojas_core::mrope_text_tables` (the collapse) |
| **Sigmoid** (Qwen3.5) | Exact scalar, `hybrid.rs` | `ojas_sigmoid_*` | WGSL `sigmoid_fwd`, `sigmoid_bwd` (`ojas-kernels/src/wgsl/pointwise.wgsl`); a tolerance match to the CPU (WGSL `exp` is not `exp_exact`), not bit for bit | `f32` | $\sigma(x)$; backward $g\,\sigma(x)\,\sigma(-x)$ (no cancellation where $\sigma$ rounds to 1). The attention output gate $\text{attn} \odot \sigma(x W_{gate}^T)$ and the delta rule's $\beta$ |
| **GDN log decay** (Qwen3.5) | Exact scalar, `hybrid.rs` | `ojas_gdn_decay_*` (tessl's `qwen35_softplus`) | WGSL `decay_fwd`, `decay_bwd` (`pointwise.wgsl`); `log1p` by series, the row sums on the chunked column reduction (a tolerance match to the CPU's ascending sums, not bit for bit); a device that flushes subnormals returns 0 where the CPU keeps a tiny subnormal once `a + dt_bias` is below about -87 | `f32` | $g = -e^{A_{\log}} \,\mathrm{softplus}(a + b_{dt})$ per head, torch's softplus threshold 20; `a` `[..., H]`, `A_log`, `dt_bias` `[H]`. The backward sums $\partial A_{\log}$ and $\partial b_{dt}$ over rows in ascending order
| **LayerNorm** (encoder) | Exact: mean and biased variance by two-pass `f64` sums, ascending, each rounded once to `f32` (a row with a mean far from zero keeps its accuracy); torch's definition. Backward (`Backend::layer_norm_backward`, `Tape::layer_norm`): exact `f64` sums for dgamma and dbeta, exact dX adjoint | tessl `bert::layer_norm` (`eps > 0`, or `ojas_ln_fwd` under `bf16_accumulation`); backward `ojas_ln_bwd_rows`, `ojas_ln_bwd_cols_part`, `ojas_cols_fin4` | WGSL `norm.wgsl` (`layer_norm_fwd`, `layer_norm_bwd_rows`) + `reduce.wgsl` (`ln_col_partial`, `col_finish`) | `f32` | $(x - \mu)/\sqrt{\sigma^2 + \epsilon} \odot w + b$ over the last axis. Forward and backward on CPU, Metal, and wgpu |
| **Channel LayerNorm** (encoder) | Exact; per-position two-pass `f64` sums ascend over channels, bit-identical to LayerNorm of the permuted tensor. Backward (`Backend::channel_layer_norm_backward`, `Tape::channel_layer_norm`) | LayerNorm composed with two permutes; backward `ojas_cln_bwd_pos`, `ojas_cln_bwd_ch_part`, `ojas_cols_fin4` | WGSL `norm.wgsl` (`cln_fwd`, `cln_bwd_pos`, `cln_bwd_ch_part`, `cln_bwd_ch_fin`) | `f32` | SAM's `LayerNorm2d` over `[N, C, *spatial]`; `w`, `b` `[C]`. Forward and backward on CPU, Metal, and wgpu |
| **GroupNorm** (SpikeTrack pixel decoder) | Exact; each `(image, group)` row of `C / groups` channels and all positions: two-pass `f64` sums ascending, the LayerNorm arithmetic, so `groups == C` and `groups == 1` are bit-identical to LayerNorm of the matching rows; no scratch beyond the output | `ojas_gn_sum`, `ojas_gn_sq`, `ojas_gn_apply`: three passes with each row cut into up to 512/rows threadgroups, at most one per 1024 values (SAM's 8 rows of 0.66 to 2.65 million values fill the GPU; 1.0 ms at `[1, 256, 144, 144]` and 2.2 ms at 288x288 against 8.0 and 32 ms for download, CPU and upload); f32 two-pass statistics in a fixed order with the mean corrected by its residual (repeatable bit for bit, within f32 summation error of the CPU's `f64` ones, not identical; a row sum, a square or the variance that overflows f32 (a row sum past abs(x) of 3.4e38 / n, 1.3e32 at 2.65 million values a row; a square past abs(x - mean) of 1.8e19) faults where the CPU finishes); the three chunk partial arrays are charged as scratch; tessl has no group norm and `bert::layer_norm` is one threadgroup per row with a per-column affine | WGSL `norm.wgsl` (`gn_stats`, `gn_fwd`, `gn_bwd_c_stats`, `gn_bwd_dx`, `gn_bwd_dwb`) | `f32` | torch's `nn.GroupNorm` over `[N, C, H, W]`; `w`, `b` `[C]`; `groups >= 1` divides `C`; `eps` finite and above 0. Autocast keeps it `f32`, as LayerNorm. Forward and backward on CPU and wgpu; Metal backward is the trait default |
| **GELU, erf** (encoder) | `gelu_erf_exact`: `f64` erf series, one rounding, bit-identical on every platform. Backward on CPU (`Backend::gelu_erf_backward`, `ojas-cpu/src/backend.rs:647`; `Tape::gelu_erf`): `gelu_erf_backward_exact` evaluating exact erf and Gaussian derivative | tessl `bert::bias_gelu_erf` (zero bias); backward `MetalBackend::gelu_erf_backward` (`ojas-metal/src/backend.rs:3171`), which dispatches `Cmd::GeluErfBwd` (`ojas-metal/src/backend/enc_bwd_host.rs:139-147`) | WGSL `pointwise.wgsl` (`gelu_erf_fwd`, `gelu_erf_bwd`, `gelu_tanh_fwd`, `gelu_tanh_bwd`) | `f32` | $0.5\,x\,(1 + \mathrm{erf}(x/\sqrt{2}))$, plus tanh form. Forward and backward on CPU, Metal, and wgpu |
| **ReLU** (DETR, memory attention) | Pointwise: `x < 0 ? 0 : x`, no arithmetic, so the bits are those of the input or `+0`; same bits on every platform | `ojas_relu_fwd` (bit-identical to the CPU) | WGSL `pointwise.wgsl` (`relu_fwd`, `relu_bwd`) | `f32` | `max(x, 0)`, torch's `relu`. Backward: `relu_backward` on CPU, Metal, and wgpu. In a bf16 autocast region a bf16-tagged input keeps its tag, as SiLU does |
| **Tanh, sum and mean over one axis, `dW`-only linear backward** (vision MLP and ViT remainder, card ft-4f11ce5a) | `tanh`: `f64` value from `exp_neg` (series below 0.1), rounded once, same bits on every platform; its backward is `dy * (1 - y^2)` from the output. Reductions: one `f64` sum an output, ascending in the axis, rounded once (mean divides in `f64` first). Reduction backwards: a copy, mean divided once. `linear_backward_weight`: the weight product of `linear_backward` alone | `ojas_tanh_fwd`, `ojas_tanh_bwd`, `ojas_reduce_axis` (one threadgroup an output, tree reduction in `f32`), `ojas_reduce_axis_bwd` (`kernels/ojas_vision.metal`); `linear_backward_weight` is two scans around one `gemm_tn`. The sums are `f32` on Metal (within 1e-4 of the CPU; an `f32` overflow that the CPU's `f64` mean survives is a fault), and the `bf16_accumulation` flag does not apply to them | WGSL `pointwise.wgsl` (`tanh_fwd`, `tanh_bwd`) and `reduce.wgsl` (`reduce_axis_partial`, `reduce_axis_finish`, `reduce_axis_bwd`); `linear_backward_weight` dispatches a single `Mm::Tn` GEMM directly | `f32` | Frozen input of a linear: the Tape runs `linear_backward_weight` and forms no `dX` |
| **Concat, Slice** (SpikeTrack memory assembly) | Copies, no arithmetic: each output value is written once and its bits are the input's; the output is the only charge; a NaN or infinity is refused as for `permute` | `ojas_concat_part` (one dispatch per input into its offset) and `ojas_slice` (the whole input scanned first, as the CPU refuses a non-finite value wherever it sits); bit-identical to the CPU, a non-finite element is a deferred fault | WGSL `layout.wgsl` (`concat_part`, `slice_fwd`, `slice_bwd`) | `f32` | `Backend::concat(&[&Tensor], axis)` is `torch.cat`: one rank, equal off `axis`, at least one input. `Backend::slice(input, axis, start, len)` is `narrow(axis, start, len).contiguous()`: `len >= 1`, `start + len` within the axis. Autocast adds no rounding: concat is bf16-tagged only when every input is, slice keeps its input's tag. `Backend::slice_backward` runs on CPU, Metal, and wgpu. `concat` has no backward method |
| **Fill** (device constants) | `f32` and `u32`: one write per element into a reserved, unzeroed allocation. `bf16`: a zeroed allocation, then filled (no host-element scratch type). Nothing is read; the output is the only charge | `ojas_fill_words` into a fresh buffer (one dispatch, no scan, nothing uploaded); bit-identical to the CPU in all three dtypes; a filled `u32` tensor can feed an embedding or a cross-entropy as ids (it carries the bound `value + 1`) | WGSL `layout.wgsl` (`fill_words`); supports `f32`, `bf16`, `u32` with `bounded(value + 1)` for `u32` | `f32`, `bf16`, `u32` | `Backend::fill(shape, dtype, value)` is `torch.full`: no host buffer is uploaded. `F32` stores the value's bits, `Bf16` only a value a bf16 holds exactly and `U32` only an integer in `0..2^32` (anything else is out of range, never rounded); a NaN or infinity is refused as everywhere. Autocast adds no rounding. Forward only |
| **Linear with bias** (encoder) | `linear_forward` then one `f32` add. Backward (`Backend::linear_bias_backward`, `Tape::linear_bias`): evaluates $dX, dW, db$ simultaneously; frozen weight (`!needs_grad`) bypasses $dW$ GEMM | exact-f32 GEMM then `ojas_bias_rows` (the bias added in place, bit for bit `linear_forward` + broadcast add) for a `[out]` bias, else `linear_forward` then broadcast add; backward GEMM + `ojas_bcast_grad_{part,fin}` | WGSL GEMM + `pointwise.wgsl` (`bias_add_rows`), backward GEMM + `reduce.wgsl` (`col_partial`, `col_finish`) | `f32`, `bf16` | $x W^T + b$, `b` `[out]`. Forward and backward on CPU, Metal, and wgpu |
| **Broadcast Add, Mul** (encoder) | One IEEE op per element; numpy broadcasting, rank ≤ 8. Backward (`Backend::broadcast_add_backward`, `broadcast_mul_backward`, `Tape::broadcast_add`, `broadcast_mul`): sums out broadcast axes | `ojas_bcast_binary`; backward `ojas_bcast_grad_{part,fin}` | WGSL `pointwise.wgsl` (`bcast_binary`) + `reduce.wgsl` (`bcast_reduce_partial`, `reduce_axis_finish`) | `f32` | Forward and backward on CPU, Metal, and wgpu |
| **Scale** (encoder) | One `f32` multiply per element. `Tape::scale` | `ojas_scale_fwd` | WGSL `pointwise.wgsl` (`scale`) | `f32` | `x * s`, finite `s` |
| **Softmax** (encoder) | Max-subtracted; `exp_exact` under Exact; ascending `f32` sum. Backward (`Backend::softmax_backward`, `Tape::softmax`): exact softmax adjoint along last axis | `ojas_softmax_rows` (one thread per row); backward `ojas_softmax_bwd_rows` | WGSL `norm.wgsl` (`softmax_fwd`, `softmax_bwd`) | `f32` | Last axis only; permute for another. Forward and backward on CPU, Metal, and wgpu |
| **Conv2d** (SAM) | Exact `ojas-cpu/src/spatial.rs`: im2col + one GEMM per image and group (a 1x1 stride-1 convolution reads the image in place); a group with one input channel (depthwise) is a direct loop. Bias added last | `ojas_im2col`, tessl exact-f32 NT GEMM (or `ojas_gemm_bf16_accum` under `bf16_accumulation`), `ojas_conv_nchw` (bias last) at any stride and padding; 1x1 stride-1 unpadded conv skips im2col for direct NN GEMM per image (>2x speedup); selects bf16 GEMM lane on bf16-exact operands (`Link::lane`); depthwise (`groups == in == out`) on the direct kernel `ojas_dwconv`, bit-identical to the CPU; backward on `ojas_col2im`, `ojas_dwconv_bwd_{x,w}`, `ojas_chan_sum`, and GEMM; dilation above 1 and other grouped convolutions are `Unsupported` naming the configuration | WGSL `spatial.wgsl` (`im2col`, `col2im`, `dwconv2d_fwd`, `dwconv2d_bwd_dx`, `dwconv2d_bwd_dw`, `conv_bias_add`, `chan_sum_partial`, `chan_sum_finish`) + WGSL GEMM; dilation != `[1, 1]` and non-depthwise `groups != 1` return `Unsupported` naming the configuration | `f32`, `bf16` | `[N, C, H, W]` input, PyTorch weight `[O, C/groups, kh, kw]`, optional bias `[O]`; stride, zero padding, dilation, groups. Patch embedding, 1x1, strided 3x3 and 7x7 depthwise are parameter choices. Backward on CPU, Metal, and wgpu (`Backend::conv2d_backward`, `Tape::conv2d`): gathers only, no scatter or atomics |
| **ConvTranspose2d** (SAM) | GEMM `weight^T . x`, then a gather in ascending `(kh, kw)` order | `ojas_permute` to NHWC, tessl exact-f32 NN GEMM (or `ojas_gemm_bf16_accum`), `ojas_convt_nchw` (bias last), and backward on GEMM + `ojas_im2col` + `ojas_chan_sum`, for kernel == stride without padding or output padding; anything else is `Unsupported` | WGSL `spatial.wgsl` (`conv_t2d_fwd`, `conv_t2d_bwd_dx`, `conv_t2d_bwd_dw`, `chan_sum_partial`, `chan_sum_finish`); supports general stride, padding, and output_padding | `f32` | Weight `[C, O, kh, kw]`, one group; stride, padding, output padding. Backward on CPU, Metal, and wgpu |
| **MaxPool2d** (SAM) | Direct loop | `ojas_max_pool2d_fwd` and `ojas_max_pool2d_bwd` (window inverse gather, zero atomics, row-major tie-break) | WGSL `spatial.wgsl` (`max_pool2d_fwd`, `max_pool2d_bwd`, `avg_pool2d_fwd`, `avg_pool2d_bwd`), gather-only backward | `f32` | `[N, C, H, W]`, kernel and stride, no padding. Values only, no indices. Forward and backward on CPU, Metal, and wgpu |
| **Bilinear interpolate** (SAM) | Torch's source-index rule in f32 | `ojas_bilinear`: one thread per output element, taps formed in the kernel from the host's f32 axis scales (bit-identical to the CPU; no axis tables, so only the output is charged) | WGSL `spatial.wgsl` (`bilinear_fwd`, `bilinear_bwd`), gather-only backward | `f32` | `[N, C, H, W]` to `out_size`, `align_corners` either way, no antialiasing. Forward and backward on CPU, Metal, and wgpu |
| **Interleaved RoPE** (SAM2, SAM3) | Exact scalar | `ojas_rope` mode 2 (bit-identical to the CPU) | WGSL `spatial.wgsl` (`rope_interleaved`) | `f32` | Rotates adjacent pairs `(x[2i], x[2i+1])`, no norm; `[B, T, H, D]`, tables `[T, D/2]`. `axial_rope_2d_tables` builds the 2D axial tables (first `D/4` pairs by column, last `D/4` by row). Forward and backward on CPU, Metal, and wgpu |
| **Window split / merge, pixel shuffle** (SAM) | Reshape views and one `permute` (`ojas_core::{window_partition, window_merge, pixel_shuffle, pixel_unshuffle}`), on any backend that implements `permute`. A height or width the window does not divide adds `fill` and `concat` (zero padding, one of each per padded axis) to the split and `slice` (one per cropped axis) to the merge, so that case needs those three ops too (CPU and Metal have them; other backends refuse it as `Unsupported` naming the window op); when the window divides, none of them is called | Window split and merge: `ojas_permute_runs` (rows of one window line, `window * C` floats, after the planner merges the window axes) when that is a multiple of 16 floats (`24 * 1024` at SAM's sizes, and `24 * 2`), else `ojas_permute`. Pixel shuffle and unshuffle: `ojas_permute` (their last axis is not contiguous in the input and the tile extent `r` is below 8, so the planner does not take either new kernel) | WGSL `layout` | `f32` | `[B, H, W, C]` to `[B * nW, w, w, C]`, and `[N, C*r*r, H, W]` to `[N, C, H*r, W*r]`. `H` and `W` that are not multiples of the window are zero-padded at the bottom and right (SAM's `window_partition`) and cropped back by the merge (`window_unpartition`), which costs the permute plus one concat per padded axis on the split and one slice per cropped axis on the merge |
| **Cross-Entropy** | Mean over valid targets; Fast tier uses vectorized exponentials (`fast_exp_vec`) | `ojas_ce_rows`, `ojas_ce_mean` | WGSL | `f32` | Mean NLL; `ignore_index`; all-ignored is `NonFinite`. Full `rows × vocab` logits and gradient are materialized. A row keeps `max + ln(sum) - z_t` and `(softmax - onehot) / valid`, bit for bit, unless its target logit is the row maximum and the `f32` sum of `exp(z - max)` is exactly 1.0 (Softmax Collapse: `p_t - 1` is then exactly 0, which past a margin of about 16.6 leaves the target gradient 0 while the other classes stay positive). That row, when it has another class, takes the target-excluded form: with `S` the sum of `exp(z_j - z_t)` over the other classes, loss `log1p(S)`, target gradient `-S / (1 + S) / valid` and each other class `exp(z_j - z_t) / (1 + S) / valid`, so the row sums to 0. The CPU Exact tier reaches no libm on that form. Applies to the CPU (both tiers), Metal `ojas_ce_fused` and WGSL `ce_fwd` / `ce_bwd` |
| **Linear Cross-Entropy** | Tiled online softmax, stream loss/grad | Tiled stream | WGSL `loss.wgsl` | `f32` | Fused linear projection + CE loss; tiles rows/vocab without materializing full logits (`LinearCeChunk`). Every row has the Cross-Entropy row's collapsed-row form on the CPU `fused_ce`, Metal `ojas_lce_*` and WGSL `lce_*`: the per-row statistics carry the target-excluded sum `S` beside (max, sum, target logit), accumulated across vocabulary tiles with the same rescaling as the sum |
| **Grad Clip** | Global norm, f64 sum of squares | tessl `sq_norm` (`qwen35_sq_sum_pieces` + `qwen35_sum_exact_f32`: two dispatches for any number of gradients, one read per value), then `ojas_scale_multi`: 24 gradients per dispatch | WGSL `clip.wgsl` (`norm_partial`, `norm_finish`, `scale_multi`): up to 16 gradients per dispatch, as the device's binding limit allows | `f32` | Scale by $\min(1, m / (\lVert g \rVert + 10^{-6}))$. Metal norm: each 4096-value piece's squares after an exact power-of-two prescale by its max, added exactly in integers and rounded once to f64 (deterministic, finite for finite gradients). wgpu norm: each 4096-value chunk's max and its sum of $(g/\max)^2$, rescaled to the global max |
| **Accumulate Grad** | In-place add (finite check) | In-place / buffer | WGSL `accumulate` | `f32` | Accumulate step gradients into parameter gradient buffers |
| **KV Cache Write** | Slice copy at timestep | Slice copy | WGSL `kv_cache` | `f32` | Write key/value token slices into time-major decode KV cache |
| **AdamW** | Single-tensor torch order | `ojas_adamw_check` then `ojas_adamw_apply` (no copies) | WGSL `adam_check` then `adam_apply` (no copies) | `f32` | Decay first; f64 bias correction; $\varepsilon$ outside sqrt. A non-finite step writes nothing |
| **Muon NS5** | 5-step Newton-Schulz | Newton-Schulz on tessl GEMM | WGSL GEMM | `f32`, or `bf16` on CPU, Metal and wgpu (nanolab: bf16) | $aX + b(XX^T)X + c(XX^T)^2X$ |
| **Affine dequant (MLX q8/q4)** | host `expand` (f32 fma, FTZ) | tessl `dequant_affine_{q8,q4}_bf16`, fault word → `NonFinite` | WGSL `dequant_affine_bf16`, fault word → `NonFinite` | codes `u32`, scales/biases `bf16` → `bf16` | $w=\mathrm{bf16}(\mathrm{fma}(s,q,b))$, group 64 |
| **Fused quantized linear (MLX q8/q4)** | blocked 64-element K-group register/stack dequant (`ojas-cpu/src/linear_q.rs`); no `[out, in]` bf16 allocation | `ojas_linear_q_{fwd,bwd}_{exact,gemv,tiled}` (`ojas-metal/kernels/linear_q.metal`); no `[out, in]` bf16 allocation | trait default via `dequant_affine_bf16` + `linear_*` | `f32`/`bf16` activation, `u32` codes, `bf16` scales/biases → `f32` | $y = x W^T$, $dx = gy W$ with on-the-fly group-64 affine dequant |

> [!NOTE]
> **wgpu for the SAM and encoder ops.** All 52 ops of `ojas_core::SAM_AUTOCAST_POLICY` (`ojas-core/src/autocast.rs:169`) are implemented on `WgpuBackend` in WGSL with gather-only deterministic backwards and deferred 128-bit non-finite fault reporting; `ojas-wgpu/tests/sam_ops_refused.rs` verifies CPU parity for the entire policy (`assert_eq!(got, want)` against `SAM_AUTOCAST_POLICY`), and `ojas-wgpu/tests/sam_parity.rs` exercises edge cases, 128-bit faults, budgets, determinism, and end-to-end MLP/CNN/Transformer training. `dequant_affine_bf16` is implemented in WGSL (MLX-exact Q4/Q8 group-64 dequantisation, verified against the MLX goldens in `ojas-wgpu/tests/dequant_affine.rs`), while `rms_qkv_norm_forward` remains a trait default (`OjasError::Unsupported`).

> [!WARNING]
> **Zero-copy UMA tensor sharing is not in any production path (checked 2026-11-01 at `dac0b5b`).**
> Where this repository's notes describe tensors shared with the GPU without a copy, the op table
> above still describes what runs. The pieces exist: `Payload::Mapped(Arc<dyn MappedBuffer>)`
> (`ojas-core/src/tensor.rs:204`), the `MappedBuffer`/`HostLease`/`Timeline` HAL traits
> (`ojas-core/src/hal.rs`), and the constructors `Tensor::from_mapped` / `from_mapped_reserved`
> (`tensor.rs:1055`, `:1067`). What is missing is a caller. Three signals, all pointing the same way:
> every call of either constructor outside tests is **absent** — the only callers are
> `ojas-core/src/tensor.rs`'s own unit tests (`:3461`, `:3490`, `:3534`),
> `ojas-metal/tests/adversarial_tier5_metal.rs` (`:298`, `:363`, `:369`, `:652`, `:779`), the other test files under `ojas-core/tests/zero_copy_uma.rs`, `ojas-metal/tests/{adversarial_m3_zero_copy,mapped_upload_window,to_host_raw_read_adv}.rs` and `ojas-cluster/tests/{cpu_and_lloyd,metal_and_session}.rs` (`rg -uu from_mapped` at 2026-11-16, ignoring `target*`, `backups` and `tmp`; every hit outside `ojas-core/src` is under `tests/`) and, in
> the sibling repository, tessl's own `tests/shared_runtime.rs` (`:171`, `:204`, on `origin/main`);
> the only non-test `MappedBuffer` implementer anywhere is tessl's `SharedBuf`
> (`tessl/src/shared_buf.rs:658` on tessl `origin/main`, `a00521f`), and nothing in production
> constructs one into a `Tensor` (the other implementers — `FakeMapped`, `Plain`, `Buf` — are test
> types); and `ojas-metal/src` contains **no** `from_mapped` call at all (`rg -uu from_mapped
> ojas-metal/src/` returns nothing), while every device tensor `MetalBackend` hands back is built by
> `Tensor::from_device_reserved` (`ojas-metal/src/backend.rs` `:945`, `:2174`, `:2246`,
> `:2300-2301`, `:3267`, `:3432`), whose readback copies through the device thread. `MetalBackend`
> does also call `Tensor::from_f32` outside its test module (`:2582`, `:2590`, `:2595`, `:4017`),
> but each of those builds a **host** staging tensor (`host_ones`, `host`) that is immediately
> passed to `self.upload(…)` — and `upload` itself ends in `from_device_reserved`
> (`backend.rs:2125-2177`, the call at `:2174`), so it is not a sharing path either. So SpikeTrack `PROJECT.md` feature 9 ("Zero-Copy UMA Buffer Sharing —
> `Payload::Mapped` on `Tensor`; timeline-fenced zero-copy `to_host` and `upload`") is **not
> landed**: it is reachable from a test, not from the framework. Treat any "zero-copy UMA" or
> "`Payload::Mapped` integrated" wording elsewhere in `docs/` as describing the HAL surface, not a
> path a model takes.
>
> **Update (2026-11-02, when this note was merged into `main`):** one half of this has moved.
> `Worker::upload` (`ojas-metal/src/device.rs:2458-2477`) now adopts a tensor whose payload is a
> tessl `SharedBuf` without copying (`SharedBuf::to_gpu_buffer`, then `adopt`, at `:2325`), and
> refuses any other mapped buffer. `ojas-metal/tests/adversarial_m3_zero_copy.rs` exercises that
> path (it asserts `mem_after == mem_before`); `ojas-core/tests/zero_copy_uma.rs` covers the
> `Payload::Mapped` surface with a mock buffer and does not reach `Worker::upload`. The other half has not
> moved: outside tests, nothing constructs a mapped `Tensor` (`from_mapped` / `from_mapped_reserved`
> still have no non-test caller), so a model run never takes this path, and feature 9 is still
> not landed for the framework.

> [!WARNING]
> `WgpuBackend` attention refuses $d_{\text{head}} >$ <!--cap:attention.wgpu_max_head_dim-->256<!--/cap--> (`ATTENTION_MAX_HEAD_DIM` in `ojas-kernels/src/geometry.rs`), and `MetalBackend` refuses $d_{\text{head}} >$ <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> in `causal_sdpa_forward` (`METAL_MAX_HEAD_DIM`, kernel `ojas_attn_fwd_d512`) and $d_{\text{head}} >$ <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> in the other attention kernels ojas builds (`METAL_MAX_GENERAL_HEAD_DIM`: the backward, the general forward kernels, cached attention), all with `OjasError::UnsupportedHeadDim`; a non-causal `attention_forward` routed to tessl's `encoder_attn` runs 512 on that kernel's own limit. Nothing is truncated. <!--cap:attention.gqa_training-->Training and eval both support grouped-query attention (n_head a multiple of n_kv_head); nanolab's default is multi-head.<!--/cap-->

## Per-method status

One row for each of the <!--cap:backend.total-->218<!--/cap--> `Backend` methods, in trait order (the order of the `fn` declarations in `BackendCore` `ojas-core/src/backend.rs:933`, `BackendFloat` `:1196`, `BackendInt` `:1670` and `BackendModule` `:1766`; `dequant_affine_bf16` is the last method of `BackendModule`, `:2885`). Method totals and per-backend override counts in this section are generated from `docs/data/capabilities.json` (`cargo run -p xtask -- doc-parity`): <!--cap:backend.total-->218<!--/cap--> total `Backend` methods; CPU overrides <!--cap:backend.cpu.implemented-->199<!--/cap-->, Metal overrides <!--cap:backend.metal.implemented-->0<!--/cap--> (refusing trait default: <!--cap:backend.metal.refusing_code_list-->none<!--/cap-->; trait defaults: <!--cap:backend.metal.defaults_code_list-->none<!--/cap-->), and wgpu overrides <!--cap:backend.wgpu.implemented-->176<!--/cap--> (each backend's remaining methods are trait defaults). The cell contents of the 107 rows that predate the 2026-11-23 land were read at c172510 and re-traced at b7ecc97; the 11 vision/encoder rows added in the 2026-11-23 land (`linear_backward_weight`, `avg_pool2d_forward`, `avg_pool2d_backward`, `batch_norm_forward`, `batch_norm_backward`, `tanh_forward`, `tanh_backward`, `reduce_sum`, `reduce_sum_backward`, `reduce_mean`, `reduce_mean_backward`) and the 2 `BackendCore` rows added on 2026-11-30 (`lend_host` and `upload_from`) follow the same definitions. Cells:

- **Implemented**: the backend overrides the method and the override computes. It does not mean every input is accepted. Method used: every `Unsupported` and `UnsupportedHeadDim` return was searched (`rg -n "Unsupported"` over all of `ojas-{cpu,metal,wgpu}/src`, `ojas-kernels/src` and `ojas-core/src`, re-run with `-uu`) and traced to the trait methods that reach it, including the shared helpers in `ojas-core/src/backend.rs` that a backend calls (`refuse_unsupported_metal_gdn`, `refuse_unsupported_metal_head_dim`, `refuse_bf16_table`; `refuse_bf16_operands` has no caller); data-dependent refusals found that way are marked Partial. The CPU column has none: `ojas-cpu/src/backend.rs` has no `Unsupported`, and the only others under `ojas-cpu/src` are in `gemm.rs` (a SIMD fallback and test code). Kernel bodies were not read line by line, and an error that is not `Unsupported` (a `Dtype`, `Shape`, `OutOfRange` or device error) does not make a cell Partial.
- **Partial**: the override computes for some inputs and returns `Unsupported` (or `UnsupportedHeadDim`) for others; the cell names the refusal and cites its line.
- **Default: refuses**: the trait default returns `Unsupported` under the method's own name (for example `sigmoid_forward`, `ojas-core/src/backend.rs:1222-1225`).
- **Default: via `<op>`**: the trait default composes other methods (for example `linear_backward_input` from `linear_backward`, `ojas-core/src/backend.rs:1805-1813`).
- **Default (host)**: the trait default does host work: `upload` and `download` copy, `argmax_rows` and `topk_rows` scan on the host after a readback and `sync`. For `cast_bf16`, `to_bf16` and `to_f32` the default converts a host tensor and refuses a device tensor.
- **Default: constant**: `numerics` is `Exact`, `bf16_operands` is `false`, `optimizer_scratch_bytes` is `Ok(None)`, `sync` is `Ok(())`.
- **CUDA**: not in this repository; the private CUDA extension keeps its own coverage record.

Three limits are not repeated per row, so a row that hits only these is still Implemented. Attention refuses a head dimension past its kernels' limit with `UnsupportedHeadDim`. On wgpu the limit is <!--cap:attention.wgpu_max_head_dim-->256<!--/cap--> (`ATTENTION_MAX_HEAD_DIM`): `causal_sdpa_forward`/`_backward` through `sdpa_plan` (`ojas-wgpu/src/backend.rs:1628`) and `cached_attention_forward` at `:3798`. On Metal the causal forward's limit is <!--cap:attention.metal_causal_max_head_dim-->512<!--/cap--> (`METAL_MAX_HEAD_DIM`: `causal_sdpa_forward` through `sdpa_launch`, `ojas-metal/src/backend.rs:2263`) and every other attention kernel's is <!--cap:attention.metal_general_max_head_dim-->256<!--/cap--> (`METAL_MAX_GENERAL_HEAD_DIM`): `causal_sdpa_backward` and `causal_sdpa_backward_recompute` through `sdpa_launch` (`:2263`), `attention_forward_saving` and `attention_backward` through `attn_launch` (`:2299`), and `cached_attention_forward` at `:4820`. The one exception is Metal `attention_forward`: a call that routes to tessl's `encoder_attn` (the conditions are `routes_to_encoder_attn_within`, `ojas-metal/src/backend.rs:2212-2244`, taken at `:3943` when bf16 accumulation is off; head dims `ENCODER_ATTN_HEAD_DIMS` = 32, 64, 256, 512, `:2161`) passes no ojas head-dim cap on that path (`encoder_attn_forward`, `:1433`), so head dim 512 runs there; a 512 call that does not route is `UnsupportedHeadDim`, and one whose route scratch the budget refuses is `CapacityExceeded` rather than a fallback (`:1480-1485`). Whether tessl's kernel accepts 512 was not read here. Metal also refuses a tensor past its kernels' 32-bit (or tessl's `i32`) indexing as `Unsupported` (for example `ojas-metal/src/backend.rs:1107`, `:1906`, `:2014`, `:4931`, `ojas-metal/src/link.rs:2101` for `linear_cross_entropy_mean`, and `seq_mean_forward`/`_backward` at `ojas-metal/src/backend/gemma_host.rs:79`, `:115`). wgpu refuses a kernel that needs more storage bindings than the device allows (`ojas-wgpu/src/context.rs:1613`), and its multi-tensor norm refuses a device with no binding to spare for one gradient (`clip_slots`, `ojas-kernels/src/source.rs:60`, reached by `clip_grad_norm`, `scale_grad` and `muon_ns5_step`, `ojas-wgpu/src/backend.rs:2279`, `:2341`, `:3515`). Not listed either, because they are not `Unsupported`: wgpu refuses a `Bf16` embedding table or fused cross-entropy weight with `Dtype` (`refuse_bf16_table`, `ojas-wgpu/src/backend.rs:2476`, `:2506`, `:3642`), and Metal refuses a mapped buffer that is not a tessl `SharedBuf` with `OjasError::Backend` (`ojas-metal/src/device.rs:2474-2476`).

| Trait method | Sub-trait | CPU | Metal | wgpu |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `BackendCore` | Implemented | Implemented | Implemented |
| `budget` | `BackendCore` | Implemented | Implemented | Implemented |
| `numerics` | `BackendCore` | Implemented | Implemented | Implemented |
| `upload` | `BackendCore` | Default (host) | Partial: a mapped view that is not a whole buffer is `Unsupported` (`ojas-metal/src/backend.rs:2794`) | Implemented |
| `download` | `BackendCore` | Default (host) | Implemented | Implemented |
| `lend_host` | `BackendCore` | Implemented: host tensors lent in place; any device or mapped tensor downloads the whole call (`ojas_core::lend_host_in_place`) | Implemented: in place on the device thread for contiguous windows of its own buffers, else the whole call by download (`ojas_core::lend_by_download`) | Default: via `download` |
| `upload_from` | `BackendCore` | Implemented: the source writes the new host tensor (`SourceRoute::Direct`) | Implemented: the source writes a new buffer's mapping on the device thread (`SourceRoute::Direct`) | Default: via `upload` (`SourceRoute::Staged`) |
| `optimizer_scratch_bytes` | `BackendCore` | Implemented | Implemented | Implemented |
| `sync` | `BackendCore` | Default: constant | Implemented | Implemented |
| `cast_bf16` | `BackendCore` | Default (host tensors; refuses a device tensor) | Implemented | Implemented |
| `bf16_operands` | `BackendCore` | Implemented | Implemented | Implemented |
| `to_bf16` | `BackendCore` | Default (host tensors; refuses a device tensor) | Implemented | Implemented |
| `to_f32` | `BackendCore` | Default (host tensors; refuses a device tensor) | Implemented | Implemented |
| `cast_f16` | `BackendCore` | Default (host tensors; refuses a device tensor) | Default (host tensors; refuses a device tensor) | Default (host tensors; refuses a device tensor) |
| `to_f16` | `BackendCore` | Default (host tensors; refuses a device tensor) | Default (host tensors; refuses a device tensor) | Default (host tensors; refuses a device tensor) |
| `cast_fp8_e4m3` | `BackendCore` | Implemented | Default: refuses | Default: refuses |
| `cast_fp8_e5m2` | `BackendCore` | Implemented | Default: refuses | Default: refuses |
| `to_fp8_e4m3` | `BackendCore` | Implemented | Default: refuses | Default: refuses |
| `to_fp8_e5m2` | `BackendCore` | Implemented | Default: refuses | Default: refuses |
| `to_fp8_e4m3_scaled` | `BackendCore` | Implemented | Default: refuses | Default: refuses |
| `autocast_region` | `BackendCore` | Default: `Off` is a no-op, `Bf16` is `Unsupported` unless the backend is `Autocast` | Default: `Off` is a no-op, `Bf16` is `Unsupported` unless the backend is `Autocast` | Default: `Off` is a no-op, `Bf16` is `Unsupported` unless the backend is `Autocast` |
| `step_fp8_scaling` | `BackendCore` | Default: a no-op (`Ok(())`); `Autocast` advances its delayed FP8 per-tensor scale table and forwards to the inner backend | Default: a no-op (`Ok(())`); `Autocast` advances its delayed FP8 per-tensor scale table and forwards to the inner backend | Default: a no-op (`Ok(())`); `Autocast` advances its delayed FP8 per-tensor scale table and forwards to the inner backend |
| `permute` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sigmoid_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sigmoid_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `silu_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `silu_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `mul_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `mul_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `residual_add_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `residual_add_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `gelu_erf_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `gelu_erf_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `gelu_tanh_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `gelu_tanh_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `relu_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `relu_backward` | `BackendFloat` | Implemented | Implemented (`ojas_relu_bwd`, bit-identical to the CPU) | Implemented |
| `tanh_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `tanh_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `reduce_sum` | `BackendFloat` | Implemented | Implemented | Implemented |
| `reduce_sum_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `reduce_mean` | `BackendFloat` | Implemented | Implemented | Implemented |
| `reduce_mean_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `concat` | `BackendFloat` | Implemented | Implemented | Implemented |
| `slice` | `BackendFloat` | Implemented | Implemented | Implemented |
| `slice_backward` | `BackendFloat` | Implemented | Implemented (`ojas_slice_bwd`, a gather, bit-identical to the CPU) | Implemented |
| `fill` | `BackendFloat` | Implemented | Implemented | Implemented |
| `broadcast_add_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `broadcast_add_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `broadcast_mul_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `broadcast_mul_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `scale_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `softmax_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `softmax_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `seq_mean_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `seq_mean_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `l2_normalize_forward` | `BackendFloat` | Implemented | Partial: only `eps == 1e-12` (`ojas-metal/src/backend/gemma_host.rs:130`) | Implemented |
| `l2_normalize_backward` | `BackendFloat` | Implemented | Partial: only `eps == 1e-12` (`ojas-metal/src/backend/gemma_host.rs:160`) | Implemented |
| `clip_grad_norm` | `BackendFloat` | Implemented | Implemented | Implemented |
| `accumulate_grad` | `BackendFloat` | Implemented | Implemented | Implemented |
| `linear_accumulate` | `BackendFloat` | Default: via `linear_forward` and `residual_add_forward` | Default: via `linear_forward` and `residual_add_forward` | Default: via `linear_forward` and `residual_add_forward` |
| `scale_grad` | `BackendFloat` | Implemented | Implemented | Implemented |
| `argmax_rows` | `BackendInt` | Default (host) | Implemented | Implemented |
| `topk_rows` | `BackendInt` | Default (host) | Partial: `k` past `METAL_TOPK_MAX_K` is `Unsupported` (`ojas-metal/src/backend.rs:3429`) | Partial: `k` past `WGPU_TOPK_MAX_K` is `Unsupported` (`ojas-wgpu/src/backend.rs:2291`) |
| `embedding_forward` | `BackendModule` | Implemented | Implemented | Partial: a U32 tensor with neither an upload's host copy nor a device bound is `Unsupported`; ids from `argmax_rows`/`topk_rows` carry a bound and are only range-checked against it (`check_ids_in`, `ojas-wgpu/src/backend.rs:758-772`, refusal `:744`) |
| `embedding_backward` | `BackendModule` | Implemented | Partial: ids produced on the device are `Unsupported` (`host_ids`, `ojas-metal/src/backend.rs:1123-1138`, called at `:3518`) | Partial: a U32 tensor not created by `WgpuBackend::upload` (device-bounded ids included) is `Unsupported` (`ojas-wgpu/src/backend.rs:744`, via `:2479`) |
| `linear_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `linear_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `linear_backward_input` | `BackendModule` | Implemented | Implemented | Implemented |
| `linear_backward_weight` | `BackendModule` | Implemented | Implemented | Implemented |
| `rms_norm_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rms_norm_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rope_half_split_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rope_half_split_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rms_qk_norm_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rms_qk_norm_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rms_qkv_norm_forward` | `BackendModule` | Implemented | Implemented | Default: refuses |
| `causal_sdpa_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `causal_sdpa_backward` | `BackendModule` | Implemented | Implemented (head dim ≤ 256: a 257 to 512 `causal_sdpa_forward` records on the `Tape` but its backward refuses with `UnsupportedHeadDim`, so training at those widths fails at the first backward) | Implemented |
| `causal_sdpa_backward_recompute` | `BackendModule` | Default: via `causal_sdpa_backward` and `causal_sdpa_forward` | Implemented: an override that checks, before any forward is dispatched, the gradient shape, the forward's validation, the bf16-accumulation refusal (`causal_sdpa_backward`) and the backward's head-dim limit (256), so no 512 forward is dispatched to be refused | Default: via `causal_sdpa_backward` and `causal_sdpa_forward` |
| `attention_forward` | `BackendModule` | Implemented | Implemented | Implemented (including native `cu_seqlens` packed causal/windowed attention) |
| `attention_forward_saving` | `BackendModule` | Implemented | Implemented | Implemented (including native `cu_seqlens` packed causal/windowed attention) |
| `attention_backward` | `BackendModule` | Implemented | Partial: `Unsupported` on a device without TensorOps (`ojas-metal/src/backend/attn_bwd.rs:62`) | Implemented (including native `cu_seqlens` packed causal/windowed attention) |
| `per_head_sigmoid_gate_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `per_head_sigmoid_gate_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `per_head_sigmoid_gate_forward_saving` | `BackendModule` | Implemented | Implemented | Implemented |
| `per_head_sigmoid_gate_backward_saved` | `BackendModule` | Implemented | Implemented | Implemented |
| `value_residual_blend_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `value_residual_blend_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `chunked_gdn_forward` | `BackendModule` | Implemented | Partial: a key dim other than `METAL_GDN_KEY_DIM` (128) or a value dim not a multiple of `METAL_GDN_VALUE_BLOCK` (16) is `Unsupported` (`refuse_unsupported_metal_gdn`, `ojas-core/src/backend.rs:857`, `:865`, called from `gdn_args`, `ojas-metal/src/backend.rs:2598`) | Partial: key or value dim above 256 is `Unsupported` (`GDN_MAX_DIM`, `ojas-wgpu/src/backend.rs`); WGSL `gdn.wgsl`, a tolerance match to the CPU (2e-4 peak-relative), not bit for bit; native `cu_seqlens` packed segments supported |
| `chunked_gdn_backward` | `BackendModule` | Implemented | Partial: as the forward, a key dim other than 128 or a value dim not a multiple of 16 is `Unsupported` (`ojas-core/src/backend.rs:857`, `:865`, via `gdn_args`, `ojas-metal/src/backend.rs:2598`) | Partial: key or value dim above 256 is `Unsupported` (`GDN_MAX_DIM`, `ojas-wgpu/src/backend.rs`); WGSL `gdn.wgsl`, a tolerance match to the CPU (2e-4 peak-relative), not bit for bit; native `cu_seqlens` packed segments supported; the backward refuses `CapacityExceeded` before allocating when its state replay buffer, `B * H * min(T, 64) * Dk * Dv * 4` bytes, passes the binding size (B * H at most 32 at 128 x 128 on default limits), and runs B * H workgroups |
| `swiglu_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `swiglu_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `causal_conv1d_silu_forward` | `BackendModule` | Implemented | Partial: widths outside `CONV1D_WIDTHS` (tessl's `CONV_KERNEL_WIDTHS`, 2 to 8) are `Unsupported` (`conv1d_geom`, `ojas-metal/src/backend.rs:1802`, called at `:4155`) | Implemented |
| `causal_conv1d_silu_backward` | `BackendModule` | Implemented | Partial: widths outside `CONV1D_WIDTHS` are `Unsupported` (`conv1d_geom`, `ojas-metal/src/backend.rs:1802`, called at `:4170`) | Implemented |
| `causal_conv1d_silu_packed_forward` | `BackendModule` | Implemented | Partial: dispatches per-segment slices via `causal_conv1d_silu_forward`; widths outside `CONV1D_WIDTHS` are `Unsupported` | Implemented (native `cu_seqlens` WGSL `hybrid.wgsl`) |
| `causal_conv1d_silu_packed_backward` | `BackendModule` | Implemented | Partial: dispatches per-segment slices via `causal_conv1d_silu_backward`; widths outside `CONV1D_WIDTHS` are `Unsupported` | Implemented (native `cu_seqlens` WGSL `hybrid.wgsl`) |
| `gated_rms_norm_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `gated_rms_norm_backward` | `BackendModule` | Implemented | Partial: rows past `GATED_RMS_BWD_MAX_DIM` are `Unsupported` (`ojas-metal/src/backend.rs:4231`) | Implemented |
| `rope_partial_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rope_partial_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `gdn_log_decay_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `gdn_log_decay_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `conv2d_forward` | `BackendModule` | Implemented | Partial: a dilation other than 1, and `groups` other than 1 or depthwise (`groups == in == out`), are `Unsupported` (`refuse_unsupported_conv2d`, `ojas-metal/src/backend.rs:2039-2041`, called at `:648`) | Partial: dilation != `[1, 1]` and non-depthwise `groups != 1` are `Unsupported` (`ojas-wgpu/src/backend/spatial.rs`) |
| `conv_transpose2d_forward` | `BackendModule` | Implemented | Partial: only `stride == kernel` with zero padding and zero output padding; anything else is `Unsupported` (`refuse_unsupported_conv_transpose2d`, `ojas-metal/src/backend.rs:2095-2097`, called at `:4340`) | Implemented |
| `max_pool2d_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `conv2d_backward` | `BackendModule` | Implemented | Partial: the forward's configurations only (`refuse_unsupported_conv2d` called at `ojas-metal/src/backend/spatial_bwd.rs:61`) | Partial: the forward's configurations only (`ojas-wgpu/src/backend/spatial.rs`) |
| `conv_transpose2d_backward` | `BackendModule` | Implemented | Partial: the forward's configurations only (`refuse_unsupported_conv_transpose2d` called at `ojas-metal/src/backend/spatial_bwd.rs:131`) | Implemented |
| `max_pool2d_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `avg_pool2d_forward` | `BackendModule` | Implemented | Implemented (`f32` window sum; agrees with the CPU's `f64` one to its rounding) | Implemented |
| `avg_pool2d_backward` | `BackendModule` | Implemented | Implemented (gather, no atomics) | Implemented |
| `batch_norm_forward` | `BackendModule` | Implemented | Implemented (fixed `f32` tree per channel; running statistics agree with the CPU's to its rounding, not bit for bit) | Implemented |
| `batch_norm_backward` | `BackendModule` | Implemented | Implemented (fixed `f32` tree per channel) | Implemented |
| `interpolate_bilinear_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `interpolate_bilinear_backward` | `BackendModule` | Implemented | Implemented (`ojas_bilinear_bwd`, a gather over the forward's taps, no atomics;  | Implemented |
| `rope_interleaved_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `rope_interleaved_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `layer_norm_forward` | `BackendModule` | Implemented | Partial: `eps <= 0` is `Unsupported` (`ojas-metal/src/backend.rs:4579`) | Implemented |
| `layer_norm_backward` | `BackendModule` | Implemented | Partial: `dim >= 2^24` is `Unsupported` (`exact_extent`, `ojas-metal/src/backend/enc_bwd_host.rs:40-44`, called at `:80`) | Implemented |
| `channel_layer_norm_forward` | `BackendModule` | Implemented | Partial: calls `layer_norm_forward`, so `eps <= 0` is `Unsupported` (`ojas-metal/src/backend.rs:4579` via `:4616`, `:4627`) | Implemented |
| `channel_layer_norm_backward` | `BackendModule` | Implemented | Partial: `channels >= 2^24` is `Unsupported` (`ojas-metal/src/backend/enc_bwd_host.rs:124`), and `spatial == 1` goes through `layer_norm_backward` (`:111`) | Implemented |
| `group_norm_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `group_norm_backward` | `BackendModule` | Implemented | Default: refuses | Implemented |
| `linear_bias_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `linear_bias_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `cross_entropy_mean_forward` | `BackendModule` | Implemented | Partial: device-produced ids (`Ids::Below`) with an ignore index below their bound are `Unsupported` (`ojas-metal/src/backend.rs:1186-1193`, via `ce`, `:4724`) | Partial: a U32 tensor not created by `WgpuBackend::upload` is `Unsupported` (`ojas-wgpu/src/backend.rs:744`, via `ce_targets`, `:1791`) |
| `cross_entropy_mean_backward` | `BackendModule` | Implemented | Partial: device-produced ids (`Ids::Below`) with an ignore index below their bound are `Unsupported` (`ojas-metal/src/backend.rs:1186-1193`, via `ce`, `:4724`) | Partial: a U32 tensor not created by `WgpuBackend::upload` is `Unsupported` (`ojas-wgpu/src/backend.rs:744`, via `ce_targets`, `:1791`) |
| `adamw_step` | `BackendModule` | Implemented | Implemented | Implemented |
| `adamw_step_batch` | `BackendModule` | Implemented | Implemented | Implemented |
| `adam_step_batch` | `BackendModule` | Implemented | Default: via `adam_step` | Default: via `adam_step` |
| `rmsprop_step_batch` | `BackendModule` | Implemented | Default: via `rmsprop_step` | Default: via `rmsprop_step` |
| `adagrad_step` | `BackendModule` | Implemented | Default: refuses | Default: refuses |
| `adagrad_step_batch` | `BackendModule` | Implemented | Default: via `adagrad_step` | Default: via `adagrad_step` |
| `grad_scaler_unscale_check` | `BackendModule` | Implemented | Default: refuses | Default: refuses |
| `check_grads_finite` | `BackendModule` | Implemented | Implemented | Implemented |
| `capabilities` | `BackendCore` | Implemented | Implemented | Implemented |
| `execute_ir` | `BackendCore` | Implemented | Default: refuses | Implemented |
| `muon_ns5_step` | `BackendModule` | Implemented | Implemented | Implemented |
| `sgd_step` | `BackendModule` | Implemented | Default: refuses | Implemented |
| `adam_step` | `BackendModule` | Implemented | Default: refuses | Implemented |
| `rmsprop_step` | `BackendModule` | Implemented | Default: refuses | Implemented |
| `linear_cross_entropy_mean` | `BackendModule` | Implemented | Partial: device-produced ids (`Ids::Below`) with an ignore index below their bound are `Unsupported` (`ojas-metal/src/backend.rs:1186-1193`, via `:4764`) | Partial: a U32 tensor not created by `WgpuBackend::upload` is `Unsupported` (`ojas-wgpu/src/backend.rs:744`, via `:3647`) |
| `cached_attention_forward` | `BackendModule` | Implemented | Partial: F32 caches on device; non-F32 caches are `Unsupported` | Implemented |
| `cached_attention_masked_forward` | `BackendModule` | Implemented | Partial: F32 caches on device; non-F32 caches are `Unsupported` | Partial: F32 and BF16 caches on device (BF16 widened to F32); other caches are `Unsupported` |
| `cached_attention_forward_with_bias` | `BackendModule` | Implemented | Default: refuses | Default: refuses |
| `kv_cache_write` | `BackendModule` | Implemented | Partial: F32 caches on device; non-F32 caches are `Unsupported` | Implemented |
| `paged_kv_write` | `BackendModule` | Implemented | Default: refuses | Implemented (WGSL, `paged_kv_block.wgsl`) |
| `paged_kv_attention_forward` | `BackendModule` | Implemented | Default: refuses | Implemented (WGSL, `paged_kv_block.wgsl`) |
| `dequant_affine_bf16` | `BackendModule` | Implemented | Partial: an operand window at a non-zero byte offset is `Unsupported` (`ojas-metal/src/backend.rs`); all `AffineSpec` group sizes (32, 64, 128, 256) run natively via `tessl::dequant` | Implemented |
| `dequant_fp8_bf16` | `BackendModule` | Implemented | Implemented (`tessl::dequant::dequant_fp8_bf16`) | Implemented (WGSL, `quant.wgsl`) |
| `paged_kv_cache_write` | `BackendModule` | Implemented | Default: refuses | Implemented (WGSL, `paged_kv.wgsl`) |
| `paged_kv_copy_blocks` | `BackendModule` | Implemented | Default: refuses | Implemented (WGSL, `paged_kv.wgsl`) |
| `paged_attention_forward` | `BackendModule` | Implemented | Default: refuses | Implemented (WGSL, `paged_kv.wgsl`) |
| `linear_q_forward` | `BackendModule` | Implemented | Partial: an operand window at a non-zero byte offset is `Unsupported` (`ojas-metal/src/backend.rs`) | Implemented (WGSL, `quant_unified.wgsl`) |
| `linear_q_backward_input` | `BackendModule` | Implemented | Partial: an operand window at a non-zero byte offset is `Unsupported` (`ojas-metal/src/backend.rs`) | Default: via `dequant_affine_bf16` and `linear_backward_input` |
| `linear_quant_forward` | `BackendModule` | Implemented | Partial: `QuantScheme::Affine` delegates to `linear_q_forward`; non-Affine schemes are `Unsupported` | Implemented (WGSL, `quant_unified.wgsl`) |
| `sub_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sub_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `div_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `div_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `pow_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `pow_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sqrt_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sqrt_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `exp_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `exp_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `log_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `log_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `dropout_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `dropout_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `mse_loss_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `mse_loss_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `l1_loss_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `l1_loss_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `huber_loss_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `huber_loss_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `log_softmax_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `log_softmax_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `bce_loss_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_loss_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_loss_with_opts_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_loss_with_opts_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_with_logits_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_with_logits_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_with_logits_with_opts_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `bce_with_logits_with_opts_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `log_sigmoid_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `log_sigmoid_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `kl_div_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `kl_div_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `nll_loss_forward` | `BackendModule` | Implemented | Implemented | Implemented |
| `nll_loss_backward` | `BackendModule` | Implemented | Implemented | Implemented |
| `softplus_forward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `softplus_backward` | `BackendFloat` | Implemented | Implemented | Implemented |
| `sequence_log_probs_forward` | `BackendFloat` | Implemented | Partial: device-produced ids (`Ids::Below`) with an ignore index below their bound are `Unsupported` (`ojas-metal/src/backend.rs`) | Partial: a U32 tensor not created by `WgpuBackend::upload` is `Unsupported` (`ojas-wgpu/src/backend.rs`) |
| `sequence_log_probs_backward` | `BackendFloat` | Implemented | Partial: device-produced ids (`Ids::Below`) with an ignore index below their bound are `Unsupported` (`ojas-metal/src/backend.rs`) | Partial: a U32 tensor not created by `WgpuBackend::upload` is `Unsupported` (`ojas-wgpu/src/backend.rs`) |
| `scan_f32_grads` | `BackendCore` | Default: via `lend_host` | External (`bharathvbcr/tessl`) | Default: via `lend_host` |
| `native_bf16_compute` | `BackendCore` | Default: constant (`false`) | External (`bharathvbcr/tessl`) | Default: constant (`false`) |
| `native_f16_compute` | `BackendCore` | Default: constant (`false`) | External (`bharathvbcr/tessl`) | Default: constant (`false`) |
| `native_fp8_compute` | `BackendCore` | Default: constant (`false`) | External (`bharathvbcr/tessl`) | Default: constant (`false`) |
| `autocast_mode` | `BackendCore` | Default: constant (`AutocastMode::Off`) | External (`bharathvbcr/tessl`) | Default: constant (`AutocastMode::Off`) |
| `broadcast_sub_forward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `broadcast_sub_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `broadcast_div_forward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `broadcast_div_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `abs_forward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `abs_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `neg_forward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `neg_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `clamp_forward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `clamp_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `reduce_max` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `reduce_max_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `reduce_min` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `reduce_min_backward` | `BackendFloat` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `matmul_forward` | `BackendModule` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |
| `matmul_backward` | `BackendModule` | Implemented | External (`bharathvbcr/tessl`) | Default: refuses |

## Model coverage by backend

A cell says "yes" only where a test in the repository constructs that backend and runs that model (read at bfc24e5; none of those tests was re-run for this table).

| Model | CPU | Metal | wgpu |
| :--- | :--- | :--- | :--- |
| nanolab GPT | yes: `oracle_forward_loss_and_logits` (`ojas-model/tests/oracle_parity.rs:364`, on `cpu_model`) | yes: `metal_trainer_matches_torch_on_the_tiny_fixtures` (`oracle_parity.rs:705`) | yes: `wgpu_trainer_matches_torch_on_the_tiny_fixtures` (`oracle_parity.rs:720`) |
| Qwen3.5 | yes: `six_straight_steps_equal_three_then_a_checkpoint_a_fresh_provider_and_three_more` (`ojas-model/tests/qwen35_step_provider.rs:520`, a `TapeStepProvider<CpuBackend>`) | yes: `on_metal_the_norm_and_the_update_read_each_gradient_once` (`qwen35_step_provider.rs:1686`) and `the_metal_tape_matches_transformers_and_the_cpu_tape` (`ojas-model/tests/qwen35_metal_tape.rs:47`, which returns early and passes when no Metal device opens, `:48`) | no `TapeStepProvider` test; the hybrid layer's ops match the CPU Tape in `the_layer_on_wgpu_matches_the_cpu_tape` and `the_gate_form_layer_on_wgpu_matches_the_cpu_tape` (`ojas-model/tests/wgpu_hybrid_tape.rs`, 2e-4 peak-relative) |
| toy image MLP (`ImageMlpProvider`, `ojas-model/src/image_mlp.rs:1-7`) | yes: `the_job_contract_is_enforced_literally` (`ojas-model/tests/image_mlp_provider.rs:307`, on `fresh()`, a CPU provider) | yes: `gpu_resume_is_bit_identical_and_matches_the_cpu_within_the_fast_tolerance` (`image_mlp_provider.rs:812`, `#[ignore]`, needs a Metal device) | no test |
| CNN, ViT | not yet (vision cards ft-4f11ce5a, ft-96023b34, ft-7f4f2d87) | not yet | not yet |

---

## Memory Footprint at Default Micro-batch

```mermaid
flowchart LR
    accTitle: Chunked cross-entropy memory footprint reduction
    accDescr: Illustrates how 16,384 tokens would require roughly 9.89 GB for three f32 logit tensors, and how chunked cross-entropy with 16-row tiles keeps memory bounded within budget without clamping.
    Tokens["16,384 Tokens\nBatch=16, Seq=1024"] --> Logits["3x Logit Tensors [16384, 50304]\n~9.89 GB (f32)"]
    Logits --> Chunking["Chunked Cross-Entropy\nTile Size = 16 Rows"]
    Chunking --> BoundedMem["Memory Fits Within Budget\nZero Clamping"]
```

* **Micro-batch Shape:** Batch size 16, sequence length 1024 = 16,384 tokens.
* **Unchunked Logits:** Three $16384 \times 50304$ `f32` tensors require $3 \times 16384 \times 50304 \times 4 \approx 9.89\text{ GB}$.
* **Status (Updated 2026-10-04):** Chunked / fused linear cross-entropy is implemented via `Backend::linear_cross_entropy_mean` (closing finding F9 in [`pytorch-parity-plan.md`](pytorch-parity-plan.md)). By chunking over rows and vocabulary tiles (default `LinearCeChunk { rows: 16, cols: 4096 }`) and calculating an online streaming softmax, peak memory drops from ~9.89 GB to under 50 MB for the logit chunk while accumulating parameter gradients directly. The unchunked fallback `cross_entropy_mean_forward/backward` remains available for small vocabulary / testing scenarios. The `Budget` refuses an allocation that does not fit (`CapacityExceeded`); it does not clamp.

---

## CPU Numerical Invariants & Quantized / Sparse Slow-Weight Extensions (`ojas-cpu::quant_sparse`)

In addition to the frozen `Backend` trait methods above, `ojas-cpu` exports (`ojas-cpu/src/quant_sparse.rs`, verified in `ojas-cpu/tests/numerical_invariants.rs`):

| Extension | Symbol | Specification & Invariant |
| :--- | :--- | :--- |
| **Full-Range Target-Excluded Cross-Entropy** | `cross_entropy_mean_backward_exact_margin` | Evaluates $S = \sum_{j \ne y} e^{z_j - z_y}$ from `0.0f32` whenever `picked == max`, eliminating the `1.0f32` mantissa absorption window ($m \in [6.0, 20.78]$) and keeping relative error $< 10^{-5}$ against `f64` across $m \in [0.5, 80.0]$. |
| **Gauge-Projected Causal SDPA Backward** | `causal_sdpa_backward_gauge_projected` | Computes $\delta_i = \sum_{j \in \text{keys}(i)} P_{ij} dP_{ij}$ directly from $P_{ij}$ and $dP_{ij}$ across all $T$ ($T \le 256$ and $T > 256$), preserving $\sum_j dS_{ij} = 0$ and key-translation gauge invariance $K \leftarrow K + \mathbf{1} c^\top$ without reading a `bf16`-rounded `output` tensor. |
| **Symmetric Per-Channel `INT8` Linear** | `QuantizedWeightI8`, `check_i8_accumulator_bound`, `I8_ACCUMULATOR_MAX_K` | Symmetric per-output-channel `i8` weight quantization (`scales = abs_max / 127.0`) and dynamic input quantization with checked `i32` accumulation, enforcing $K \le 131,071$ ($\lfloor(2^{31}-1)/127^2\rfloor$). |
| **Wanda `2:4` Structured Sparsity & Prune-Then-Quantize** | `Sparse24Weight::prune_24_wanda`, `Sparse24Weight::quantize_i8` | Ranks each 4-element group along $K$ by Wanda score $\lvert W_{ij}\rvert \cdot \lVert X_{\cdot,j}\rVert_2$, retains at most 2 non-zeros per 4-tuple ($\ge 50\%$ sparsity), and supports prune-then-quantize `INT8` compression for consolidated slow weights. |
