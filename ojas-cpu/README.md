# ojas-cpu

`ojas-cpu` provides the high-performance CPU backend and reference implementation for **ojas**, executing the full **nanolab default GPT** training step, autoregressive inference, and autograd gradient evaluation.

It supports both the bit-identical **Exact tier** and the hardware-accelerated **Fast tier** (via `ojas-simd` and Apple Accelerate).

---

## Architectural Topology & Execution Modes

```mermaid
flowchart TD
    accTitle: ojas-cpu execution modes, thread pool, and operator dispatch
    accDescr: Routes incoming CPU operations through either Numerics Exact bit-identical packed GEMM or Numerics Fast FMA and Accelerate BLAS paths, dispatching through a persistent scoped thread pool to core compute kernels.
    subgraph Client["Execution Request"]
        Op["Matrix Multiplication / Transformer Step"]
    end

    subgraph BackendConfig["CpuBackend Configuration"]
        Config{"Numerics Mode"}
        ExactMode["Numerics::Exact (opt-in reference)\n- Packed GEMM\n- Persistent thread pool (1..=1024 threads (`CPU_THREAD_CEILING`))\n- No FMA, ascending-k reductions\n- Bit-identical across all thread counts"]
        FastMode["Numerics::Fast (Default)\n- FMA enabled\n- On macOS, products >= 2^13 multiply-adds route to Accelerate BLAS (2^21 elsewhere, to sgemm_tile)\n- Smaller products run on tile_fast SIMD"]
    end

    subgraph ThreadPool["Persistent Worker Pool (pool.rs)"]
        Pool["Scoped Thread Pool\n- Avoids repeated thread spawn latency\n- Chunked work splitting across CPU cores"]
    end

    subgraph Kernels["Compute Operators"]
        GEMM["Packed GEMM / BLAS"]
        RMS["RMSNorm & Two-Pass f64 LayerNorm/GroupNorm"]
        RoPE["Half-Split & Interleaved 2D RoPE"]
        SDPA["Causal & General Attention (Bidirectional, Cross-Attn, Bias)"]
        Spatial["Spatial Ops: Conv2d, ConvT, MaxPool, Bilinear"]
        Encoder["Vision/Encoder Ops: GELU erf, ReLU, Concat, Slice, Fill"]
        SwiGLU["SwiGLU MLP"]
        DualOpt["Dual Optimizers (Muon NS5 + AdamW)"]
    end

    Op --> Config
    Config -->|Exact| ExactMode
    Config -->|Fast| FastMode
    ExactMode --> Pool
    FastMode --> Pool
    Pool --> Kernels
```

---

## Transformer Layer & Optimizer Flow

```mermaid
flowchart TD
    accTitle: ojas-cpu transformer forward, loss, backward, and optimizer pipeline
    accDescr: Traces a transformer forward pass through RMSNorm, QKV projections, RoPE, QK-norm, causal SDPA, per-head gating, value residual blending, SwiGLU MLP, chunked cross-entropy, gradient clipping, and rank-based Muon or AdamW updates.
    subgraph LayerFlow["Transformer Forward Pass"]
        X["Input Tensors [B, T, D]"] --> Norm1["RMSNorm (eps = 1e-6)"]
        Norm1 --> Proj["Q, K, V Projections (Packed GEMM)"]
        Proj --> RoPE["Half-Split RoPE (rotates -x2, x1)"]
        RoPE --> QKN["RMS QK-Norm"]
        QKN --> SDPA["Causal SDPA (Causal mask, scale = 1/sqrt(d))"]
        Norm1 --> Gate["Linear Gate: sigmoid(x W_g + b_g)"]
        SDPA --> GatedAttn["Per-Head Gated Attention = SDPA * Gate"]
        Gate --> GatedAttn
        GatedAttn --> VR["Value Residual Blend: lerp(Attn, V0, sigmoid(vr_lambda))"]
        VR --> OutProj["Output Projection"]
        OutProj --> Res1["Residual Add (+)"]
        X --> Res1
        Res1 --> Norm2["Post-RMSNorm"]
        Norm2 --> SwiGLU["SwiGLU MLP: (x W_g) * silu(x W_up) W_down"]
        SwiGLU --> Res2["Residual Add (+)"]
        Res1 --> Res2
    end

    subgraph BackwardOptim["Loss, Backward & Dual Optimizers"]
        Res2 --> CE["Chunked Cross-Entropy (Mean over valid tokens)"]
        CE --> Clip["Gradient Clipping (CLIP_GRAD_NORM_EPS = 1e-6)"]
        Clip --> OptSplit{"Parameter Rank"}
        OptSplit -->|"Rank >= 2 (2D Weights)"| Muon["Muon NS5 Optimizer (f32 Newton-Schulz by default; Ns5Precision::Bf16 opt-in)"]
        OptSplit -->|"Rank < 2 (1D / Embeds)"| AdamW["AdamW (decay first, eps = 1e-8 outside sqrt)"]
    end

    LayerFlow --> BackwardOptim
```

---

## Exact vs. Fast Numerics Contract

> [!NOTE]
> * **Exact Tier (`Numerics::Exact`, opt-in via `.with_numerics(Numerics::Exact)`):** The reference contract. Uses an ascending-$k$ packed GEMM without hardware FMA. Successive executions with identical inputs produce **bit-identical floating point digests** across 1, 2, 3, 7, 16, and 18 thread configurations.
> * **Fast Tier (`Numerics::Fast`, the default since 2026-10-01):** Leverages SIMD FMA instructions via `ojas-simd`. On macOS, products with at least $2^{13}$ multiply-adds (`FAST_WHOLE_CALL_MACS`) dispatch to Apple Accelerate `cblas_sgemm` as one call; elsewhere the cutoff is $2^{21}$ and the call goes to `ojas-simd`.

---

## Defensive Countermeasures & Safety Guarantees

> [!IMPORTANT]
> 1. **Zero-Loss Defect Defense:** Cross-entropy evaluated over sequences containing zero valid tokens (e.g. all targets match `ignore_index`) immediately returns `Err(OjasError::NonFinite)` rather than falsely returning $0.0$ loss.
> 2. **AdamW Moment Protection:** If parameter updates evaluate to non-finite values (NaN / Inf), the optimizer aborts before touching internal moment buffers, preventing persistent corruption.
> 3. **Arbitrary Head Dimension:** CPU attention has no head-dimension cap (for example $d=65$ in the test suites). Metal refuses above 512 in the causal forward (`METAL_MAX_HEAD_DIM`) and above 256 in its backward, cached and general attention kernels (`METAL_MAX_GENERAL_HEAD_DIM`), and wgpu above 256 (`ATTENTION_MAX_HEAD_DIM`).
> 4. **No Allocation Leaks:** The persistent worker pool reuses memory across training steps, preventing thread spawn overhead and memory fragmentation.
> 5. **AdamW and Gradient Clip Charge Nothing (since 2026-10-01):** `adamw_step` updates the parameter and both moments in place in two passes (check every element finite, then store), and `clip_grad_norm` scales each gradient where it is after the norm pass. Neither uses a buffer or charges the `Budget`, so both succeed on an exhausted budget; before, each charged one buffer (the parameter's length, or the largest gradient's) and refused with `CapacityExceeded` when it did not fit. Both are still all or nothing: a non-finite value, a shared or device target, or a bad layout is refused before anything is written, and the results are bit-identical to the buffered versions. Gated by `adamw_charges_nothing` and `clip_charges_nothing` (`tests/heavy_ops.rs`) and the heap gate in `tests/redteam_ops_heap.rs`. Since 2026-10-02 `accumulate_grad` into a uniquely owned accumulator works the same way: one pass checks every sum finite, a second adds in place, and nothing is charged (`tests/budget_inputs.rs` `accumulate_into_a_unique_acc_charges_nothing`, `tests/framework_accum.rs`); before, the sum was built in a charged buffer and copied in. A shared accumulator still needs one new tensor, written straight into it.
> 6. **Operands Are Read in Place, Never Copied (since 2026-10-01):** every op reads its tensor inputs where they are: a borrowed slice on the calling thread (the GEMM core's `Mat`, and `scoped` threads where a pass splits), or a clone of the tensor that the pool's tasks share (`validate.rs` `Shared`, one more owner of the storage, freed before the op returns). Inputs are therefore never charged: an op's budget peak is its output plus the scratch its kernel documents, so ops succeed in less room than before, when each operand was copied and the copy charged (`tests/budget_inputs.rs` pins each op's exact peak; `tests/redteam_linear_budget.rs` bounds linear at outputs plus GEMM scratch). Mul, add, the value-residual blend and (since 2026-10-02) causal SDPA forward and backward, linear forward and backward, SiLU forward and backward, RMSNorm forward and backward, RoPE forward and backward and the attention gate forward write straight into their output tensors: tasks fill disjoint slices of the outputs on scoped threads (`pool/scoped.rs` `fill_parts`, `chunks_into`, `rows_into`, with the pool's partitions and inline thresholds) instead of returning per-task results that were joined and then copied, so outputs are no longer held twice and the uncharged per-task parts are gone. GEMM writes into a caller's slice (`gemm_out`), so linear's outputs are the GEMM's output, and the Muon step borrows its parameter, gradient and momentum and frees each Newton–Schulz intermediate after its last reader. `tests/budget_inputs.rs` pins the new peaks: SDPA forward at its output plus one task's 24 floats, SiLU forward at its output alone, RMSNorm forward at its output plus one `rstd` per row. Bits match the earlier build: `bench_ops` dump mode at 6 threads for the SiLU, RMSNorm, QK-norm, RoPE and gate cases, and for the block case, whose forward output and every weight gradient cover linear forward and backward at the nanolab shapes; a dump of the Muon step output; the SDPA per-row path at 1 and 6 threads. Timing of these conversions on their own is not measured. The rest followed the same day: gate and value-residual backward fill all their outputs from one partition (`scoped::chunks_into_n`), the fused cross-entropy gradients are accumulated by `gemm_acc` straight into their tensors (at nanolab's 50304×768 vocabulary the weight gradient, 155 MB, was held twice during its copy), KV-cache attention copies each head's rows once into the output (its heads stay on the persistent pool, since decode calls it per layer and token), and a shared accumulator's replacement is written in place. No op copies a joined result into its tensor any more; `alloc_out` and `F32Out` are deleted, with `Exec::chunks` and the helpers only they used. `tests/budget_inputs.rs` pins gate backward at 346 floats, value-residual backward at 131, the fused cross-entropy at 828 at its test shape and a shared accumulator at 64, and each pin is refused by the earlier tree. Bits match the earlier tree: the `bench_ops` gate and value-residual dumps at 6 threads, and a dump of all five ops at 1 and 6 threads under both numerics (52 files). Interleaved A/B against the earlier tree (6 threads, 7 rounds, load about 4, after/before by min / median): gate backward 0.73 / 0.75, value-residual backward 0.56 / 0.58, block step 0.99 / 0.99, block forward 1.00 / 1.00, value-residual forward 1.00 / 1.00, gate forward 1.07 / 1.04 (a 0.2 ms case whose code changed only in holding its gates in a `Vec` instead of an `Arc<Vec>`). Later the same day, mul forward and backward, add forward and the value-residual forward, which had run on the calling thread, were split across scoped threads, written in place (`pointwise.rs`). New outputs are now scanned for NaN with the operand scan, in 4 MiB blocks on scoped threads (`validate.rs` `window_finite`). Bits match. Interleaved A/B at load 5–6, after/before by min / median: mul forward 0.72 / 0.76, mul backward 0.72 / 0.74, add forward 0.91 / 0.93, value-residual forward 0.94 / 0.97. Measured on its own, the parallel output scan landed between 0.92 (value-residual backward) and 1.03 (cross-entropy backward) by min across cases, mostly within run-to-run noise. The one gain consistent by both min and median is the LM-head linear forward, 0.97 / 0.97, about −1.4 ms (`docs/bench-cpu-vs-torch.md`). It is kept because operands and outputs now share one scan, not for speed. The elementwise passes then moved their scan onto the writing threads (`validate.rs` `fill_outs_chunked`, which splits the pass and scans each piece where it was written, with no second pass): against the s9 tree, mul forward 0.80 / 0.79, mul backward 0.81 / 0.80, add forward 0.80 / 0.79, value-residual forward 0.75 / 0.74, with bits matching (`s10_gate.sh` (a gitignored lane file, not kept), load about 5). The row-split ops followed through one row-shaped owner (`validate.rs` `fill_rows`): SiLU forward 0.75 / 0.88, SiLU backward 0.84 / 0.90, RMSNorm forward 0.82 / 0.81 (QK-norm forward with it), RoPE forward 0.80 / 0.78 and backward 0.82 / 0.83, gate forward 0.77 / 0.82; the block step does not move (1.02 / 1.00). Bits match (`s11_gate.sh` (a gitignored lane file, not kept)). The NaN refusal is unchanged: every operand is checked at entry, before anything is charged.
> 7. **Each Storage Is Scanned for NaN Once Until It Is Written (since 2026-10-02):** the entry scan goes through `Tensor::all_finite_cached` (ojas-core), which records on the storage that a scan of the whole allocation found every value finite. Later ops on that tensor, its clones and its views skip the scan; a smaller view over a storage not known finite still scans its own window. Every host write (`f32_slice_mut`, `write_f32`) needs sole ownership and resets the record, so a NaN written in place after a successful op is refused by the next one (`tests/redteam.rs` `a_nan_written_in_place_after_a_successful_op_is_refused_by_the_next`; the core test `a_nan_written_after_a_finite_result_is_caught_on_the_next_call` fails if the reset is removed). Computed outputs are built by `fill_out` / `fill_outs` (see point 6) and recorded finite as they are made; outputs finite by construction (embedding, permute, the CE gradient, the add backward copies) start unknown and are scanned once by their first consumer, as every operand was before. The finiteness test itself has one owner, `ojas_core::f32_all_finite`. Interleaved A/B on `bench_ops` (6 threads, 9 rounds, min / median, under a load of about 30): embedding forward 0.08 / 0.09 of before (its 50304×768 table was rescanned every call), embedding backward 0.39 / 0.47, mul forward 0.69 / 0.64, mul backward 0.79 / 0.72; linear was within the noise of that load. `bench_ops` reuses its inputs, so these numbers are for operands already recorded finite. An op's first touch of an unknown operand now scans each operand in turn (each split into 1M-value pieces on the pool) where it used to scan all of them in one parallel pass, so an op with several fresh operands under 1M values each scans them serially. The `block` case, whose intermediate activations are fresh every step, measures the net: block step 0.95 of before by min and 0.98 by median, block forward 0.98 / 0.88 (7 interleaved rounds against the pre-flag tree, load 20–28): no regression, within noise of a small gain.
> 8. **Kernel Hardening & Pointwise Parallel Execution (since 2026-10-04, updated 2026-10-05):** pointwise parallel execution (`pointwise.rs`: SiLU, mul, add, gate, value residual) over scoped worker threads (`tests/pointwise_parallel.rs`). Validated and hardened memory layout transformations (`tests/permute_harden.rs`), token embedding lookup bounds (`tests/embedding_harden.rs`), AdamW finite checking and zero-step updates (`tests/adamw_harden.rs`), elementwise edge handling (`tests/elementwise_harden.rs`), and IEEE 754 numeric compliance (`tests/numerics.rs`).
> 9. **Vision, Spatial & General Attention Stack (since 2026-10-26):**
>    - **General attention (`src/attn.rs`):** Exact reference supporting bidirectional self-attention, cross-attention ($T_q \ne T_k$), broadcastable additive score bias $[B, H, T_q, T_k]$ with dedicated deterministic gradient pass, and per-batch key-length masks. Reuses causal row kernels so overlapping layouts are bit-equal to causal SDPA.
>    - **Spatial operators (`src/spatial.rs`, `ojas_core::spatial`):** Exact `conv2d_forward` (im2col + GEMM supporting arbitrary stride, padding, dilation, and groups, with direct depthwise loop and optional bias), `conv_transpose2d_forward`, `max_pool2d_forward`, and `interpolate_bilinear_forward` (both `align_corners` modes).
>    - **Encoder & vision operators (`src/encoder_ops.rs`):** Two-pass f64 LayerNorm and channel LayerNorm (mean and variance sums computed in f64 to maintain accuracy on wide rows with large means), exact two-pass f64 `group_norm_forward`, `relu_forward`, exact erf series `gelu_erf_forward`, `concat`, `slice` (whole-input finite check), and `fill` (torch.full equivalent).
> 10. **Encoder & Vision Backward Passes, Fast Fused CE Exponentials & Window Padding (since 2026-10-30):**
>     - **Encoder & vision backward passes (`src/encoder_ops.rs`):** Exact CPU backward passes for 7 core operations: `layer_norm_backward`, `channel_layer_norm_backward` (LayerNorm over channel dimension $[B, C, H, W]$), `gelu_erf_backward` (via `gelu_erf_backward_exact` computing the analytic Gaussian derivative and erf series), `linear_bias_backward` (evaluating $dX, dW, db$ simultaneously, with frozen weight $dW$ GEMM bypass), `broadcast_add_backward`, `broadcast_mul_backward`, and `softmax_backward`. Checked within tolerance against 31 PyTorch 2.15 golden cases (`ojas-oracle/fixtures/encoder_bwd/golden.txt`) and f64 finite differences in `tests/encoder_backward.rs`.
>     - **Fast fused cross-entropy exponentials (`src/fused_ce.rs`):** Under `Numerics::Fast`, the fused cross-entropy takes the unfused Fast path's exponentials (`exp`, and the tile's `exp_sub_sum`), so it matches the composed Fast path on the same operands. A row whose standard target gradient $p_t - 1$ rounds to 0 takes the target-excluded form, with the loss through `log1p_exact`.
>     - **Window partition padding & cropping (`ojas_core::spatial`):** `window_partition` zero-pads the bottom and right edges when the window does not divide the image, and `window_merge` crops the padding back off; the padded path is built from `fill`, `concat` and `slice` (`tests/window_padding.rs`).
> 11. **Gemma Embedding Operations Suite (`src/gemma_ops.rs`, since 2026-10-31):**
>     - **GELU Tanh Forward & Backward (`gelu_tanh_forward`/`_backward`):** Exact tanh-approximate GELU evaluated via double-precision analytical sigmoid formulation $y = x \cdot \sigma(2 \cdot \sqrt{2/\pi} \cdot (x + 0.044715 x^3))$ in `f64`. Avoids the catastrophic float cancellation and NaN hazards found in naive $1 + \tanh(\dots)$ implementations on extreme negative tails.
>     - **Ragged Sequence Mean Pooling (`seq_mean_forward`, `seq_mean_backward`):** Evaluates mean embeddings over ragged variable-length sequences from boundary segment offsets without padding waste or heap allocation overhead.
>     - **$L_2$ Normalization & Matryoshka Slicing (`l2_normalize_forward`, `l2_normalize_backward`):** Evaluates unit-norm vectors with $\epsilon$ denominator stabilization, verifying invariance across full-dimension and Matryoshka dimension prefixes (e.g. 512, 256, 128).
>     - **Weightless Per-Head RMS QK/V Norm (`rms_qkv_norm_forward`):** Evaluates per-head normalization without learned affine weights across $Q$, $K$, and $V$ tensors with strict non-finite checking.
> 12. **SAM Vision Operations & Exact Numerics Contract (since 2026-10-31):**
>     - **Max Pooling Forward & Backward (`max_pool2d_forward`/`_backward`):** Evaluates 2D spatial pooling with deterministic row-major first-occurrence tie-breaking. The backward pass executes a window inverse gather with zero atomic contentions, preserving signed zero (`-0.0`) gradients.
>     - **Transposed Convolution (`conv_transpose2d_forward`/`_backward`):** Implements exact 2D transposed convolution supporting arbitrary stride, padding, dilation, and output padding, verified against PyTorch golden references.
>     - **Bit-Identical Exact Numerics (`Numerics::Exact`):** Every reduction runs in a fixed, documented ascending order. Parallel execution splits whole independent rows without splitting summations, guaranteeing bit-identical outputs regardless of worker thread count (1..=1024 threads (`CPU_THREAD_CEILING`)). Any non-finite operand fails closed immediately with `OjasError::NonFinite`.
> 13. **Gauge-Projected Attention Backward, Exact-Margin Cross-Entropy & Quantized/Sparse Slow-Weight Kernels (`src/quant_sparse.rs`, `tests/numerical_invariants.rs`):**
>     - **Full-Range Target-Excluded Cross-Entropy (`cross_entropy_mean_backward_exact_margin`):** Evaluates $S = \sum_{j \ne y} e^{z_j - z_y}$ starting from `0.0f32` across all positive target margins (`picked == max`), eliminating the $m \in [6.0, 20.78]$ `1.0f32` mantissa absorption window (`< 1e-5` relative error against `f64` across $m \in [0.5, 80.0]$) while preserving row-wise zero-sum gradient conservation.
>     - **Gauge-Projected Causal SDPA Backward (`causal_sdpa_backward_gauge_projected`):** Computes $\delta_i = \sum_{j \in \text{keys}(i)} P_{ij} dP_{ij}$ directly from the backward's recomputed $P_{ij}$ and $dP_{ij}$ across all sequence lengths ($T \le 256$ and $T > 256$), guaranteeing exact row-sum cancellation ($\sum_j dS_{ij} = 0$) and key-translation gauge invariance ($K \leftarrow K + \mathbf{1} c^\top$) even when the forward output tensor was rounded to `bf16`.
>     - **Quantized `INT8` & Wanda `2:4` Sparse Linear Engine (`QuantizedWeightI8`, `Sparse24Weight`):** Enforces the analytical `i8 x i8 -> i32` accumulator bound `I8_ACCUMULATOR_MAX_K = 131_071` ($\lfloor(2^{31}-1)/127^2\rfloor$), refusing $K > 131,071$ with `OjasError::OutOfRange`, and implements Wanda activation-weighted ($|W_{ij}|\cdot\|X_{\cdot,j}\|_2$) `2:4` semi-structured pruning and prune-then-quantize slow-weight compression.
