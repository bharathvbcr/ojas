# ojas-infer

`ojas-infer` serves nanolab's default decoder: KV-cached incremental decoding (single-sequence and batched static `B >= 1`) on the CPU (`CpuGpt`) and on any `Backend` (`DeviceDecoder`), greedy decoding, and seeded temperature / top-k / top-p sampling with optional repetition, frequency, and presence penalties.

The model is defined once, in `ojas-model`. `GptConfig` is `ojas_model::ModelSpec`, `GptWeights` is `ojas_model::ModelParams<Tensor>` and `BlockWeights` is `ojas_model::BlockParams<Tensor>`, all under nanolab's `state_dict` names. Both decoders check the weights against `ojas_model::param_table`.

---

## The block

Both decoders run nanolab's default attention block (`nanolab/mixers.py` `Attention.forward`, `nanolab/model.py` `Block` and `SwiGLU`):

| step | what | weights |
| :--- | :--- | :--- |
| 1 | `h = RMSNorm(x)`, eps `rms_eps` (`1e-6`) | `norm1 [d]` |
| 2 | `q, k, v` linears, no bias | `q_proj [H*Dh, d]`, `k_proj`/`v_proj [Hkv*Dh, d]` |
| 3 | RMS QK-norm over `Dh`, **then** half-split RoPE at the absolute position (base `rope_base`) | `q_norm`, `k_norm [Dh]` |
| 4 | value residual: layer 0 publishes its `v` as `v0`; later layers use `(1-s) v + s v0`, `s = sigmoid(lambda)`. The cache holds blended values | `vr_lambda [1]` (layer 0's is unused) |
| 5 | causal attention, scale `1/sqrt(Dh)`, GQA (query head `i` reads KV head `i / (H/Hkv)`) | |
| 6 | per-head gate `sigmoid(h W_g^T + b_g)` on each head's output (reads the normed `h`) | `gate_w [H, d]`, `gate_b [H]` |
| 7 | `x += y Wo^T`; `x += down(silu(h2 W_gate^T) * (h2 W_up^T))`, `h2 = RMSNorm(x)` | `o_proj [d, H*Dh]`, `norm2`, `ffn_gate`/`ffn_up [hidden, d]`, `ffn_down [d, hidden]` |

The head is the tied embedding (`tok_emb`) after a final RMSNorm (`norm_f`). `head_dim` is its own config field, so `H * Dh` need not equal `d`. RoPE rows come from `ojas_model::Rope`: angles computed in f64 and rounded once, as `ojas-autograd`'s `rope_cache` does; nanolab builds its table in f32, so the last bits differ and the gap grows with position.

## Three forwards, one model

- `DeviceDecoder<B>::forward(tokens)` / `forward_batch(prompts)`: decode on any `Backend` with the KV cache resident there, one `[B, slots, Hkv, D]` key and value tensor per layer (`new` sets `B = 1`; `new_batched` / `from_checkpoint_batched` accept any `B >= 1`). Each layer is `ojas_model::block_with` on `Eval`, the same block the trainer uses. Only the attention step belongs to this crate (`src/cache.rs`): it writes the new positions' post-RoPE keys and blended values with `kv_cache_write`, then attends with `cached_attention_forward` at `kv_len = len + Tn`. One path serves prefill (several tokens, onto an empty or warm cache) and decode (one token), and it runs GQA. Only the last position runs the final norm and the head. A call past the capacity is `CapacityExceeded` before anything runs, and a failed call leaves `len` unchanged.
- `CpuGpt::forward_tokens(tokens, cache)` / `forward_batch(prompts, cache)`: the same step on an `ojas_cpu::CpuBackend` (one thread per core, `Numerics::Fast` by default) against a caller-owned host `KvCache` (`new` / `for_model` for `B = 1`, `new_batched` / `for_model_batched` for `B >= 1`). `forward_token` is the one-token case. There is no second copy of the block.
- The full forward is `ojas_model::forward_logits` on `ojas_model::Eval`: causal SDPA, with the model's sliding window if it has one.

**Sliding window.** A `ModelSpec` with `window: Some(W)` attends to the last `W` positions on every layer (nanolab's `swa` mixer with `swa_sinks = 0`). Training (the tape's windowed SDPA) and both decoders read `ModelSpec::attention_window`, which is `None` once `W >= max_seq`. The caches are rings (position `j` in slot `j % slots`); a windowed model keeps `2W - 1` slots instead of the capacity. A call of more than `W` tokens runs as `W`-token pieces, each all or nothing: a failure leaves `len` after the last piece that completed. `truncate` refuses a prefix whose window the ring has overwritten.

`tests/parity.rs` holds cached decode, the full forward and an f64 transcription of nanolab to each other at every position: MHA; GQA with `H*Dh != d`; and a second prompt appended to a warm cache. The decoder's prefill of every prefix is held to the full forward too. G7 holds `forward_token`, `Eval` and `DeviceDecoder<CpuBackend>` to each other over a 4-token prefill and 12 decode steps, on MHA and GQA, under both numerics.

Measured on 2026-10-01 (Apple silicon, release):

- **`Numerics::Exact`:** all three are bit-identical, on MHA and GQA. On the CPU, the fused QK-norm runs the same row kernel as two `rms_norm` calls, and `cached_attention_forward` runs causal SDPA's per-row kernel.
- **`Numerics::Fast`:** cached decode vs the full forward is within 5.7e-7 relative (asserted at 2e-5; G7 at 1e-5). Cached decode is within 3.5e-7 of the f64 reference, and the full forward within 4.1e-7 (both asserted at 2e-4).

`tests/device.rs` runs `DeviceDecoder` on wgpu and on Metal against `CpuGpt` Exact. The run is an 8-token prefill, 36 decode steps, then a 3-token prefill onto the warm cache, on MHA and GQA. Measured worst relative error was 9.9e-7 to 1.25e-6 (asserted at 1e-4), with exactly one readback per call of `4 * vocab` bytes, counted with `Budget::device_readbacks`. The same file pins the decode paths' readbacks: greedy reads back the 4-byte id, and sampling with a `top_k` (or at temperature 0) reads back its `k` leaders, two readbacks of `4k` bytes, with ids equal to `CpuGpt`'s. A missing device fails unless `OJAS_ALLOW_NO_GPU=1`.

## Decoding

`greedy_decode` and `generate` share one loop (`src/decode.rs`) on both decoders. Both forward the prompt as one prefill. The prompt is forwarded from the cache's current length; every emitted token except the last is forwarded, so `N` new tokens need `prompt + N - 1` free positions. That is checked before any forward: a request that does not fit is `CapacityExceeded` and the cache is untouched. To continue, pass the last returned token as the first token of the next prompt.

`generate` samples with a `SplitMix64` seeded from `GenerateConfig::seed` (the same stream as `ojas_data::CounterRng`), stops after `max_new_tokens` or right after a stop token (included in the output).

What a decode step reads back on `DeviceDecoder`:

| pick | path | readback per step |
| :--- | :--- | :--- |
| `greedy_decode` | `forward_greedy`: `Backend::argmax_rows` on the device | the 4-byte id |
| `generate` at temperature 0 (Go's `GenerateIDs` at 0), or with `top_k = 1` | `forward_top`, `k` = 1: `Backend::topk_rows` on the device | the leader's value and id, 8 bytes |
| `generate` with a `top_k` > 1, or neither | `forward_top` (`k` > 1) or `forward`: ranked on the host | the `[vocab]` logit row |

`forward_top` selects on the device only for one leader (temperature 0, or `top_k = 1`): it refuses an all-masked row (a `-inf` leader) as the host ranking does, and the next forward takes the id from the device with no upload, as after `forward_greedy`. With `k` > 1 it reads the row back and ranks it on the host, because the `topk_rows` kernels make `k` passes over the row. At nanolab's vocabulary and `top_k = 50`, device selection made a sampled step about 0.5 ms slower on Metal (+4.6%), and a per-`k` probe found it slower than the 201 KB readback plus a host select at every `k` from 2 to 1024 on Metal and wgpu (`bench/results/2026-10-10-decode-after/`, `ab/` and `probes/`). At `k` = 1 it reads back 8 B instead of 201 KB and uploads nothing; its time against the row path is below the A/B's noise (`ab-k1/` there), so no speedup is claimed. A faster selection would need a kernel that does not take `k` passes, and a machine where the readback costs more than this unified-memory one.

`sample_token` / `sample_token_with_history` order: apply optional `repetition_penalty` (finite, `> 0`), `frequency_penalty` (finite), and `presence_penalty` (finite) to the logit row using token history, then divide by temperature, keep the top `k`, softmax (f64), keep the smallest most-probable prefix whose mass reaches `top_p`, draw. When all penalties are absent or neutral (`repetition_penalty = 1.0`, `frequency_penalty = 0.0`, `presence_penalty = 0.0`), the fast path runs untouched and preserves `ojas_core::rank_logits` tie-breaking. Differences from nanolab's `GPT.generate`, on purpose:

- temperature `0` is greedy (nanolab divides by `max(T, 1e-6)` and always draws);
- top-k is strict, ranked by (logit desc, index asc), so `top_k = 1` is greedy (nanolab keeps every logit tied with the k-th);
- top-p exists (nanolab has none).

Refused: temperature that is negative or not finite, `top_k == 0`, `top_p` outside `(0, 1]`, NaN or `+inf` logits, and a row with no finite logit. `-inf` is a mask. `argmax_token` stays strict and refuses `-inf` as well.

**One greedy rule** (decided 2026-10-10). Every greedy pick is the lowest index of the largest logit, with `+0.0` and `-0.0` one value. `argmax_token` and `Backend::argmax_rows` scan with IEEE `>`; `sample_token` (temperature 0, `top_k = 1`) and `Backend::topk_rows` on every backend rank by `ojas_core::rank_logits`; both give that pick. This is `torch.argmax`'s rule. Until then the sampler and `topk_rows` ranked by `f32::total_cmp`, which puts `+0.0` ahead of a `-0.0` at a lower index, so greedy decode and temperature-0 sampling could pick different ids on that one tie, and tests pinned both rules. The argmax rule won; the sampler's test (`partial_select_keeps_the_full_sort_order_at_qwen_vocab`) and the `topk_rows` tests changed, with the reason in their docs. The `-inf` difference stays on purpose: `argmax_token` and `argmax_rows` refuse it, and the sampler treats it as a mask, so no temperature-0 path is rerouted to `argmax_rows`.

## Scope

Recorded 2026-10-10:

- **Batched static KV (`B >= 1`) is supported; paged KV remains out of scope.** `DeviceDecoder::new_batched` and `KvCache::new_batched` allocate `[B, slots, Hkv, D]` caches per layer and track per-sequence finish masks (`finished()`, `set_finished()`) for `greedy_decode_batch` and `generate_batch` across MHA, GQA, and sliding-window rings. Paged KV for dynamic heterogeneous-length continuous batching remains out of scope.
- **Hybrid (Gated DeltaNet) layers are not decoded in ojas.** These decoders run nanolab's attention block only. On the trait, `chunked_gdn_forward` already takes `GdnInputs::initial_state` and returns `GdnForward::final_state`, but the tape passes `initial_state: None` (whole training sequences), and `causal_conv1d_silu_forward` starts from a zero state and takes no tail. `ojas-qwen35` is a training provider and does not decode. Qwen3.5 decode with carried recurrent and conv state is tessl's (`tessl/src/qwen35.rs`: `gdn_recurrent`, `conv1d_silu` with `state_in` / `state_out`). Hybrid decode stays there; the conv tail and state threading come to the trait with the first ojas decoder for a hybrid model.

## Safety properties

- An all-NaN logit row is `NonFinite`, never token 0.
- The backend's ops refuse non-finite results, so returned logits are finite.
- `KvCache` is per-layer budget-charged tensors, refused as one request; appending past `max_len` is `CapacityExceeded`, never a clamp or overwrite. A cache shaped for another model (heads, layers, window), or longer than `max_seq`, is refused before any position is written.
- `reset` and `truncate` (on both `KvCache` and `DeviceDecoder`) roll back to a prefix; the last token `generate` returns is not in the cache.
