// Whisper encoder, decoder, audio frontend, and alignment kernels (Metal 4).
//
// Invariants (verified by tests/kernel_fast_math.rs and
// tests/shader_index_arithmetic.rs):
// - Compiled with -fmetal-math-mode=fast: every transcendental and division
//   uses `precise::`, and no kernel spells INFINITY, NAN, HUGE_VAL, MAXFLOAT,
//   a self-compare (v != v), a compare with -FLT_MAX, or as_type<float>(NaN).
// - All multi-dimensional buffer offsets are formed in 64-bit `ulong`.
// - Out-of-bounds device token IDs are clamped before reading and write the
//   quiet-NaN bit pattern 0x7fc00000u through a `device uint *` view.

#include <metal_stdlib>
#include "reduce_tree.h"
using namespace metal;

// =============================================================================
// Exact erf GELU (matches PyTorch nn.GELU(approximate='none') and bert.metal)
// =============================================================================

/// erfc(x) to relative error < 1.2e-7 everywhere (Chebyshev fit).
/// |x| is capped at 10, past which erfc is below f32's smallest normal.
static inline float whisper_erfc(float x) {
    const float z = min(fabs(x), 10.0f);
    const float t = precise::divide(1.0f, 1.0f + 0.5f * z);
    const float poly = -z * z - 1.26551223f
        + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
        + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f
        + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
    const float r = t * precise::exp(poly);
    return x >= 0.0f ? r : 2.0f - r;
}

/// Exact erf GELU: 0.5 * x * erfc(-x / sqrt(2)).
static inline float whisper_gelu_erf(float x) {
    return 0.5f * x * whisper_erfc(-x * 0.70710678118654752f);
}

// =============================================================================
// 1. Conv1d k=3 im2col (padding=1, stride=1 or 2) -> [T_out, 3 * C_in]
//
// Columns are ordered as `c * 3 + k` (k in 0..3), matching PyTorch Conv1d
// weight layout `[C_out, C_in, 3]` reshaped `[C_out, 3 * C_in]` with zero
// weight permutation.
//   time_first == 0: x is [C_in, T_in] (Whisper log-mel input to conv1)
//   time_first != 0: x is [T_in, C_in] (conv1 GEMM output input to conv2)
// =============================================================================

template <typename OutT>
static inline void whisper_conv1d_im2col_k3_impl(
    device const float *x,
    device OutT *out,
    uint C_in,
    uint T_in,
    uint T_out,
    uint stride,
    uint time_first,
    uint2 gid)
{
    const ulong col_width = (ulong)C_in * 3ul;
    if ((ulong)gid.x >= col_width || gid.y >= T_out) return;
    const uint c = gid.x / 3u;
    const uint k = gid.x % 3u;
    const long t_in = (long)gid.y * (long)stride + (long)k - 1l;
    float val = 0.0f;
    if (t_in >= 0l && t_in < (long)T_in) {
        const ulong x_idx = (time_first != 0u)
            ? ((ulong)t_in * (ulong)C_in + (ulong)c)
            : ((ulong)c * (ulong)T_in + (ulong)t_in);
        val = x[x_idx];
    }
    out[(ulong)gid.y * col_width + (ulong)gid.x] = OutT(val);
}

kernel void whisper_conv1d_im2col_k3_f32(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &C_in [[buffer(2)]],
    constant uint &T_in [[buffer(3)]],
    constant uint &T_out [[buffer(4)]],
    constant uint &stride [[buffer(5)]],
    constant uint &time_first [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    whisper_conv1d_im2col_k3_impl<float>(x, out, C_in, T_in, T_out, stride, time_first, gid);
}

kernel void whisper_conv1d_im2col_k3_bf16(
    device const float *x [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant uint &C_in [[buffer(2)]],
    constant uint &T_in [[buffer(3)]],
    constant uint &T_out [[buffer(4)]],
    constant uint &stride [[buffer(5)]],
    constant uint &time_first [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    whisper_conv1d_im2col_k3_impl<bfloat>(x, out, C_in, T_in, T_out, stride, time_first, gid);
}

kernel void whisper_conv1d_im2col_k3_f16(
    device const float *x [[buffer(0)]],
    device half *out [[buffer(1)]],
    constant uint &C_in [[buffer(2)]],
    constant uint &T_in [[buffer(3)]],
    constant uint &T_out [[buffer(4)]],
    constant uint &stride [[buffer(5)]],
    constant uint &time_first [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    whisper_conv1d_im2col_k3_impl<half>(x, out, C_in, T_in, T_out, stride, time_first, gid);
}

// =============================================================================
// 2. Bias + Exact erf GELU, Position Add, Token+Pos Embed, Residual Add,
//    and LayerNorm with Narrow Cast Store
// =============================================================================

/// In place: x[r, c] = gelu_erf(x[r, c] + (has_bias ? bias[c] : 0)).
kernel void whisper_bias_gelu_erf_f32(
    device float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &cols [[buffer(3)]],
    constant uint &has_bias [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    const float v = x[idx] + (has_bias != 0u ? bias[gid.x] : 0.0f);
    x[idx] = whisper_gelu_erf(v);
}

template <typename OutT>
static inline void whisper_bias_gelu_erf_cast_impl(
    device const float *x,
    device const float *bias,
    device OutT *out,
    uint rows,
    uint cols,
    uint has_bias,
    uint2 gid)
{
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    const float v = x[idx] + (has_bias != 0u ? bias[gid.x] : 0.0f);
    out[idx] = OutT(whisper_gelu_erf(v));
}

kernel void whisper_bias_gelu_erf_cast_bf16(
    device const float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &cols [[buffer(4)]],
    constant uint &has_bias [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    whisper_bias_gelu_erf_cast_impl<bfloat>(x, bias, out, rows, cols, has_bias, gid);
}

kernel void whisper_bias_gelu_erf_cast_f16(
    device const float *x [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device half *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &cols [[buffer(4)]],
    constant uint &has_bias [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    whisper_bias_gelu_erf_cast_impl<half>(x, bias, out, rows, cols, has_bias, gid);
}

/// In place: x[r, d] += pos[pos_offset + r, d].
kernel void whisper_add_pos_f32(
    device float *x [[buffer(0)]],
    device const float *pos [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &dim [[buffer(3)]],
    constant uint &pos_offset [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dim || gid.y >= rows) return;
    const ulong x_idx = (ulong)gid.y * (ulong)dim + (ulong)gid.x;
    const ulong p_idx = ((ulong)pos_offset + (ulong)gid.y) * (ulong)dim + (ulong)gid.x;
    x[x_idx] += pos[p_idx];
}

/// Decoder token + learned positional embedding:
///   out[r, d] = tok[ids[r], d] + pos[pos_offset + r, d]
/// An out-of-range id >= vocab is clamped to 0 for the load and writes the
/// quiet-NaN bit pattern 0x7fc00000u via a uint pointer (fast-math safe).
kernel void whisper_embed_token_pos_f32(
    device const uint *ids [[buffer(0)]],
    device const float *tok [[buffer(1)]],
    device const float *pos [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant uint &vocab [[buffer(6)]],
    constant uint &pos_offset [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dim || gid.y >= rows) return;
    const uint id = ids[gid.y];
    const bool bad = id >= vocab;
    const ulong t_idx = (ulong)(bad ? 0u : id) * (ulong)dim + (ulong)gid.x;
    const ulong p_idx = ((ulong)pos_offset + (ulong)gid.y) * (ulong)dim + (ulong)gid.x;
    const ulong o_idx = (ulong)gid.y * (ulong)dim + (ulong)gid.x;
    const float v = tok[t_idx] + pos[p_idx];
    device uint *ob = (device uint *)out;
    ob[o_idx] = bad ? 0x7fc00000u : as_type<uint>(v);
}

/// In place: resid[r, d] += y[r, d] + (has_bias ? bias[d] : 0).
kernel void whisper_residual_add_f32(
    device float *resid [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant uint &has_bias [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dim || gid.y >= rows) return;
    const ulong idx = (ulong)gid.y * (ulong)dim + (ulong)gid.x;
    resid[idx] += y[idx] + (has_bias != 0u ? bias[gid.x] : 0.0f);
}

/// Two-pass LayerNorm in f32 storing directly to OutT (bfloat or half).
template <typename OutT>
static inline void whisper_layer_norm_cast_impl(
    device const float *x,
    device const float *w,
    device const float *b,
    device OutT *out,
    threadgroup float *scratch,
    uint rows,
    uint dim,
    float eps,
    uint row,
    uint lid,
    uint sgid,
    uint lane,
    uint tptg)
{
    if (row >= rows) return;
    device const float *xr = x + (ulong)row * (ulong)dim;
    device OutT *o = out + (ulong)row * (ulong)dim;
    float s = 0.0f;
    for (ulong d = lid; d < (ulong)dim; d += tptg) {
        s += xr[d];
    }
    const float mean = precise::divide(reduce_row_add(s, scratch, sgid, lane, tptg), (float)dim);
    float q = 0.0f;
    for (ulong d = lid; d < (ulong)dim; d += tptg) {
        const float c = xr[d] - mean;
        q += c * c;
    }
    const float var = precise::divide(
        reduce_row_add(q, scratch + REDUCE_MAX_SIMDGROUPS, sgid, lane, tptg),
        (float)dim);
    const float inv = precise::rsqrt(var + eps);
    for (ulong d = lid; d < (ulong)dim; d += tptg) {
        const float v = (xr[d] - mean) * inv * w[d] + b[d];
        o[d] = OutT(v);
    }
}

kernel void whisper_layer_norm_cast_bf16(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    whisper_layer_norm_cast_impl<bfloat>(
        x, w, b, out, scratch, rows, dim, eps, row, lid, sgid, lane, tptg);
}

kernel void whisper_layer_norm_cast_f16(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device half *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    whisper_layer_norm_cast_impl<half>(
        x, w, b, out, scratch, rows, dim, eps, row, lid, sgid, lane, tptg);
}

// =============================================================================
// 3. Fused Cross-Attention (D = 64) with Optional Alignment Weight Extraction
//
// Q: [T_q, H, 64] (ElemT), K: [T_enc, H, 64] (ElemT), V: [T_enc, H, 64] (ElemT)
// O: [T_q, H, 64] (float)
// Optional alignment capture:
//   align_head_slots: [H] uint (0xffffffff = skip, slot < n_align = capture)
//   align_out: [n_align, T_q, T_enc] float (post-softmax probabilities)
// Launch: grid (T_q, H, 1), threadgroup (256, 1, 1) = 8 simdgroups of 32 lanes.
// =============================================================================

constant uint WHISPER_CROSS_ATTN_TG = 256u;
constant uint WHISPER_CROSS_ATTN_SG = WHISPER_CROSS_ATTN_TG / 32u;
constant uint WHISPER_CROSS_ATTN_CACHE_MAX = 2048u;

template <typename ElemT>
static inline void whisper_cross_attn_h64_impl(
    device const ElemT *Q,
    device const ElemT *K,
    device const ElemT *V,
    device float *O,
    device const uint *align_head_slots,
    device float *align_out,
    threadgroup float *s_buf,
    threadgroup float *scratch,
    threadgroup float *o_sh,
    uint T_q,
    uint T_enc,
    uint H,
    uint n_align,
    float scale,
    uint write_align,
    uint2 tgpig,
    uint lid,
    uint sgid,
    uint lane,
    uint tptg)
{
    const uint t_q = tgpig.x;
    const uint h = tgpig.y;
    if (t_q >= T_q || h >= H || T_enc == 0u) return;

    const uint n_sg = tptg / 32u;
    const ulong q_base = ((ulong)t_q * (ulong)H + (ulong)h) * 64ul;
    const float q0 = float(Q[q_base + (ulong)lane]);
    const float q1 = float(Q[q_base + (ulong)lane + 32ul]);

    const uint slot = (write_align != 0u) ? align_head_slots[h] : 0xffffffffu;
    const bool do_align = (write_align != 0u) && (slot < n_align);
    const ulong align_base = do_align
        ? (((ulong)slot * (ulong)T_q + (ulong)t_q) * (ulong)T_enc)
        : 0ul;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (T_enc <= WHISPER_CROSS_ATTN_CACHE_MAX) {
        // Fast single-K-pass path: fits all Whisper encoder lengths (T_enc <= 1500).
        for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg) {
            const ulong k_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            const float k0 = float(K[k_off + (ulong)lane]);
            const float k1 = float(K[k_off + (ulong)lane + 32ul]);
            const float dot = simd_sum(q0 * k0 + q1 * k1) * scale;
            if (lane == 0u) {
                s_buf[t_k] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Seed from data (s_buf[0]): no -FLT_MAX or INFINITY needed.
        float local_max = s_buf[0];
        for (ulong t_k = lid; t_k < (ulong)T_enc; t_k += tptg) {
            local_max = max(local_max, s_buf[t_k]);
        }
        const float max_s = reduce_row_max(local_max, scratch, sgid, lane, tptg);

        float local_sum = 0.0f;
        for (ulong t_k = lid; t_k < (ulong)T_enc; t_k += tptg) {
            const float w = precise::exp(s_buf[t_k] - max_s);
            s_buf[t_k] = w;
            local_sum += w;
        }
        const float sum_w = reduce_row_add(
            local_sum, scratch + REDUCE_MAX_SIMDGROUPS, sgid, lane, tptg);
        const float inv_sum = precise::divide(1.0f, sum_w);

        for (ulong t_k = lid; t_k < (ulong)T_enc; t_k += tptg) {
            const float p = s_buf[t_k] * inv_sum;
            s_buf[t_k] = p;
            if (do_align) {
                align_out[align_base + t_k] = p;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg) {
            const float p = s_buf[t_k];
            const ulong v_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            acc0 += p * float(V[v_off + (ulong)lane]);
            acc1 += p * float(V[v_off + (ulong)lane + 32ul]);
        }
    } else {
        // General path for arbitrary T_enc > 2048: three streaming passes over K.
        const ulong k0_off = (ulong)h * 64ul;
        const float dot0 = simd_sum(
            q0 * float(K[k0_off + (ulong)lane]) +
            q1 * float(K[k0_off + (ulong)lane + 32ul])) * scale;
        float sg_max = dot0;
        for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg) {
            const ulong k_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            const float dot = simd_sum(
                q0 * float(K[k_off + (ulong)lane]) +
                q1 * float(K[k_off + (ulong)lane + 32ul])) * scale;
            sg_max = max(sg_max, dot);
        }
        const float max_s = reduce_row_max(sg_max, scratch, sgid, lane, tptg);

        float sg_sum = 0.0f;
        for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg) {
            const ulong k_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            const float dot = simd_sum(
                q0 * float(K[k_off + (ulong)lane]) +
                q1 * float(K[k_off + (ulong)lane + 32ul])) * scale;
            sg_sum += precise::exp(dot - max_s);
        }
        const float lane_sum = (lane == 0u) ? sg_sum : 0.0f;
        const float sum_w = reduce_row_add(
            lane_sum, scratch + REDUCE_MAX_SIMDGROUPS, sgid, lane, tptg);
        const float inv_sum = precise::divide(1.0f, sum_w);

        for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg) {
            const ulong k_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            const float dot = simd_sum(
                q0 * float(K[k_off + (ulong)lane]) +
                q1 * float(K[k_off + (ulong)lane + 32ul])) * scale;
            const float p = precise::exp(dot - max_s) * inv_sum;
            if (do_align && lane == 0u) {
                align_out[align_base + t_k] = p;
            }
            const ulong v_off = (t_k * (ulong)H + (ulong)h) * 64ul;
            acc0 += p * float(V[v_off + (ulong)lane]);
            acc1 += p * float(V[v_off + (ulong)lane + 32ul]);
        }
    }

    o_sh[sgid * 64u + lane] = acc0;
    o_sh[sgid * 64u + lane + 32u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 64u) {
        float out_v = 0.0f;
        for (uint s = 0u; s < n_sg; ++s) {
            out_v += o_sh[s * 64u + lid];
        }
        O[q_base + (ulong)lid] = out_v;
    }
}

kernel void whisper_cross_attn_h64_f32(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint *align_head_slots [[buffer(4)]],
    device float *align_out [[buffer(5)]],
    constant uint &T_q [[buffer(6)]],
    constant uint &T_enc [[buffer(7)]],
    constant uint &H [[buffer(8)]],
    constant uint &n_align [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &write_align [[buffer(11)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    threadgroup float s_buf[WHISPER_CROSS_ATTN_CACHE_MAX];
    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    threadgroup float o_sh[WHISPER_CROSS_ATTN_SG * 64u];
    whisper_cross_attn_h64_impl<float>(
        Q, K, V, O, align_head_slots, align_out, s_buf, scratch, o_sh,
        T_q, T_enc, H, n_align, scale, write_align,
        tgpig, tpitg.x, sgid, lane, tptg.x);
}

kernel void whisper_cross_attn_h64_bf16(
    device const bfloat *Q [[buffer(0)]],
    device const bfloat *K [[buffer(1)]],
    device const bfloat *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint *align_head_slots [[buffer(4)]],
    device float *align_out [[buffer(5)]],
    constant uint &T_q [[buffer(6)]],
    constant uint &T_enc [[buffer(7)]],
    constant uint &H [[buffer(8)]],
    constant uint &n_align [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &write_align [[buffer(11)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    threadgroup float s_buf[WHISPER_CROSS_ATTN_CACHE_MAX];
    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    threadgroup float o_sh[WHISPER_CROSS_ATTN_SG * 64u];
    whisper_cross_attn_h64_impl<bfloat>(
        Q, K, V, O, align_head_slots, align_out, s_buf, scratch, o_sh,
        T_q, T_enc, H, n_align, scale, write_align,
        tgpig, tpitg.x, sgid, lane, tptg.x);
}

kernel void whisper_cross_attn_h64_f16(
    device const half *Q [[buffer(0)]],
    device const half *K [[buffer(1)]],
    device const half *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device const uint *align_head_slots [[buffer(4)]],
    device float *align_out [[buffer(5)]],
    constant uint &T_q [[buffer(6)]],
    constant uint &T_enc [[buffer(7)]],
    constant uint &H [[buffer(8)]],
    constant uint &n_align [[buffer(9)]],
    constant float &scale [[buffer(10)]],
    constant uint &write_align [[buffer(11)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    threadgroup float s_buf[WHISPER_CROSS_ATTN_CACHE_MAX];
    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    threadgroup float o_sh[WHISPER_CROSS_ATTN_SG * 64u];
    whisper_cross_attn_h64_impl<half>(
        Q, K, V, O, align_head_slots, align_out, s_buf, scratch, o_sh,
        T_q, T_enc, H, n_align, scale, write_align,
        tgpig, tpitg.x, sgid, lane, tptg.x);
}

// =============================================================================
// 4. GPU Log-Mel Spectrogram (400-pt STFT power + Slaney mel + log10 + norm)
// =============================================================================

/// 400-pt real DFT power spectrum:
///   power[t, k] = |sum_{n=0}^{399} padded_pcm[t * hop + n] * window[n] * e^{-i 2pi k n / 400}|^2
/// for t in 0..n_frames, k in 0..201.
/// Launch: grid (n_frames, 1, 1), threadgroup (256, 1, 1).
kernel void whisper_stft_power_f32(
    device const float *padded_pcm [[buffer(0)]],
    device const float *window [[buffer(1)]],
    device float *power [[buffer(2)]],
    constant uint &n_frames [[buffer(3)]],
    constant uint &hop [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    if (t >= n_frames) return;

    threadgroup float x_sh[400];
    threadgroup float cos_sh[400];
    threadgroup float sin_sh[400];

    const ulong frame_base = (ulong)t * (ulong)hop;
    // 2 * pi / 400
    constexpr float STEP = 0.01570796326794896619f;

    for (uint n = lid; n < 400u; n += tptg) {
        x_sh[n] = padded_pcm[frame_base + (ulong)n] * window[n];
        if (n == 0u) {
            cos_sh[n] = 1.0f;
            sin_sh[n] = 0.0f;
        } else if (n == 100u) {
            cos_sh[n] = 0.0f;
            sin_sh[n] = 1.0f;
        } else if (n == 200u) {
            cos_sh[n] = -1.0f;
            sin_sh[n] = 0.0f;
        } else if (n == 300u) {
            cos_sh[n] = 0.0f;
            sin_sh[n] = -1.0f;
        } else {
            const float ang = (float)n * STEP;
            cos_sh[n] = precise::cos(ang);
            sin_sh[n] = precise::sin(ang);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 201u) {
        const uint k = lid;
        float re = 0.0f;
        float im = 0.0f;
        uint m = 0u;
        for (uint n = 0u; n < 400u; ++n) {
            const float xn = x_sh[n];
            re += xn * cos_sh[m];
            im -= xn * sin_sh[m];
            m += k;
            if (m >= 400u) {
                m -= 400u;
            }
        }
        power[(ulong)t * 201ul + (ulong)k] = re * re + im * im;
    }
}

/// Slaney mel projection + log10(max(val, 1e-10)) + per-block max reduction.
///   mel[m, t] = log10(max(sum_{k=0}^{200} mel_filters[m, k] * power[t, k], 1e-10))
/// Launch: grid (frame_blocks, n_mels, 1), threadgroup (256, 1, 1)
/// where frame_blocks = ceil(n_frames / 256).
kernel void whisper_mel_proj_log10_f32(
    device const float *power [[buffer(0)]],
    device const float *mel_filters [[buffer(1)]],
    device float *mel [[buffer(2)]],
    device float *partial_max [[buffer(3)]],
    constant uint &n_frames [[buffer(4)]],
    constant uint &n_mels [[buffer(5)]],
    constant uint &frame_blocks [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    const uint blk = tgpig.x;
    const uint m = tgpig.y;
    const uint lid = tpitg.x;
    const uint tg_w = tptg.x;
    if (blk >= frame_blocks || m >= n_mels) return;

    threadgroup float mf_sh[201];
    threadgroup float scratch[REDUCE_MAX_SIMDGROUPS];
    threadgroup float first_lv;

    const ulong mf_base = (ulong)m * 201ul;
    for (uint k = lid; k < 201u; k += tg_w) {
        mf_sh[k] = mel_filters[mf_base + (ulong)k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong t = (ulong)blk * (ulong)tg_w + (ulong)lid;
    float lv = 0.0f;
    if (t < (ulong)n_frames) {
        const ulong p_base = t * 201ul;
        float acc = 0.0f;
        for (uint k = 0u; k < 201u; ++k) {
            acc += mf_sh[k] * power[p_base + (ulong)k];
        }
        lv = precise::log10(max(acc, 1.0e-10f));
        mel[(ulong)m * (ulong)n_frames + t] = lv;
    }
    // Every launched block has blk * tg_w < n_frames, so lid == 0 is always active.
    if (lid == 0u) {
        first_lv = lv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float my_lv = (t < (ulong)n_frames) ? lv : first_lv;
    const float tg_max = reduce_row_max(my_lv, scratch, sgid, lane, tg_w);
    if (lid == 0u) {
        partial_max[(ulong)m * (ulong)frame_blocks + (ulong)blk] = tg_max;
    }
}

/// Reduce partial_max[0..n_blocks] into global_max[0] (single threadgroup).
kernel void whisper_mel_global_max_f32(
    device const float *partial_max [[buffer(0)]],
    device float *global_max [[buffer(1)]],
    constant uint &n_blocks [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    if (n_blocks == 0u) return;
    threadgroup float scratch[REDUCE_MAX_SIMDGROUPS];
    float local_max = partial_max[0];
    for (ulong i = lid; i < (ulong)n_blocks; i += tptg) {
        local_max = max(local_max, partial_max[i]);
    }
    const float gmax = reduce_row_max(local_max, scratch, sgid, lane, tptg);
    if (lid == 0u) {
        global_max[0] = gmax;
    }
}

/// Dynamic range clamp + Whisper normalization:
///   mel[m, t] = (max(mel[m, t], global_max[0] - 8.0) + 4.0) / 4.0
kernel void whisper_mel_clamp_norm_f32(
    device float *mel [[buffer(0)]],
    device const float *global_max [[buffer(1)]],
    constant uint &n_frames [[buffer(2)]],
    constant uint &n_mels [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= n_frames || gid.y >= n_mels) return;
    const float floor_v = global_max[0] - 8.0f;
    const ulong idx = (ulong)gid.y * (ulong)n_frames + (ulong)gid.x;
    mel[idx] = (max(mel[idx], floor_v) + 4.0f) * 0.25f;
}

// =============================================================================
// 5. GPU Alignment Post-Processing (Z-Score + 1D Median Filter + Head Mean)
//
// Input:  weights [n_align, n_tok, n_frames] (float)
// Output: out     [n_tok, n_frames]          (float)
//
// Per (head, tok) row across 0..n_frames:
//   mean = sum(w) / n_frames
//   var  = sum((w - mean)^2) / n_frames   (unbiased = false)
//   z[f] = (var > 1e-12) ? (w[f] - mean) * rsqrt(var) : 0.0
//   med[f] = median over k in [-half..=half] of z[clamp(f + k, 0, n_frames - 1)]
// Then out[tok, f] = (1 / n_align) * sum_{h=0}^{n_align-1} med[h, tok, f].
// Launch: grid (n_tok, 1, 1), threadgroup (tptg, 1, 1) with tptg <= REDUCE_MAX_TG.
// =============================================================================

constant uint WHISPER_ALIGN_CACHE_MAX = 2048u;
constant uint WHISPER_ALIGN_MAX_MEDFILT = 15u;

kernel void whisper_align_zscore_median_mean_f32(
    device const float *weights [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &n_align [[buffer(2)]],
    constant uint &n_tok [[buffer(3)]],
    constant uint &n_frames [[buffer(4)]],
    constant uint &medfilt_width [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    if (tok >= n_tok || n_align == 0u || n_frames == 0u) return;

    const uint width = min(medfilt_width, WHISPER_ALIGN_MAX_MEDFILT);
    const uint half_w = width / 2u;
    const ulong out_base = (ulong)tok * (ulong)n_frames;

    for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
        out[out_base + f] = 0.0f;
    }

    threadgroup float scratch[2u * REDUCE_MAX_SIMDGROUPS];
    threadgroup float z_sh[WHISPER_ALIGN_CACHE_MAX];

    const float inv_frames = precise::divide(1.0f, (float)n_frames);
    const long max_idx = (long)n_frames - 1l;

    for (uint h = 0u; h < n_align; ++h) {
        const ulong row_base = ((ulong)h * (ulong)n_tok + (ulong)tok) * (ulong)n_frames;

        float s = 0.0f;
        for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
            s += weights[row_base + f];
        }
        const float mean = reduce_row_add(s, scratch, sgid, lane, tptg) * inv_frames;

        float q = 0.0f;
        for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
            const float c = weights[row_base + f] - mean;
            q += c * c;
        }
        const float var = reduce_row_add(
            q, scratch + REDUCE_MAX_SIMDGROUPS, sgid, lane, tptg) * inv_frames;
        const float inv_std = (var > 1.0e-12f) ? precise::rsqrt(var) : 0.0f;

        if (n_frames <= WHISPER_ALIGN_CACHE_MAX) {
            for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
                z_sh[f] = (weights[row_base + f] - mean) * inv_std;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
                float win[WHISPER_ALIGN_MAX_MEDFILT];
                for (uint k = 0u; k < width; ++k) {
                    const long idx = clamp((long)f + (long)k - (long)half_w, 0l, max_idx);
                    win[k] = z_sh[(uint)idx];
                }
                for (uint i = 1u; i < width; ++i) {
                    const float key = win[i];
                    uint j = i;
                    while (j > 0u && win[j - 1u] > key) {
                        win[j] = win[j - 1u];
                        --j;
                    }
                    win[j] = key;
                }
                out[out_base + f] += win[half_w];
            }
        } else {
            for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
                float win[WHISPER_ALIGN_MAX_MEDFILT];
                for (uint k = 0u; k < width; ++k) {
                    const long idx = clamp((long)f + (long)k - (long)half_w, 0l, max_idx);
                    win[k] = (weights[row_base + (ulong)idx] - mean) * inv_std;
                }
                for (uint i = 1u; i < width; ++i) {
                    const float key = win[i];
                    uint j = i;
                    while (j > 0u && win[j - 1u] > key) {
                        win[j] = win[j - 1u];
                        --j;
                    }
                    win[j] = key;
                }
                out[out_base + f] += win[half_w];
            }
        }
        // Barrier before the next head iteration reuses `scratch` and `z_sh`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_align = precise::divide(1.0f, (float)n_align);
    for (ulong f = lid; f < (ulong)n_frames; f += tptg) {
        out[out_base + f] *= inv_align;
    }
}
