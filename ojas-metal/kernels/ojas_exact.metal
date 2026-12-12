// Fixed-order, ascending-index, no-FMA `f32` kernels for `MetalBackend`
// under `Numerics::Exact`.
//
// Compiled with `-ffp-contract=off -fmetal-math-mode=safe`.
// Every reduction walks its index in strictly ascending order (`0, 1, 2, ...`)
// on a single thread per output element (or per row), with:
//   - NO fused multiply-add (`fma` / `fmaf` forbidden)
//   - NO atomic accumulation (`atomic_fetch_add` forbidden; status fault flags
//     use `atomic_store_explicit` only, matching `ojas_backend.metal`)
//   - NO cross-thread SIMD/threadgroup tree reductions (`simd_sum` forbidden)
//
// Apple GPU subnormal boundary: Apple GPUs flush `f32` subnormals to zero
// (operands, products, partial sums, and results) regardless of compiler flags.
// Bit-identity with CPU `Exact` holds on all normal values; subnormal
// divergences are classified as flushed-to-zero by `ojas_metal::exact`.
//
// Status words match `ojas_backend.metal`:
//   word 0 (`EXACT_ST_IN`): non-finite input encountered
//   word 1 (`EXACT_ST_OUT`): non-finite output produced
#include <metal_stdlib>
using namespace metal;

#define EXACT_ST_IN 0u
#define EXACT_ST_OUT 1u
#define EXACT_NO_IGNORE 0xffffffffu

static inline void exact_flag(device atomic_uint *st, uint word)
{
    atomic_store_explicit(&st[word], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Reductions: reduce_sum, reduce_mean, and their backwards
// ---------------------------------------------------------------------------

/// One thread per output element `(o, i)` of `[outer, inner]`, summing
/// `x[o, a, i]` in strictly ascending `a = 0..axis_len`.
kernel void ojas_exact_reduce_axis_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &outer [[buffer(2)]],
    constant uint &axis_len [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &use_mean [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint out_idx [[thread_position_in_grid]])
{
    const uint total = outer * inner;
    if (out_idx >= total) return;
    const uint o = out_idx / inner;
    const uint i = out_idx % inner;
    const uint base = o * axis_len * inner + i;
    float sum = 0.0f;
    for (uint a = 0u; a < axis_len; ++a) {
        const float v = x[base + a * inner];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        sum = sum + v;
    }
    const float r = use_mean ? (sum / float(axis_len)) : sum;
    y[out_idx] = r;
    if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
}

/// Backward of `ojas_exact_reduce_axis_f32`: one thread per element of
/// `[outer, axis_len, inner]`.
kernel void ojas_exact_reduce_axis_bwd_f32(
    device const float *g [[buffer(0)]],
    device float *dx [[buffer(1)]],
    constant uint &outer [[buffer(2)]],
    constant uint &axis_len [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &use_mean [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    const uint total = outer * axis_len * inner;
    if (idx >= total) return;
    const uint i = idx % inner;
    const uint o = idx / (axis_len * inner);
    const float gv = g[o * inner + i];
    if (!isfinite(gv)) exact_flag(st, EXACT_ST_IN);
    const float r = use_mean ? (gv / float(axis_len)) : gv;
    dx[idx] = r;
    if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
}

// ---------------------------------------------------------------------------
// Softmax forward and backward
// ---------------------------------------------------------------------------

/// One thread per row of `[rows, dim]`: ascending max, ascending `exp(x - max)`
/// sum, and elementwise division.
kernel void ojas_exact_softmax_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &dim [[buffer(3)]],
    device atomic_uint *st [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float mx = -INFINITY;
    for (uint j = 0u; j < dim; ++j) {
        const float v = x[base + j];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float e = precise::exp(x[base + j] - mx);
        y[base + j] = e;
        sum = sum + e;
    }
    if (!isfinite(sum) || !(sum > 0.0f)) exact_flag(st, EXACT_ST_OUT);
    for (uint j = 0u; j < dim; ++j) {
        const float r = y[base + j] / sum;
        y[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// One thread per row of `[rows, dim]`: ascending `dot = sum_j (y_j * gy_j)`,
/// then `dx_j = y_j * (gy_j - dot)`.
kernel void ojas_exact_softmax_bwd_f32(
    device const float *y [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *dx [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    device atomic_uint *st [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float dot = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float p = y[base + j];
        const float g = gy[base + j];
        if (!isfinite(p) || !isfinite(g)) exact_flag(st, EXACT_ST_IN);
        dot = dot + (p * g);
    }
    for (uint j = 0u; j < dim; ++j) {
        const float r = y[base + j] * (gy[base + j] - dot);
        dx[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

// ---------------------------------------------------------------------------
// Norms: RMSNorm, LayerNorm, GroupNorm
// ---------------------------------------------------------------------------

/// One thread per row of `[rows, dim]`: ascending sum of squares, exact
/// `inv = 1 / sqrt(sum / dim + eps)`, then `y[j] = (x[j] * inv) * w[j]`.
kernel void ojas_exact_rms_norm_fwd_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float sum_sq = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float v = x[base + j];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        sum_sq = sum_sq + (v * v);
    }
    const float inv = 1.0f / precise::sqrt(sum_sq / float(dim) + eps);
    if (!isfinite(inv)) exact_flag(st, EXACT_ST_OUT);
    for (uint j = 0u; j < dim; ++j) {
        const float wv = w[j];
        if (!isfinite(wv)) exact_flag(st, EXACT_ST_IN);
        const float r = (x[base + j] * inv) * wv;
        y[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// RMSNorm backward `dx`: one thread per row of `[rows, dim]`.
kernel void ojas_exact_rms_norm_bwd_dx_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *gy [[buffer(2)]],
    device float *dx [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float sum_sq = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float v = x[base + j];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        sum_sq = sum_sq + (v * v);
    }
    const float inv = 1.0f / precise::sqrt(sum_sq / float(dim) + eps);
    const float inv3 = inv * inv * inv;
    float dot = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float g = gy[base + j];
        const float wv = w[j];
        if (!isfinite(g) || !isfinite(wv)) exact_flag(st, EXACT_ST_IN);
        dot = dot + ((g * wv) * x[base + j]);
    }
    const float scale = (dot / float(dim)) * inv3;
    for (uint j = 0u; j < dim; ++j) {
        const float r = (gy[base + j] * w[j]) * inv - x[base + j] * scale;
        dx[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// RMSNorm backward `dw`: one thread per weight column `j = 0..dim`, summing
/// over ascending rows `r = 0..rows`.
kernel void ojas_exact_rms_norm_bwd_dw_f32(
    device const float *x [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *dw [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= dim) return;
    float acc = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        const uint base = r * dim;
        float sum_sq = 0.0f;
        for (uint j = 0u; j < dim; ++j) {
            const float v = x[base + j];
            sum_sq = sum_sq + (v * v);
        }
        const float inv = 1.0f / precise::sqrt(sum_sq / float(dim) + eps);
        acc = acc + (gy[base + col] * (x[base + col] * inv));
    }
    dw[col] = acc;
    if (!isfinite(acc)) exact_flag(st, EXACT_ST_OUT);
}

/// LayerNorm forward: one thread per row of `[rows, dim]`.
kernel void ojas_exact_layer_norm_fwd_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float sum = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float v = x[base + j];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        sum = sum + v;
    }
    const float mean = sum / float(dim);
    float var_sum = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float d = x[base + j] - mean;
        var_sum = var_sum + (d * d);
    }
    const float rstd = 1.0f / precise::sqrt(var_sum / float(dim) + eps);
    if (!isfinite(rstd)) exact_flag(st, EXACT_ST_OUT);
    for (uint j = 0u; j < dim; ++j) {
        const float wv = w[j];
        const float bv = b[j];
        if (!isfinite(wv) || !isfinite(bv)) exact_flag(st, EXACT_ST_IN);
        const float xhat = (x[base + j] - mean) * rstd;
        const float r = xhat * wv + bv;
        y[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// LayerNorm backward `dx`: one thread per row of `[rows, dim]`.
kernel void ojas_exact_layer_norm_bwd_dx_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device const float *gy [[buffer(3)]],
    device float *dx [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &dim [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    device atomic_uint *st [[buffer(8)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * dim;
    float sum = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float v = x[base + j];
        if (!isfinite(v) || !isfinite(w[j]) || !isfinite(b[j]) || !isfinite(gy[base + j])) {
            exact_flag(st, EXACT_ST_IN);
        }
        sum = sum + v;
    }
    const float mean = sum / float(dim);
    float var_sum = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float d = x[base + j] - mean;
        var_sum = var_sum + (d * d);
    }
    const float rstd = 1.0f / precise::sqrt(var_sum / float(dim) + eps);
    float mean_dxhat = 0.0f;
    float mean_dxhat_xhat = 0.0f;
    for (uint j = 0u; j < dim; ++j) {
        const float xhat = (x[base + j] - mean) * rstd;
        const float dxhat = gy[base + j] * w[j];
        mean_dxhat = mean_dxhat + dxhat;
        mean_dxhat_xhat = mean_dxhat_xhat + (dxhat * xhat);
    }
    mean_dxhat = mean_dxhat / float(dim);
    mean_dxhat_xhat = mean_dxhat_xhat / float(dim);
    for (uint j = 0u; j < dim; ++j) {
        const float xhat = (x[base + j] - mean) * rstd;
        const float dxhat = gy[base + j] * w[j];
        const float r = rstd * ((dxhat - mean_dxhat) - (xhat * mean_dxhat_xhat));
        dx[base + j] = r;
        if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// LayerNorm backward `dw` and `db`: one thread per column `col = 0..dim`,
/// ascending over rows `r = 0..rows`.
kernel void ojas_exact_layer_norm_bwd_dwb_f32(
    device const float *x [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *dw [[buffer(2)]],
    device float *db [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= dim) return;
    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        const uint base = r * dim;
        float sum = 0.0f;
        for (uint j = 0u; j < dim; ++j) {
            sum = sum + x[base + j];
        }
        const float mean = sum / float(dim);
        float var_sum = 0.0f;
        for (uint j = 0u; j < dim; ++j) {
            const float d = x[base + j] - mean;
            var_sum = var_sum + (d * d);
        }
        const float rstd = 1.0f / precise::sqrt(var_sum / float(dim) + eps);
        const float xhat = (x[base + col] - mean) * rstd;
        const float g = gy[base + col];
        acc_w = acc_w + (g * xhat);
        acc_b = acc_b + g;
    }
    dw[col] = acc_w;
    db[col] = acc_b;
    if (!isfinite(acc_w) || !isfinite(acc_b)) exact_flag(st, EXACT_ST_OUT);
}

/// GroupNorm forward: one thread per `(batch, group)` row of `[rows, width]`
/// where `width = per_group * spatial`.
kernel void ojas_exact_group_norm_fwd_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *b [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    constant uint &spatial [[buffer(6)]],
    constant uint &per_group [[buffer(7)]],
    constant uint &groups [[buffer(8)]],
    constant float &eps [[buffer(9)]],
    device atomic_uint *st [[buffer(10)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * width;
    float sum = 0.0f;
    for (uint j = 0u; j < width; ++j) {
        const float v = x[base + j];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        sum = sum + v;
    }
    const float mean = sum / float(width);
    float var_sum = 0.0f;
    for (uint j = 0u; j < width; ++j) {
        const float d = x[base + j] - mean;
        var_sum = var_sum + (d * d);
    }
    const float rstd = 1.0f / precise::sqrt(var_sum / float(width) + eps);
    if (!isfinite(rstd)) exact_flag(st, EXACT_ST_OUT);
    const uint first_c = (row % groups) * per_group;
    for (uint pc = 0u; pc < per_group; ++pc) {
        const float wv = w[first_c + pc];
        const float bv = b[first_c + pc];
        if (!isfinite(wv) || !isfinite(bv)) exact_flag(st, EXACT_ST_IN);
        const uint pbase = base + pc * spatial;
        for (uint s = 0u; s < spatial; ++s) {
            const float xhat = (x[pbase + s] - mean) * rstd;
            const float r = xhat * wv + bv;
            y[pbase + s] = r;
            if (!isfinite(r)) exact_flag(st, EXACT_ST_OUT);
        }
    }
}

// ---------------------------------------------------------------------------
// Attention forward and backward (causal SDPA and general attention)
// ---------------------------------------------------------------------------

static inline bool exact_attn_allowed(
    uint q_pos,
    uint k_pos,
    uint kv_limit,
    uint causal,
    uint window)
{
    if (k_pos >= kv_limit) return false;
    if (causal != 0u) {
        if (k_pos > q_pos) return false;
        if (window != 0u && q_pos >= window && k_pos < (q_pos + 1u - window)) {
            return false;
        }
    } else if (window != 0u) {
        const uint r = window - 1u;
        if (k_pos + r < q_pos || k_pos > q_pos + r) return false;
    }
    return true;
}

/// Fixed-order ascending attention forward: one thread per `(b, h, qi)`.
kernel void ojas_exact_attn_fwd_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device const uint *lens [[buffer(4)]],
    device float *out [[buffer(5)]],
    device float *lse [[buffer(6)]],
    constant uint &batch [[buffer(7)]],
    constant uint &heads [[buffer(8)]],
    constant uint &kv_heads [[buffer(9)]],
    constant uint &q_len [[buffer(10)]],
    constant uint &kv_len [[buffer(11)]],
    constant uint &d [[buffer(12)]],
    constant uint &causal [[buffer(13)]],
    constant uint &window [[buffer(14)]],
    constant uint &has_bias [[buffer(15)]],
    constant uint &bias_b_stride [[buffer(16)]],
    constant uint &bias_h_stride [[buffer(17)]],
    constant uint &has_lens [[buffer(18)]],
    constant float &scale [[buffer(19)]],
    device atomic_uint *st [[buffer(20)]],
    uint row [[thread_position_in_grid]])
{
    const uint total_rows = batch * heads * q_len;
    if (row >= total_rows) return;
    const uint qi = row % q_len;
    const uint bh = row / q_len;
    const uint h = bh % heads;
    const uint b = bh / heads;
    const uint kvh = h / (heads / kv_heads);
    const uint kv_limit = (has_lens != 0u) ? min(lens[b], kv_len) : kv_len;

    const uint q_base = ((b * heads + h) * q_len + qi) * d;
    const uint kv_head_base = (b * kv_heads + kvh) * kv_len * d;
    const uint bias_base = (has_bias != 0u)
        ? (b * bias_b_stride + h * bias_h_stride + qi * kv_len)
        : 0u;

    // Pass 1: ascending max score over allowed keys.
    float mx = -INFINITY;
    for (uint ki = 0u; ki < kv_len; ++ki) {
        if (!exact_attn_allowed(qi, ki, kv_limit, causal, window)) continue;
        const uint k_base = kv_head_base + ki * d;
        float dot = 0.0f;
        for (uint di = 0u; di < d; ++di) {
            const float qv = q[q_base + di];
            const float kv = k[k_base + di];
            if (!isfinite(qv) || !isfinite(kv)) exact_flag(st, EXACT_ST_IN);
            dot = dot + (qv * kv);
        }
        float s = dot * scale;
        if (has_bias != 0u) {
            const float bv = bias[bias_base + ki];
            if (!isfinite(bv)) exact_flag(st, EXACT_ST_IN);
            s = s + bv;
        }
        if (s > mx) mx = s;
    }

    // Pass 2: ascending exp sum over allowed keys.
    float sum = 0.0f;
    for (uint ki = 0u; ki < kv_len; ++ki) {
        if (!exact_attn_allowed(qi, ki, kv_limit, causal, window)) continue;
        const uint k_base = kv_head_base + ki * d;
        float dot = 0.0f;
        for (uint di = 0u; di < d; ++di) {
            dot = dot + (q[q_base + di] * k[k_base + di]);
        }
        float s = dot * scale;
        if (has_bias != 0u) s = s + bias[bias_base + ki];
        sum = sum + precise::exp(s - mx);
    }

    const float row_lse = mx + precise::log(sum);
    lse[row] = row_lse;
    if (!isfinite(row_lse)) exact_flag(st, EXACT_ST_OUT);

    // Pass 3: ascending weighted sum over allowed values for each output dim.
    for (uint di = 0u; di < d; ++di) {
        float acc = 0.0f;
        for (uint ki = 0u; ki < kv_len; ++ki) {
            if (!exact_attn_allowed(qi, ki, kv_limit, causal, window)) continue;
            const uint k_base = kv_head_base + ki * d;
            float dot = 0.0f;
            for (uint dj = 0u; dj < d; ++dj) {
                dot = dot + (q[q_base + dj] * k[k_base + dj]);
            }
            float s = dot * scale;
            if (has_bias != 0u) s = s + bias[bias_base + ki];
            const float prob = precise::exp(s - mx) / sum;
            const float vv = v[k_base + di];
            if (!isfinite(vv)) exact_flag(st, EXACT_ST_IN);
            acc = acc + (prob * vv);
        }
        out[q_base + di] = acc;
        if (!isfinite(acc)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// Fixed-order ascending attention backward `dQ`: one thread per `(b, h, qi)`.
kernel void ojas_exact_attn_bwd_dq_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *out [[buffer(3)]],
    device const float *lse [[buffer(4)]],
    device const float *dout [[buffer(5)]],
    device const float *bias [[buffer(6)]],
    device const uint *lens [[buffer(7)]],
    device float *dq [[buffer(8)]],
    constant uint &batch [[buffer(9)]],
    constant uint &heads [[buffer(10)]],
    constant uint &kv_heads [[buffer(11)]],
    constant uint &q_len [[buffer(12)]],
    constant uint &kv_len [[buffer(13)]],
    constant uint &d [[buffer(14)]],
    constant uint &causal [[buffer(15)]],
    constant uint &window [[buffer(16)]],
    constant uint &has_bias [[buffer(17)]],
    constant uint &bias_b_stride [[buffer(18)]],
    constant uint &bias_h_stride [[buffer(19)]],
    constant uint &has_lens [[buffer(20)]],
    constant float &scale [[buffer(21)]],
    device atomic_uint *st [[buffer(22)]],
    uint row [[thread_position_in_grid]])
{
    const uint total_rows = batch * heads * q_len;
    if (row >= total_rows) return;
    const uint qi = row % q_len;
    const uint bh = row / q_len;
    const uint h = bh % heads;
    const uint b = bh / heads;
    const uint kvh = h / (heads / kv_heads);
    const uint kv_limit = (has_lens != 0u) ? min(lens[b], kv_len) : kv_len;

    const uint q_base = ((b * heads + h) * q_len + qi) * d;
    const uint kv_head_base = (b * kv_heads + kvh) * kv_len * d;
    const uint bias_base = (has_bias != 0u)
        ? (b * bias_b_stride + h * bias_h_stride + qi * kv_len)
        : 0u;
    const float row_lse = lse[row];
    if (!isfinite(row_lse)) exact_flag(st, EXACT_ST_IN);

    float delta = 0.0f;
    for (uint di = 0u; di < d; ++di) {
        const float ov = out[q_base + di];
        const float gov = dout[q_base + di];
        if (!isfinite(ov) || !isfinite(gov)) exact_flag(st, EXACT_ST_IN);
        delta = delta + (ov * gov);
    }

    for (uint di = 0u; di < d; ++di) {
        float acc = 0.0f;
        for (uint ki = 0u; ki < kv_len; ++ki) {
            if (!exact_attn_allowed(qi, ki, kv_limit, causal, window)) continue;
            const uint k_base = kv_head_base + ki * d;
            float dot = 0.0f;
            float dp = 0.0f;
            for (uint dj = 0u; dj < d; ++dj) {
                dot = dot + (q[q_base + dj] * k[k_base + dj]);
                dp = dp + (dout[q_base + dj] * v[k_base + dj]);
            }
            float s = dot * scale;
            if (has_bias != 0u) s = s + bias[bias_base + ki];
            const float prob = precise::exp(s - row_lse);
            const float ds = (prob * (dp - delta)) * scale;
            acc = acc + (ds * k[k_base + di]);
        }
        dq[q_base + di] = acc;
        if (!isfinite(acc)) exact_flag(st, EXACT_ST_OUT);
    }
}

/// Fixed-order ascending attention backward `dK` and `dV`: one thread per
/// `(b, kvh, ki)`, summing over ascending GQA query heads and ascending `qi`.
kernel void ojas_exact_attn_bwd_dkv_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *out [[buffer(3)]],
    device const float *lse [[buffer(4)]],
    device const float *dout [[buffer(5)]],
    device const float *bias [[buffer(6)]],
    device const uint *lens [[buffer(7)]],
    device float *dk [[buffer(8)]],
    device float *dv [[buffer(9)]],
    constant uint &batch [[buffer(10)]],
    constant uint &heads [[buffer(11)]],
    constant uint &kv_heads [[buffer(12)]],
    constant uint &q_len [[buffer(13)]],
    constant uint &kv_len [[buffer(14)]],
    constant uint &d [[buffer(15)]],
    constant uint &causal [[buffer(16)]],
    constant uint &window [[buffer(17)]],
    constant uint &has_bias [[buffer(18)]],
    constant uint &bias_b_stride [[buffer(19)]],
    constant uint &bias_h_stride [[buffer(20)]],
    constant uint &has_lens [[buffer(21)]],
    constant float &scale [[buffer(22)]],
    device atomic_uint *st [[buffer(23)]],
    uint row [[thread_position_in_grid]])
{
    const uint total_rows = batch * kv_heads * kv_len;
    if (row >= total_rows) return;
    const uint ki = row % kv_len;
    const uint bkh = row / kv_len;
    const uint kvh = bkh % kv_heads;
    const uint b = bkh / kv_heads;
    const uint group = heads / kv_heads;
    const uint kv_limit = (has_lens != 0u) ? min(lens[b], kv_len) : kv_len;
    const uint k_base = ((b * kv_heads + kvh) * kv_len + ki) * d;

    for (uint di = 0u; di < d; ++di) {
        float acc_k = 0.0f;
        float acc_v = 0.0f;
        for (uint g = 0u; g < group; ++g) {
            const uint h = kvh * group + g;
            for (uint qi = 0u; qi < q_len; ++qi) {
                if (!exact_attn_allowed(qi, ki, kv_limit, causal, window)) continue;
                const uint q_row = (b * heads + h) * q_len + qi;
                const uint q_base = q_row * d;
                const float row_lse = lse[q_row];
                float delta = 0.0f;
                float dot = 0.0f;
                float dp = 0.0f;
                for (uint dj = 0u; dj < d; ++dj) {
                    delta = delta + (out[q_base + dj] * dout[q_base + dj]);
                    dot = dot + (q[q_base + dj] * k[k_base + dj]);
                    dp = dp + (dout[q_base + dj] * v[k_base + dj]);
                }
                float s = dot * scale;
                if (has_bias != 0u) {
                    const uint bias_idx = b * bias_b_stride + h * bias_h_stride + qi * kv_len + ki;
                    s = s + bias[bias_idx];
                }
                const float prob = precise::exp(s - row_lse);
                const float ds = (prob * (dp - delta)) * scale;
                acc_k = acc_k + (ds * q[q_base + di]);
                acc_v = acc_v + (prob * dout[q_base + di]);
            }
        }
        dk[k_base + di] = acc_k;
        dv[k_base + di] = acc_v;
        if (!isfinite(acc_k) || !isfinite(acc_v)) exact_flag(st, EXACT_ST_OUT);
    }
}

// ---------------------------------------------------------------------------
// Cross-entropy forward and backward
// ---------------------------------------------------------------------------

/// Per-row cross-entropy loss in strictly ascending class order, writing one
/// scalar per row into `losses[row]` (0.0 for ignored rows).
kernel void ojas_exact_ce_fwd_row_f32(
    device const float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *losses [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &vocab [[buffer(4)]],
    constant uint &ignore [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * vocab;
    const uint tgt = targets[row];
    if (ignore != EXACT_NO_IGNORE && tgt == ignore) {
        for (uint c = 0u; c < vocab; ++c) {
            if (!isfinite(logits[base + c])) exact_flag(st, EXACT_ST_IN);
        }
        losses[row] = 0.0f;
        return;
    }
    float mx = -INFINITY;
    for (uint c = 0u; c < vocab; ++c) {
        const float v = logits[base + c];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint c = 0u; c < vocab; ++c) {
        sum = sum + precise::exp(logits[base + c] - mx);
    }
    if (!isfinite(sum) || !(sum > 0.0f)) exact_flag(st, EXACT_ST_OUT);
    const float picked = logits[base + tgt];
    float loss = 0.0f;
    if (picked == mx && sum == 1.0f) {
        float other = 0.0f;
        for (uint c = 0u; c < vocab; ++c) {
            if (c != tgt) other = other + precise::exp(logits[base + c] - mx);
        }
        loss = (other > 0.0f) ? precise::log(1.0f + other) : 0.0f;
    } else {
        loss = (mx + precise::log(sum)) - picked;
    }
    losses[row] = loss;
    if (!isfinite(loss)) exact_flag(st, EXACT_ST_OUT);
}

/// Single-thread ascending sum over `losses[0..rows]` divided by `valid`.
kernel void ojas_exact_ce_fwd_mean_f32(
    device const float *losses [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &ignore [[buffer(4)]],
    constant uint &valid [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    float total = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        if (ignore != EXACT_NO_IGNORE && targets[r] == ignore) continue;
        total = total + losses[r];
    }
    const float mean = total / float(valid);
    out[0] = mean;
    if (!isfinite(mean)) exact_flag(st, EXACT_ST_OUT);
}

/// Per-row cross-entropy backward gradient in strictly ascending class order.
kernel void ojas_exact_ce_bwd_f32(
    device const float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *grad [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &vocab [[buffer(4)]],
    constant uint &ignore [[buffer(5)]],
    constant uint &valid [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    const uint base = row * vocab;
    const uint tgt = targets[row];
    if (ignore != EXACT_NO_IGNORE && tgt == ignore) {
        for (uint c = 0u; c < vocab; ++c) {
            if (!isfinite(logits[base + c])) exact_flag(st, EXACT_ST_IN);
            grad[base + c] = 0.0f;
        }
        return;
    }
    float mx = -INFINITY;
    for (uint c = 0u; c < vocab; ++c) {
        const float v = logits[base + c];
        if (!isfinite(v)) exact_flag(st, EXACT_ST_IN);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint c = 0u; c < vocab; ++c) {
        const float e = precise::exp(logits[base + c] - mx);
        grad[base + c] = e;
        sum = sum + e;
    }
    if (!isfinite(sum) || !(sum > 0.0f)) exact_flag(st, EXACT_ST_OUT);
    const float picked = logits[base + tgt];
    const float denom = float(valid);
    if (picked == mx && sum == 1.0f) {
        float other = 0.0f;
        for (uint c = 0u; c < vocab; ++c) {
            if (c != tgt) other = other + grad[base + c];
        }
        if (other > 0.0f) {
            const float d = 1.0f + other;
            for (uint c = 0u; c < vocab; ++c) {
                grad[base + c] = (grad[base + c] / d) / denom;
            }
            grad[base + tgt] = -(other / d) / denom;
            return;
        }
    }
    for (uint c = 0u; c < vocab; ++c) {
        const float p = grad[base + c] / sum;
        grad[base + c] = p / denom;
    }
    grad[base + tgt] = grad[base + tgt] - (1.0f / denom);
}

/// Fixed-order ascending tile statistics for `linear_cross_entropy_mean`:
/// one thread per row in the tile, scanning `c = 0..cc` in ascending order
/// and merging into `stats[4*r .. 4*r + 4]` = `(max, sum, picked, sum_other)`.
kernel void ojas_exact_lce_stats_f32(
    device const float *tile [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    device float *stats [[buffer(3)]],
    constant uint &rr [[buffer(4)]],
    constant uint &cc [[buffer(5)]],
    constant uint &col0 [[buffer(6)]],
    constant uint &first [[buffer(7)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= rr) return;
    const ulong base = (ulong)r * cc;
    const uint t = targets[r];
    float m_run = (first != 0u) ? -INFINITY : stats[4u * r];
    float s_run = (first != 0u) ? 0.0f : stats[4u * r + 1u];
    float so_run = (first != 0u) ? 0.0f : stats[4u * r + 3u];
    for (uint c = 0u; c < cc; ++c) {
        const float x = tile[base + c];
        if (!isfinite(x)) {
            exact_flag(st, EXACT_ST_IN);
            continue;
        }
        const bool is_target = (col0 + c == t);
        if (x > m_run) {
            const float k = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - x);
            s_run = (s_run * k) + 1.0f;
            so_run = (so_run * k) + (is_target ? 0.0f : 1.0f);
            m_run = x;
        } else {
            const float e = precise::exp(x - m_run);
            s_run = s_run + e;
            if (!is_target) so_run = so_run + e;
        }
    }
    stats[4u * r] = m_run;
    stats[4u * r + 1u] = s_run;
    stats[4u * r + 3u] = so_run;
    if (t >= col0 && t - col0 < cc) {
        stats[4u * r + 2u] = tile[base + (t - col0)];
    }
}

