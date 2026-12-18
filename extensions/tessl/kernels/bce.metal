// Fused binary cross-entropy (probabilities and logits, with optional
// pos_weight, per-element weight/mask, Reduction::{None, Mean, Sum}, and
// target [0, 1] validation) and log_sigmoid kernels for Metal 4.
//
// Reductions use a fixed-order 256-lane threadgroup binary tree over 4096-elem
// chunks with zero value atomics, preserving deterministic Numerics::Exact bits.

#include <metal_stdlib>
using namespace metal;

#define TESSL_BCE_ST_IN 0u
#define TESSL_BCE_ST_OUT 1u
#define TESSL_BCE_CHUNK 4096u
#define TESSL_BCE_THREADS 256u

// Exact ln(1 + x) for x in [0, 1] via 2 * atanh(x / (2 + x)) (z <= 1/3).
static inline float tessl_bce_log1p_unit(float x) {
    const float z = x / (2.0f + x);
    const float z2 = z * z;
    float p = 1.0f / 15.0f;
    p = p * z2 + 1.0f / 13.0f;
    p = p * z2 + 1.0f / 11.0f;
    p = p * z2 + 1.0f / 9.0f;
    p = p * z2 + 1.0f / 7.0f;
    p = p * z2 + 1.0f / 5.0f;
    p = p * z2 + 1.0f / 3.0f;
    p = p * z2 + 1.0f;
    return 2.0f * z * p;
}

static inline float tessl_bce_tree_sum(float v, threadgroup float *sh, uint tid) {
    sh[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TESSL_BCE_THREADS >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh[tid] = sh[tid] + sh[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sh[0];
}

static inline float tessl_bce_pos_weight_at(
    device const float *pw,
    uint i,
    uint pw_mode,
    uint pw_stride)
{
    if (pw_mode == 0u) {
        return 1.0f;
    } else if (pw_mode == 1u) {
        return pw[0u];
    } else if (pw_mode == 2u) {
        return pw[i % pw_stride];
    } else {
        return pw[i];
    }
}

static inline float tessl_bce_logits_elem(
    float x,
    float t,
    float pw_val,
    float w_val,
    uint validate_target,
    thread bool &bad_in,
    thread bool &bad_out)
{
    if (!isfinite(x) || !isfinite(t) || !isfinite(pw_val) || !isfinite(w_val)) {
        bad_in = true;
        return NAN;
    }
    if (validate_target != 0u && (t < 0.0f || t > 1.0f)) {
        bad_out = true;
        return NAN;
    }
    const float log_w = (pw_val - 1.0f) * t + 1.0f;
    const float softp = tessl_bce_log1p_unit(precise::exp(-fabs(x)));
    const float loss = (x >= 0.0f)
        ? ((1.0f - t) * x + log_w * softp)
        : (-pw_val * t * x + log_w * softp);
    const float out = loss * w_val;
    if (!isfinite(out)) {
        bad_out = true;
    }
    return out;
}

// Stage 1 partial sum for bce_loss_forward.
kernel void tessl_bce_loss_fwd_partial(
    device const float *pred [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device float *part [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[TESSL_BCE_THREADS];
    const uint base = gid * TESSL_BCE_CHUNK;
    const uint end = min(base + TESSL_BCE_CHUNK, n);
    bool bad_in = false;
    bool bad_out = false;
    float acc = 0.0f;
    for (uint i = base + tid; i < end; i += TESSL_BCE_THREADS) {
        const float p = pred[i];
        const float t = target[i];
        if (!isfinite(p) || !isfinite(t)) {
            bad_in = true;
            acc = NAN;
        } else if (p < 0.0f || p > 1.0f || t < 0.0f || t > 1.0f) {
            bad_out = true;
            acc = NAN;
        } else {
            float term1 = 0.0f;
            if (t != 0.0f) {
                if (p == 0.0f) {
                    bad_out = true;
                    term1 = NAN;
                } else {
                    term1 = t * precise::log(p);
                }
            }
            float term2 = 0.0f;
            if (t != 1.0f) {
                if (p == 1.0f) {
                    bad_out = true;
                    term2 = NAN;
                } else {
                    term2 = (1.0f - t) * precise::log(1.0f - p);
                }
            }
            acc = acc + (-(term1 + term2));
        }
    }
    const float s = tessl_bce_tree_sum(acc, sh, tid);
    if (tid == 0u) {
        if (!isfinite(s)) {
            bad_out = true;
        }
        part[gid] = s;
    }
    if (bad_in) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
    }
    if (bad_out) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Backward for bce_loss.
kernel void tessl_bce_loss_bwd(
    device const float *pred [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device float *out [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant float &inv_n [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float p = pred[i];
    const float t = target[i];
    if (!isfinite(p) || !isfinite(t)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    if (p <= 0.0f || p >= 1.0f || t < 0.0f || t > 1.0f) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    const float g = ((p - t) / (p * (1.0f - p))) * inv_n;
    if (!isfinite(g)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
    out[i] = g;
}

// Elementwise forward for bce_with_logits (Reduction::None).
kernel void tessl_bce_logits_fwd_elem(
    device const float *logits [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device const float *pos_weight [[buffer(2)]],
    device const float *weight [[buffer(3)]],
    device float *out [[buffer(4)]],
    device atomic_uint *st [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &pw_mode [[buffer(7)]],
    constant uint &pw_stride [[buffer(8)]],
    constant uint &has_weight [[buffer(9)]],
    constant uint &validate_target [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    const float pw_val = tessl_bce_pos_weight_at(pos_weight, i, pw_mode, pw_stride);
    const float w_val = (has_weight != 0u) ? weight[i] : 1.0f;
    out[i] = tessl_bce_logits_elem(logits[i], target[i], pw_val, w_val, validate_target, bad_in, bad_out);
    if (bad_in) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
    }
    if (bad_out) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Stage 1 partial sum for bce_with_logits (Reduction::Mean / Reduction::Sum).
kernel void tessl_bce_logits_fwd_partial(
    device const float *logits [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device const float *pos_weight [[buffer(2)]],
    device const float *weight [[buffer(3)]],
    device float *part [[buffer(4)]],
    device atomic_uint *st [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &pw_mode [[buffer(7)]],
    constant uint &pw_stride [[buffer(8)]],
    constant uint &has_weight [[buffer(9)]],
    constant uint &validate_target [[buffer(10)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[TESSL_BCE_THREADS];
    const uint base = gid * TESSL_BCE_CHUNK;
    const uint end = min(base + TESSL_BCE_CHUNK, n);
    bool bad_in = false;
    bool bad_out = false;
    float acc = 0.0f;
    for (uint i = base + tid; i < end; i += TESSL_BCE_THREADS) {
        const float pw_val = tessl_bce_pos_weight_at(pos_weight, i, pw_mode, pw_stride);
        const float w_val = (has_weight != 0u) ? weight[i] : 1.0f;
        acc = acc + tessl_bce_logits_elem(logits[i], target[i], pw_val, w_val, validate_target, bad_in, bad_out);
    }
    const float s = tessl_bce_tree_sum(acc, sh, tid);
    if (tid == 0u) {
        if (!isfinite(s)) {
            bad_out = true;
        }
        part[gid] = s;
    }
    if (bad_in) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
    }
    if (bad_out) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Stage 2 finish reduction: part[0..chunks] -> out[0] = sum / denom.
kernel void tessl_bce_reduce_finish(
    device const float *part [[buffer(0)]],
    device float *out [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &chunks [[buffer(3)]],
    constant float &denom [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh[TESSL_BCE_THREADS];
    float acc = 0.0f;
    for (uint i = tid; i < chunks; i += TESSL_BCE_THREADS) {
        acc = acc + part[i];
    }
    const float s = tessl_bce_tree_sum(acc, sh, tid);
    if (tid == 0u) {
        const float v = s / denom;
        if (!isfinite(v)) {
            atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
        }
        out[0u] = v;
    }
}

// Backward for bce_with_logits (both 2-arg and _opts).
kernel void tessl_bce_logits_bwd(
    device const float *logits [[buffer(0)]],
    device const float *target [[buffer(1)]],
    device const float *pos_weight [[buffer(2)]],
    device const float *weight [[buffer(3)]],
    device const float *grad_output [[buffer(4)]],
    device float *out [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    constant uint &n [[buffer(7)]],
    constant uint &pw_mode [[buffer(8)]],
    constant uint &pw_stride [[buffer(9)]],
    constant uint &has_weight [[buffer(10)]],
    constant uint &validate_target [[buffer(11)]],
    constant uint &reduction [[buffer(12)]],
    constant float &inv_n [[buffer(13)]],
    constant uint &has_grad_output [[buffer(14)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float x = logits[i];
    const float t = target[i];
    const float pw_val = tessl_bce_pos_weight_at(pos_weight, i, pw_mode, pw_stride);
    const float w_val = (has_weight != 0u) ? weight[i] : 1.0f;
    if (!isfinite(x) || !isfinite(t) || !isfinite(pw_val) || !isfinite(w_val)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    if (validate_target != 0u && (t < 0.0f || t > 1.0f)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    float g_scale = inv_n;
    if (has_grad_output != 0u) {
        const float go = (reduction == 0u) ? grad_output[i] : grad_output[0u];
        if (!isfinite(go)) {
            atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
            out[i] = NAN;
            return;
        }
        g_scale = (reduction == 1u) ? (go * inv_n) : go;
    }
    const float e = precise::exp(-fabs(x));
    const float inv = 1.0f / (1.0f + e);
    const float sig_pos = (x >= 0.0f) ? inv : (e * inv);
    const float sig_neg = (x >= 0.0f) ? (e * inv) : inv;
    const float dloss = (1.0f - t) * sig_pos - pw_val * t * sig_neg;
    const float res = dloss * w_val * g_scale;
    if (!isfinite(res)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
    out[i] = res;
}

// Elementwise log_sigmoid forward.
kernel void tessl_log_sigmoid_fwd(
    device const float *input [[buffer(0)]],
    device float *out [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float x = input[i];
    if (!isfinite(x)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    const float res = min(x, 0.0f) - tessl_bce_log1p_unit(precise::exp(-fabs(x)));
    if (!isfinite(res)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
    out[i] = res;
}

// Elementwise log_sigmoid backward.
kernel void tessl_log_sigmoid_bwd(
    device const float *input [[buffer(0)]],
    device const float *grad_output [[buffer(1)]],
    device float *out [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float x = input[i];
    const float g = grad_output[i];
    if (!isfinite(x) || !isfinite(g)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    const float e = precise::exp(-fabs(x));
    const float inv = 1.0f / (1.0f + e);
    const float sig_neg = (x >= 0.0f) ? (e * inv) : inv;
    const float res = g * sig_neg;
    if (!isfinite(res)) {
        atomic_store_explicit(&st[TESSL_BCE_ST_OUT], 1u, memory_order_relaxed);
    }
    out[i] = res;
}
