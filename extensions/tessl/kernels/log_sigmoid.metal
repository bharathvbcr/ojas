// Fused elementwise log_sigmoid forward and backward kernels for Metal 4.

#include <metal_stdlib>
using namespace metal;

#define TESSL_LOG_SIGMOID_ST_IN 0u
#define TESSL_LOG_SIGMOID_ST_OUT 1u

// Exact ln(1 + x) for x in [0, 1] via 2 * atanh(x / (2 + x)) (z <= 1/3).
static inline float tessl_log_sigmoid_log1p_unit(float x) {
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
        atomic_store_explicit(&st[TESSL_LOG_SIGMOID_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    const float res = min(x, 0.0f) - tessl_log_sigmoid_log1p_unit(precise::exp(-fabs(x)));
    if (!isfinite(res)) {
        atomic_store_explicit(&st[TESSL_LOG_SIGMOID_ST_OUT], 1u, memory_order_relaxed);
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
        atomic_store_explicit(&st[TESSL_LOG_SIGMOID_ST_IN], 1u, memory_order_relaxed);
        out[i] = NAN;
        return;
    }
    const float e = precise::exp(-fabs(x));
    const float inv = 1.0f / (1.0f + e);
    const float sig_neg = (x >= 0.0f) ? (e * inv) : inv;
    const float res = g * sig_neg;
    if (!isfinite(res)) {
        atomic_store_explicit(&st[TESSL_LOG_SIGMOID_ST_OUT], 1u, memory_order_relaxed);
    }
    out[i] = res;
}
