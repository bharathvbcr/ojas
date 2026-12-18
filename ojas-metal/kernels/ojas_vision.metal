// Vision-op remainder (card ft-4f11ce5a): tanh and its backward, the sum and
// mean over one axis and their backward. The linear weight-gradient-only
// backward is two checks around one tessl GEMM and has no kernel here.
//
//   ojas_tanh_fwd          y = tanh(x)                         one element a thread
//   ojas_tanh_bwd          dx = dy * (1 - y) * (1 + y)         one element a thread
//   ojas_reduce_axis       y[o, i] = sum_a x[o, a, i]          one threadgroup an output
//                          (mean: divided by the extent)
//   ojas_reduce_axis_bwd   dx[o, a, i] = dy[o, i] (/ extent)   one element a thread
//
// The CPU references are `vision_ops.rs` in ojas-cpu. The status words are
// the ones of `ojas_backend.metal`: word 0 an input is non-finite, word 1 an
// output is non-finite, so the next sync reports NonFinite for the op. The
// helpers are defined again here because a metallib's files share no
// symbols; the names are prefixed so the link cannot collide with
// `ojas_backend.metal`'s.
//
// The reduction is a tree in threadgroup memory: each thread sums a strided
// share of the axis from the front, then the partials are added pairwise
// from half the group down to one. The order is fixed by the axis extent and
// the group size, so a repeat run gives the same bits. It is an f32 sum where
// the CPU's is f64 (Exact): the two agree to the f32 rounding of the partial
// sums, not bit for bit; the tests hold the Metal tolerance. The
// `bf16_accumulation` flag does not apply to these reductions.
//
// 1 - y^2 is written (1 - y) * (1 + y): for |y| near 1 the product y * y
// rounds and the subtraction then cancels what is left. In the factored form
// 1 - y is exact for y in [0.5, 2] (Sterbenz) and 1 + y is exact for y in
// [-2, -0.5], so for 0.5 <= |y| <= 1 one factor is exact and the other rounds
// once; for smaller |y| both may round, but 1 - y^2 is then far from 0 and
// the relative error stays at a few f32 ulps.
//
// Compiled with -ffp-contract=off and -fmetal-math-mode=safe;
// transcendentals are `precise::`.
#include <metal_stdlib>
#include "norm_rescale.h"
using namespace metal;

#define VISION_ST_IN 0u
#define VISION_ST_OUT 1u
/// Threads of one reduction threadgroup: a power of two, the size of
/// `partial`. The host dispatches exactly this many (`REDUCE_THREADS` in
/// `device/vision_dev.rs`).
#define VISION_REDUCE_THREADS 256u

static inline void vision_flag(device atomic_uint *st, uint word)
{
    atomic_store_explicit(&st[word], 1u, memory_order_relaxed);
}

kernel void ojas_tanh_fwd(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float v = x[i];
    const float r = precise::tanh(v);
    y[i] = r;
    if (!isfinite(v)) vision_flag(st, VISION_ST_IN);
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

/// `dy * (1 - y^2)` from the forward's output `y`.
kernel void ojas_tanh_bwd(
    device const float *y [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *st [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float v = y[i];
    const float gy = g[i];
    const float r = gy * ((1.0f - v) * (1.0f + v));
    out[i] = r;
    if (!isfinite(v) || !isfinite(gy)) vision_flag(st, VISION_ST_IN);
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

/// One threadgroup an output element `(o, i)` of `[outer, inner]`, summing
/// `x[o, :, i]` (`axis_len` values, stride `inner`). `outer * inner` fits
/// u32 (the host bounds the input's element count), and the group index is
/// uniform across the group, so the early return is taken by every thread or
/// none and cannot strand a barrier.
kernel void ojas_reduce_axis(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &outer [[buffer(2)]],
    constant uint &axis_len [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &use_mean [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint out_idx [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    threadgroup float partial[VISION_REDUCE_THREADS];
    // The tree below needs exactly this group size (a power of two, the size
    // of `partial`). The size is the same for every thread, so every thread
    // takes this return or none does; a mismatch flags the output word and
    // writes nothing, so it fails the next sync rather than reading past
    // `partial`.
    if (tptg != VISION_REDUCE_THREADS) {
        if (lid == 0u) vision_flag(st, VISION_ST_OUT);
        return;
    }
    if (out_idx >= outer * inner) return;
    const uint o = out_idx / inner;
    const uint i = out_idx % inner;
    const ulong base = (ulong)o * axis_len * inner + i;
    float acc = 0.0f;
    bool bad = false;
    for (uint a = lid; a < axis_len; a += tptg) {
        const float v = x[base + (ulong)a * inner];
        bad = bad || !isfinite(v);
        acc += v;
    }
    partial[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tptg >> 1; s > 0u; s >>= 1) {
        if (lid < s) partial[lid] += partial[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bad) vision_flag(st, VISION_ST_IN);
    if (lid == 0u) {
        const float total = partial[0];
        const float r = use_mean != 0u ? precise::divide(total, (float)axis_len) : total;
        y[out_idx] = r;
        if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
    }
}

/// `dx[o, a, i] = dy[o, i]`, divided by `axis_len` for the mean: one output
/// element a thread, a gather. `n` is the element count of `dx`.
kernel void ojas_reduce_axis_bwd(
    device const float *g [[buffer(0)]],
    device float *dx [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &axis_len [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &use_mean [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= n) return;
    const uint i = idx % inner;
    const uint o = idx / (axis_len * inner);
    const float v = g[o * inner + i];
    const float r = use_mean != 0u ? precise::divide(v, (float)axis_len) : v;
    dx[idx] = r;
    if (!isfinite(v)) vision_flag(st, VISION_ST_IN);
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

// ---------------------------------------------------------------------------
// CNN op remainder (card ft-96023b34): average pooling and BatchNorm2d.
//
//   ojas_avg_pool2d_fwd    y = mean of each window               one output a thread
//   ojas_avg_pool2d_bwd    dx = (sum of the covering dy) / area  one input a thread, a
//                          gather in ascending (oy, ox): no atomics, deterministic
//   ojas_bn_stats          per channel mean, invstd (training: the batch's, two
//                          passes on a fixed tree, and the running-stat update;
//                          eval: the running statistics)        one threadgroup a channel
//   ojas_bn_apply          y = ((x - mean) * invstd) * w + b     one element a thread
//   ojas_bn_bwd_sums       db = sum dy, dw = sum dy * xhat       one threadgroup a channel
//   ojas_bn_bwd_dx         dx from the saved statistics          one element a thread
//
// The CPU references are `cnn_ops.rs` in ojas-cpu. A channel's sums are f32 on
// the tree of `ojas_reduce_axis` (each thread sums a strided share from the
// front, then the partials are added pairwise from half the group down to
// one), where the CPU's are f64: the two agree to the f32 rounding of those
// sums, not bit for bit. `vision_tree_sum` hands the total to every thread
// and ends in a barrier, so the next pass can reuse `partial`.
//
// `(float)n` is exact for the counts the host admits (at most 2^24): the host
// refuses a larger window, or a larger N * H * W in training, as Unsupported.
// The saved invstd is `1 / sqrt(var + eps)` built from the correctly rounded
// `precise::sqrt` and `precise::divide`, not `rsqrt`. Compiled with
// -ffp-contract=off and -fmetal-math-mode=safe, so no multiply-add fuses.

/// The first window on one pooling axis whose span reaches input index `i`:
/// `ceil(max(i + 1 - k, 0) / s)`.
static inline uint vision_first_window(uint i, uint k, uint s)
{
    const uint lo = (i + 1u > k) ? (i + 1u - k) : 0u;
    return (lo + s - 1u) / s;
}

/// y[plane][oy][ox] = the mean of the window at (oy, ox), summed ascending in
/// (ky, kx) in f32 and divided by the window area. One thread an output
/// element; `total` = planes * oh * ow. The host checks the windows lie in
/// the image and that the area is at most 2^24.
kernel void ojas_avg_pool2d_fwd(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    constant uint &h [[buffer(3)]],
    constant uint &w [[buffer(4)]],
    constant uint &oh [[buffer(5)]],
    constant uint &ow [[buffer(6)]],
    constant uint &kh [[buffer(7)]],
    constant uint &kw [[buffer(8)]],
    constant uint &sh [[buffer(9)]],
    constant uint &sw [[buffer(10)]],
    device atomic_uint *st [[buffer(11)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= total) return;
    const uint ox = i % ow;
    const uint oy = (i / ow) % oh;
    const uint p = i / (ow * oh);
    device const float *plane = x + (ulong)p * h * w;
    float sum = 0.0f;
    for (uint ky = 0u; ky < kh; ++ky) {
        device const float *row = plane + (oy * sh + ky) * w + ox * sw;
        for (uint kx = 0u; kx < kw; ++kx) sum += row[kx];
    }
    const float r = precise::divide(sum, (float)(kh * kw));
    y[i] = r;
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

/// dx[plane][iy][ix] = the sum, over the windows that cover (iy, ix), of dy
/// at that window, in ascending (oy, ox), divided by the window area. One
/// thread an input element; `total` = planes * h * w. An input no window
/// covers (the floor-mode remainder) gets +0.0 / area = +0.0, as the CPU's.
kernel void ojas_avg_pool2d_bwd(
    device const float *dy [[buffer(0)]],
    device float *dx [[buffer(1)]],
    constant uint &total [[buffer(2)]],
    constant uint &h [[buffer(3)]],
    constant uint &w [[buffer(4)]],
    constant uint &oh [[buffer(5)]],
    constant uint &ow [[buffer(6)]],
    constant uint &kh [[buffer(7)]],
    constant uint &kw [[buffer(8)]],
    constant uint &sh [[buffer(9)]],
    constant uint &sw [[buffer(10)]],
    device atomic_uint *st [[buffer(11)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= total) return;
    const uint ix = i % w;
    const uint iy = (i / w) % h;
    const uint p = i / (w * h);
    device const float *grads = dy + (ulong)p * oh * ow;
    const uint y_lo = vision_first_window(iy, kh, sh);
    const uint y_hi = min(iy / sh + 1u, oh);
    const uint x_lo = vision_first_window(ix, kw, sw);
    const uint x_hi = min(ix / sw + 1u, ow);
    float acc = 0.0f;
    for (uint oy = y_lo; oy < y_hi; ++oy) {
        for (uint ox = x_lo; ox < x_hi; ++ox) acc += grads[oy * ow + ox];
    }
    const float r = precise::divide(acc, (float)(kh * kw));
    dx[i] = r;
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

/// The sum of `v` over the threadgroup, on the fixed tree, returned to every
/// thread. Every thread of the group must call it (it holds barriers), and
/// the group must have exactly VISION_REDUCE_THREADS threads.
static inline float vision_tree_sum(threadgroup float *partial, uint lid, float v)
{
    partial[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = VISION_REDUCE_THREADS >> 1; s > 0u; s >>= 1) {
        if (lid < s) partial[lid] += partial[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = partial[0];
    // Every thread has read partial[0] before the next call overwrites it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/// One threadgroup a channel `c`. Training: the mean and the biased variance
/// of the channel's `batch * spatial` values (two passes, the second over the
/// deviations from the f32 mean), `invstd = 1 / sqrt(var + eps)`, and the
/// running-statistic update (`rm_o`, `rv_o`, the variance scaled by n / (n -
/// 1)). Eval: `mean_o = rm`, `invstd_o = 1 / sqrt(rv + eps)`; nothing is
/// written to `rm_o` and `rv_o`. `channels` and the group size are the same
/// for every thread, so every early return is taken by the whole group or by
/// none and cannot strand a barrier.
kernel void ojas_bn_stats(
    device const float *x [[buffer(0)]],
    device const float *rm [[buffer(1)]],
    device const float *rv [[buffer(2)]],
    device float *mean_o [[buffer(3)]],
    device float *invstd_o [[buffer(4)]],
    device float *rm_o [[buffer(5)]],
    device float *rv_o [[buffer(6)]],
    constant uint &batch [[buffer(7)]],
    constant uint &channels [[buffer(8)]],
    constant uint &spatial [[buffer(9)]],
    constant uint &training [[buffer(10)]],
    constant float &momentum [[buffer(11)]],
    constant float &eps [[buffer(12)]],
    device atomic_uint *st [[buffer(13)]],
    uint c [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    threadgroup float partial[VISION_REDUCE_THREADS];
    if (tptg != VISION_REDUCE_THREADS) {
        if (lid == 0u) vision_flag(st, VISION_ST_OUT);
        return;
    }
    if (c >= channels) return;
    if (training == 0u) {
        if (lid == 0u) {
            const float m = rm[c];
            const float iv = precise::divide(1.0f, precise::sqrt(rv[c] + eps));
            mean_o[c] = m;
            invstd_o[c] = iv;
            if (!isfinite(iv)) vision_flag(st, VISION_ST_OUT);
        }
        return;
    }
    const uint n = batch * spatial;
    const float nf = (float)n;
    float acc = 0.0f;
    for (uint idx = lid; idx < n; idx += tptg) {
        const uint img = idx / spatial;
        const uint s = idx - img * spatial;
        acc += x[((ulong)img * channels + c) * spatial + s];
    }
    float mean = precise::divide(tessl_norm_tg_tree_sum(partial, lid, tptg, acc), nf);
    if (!isfinite(mean)) {
        float local_mx = 0.0f;
        for (uint idx = lid; idx < n; idx += tptg) {
            const uint img = idx / spatial;
            const uint s = idx - img * spatial;
            local_mx = tessl_norm_max_prop_nan(local_mx, fabs(x[((ulong)img * channels + c) * spatial + s]));
        }
        const float mx = tessl_norm_tg_tree_max(partial, lid, tptg, local_mx);
        if (isfinite(mx) && mx > 0.0f) {
            float acc_u = 0.0f;
            for (uint idx = lid; idx < n; idx += tptg) {
                const uint img = idx / spatial;
                const uint s = idx - img * spatial;
                acc_u += precise::divide(x[((ulong)img * channels + c) * spatial + s], mx);
            }
            mean = precise::divide(tessl_norm_tg_tree_sum(partial, lid, tptg, acc_u), nf) * mx;
        }
    }
    float squares = 0.0f;
    for (uint idx = lid; idx < n; idx += tptg) {
        const uint img = idx / spatial;
        const uint s = idx - img * spatial;
        const float d = x[((ulong)img * channels + c) * spatial + s] - mean;
        squares += d * d;
    }
    const float total_sq = tessl_norm_tg_tree_sum(partial, lid, tptg, squares);
    const float var = precise::divide(total_sq, nf);
    float var_u = var;
    float m = 1.0f;
    bool scaled = false;
    if (tessl_norm_needs_rescale(total_sq) || !isfinite(var)) {
        float local_max = 0.0f;
        for (uint idx = lid; idx < n; idx += tptg) {
            const uint img = idx / spatial;
            const uint s = idx - img * spatial;
            const float d = x[((ulong)img * channels + c) * spatial + s] - mean;
            local_max = tessl_norm_max_prop_nan(local_max, fabs(d));
        }
        m = tessl_norm_tg_tree_max(partial, lid, tptg, local_max);
        if (isfinite(m) && m > 0.0f) {
            float sq_u = 0.0f;
            for (uint idx = lid; idx < n; idx += tptg) {
                const uint img = idx / spatial;
                const uint s = idx - img * spatial;
                const float u = precise::divide(x[((ulong)img * channels + c) * spatial + s] - mean, m);
                sq_u += u * u;
            }
            var_u = precise::divide(tessl_norm_tg_tree_sum(partial, lid, tptg, sq_u), nf);
            scaled = true;
        } else if (!isfinite(m)) {
            var_u = as_type<float>(TESSL_NORM_QNAN_BITS);
            scaled = true;
        } else {
            var_u = 0.0f;
            m = 1.0f;
            scaled = false;
        }
    }
    if (lid == 0u) {
        float iv = 0.0f;
        float unbiased = 0.0f;
        bool bn_ok = false;
        tessl_norm_bn_finalize(var_u, m, nf, eps, scaled, iv, unbiased, bn_ok);
        const float rmean = (1.0f - momentum) * rm[c] + momentum * mean;
        const float rvar = (1.0f - momentum) * rv[c] + momentum * unbiased;
        if (!bn_ok || !isfinite(mean) || !isfinite(iv) || !isfinite(rmean) || !isfinite(rvar)) {
            ((device uint *)mean_o)[c] = TESSL_NORM_QNAN_BITS;
            ((device uint *)invstd_o)[c] = TESSL_NORM_QNAN_BITS;
            ((device uint *)rm_o)[c] = TESSL_NORM_QNAN_BITS;
            ((device uint *)rv_o)[c] = TESSL_NORM_QNAN_BITS;
            vision_flag(st, VISION_ST_OUT);
        } else {
            mean_o[c] = mean;
            invstd_o[c] = iv;
            rm_o[c] = rmean;
            rv_o[c] = rvar;
        }
    }
}

/// y = ((x - mean[c]) * invstd[c]) * w[c] + b[c], c the element's channel.
/// One thread an element; `n` is the element count of `x`.
kernel void ojas_bn_apply(
    device const float *x [[buffer(0)]],
    device const float *mean [[buffer(1)]],
    device const float *invstd [[buffer(2)]],
    device const float *w [[buffer(3)]],
    device const float *b [[buffer(4)]],
    device float *y [[buffer(5)]],
    constant uint &n [[buffer(6)]],
    constant uint &channels [[buffer(7)]],
    constant uint &spatial [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const uint c = (i / spatial) % channels;
    const float v = x[i];
    const float r = ((v - mean[c]) * invstd[c]) * w[c] + b[c];
    y[i] = r;
    if (!isfinite(v)) vision_flag(st, VISION_ST_IN);
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

/// db[c] = sum of dy and dw[c] = sum of dy * xhat over channel `c`'s
/// `batch * spatial` values, xhat = (x - mean[c]) * invstd[c]: one threadgroup
/// a channel, each sum on the fixed tree.
kernel void ojas_bn_bwd_sums(
    device const float *x [[buffer(0)]],
    device const float *dy [[buffer(1)]],
    device const float *mean [[buffer(2)]],
    device const float *invstd [[buffer(3)]],
    device float *db [[buffer(4)]],
    device float *dw [[buffer(5)]],
    constant uint &batch [[buffer(6)]],
    constant uint &channels [[buffer(7)]],
    constant uint &spatial [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint c [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]])
{
    threadgroup float partial[VISION_REDUCE_THREADS];
    if (tptg != VISION_REDUCE_THREADS) {
        if (lid == 0u) vision_flag(st, VISION_ST_OUT);
        return;
    }
    if (c >= channels) return;
    const uint n = batch * spatial;
    const float m = mean[c];
    const float iv = invstd[c];
    float sum_dy = 0.0f;
    float sum_dxhat = 0.0f;
    bool bad = false;
    for (uint idx = lid; idx < n; idx += tptg) {
        const uint img = idx / spatial;
        const uint s = idx - img * spatial;
        const ulong at = ((ulong)img * channels + c) * spatial + s;
        const float g = dy[at];
        const float v = x[at];
        bad = bad || !isfinite(g) || !isfinite(v);
        sum_dy += g;
        sum_dxhat += g * ((v - m) * iv);
    }
    const float total_dy = vision_tree_sum(partial, lid, sum_dy);
    const float total_dxhat = vision_tree_sum(partial, lid, sum_dxhat);
    if (bad) vision_flag(st, VISION_ST_IN);
    if (lid == 0u) {
        db[c] = total_dy;
        dw[c] = total_dxhat;
        if (!isfinite(total_dy) || !isfinite(total_dxhat)) vision_flag(st, VISION_ST_OUT);
    }
}

/// dx = w * invstd * (dy - db / n - xhat * dw / n) in training mode (the
/// statistics depend on x), dx = dy * (w * invstd) in eval mode (they are
/// constants); `db` and `dw` are the sums of `ojas_bn_bwd_sums`. One thread
/// an element; `n` is the element count of `x`, `count` = batch * spatial.
kernel void ojas_bn_bwd_dx(
    device const float *x [[buffer(0)]],
    device const float *dy [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *mean [[buffer(3)]],
    device const float *invstd [[buffer(4)]],
    device const float *db [[buffer(5)]],
    device const float *dw [[buffer(6)]],
    device float *dx [[buffer(7)]],
    constant uint &n [[buffer(8)]],
    constant uint &channels [[buffer(9)]],
    constant uint &spatial [[buffer(10)]],
    constant uint &count [[buffer(11)]],
    constant uint &training [[buffer(12)]],
    device atomic_uint *st [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const uint c = (i / spatial) % channels;
    const float g = dy[i];
    const float iv = invstd[c];
    const float scale = w[c] * iv;
    float r;
    if (training != 0u) {
        const float nf = (float)count;
        const float xhat = (x[i] - mean[c]) * iv;
        r = scale * ((g - precise::divide(db[c], nf)) - xhat * precise::divide(dw[c], nf));
    } else {
        r = g * scale;
    }
    dx[i] = r;
    if (!isfinite(g)) vision_flag(st, VISION_ST_IN);
    if (!isfinite(r)) vision_flag(st, VISION_ST_OUT);
}

// ---------------------------------------------------------------------------
// Backwards of relu, slice and bilinear resampling (cards ft-4f11ce5a and
// ft-96023b34), the Metal arms of ojas-cpu's references.
//
//   ojas_relu_bwd       dx = x > 0 ? dy : +0                  one element a thread; exact
//   ojas_slice_bwd      dx = rows start..start+len of the axis hold dy, else +0
//                       one element a thread, a gather; exact
//   ojas_bilinear_bwd   dx[iy][ix] = sum over the outputs that read it of
//                       dy * (wy * wx), ascending in (oy, ox)  one input a thread
//
// The bilinear backward is a gather over host-built tables (the inverse of the
// forward's taps, the CPU's `AxisGather`): input index i is read by the outputs
// taps[starts[i]..starts[i + 1]], ascending, each with its f32 weight (an output
// whose two sources coincide lists the input once, the two weights added). No
// atomics: no two threads write one value and the order of every sum is fixed.
// The CPU sums in f64, this kernel in f32, so they agree to the f32 rounding of
// a sum of at most (taps in y) * (taps in x) products.

kernel void ojas_relu_bwd(
    device const float *x [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *dx [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *st [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float v = x[i];
    const float gy = g[i];
    // The sign and zero test is on the bits: a float compare flushes
    // subnormals on the GPU, so a subnormal positive input must not read as 0.
    const uint b = as_type<uint>(v);
    dx[i] = ((b >> 31) == 0u && (b << 1) != 0u) ? gy : 0.0f;
    if (!isfinite(v) || !isfinite(gy)) vision_flag(st, VISION_ST_IN);
}

/// `n` is the element count of `dx` (outer * axis_len * inner).
kernel void ojas_slice_bwd(
    device const float *g [[buffer(0)]],
    device float *dx [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &axis_len [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &start [[buffer(5)]],
    constant uint &len [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const uint in_row = i % inner;
    const uint a = (i / inner) % axis_len;
    const uint o = i / (inner * axis_len);
    float r = 0.0f;
    if (a >= start && a < start + len) {
        const float v = g[((ulong)o * len + (a - start)) * inner + in_row];
        r = v;
        if (!isfinite(v)) vision_flag(st, VISION_ST_IN);
    }
    dx[i] = r;
}

kernel void ojas_bilinear_bwd(
    device const float *dy [[buffer(0)]],
    device const uint *y_starts [[buffer(1)]],
    device const uint *y_taps [[buffer(2)]],
    device const float *y_weights [[buffer(3)]],
    device const uint *x_starts [[buffer(4)]],
    device const uint *x_taps [[buffer(5)]],
    device const float *x_weights [[buffer(6)]],
    device float *dx [[buffer(7)]],
    constant uint &total [[buffer(8)]],
    constant uint &h [[buffer(9)]],
    constant uint &w [[buffer(10)]],
    constant uint &oh [[buffer(11)]],
    constant uint &ow [[buffer(12)]],
    device atomic_uint *st [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= total) return;
    const uint ix = i % w;
    const uint iy = (i / w) % h;
    const ulong plane = (ulong)(i / (w * h));
    device const float *grads = dy + plane * oh * ow;
    float acc = 0.0f;
    for (uint a = y_starts[iy]; a < y_starts[iy + 1u]; ++a) {
        const uint o_y = y_taps[a];
        const float wy = y_weights[a];
        for (uint b = x_starts[ix]; b < x_starts[ix + 1u]; ++b) {
            acc += grads[o_y * ow + x_taps[b]] * (wy * x_weights[b]);
        }
    }
    dx[i] = acc;
    if (!isfinite(acc)) vision_flag(st, VISION_ST_OUT);
}
