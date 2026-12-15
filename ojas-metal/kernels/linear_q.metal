// Fused MLX-exact affine-quantised linear forward and backward-input kernels
// for group_size = 64, Q4 and Q8 weights.
//
// Compiled with -std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe.
// Dequantisation reproduces ojas_core::dequantize_affine_bf16_tensors bit for
// bit: bf16(flush(fma(flush(scale), code, flush(bias)))) widened to f32.
//
// Status words (matching ojas_backend.metal):
//   ST_IN  (0): non-finite input
//   ST_OUT (1): non-finite dequantised weight or output
#include <metal_stdlib>
using namespace metal;

#define LQ_ST_OUT 1u
#define LQ_GROUP_SIZE 64u

inline float lq_flush_subnormal(float x)
{
    const uint b = as_type<uint>(x);
    return (b & 0x7f800000u) == 0u ? as_type<float>(b & 0x80000000u) : x;
}

inline float lq_bf16_bits_to_f32(ushort b)
{
    return as_type<float>(uint(b) << 16u);
}

inline ushort lq_f32_to_bf16_bits(float v)
{
    const uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16u) | 0x0040u);
    }
    const uint lsb = (u >> 16u) & 1u;
    const uint rounding_bias = 0x7fffu + lsb;
    return ushort((u + rounding_bias) >> 16u);
}

inline float lq_dequant_one(float s, float b, float code, thread bool &bad)
{
    const float r = lq_flush_subnormal(fma(s, code, b));
    if (!isfinite(r)) {
        bad = true;
        return 0.0f;
    }
    const ushort bf = lq_f32_to_bf16_bits(r);
    if ((bf & 0x7f80u) == 0x7f80u) {
        bad = true;
        return 0.0f;
    }
    return lq_bf16_bits_to_f32(bf);
}

inline float lq_extract_code(
    device const uint *packed,
    ulong row_word_base,
    uint k,
    uint bits)
{
    const uint per_word = 32u / bits;
    const uint mask = (1u << bits) - 1u;
    const uint w = packed[row_word_base + ulong(k / per_word)];
    const uint lane = k % per_word;
    return float((w >> (bits * lane)) & mask);
}

// --------------------------------------------------------------- forward ---

// Exact ascending-k forward: bit-identical to CPU Numerics::Exact.
// Grid: 2D (nout, rows).
kernel void ojas_linear_q_fwd_exact(
    device const float *x [[buffer(0)]],
    device const uint *packed [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &kin [[buffer(6)]],
    constant uint &nout [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint n = gid.x;
    const uint m = gid.y;
    if (n >= nout || m >= rows) return;

    const uint groups = kin / LQ_GROUP_SIZE;
    const uint per_word = 32u / bits;
    const uint wpg = LQ_GROUP_SIZE / per_word;
    const uint mask = (1u << bits) - 1u;
    const ulong x_base = ulong(m) * ulong(kin);
    const ulong w_row_base = ulong(n) * ulong(groups) * ulong(wpg);
    const ulong s_row_base = ulong(n) * ulong(groups);

    bool bad = false;
    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const float s = lq_flush_subnormal(lq_bf16_bits_to_f32(scales[s_row_base + g]));
        const float b = lq_flush_subnormal(lq_bf16_bits_to_f32(biases[s_row_base + g]));
        if (!isfinite(s) || !isfinite(b)) {
            bad = true;
        }
        const ulong g_word_base = w_row_base + ulong(g) * ulong(wpg);
        const ulong x_g_base = x_base + ulong(g) * ulong(LQ_GROUP_SIZE);
        for (uint wi = 0u; wi < wpg; ++wi) {
            const uint word = packed[g_word_base + wi];
            const uint k_off = wi * per_word;
            for (uint lane = 0u; lane < per_word; ++lane) {
                const float code = float((word >> (bits * lane)) & mask);
                const float wv = lq_dequant_one(s, b, code, bad);
                acc = acc + x[x_g_base + k_off + lane] * wv;
            }
        }
    }
    y[ulong(m) * ulong(nout) + ulong(n)] = acc;
    if (bad || !isfinite(acc)) {
        atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Fast small-batch GEMV (MLX qmv pattern): 1 simdgroup (32 threads) per (n, m).
// Threadgroup: 32 threads; grid: (nout, rows) threadgroups.
kernel void ojas_linear_q_fwd_gemv(
    device const float *x [[buffer(0)]],
    device const uint *packed [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &kin [[buffer(6)]],
    constant uint &nout [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n = tgid.x;
    const uint m = tgid.y;
    if (n >= nout || m >= rows) return;

    const uint groups = kin / LQ_GROUP_SIZE;
    const uint per_word = 32u / bits;
    const uint words_per_row = kin / per_word;
    const ulong x_base = ulong(m) * ulong(kin);
    const ulong w_row_base = ulong(n) * ulong(words_per_row);
    const ulong s_row_base = ulong(n) * ulong(groups);

    bool bad = false;
    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const float s = lq_flush_subnormal(lq_bf16_bits_to_f32(scales[s_row_base + g]));
        const float b = lq_flush_subnormal(lq_bf16_bits_to_f32(biases[s_row_base + g]));
        if (!isfinite(s) || !isfinite(b)) {
            bad = true;
        }
        const uint k0 = g * LQ_GROUP_SIZE + tid;
        const uint k1 = k0 + 32u;
        const float w0 = lq_dequant_one(s, b, lq_extract_code(packed, w_row_base, k0, bits), bad);
        const float w1 = lq_dequant_one(s, b, lq_extract_code(packed, w_row_base, k1, bits), bad);
        acc = fma(x[x_base + k0], w0, acc);
        acc = fma(x[x_base + k1], w1, acc);
    }

    const float sum = simd_sum(acc);
    if (bad) {
        atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
    }
    if (tid == 0u) {
        y[ulong(m) * ulong(nout) + ulong(n)] = sum;
        if (!isfinite(sum)) {
            atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
        }
    }
}

// Fast tiled quantized GEMM (MLX qmm pattern): BM=32, BN=32, BK=64.
// Threadgroup: 256 threads (8 rows x 32 cols, each thread computes 4 rows x 1 col).
// Grid: (ceil(nout/32), ceil(rows/32)) threadgroups.
constant uint LQ_FWD_BM = 32u;
constant uint LQ_FWD_BN = 32u;

kernel void ojas_linear_q_fwd_tiled(
    device const float *x [[buffer(0)]],
    device const uint *packed [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &kin [[buffer(6)]],
    constant uint &nout [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float xs[LQ_FWD_BM][LQ_GROUP_SIZE];
    threadgroup float ws[LQ_FWD_BN][LQ_GROUP_SIZE];

    const uint n0 = tgid.x * LQ_FWD_BN;
    const uint m0 = tgid.y * LQ_FWD_BM;
    const uint ty = tid / 32u; // 0..7
    const uint tx = tid % 32u; // 0..31
    const uint groups = kin / LQ_GROUP_SIZE;
    const uint per_word = 32u / bits;
    const uint words_per_row = kin / per_word;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool bad = false;

    for (uint g = 0u; g < groups; ++g) {
        const uint k_base = g * LQ_GROUP_SIZE;
        // Cooperatively load xs[32][64] and unpack ws[32][64] (2048 floats / 256 threads = 8 each).
        for (uint step = 0u; step < 8u; ++step) {
            const uint idx = tid + step * 256u;
            const uint r = idx / LQ_GROUP_SIZE;
            const uint c = idx % LQ_GROUP_SIZE;

            const uint gm = m0 + r;
            xs[r][c] = (gm < rows) ? x[ulong(gm) * ulong(kin) + ulong(k_base + c)] : 0.0f;

            const uint gn = n0 + r;
            if (gn < nout) {
                const ulong s_idx = ulong(gn) * ulong(groups) + ulong(g);
                const float s = lq_flush_subnormal(lq_bf16_bits_to_f32(scales[s_idx]));
                const float b = lq_flush_subnormal(lq_bf16_bits_to_f32(biases[s_idx]));
                if (!isfinite(s) || !isfinite(b)) {
                    bad = true;
                }
                const float code = lq_extract_code(packed, ulong(gn) * ulong(words_per_row), k_base + c, bits);
                ws[r][c] = lq_dequant_one(s, b, code, bad);
            } else {
                ws[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0u; p < LQ_GROUP_SIZE; ++p) {
            const float wv = ws[tx][p];
            acc[0] = fma(xs[ty][p], wv, acc[0]);
            acc[1] = fma(xs[ty + 8u][p], wv, acc[1]);
            acc[2] = fma(xs[ty + 16u][p], wv, acc[2]);
            acc[3] = fma(xs[ty + 24u][p], wv, acc[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gn = n0 + tx;
    if (gn < nout) {
        for (uint i = 0u; i < 4u; ++i) {
            const uint gm = m0 + ty + i * 8u;
            if (gm < rows) {
                y[ulong(gm) * ulong(nout) + ulong(gn)] = acc[i];
                if (!isfinite(acc[i])) {
                    bad = true;
                }
            }
        }
    }
    if (bad) {
        atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
    }
}

// -------------------------------------------------------- backward input ---

// Exact ascending-n backward-input: bit-identical to CPU Numerics::Exact.
// Grid: 2D (kin, rows).
kernel void ojas_linear_q_bwd_exact(
    device const float *gy [[buffer(0)]],
    device const uint *packed [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float *dx [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &kin [[buffer(6)]],
    constant uint &nout [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint k = gid.x;
    const uint m = gid.y;
    if (k >= kin || m >= rows) return;

    const uint groups = kin / LQ_GROUP_SIZE;
    const uint g = k / LQ_GROUP_SIZE;
    const uint per_word = 32u / bits;
    const uint words_per_row = kin / per_word;
    const ulong gy_base = ulong(m) * ulong(nout);

    bool bad = false;
    float acc = 0.0f;
    for (uint n = 0u; n < nout; ++n) {
        const ulong s_idx = ulong(n) * ulong(groups) + ulong(g);
        const float s = lq_flush_subnormal(lq_bf16_bits_to_f32(scales[s_idx]));
        const float b = lq_flush_subnormal(lq_bf16_bits_to_f32(biases[s_idx]));
        if (!isfinite(s) || !isfinite(b)) {
            bad = true;
        }
        const float code = lq_extract_code(packed, ulong(n) * ulong(words_per_row), k, bits);
        const float wv = lq_dequant_one(s, b, code, bad);
        acc = acc + gy[gy_base + n] * wv;
    }
    dx[ulong(m) * ulong(kin) + ulong(k)] = acc;
    if (bad || !isfinite(acc)) {
        atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Fast tiled quantized backward-input: BM=32, BK_OUT=64 (1 group), BN_RED=32.
// Threadgroup: 256 threads (4 rows x 64 cols, each thread computes 8 rows x 1 col).
// Grid: (groups, ceil(rows/32)) threadgroups.
constant uint LQ_BWD_BM = 32u;
constant uint LQ_BWD_BN = 32u;

kernel void ojas_linear_q_bwd_tiled(
    device const float *gy [[buffer(0)]],
    device const uint *packed [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float *dx [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &kin [[buffer(6)]],
    constant uint &nout [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    device atomic_uint *st [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float gys[LQ_BWD_BM][LQ_BWD_BN];
    threadgroup float ws[LQ_BWD_BN][LQ_GROUP_SIZE];

    const uint g = tgid.x;
    const uint m0 = tgid.y * LQ_BWD_BM;
    const uint k_base = g * LQ_GROUP_SIZE;
    const uint ty = tid / LQ_GROUP_SIZE; // 0..3
    const uint tx = tid % LQ_GROUP_SIZE; // 0..63
    const uint groups = kin / LQ_GROUP_SIZE;
    const uint per_word = 32u / bits;
    const uint words_per_row = kin / per_word;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool bad = false;

    for (uint n0 = 0u; n0 < nout; n0 += LQ_BWD_BN) {
        // Load gys[32][32] (1024 floats / 256 threads = 4 each).
        for (uint step = 0u; step < 4u; ++step) {
            const uint idx = tid + step * 256u;
            const uint r = idx / LQ_BWD_BN;
            const uint c = idx % LQ_BWD_BN;
            const uint gm = m0 + r;
            const uint gn = n0 + c;
            gys[r][c] = (gm < rows && gn < nout) ? gy[ulong(gm) * ulong(nout) + ulong(gn)] : 0.0f;
        }
        // Unpack ws[32][64] (2048 floats / 256 threads = 8 each).
        for (uint step = 0u; step < 8u; ++step) {
            const uint idx = tid + step * 256u;
            const uint r = idx / LQ_GROUP_SIZE;
            const uint c = idx % LQ_GROUP_SIZE;
            const uint gn = n0 + r;
            if (gn < nout) {
                const ulong s_idx = ulong(gn) * ulong(groups) + ulong(g);
                const float s = lq_flush_subnormal(lq_bf16_bits_to_f32(scales[s_idx]));
                const float b = lq_flush_subnormal(lq_bf16_bits_to_f32(biases[s_idx]));
                if (!isfinite(s) || !isfinite(b)) {
                    bad = true;
                }
                const float code = lq_extract_code(packed, ulong(gn) * ulong(words_per_row), k_base + c, bits);
                ws[r][c] = lq_dequant_one(s, b, code, bad);
            } else {
                ws[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0u; p < LQ_BWD_BN; ++p) {
            const float wv = ws[p][tx];
            for (uint i = 0u; i < 8u; ++i) {
                acc[i] = fma(gys[ty + i * 4u][p], wv, acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gk = k_base + tx;
    for (uint i = 0u; i < 8u; ++i) {
        const uint gm = m0 + ty + i * 4u;
        if (gm < rows) {
            dx[ulong(gm) * ulong(kin) + ulong(gk)] = acc[i];
            if (!isfinite(acc[i])) {
                bad = true;
            }
        }
    }
    if (bad) {
        atomic_store_explicit(&st[LQ_ST_OUT], 1u, memory_order_relaxed);
    }
}
