// Fused MLX-affine quantised linear forward and backward-input kernels (group size 64).
//
//   Forward:        Y[M, N]  = X[M, K]  @ W[N, K]^T
//   Backward-input: dX[M, K] = dY[M, N] @ W[N, K]
//
// Reads MLX's separate `packed` (u32 [N, K * BITS / 32]), `scales` (bfloat [N, K / 64]),
// and `biases` (bfloat [N, K / 64]) buffers directly without repacking weights into
// interleaved `bfloat2` pairs or materialising a full `[N, K]` dense weight buffer.
//
// Each 32x32 output tile is computed by 4 simdgroups (128 threads, 2x2 grid of 16x16
// sub-tiles using 2x2 `simdgroup_float8x8` accumulators), dequantising 32x32 weight
// tiles into threadgroup memory via the exact MLX-affine formula:
//
//   w = float(bfloat(fma(float(scale), float(code), float(bias))))
//
// Finiteness is checked via integer exponent-bit tests (which fast math cannot fold)
// on every loaded input/grad element, every dequantised bf16 weight element (catching
// non-finite scales, non-finite biases, and finite pairs whose affine map overflows
// bf16), and every written f32 output element. Any non-finite value atomically stores
// 1u to `*fault` (bound at a 4-byte-aligned status slab offset).

#include <metal_stdlib>
using namespace metal;

inline bool lq_non_finite_f32(float v) {
    return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
}

inline bool lq_non_finite_bf16(bfloat v) {
    return ((uint)as_type<ushort>(v) & 0x7f80u) == 0x7f80u;
}

inline float lq_load_in(device const float *ptr, ulong idx, thread uint &non_finite) {
    float v = ptr[idx];
    non_finite |= (uint)lq_non_finite_f32(v);
    return v;
}

inline float lq_load_in(device const bfloat *ptr, ulong idx, thread uint &non_finite) {
    bfloat v = ptr[idx];
    non_finite |= (uint)lq_non_finite_bf16(v);
    return float(v);
}

template <int BITS, typename InT>
inline void linear_q_fwd_g64(
    device const InT *x,
    device const uint *packed,
    device const bfloat *scales,
    device const bfloat *biases,
    device float *y,
    device atomic_uint *fault,
    uint M,
    uint N,
    uint K,
    threadgroup float *As,
    threadgroup float *Bs,
    uint2 tg,
    uint tid,
    uint sid)
{
    const uint ty = tg.y * 32u;
    const uint tx = tg.x * 32u;
    const uint sg_m = sid >> 1;
    const uint sg_n = sid & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const ulong groups = (ulong)(K >> 6);
    const ulong words_per_row = ((ulong)K * (ulong)BITS) >> 5;
    const uint r_a = tid >> 2;
    const uint c_a0 = (tid & 3u) << 3;
    const uint n_local = tid >> 2;
    const uint k_chunk = (tid & 3u) << 3;
    const uint row_m = ty + r_a;
    const uint col_n = tx + n_local;

    uint non_finite = 0u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (row_m < M) {
            const ulong x_base = (ulong)row_m * (ulong)K + (ulong)(k0 + c_a0);
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                As[r_a * 32u + c_a0 + j] = lq_load_in(x, x_base + (ulong)j, non_finite);
            }
        } else {
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                As[r_a * 32u + c_a0 + j] = 0.0f;
            }
        }

        if (col_n < N) {
            const uint k_abs = k0 + k_chunk;
            const ulong g_idx = (ulong)col_n * groups + (ulong)(k_abs >> 6);
            const float s = float(scales[g_idx]);
            const float b = float(biases[g_idx]);
            if (BITS == 4) {
                const uint w = packed[(ulong)col_n * words_per_row + (ulong)(k_abs >> 3)];
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const float q = float((w >> (4u * j)) & 0xFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[(k_chunk + j) * 32u + n_local] = float(w_bf);
                }
            } else {
                const ulong w_base = (ulong)col_n * words_per_row + (ulong)(k_abs >> 2);
                const uint w0 = packed[w_base];
                const uint w1 = packed[w_base + 1ul];
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const float q = float((w0 >> (8u * j)) & 0xFFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[(k_chunk + j) * 32u + n_local] = float(w_bf);
                }
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const float q = float((w1 >> (8u * j)) & 0xFFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[(k_chunk + 4u + j) * 32u + n_local] = float(w_bf);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                Bs[(k_chunk + j) * 32u + n_local] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m * 16u + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m * 16u + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + ks * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, Bs + ks * 32u + (sg_n * 16u + 8u), 32);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, As + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, As + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, As + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_m < M) {
        const ulong y_row = (ulong)row_m * (ulong)N;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = tx + c_a0 + j;
            if (col < N) {
                const float val = As[r_a * 32u + c_a0 + j];
                non_finite |= (uint)lq_non_finite_f32(val);
                y[y_row + (ulong)col] = val;
            }
        }
    }

    if (non_finite != 0u) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
}

template <int BITS, typename InT>
inline void linear_q_bwd_in_g64(
    device const InT *gy,
    device const uint *packed,
    device const bfloat *scales,
    device const bfloat *biases,
    device float *dx,
    device atomic_uint *fault,
    uint M,
    uint N,
    uint K,
    threadgroup float *As,
    threadgroup float *Bs,
    uint2 tg,
    uint tid,
    uint sid)
{
    const uint ty = tg.y * 32u;
    const uint tx = tg.x * 32u;
    const uint sg_m = sid >> 1;
    const uint sg_n = sid & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const ulong groups = (ulong)(K >> 6);
    const ulong words_per_row = ((ulong)K * (ulong)BITS) >> 5;
    const ulong col_group = (ulong)(tx >> 6);
    const uint r_a = tid >> 2;
    const uint c_a0 = (tid & 3u) << 3;
    const uint n_local = tid >> 2;
    const uint k_chunk = (tid & 3u) << 3;
    const uint row_m = ty + r_a;

    uint non_finite = 0u;

    for (uint n0 = 0u; n0 < N; n0 += 32u) {
        if (row_m < M) {
            const ulong gy_row = (ulong)row_m * (ulong)N;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const uint n_idx = n0 + c_a0 + j;
                As[r_a * 32u + c_a0 + j] = (n_idx < N)
                    ? lq_load_in(gy, gy_row + (ulong)n_idx, non_finite)
                    : 0.0f;
            }
        } else {
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                As[r_a * 32u + c_a0 + j] = 0.0f;
            }
        }

        const uint row_n = n0 + n_local;
        const uint k_abs = tx + k_chunk;
        if (row_n < N && k_abs < K) {
            const ulong g_idx = (ulong)row_n * groups + col_group;
            const float s = float(scales[g_idx]);
            const float b = float(biases[g_idx]);
            if (BITS == 4) {
                const uint w = packed[(ulong)row_n * words_per_row + (ulong)(k_abs >> 3)];
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const float q = float((w >> (4u * j)) & 0xFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[n_local * 32u + k_chunk + j] = float(w_bf);
                }
            } else {
                const ulong w_base = (ulong)row_n * words_per_row + (ulong)(k_abs >> 2);
                const uint w0 = packed[w_base];
                const uint w1 = packed[w_base + 1ul];
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const float q = float((w0 >> (8u * j)) & 0xFFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[n_local * 32u + k_chunk + j] = float(w_bf);
                }
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const float q = float((w1 >> (8u * j)) & 0xFFu);
                    const bfloat w_bf = bfloat(fma(s, q, b));
                    non_finite |= (uint)lq_non_finite_bf16(w_bf);
                    Bs[n_local * 32u + k_chunk + 4u + j] = float(w_bf);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                Bs[n_local * 32u + k_chunk + j] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m * 16u + 0u) * 32u + ks, 32);
            simdgroup_load(a1, As + (sg_m * 16u + 8u) * 32u + ks, 32);
            simdgroup_load(b0, Bs + ks * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, Bs + ks * 32u + (sg_n * 16u + 8u), 32);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, As + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, As + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, As + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, As + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_m < M) {
        const ulong dx_row = (ulong)row_m * (ulong)K;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = tx + c_a0 + j;
            if (col < K) {
                const float val = As[r_a * 32u + c_a0 + j];
                non_finite |= (uint)lq_non_finite_f32(val);
                dx[dx_row + (ulong)col] = val;
            }
        }
    }

    if (non_finite != 0u) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
}

#define TESSL_LINEAR_Q_FWD_KERNEL(NAME, BITS, INTYPE)              \
    kernel void NAME(                                              \
        device const INTYPE *x [[buffer(0)]],                      \
        device const uint *packed [[buffer(1)]],                   \
        device const bfloat *scales [[buffer(2)]],                 \
        device const bfloat *biases [[buffer(3)]],                 \
        device float *y [[buffer(4)]],                             \
        device atomic_uint *fault [[buffer(5)]],                   \
        constant uint &M [[buffer(6)]],                            \
        constant uint &N [[buffer(7)]],                            \
        constant uint &K [[buffer(8)]],                            \
        uint2 tg [[threadgroup_position_in_grid]],                 \
        uint tid [[thread_index_in_threadgroup]],                  \
        uint sid [[simdgroup_index_in_threadgroup]])               \
    {                                                              \
        threadgroup float As[1024];                                \
        threadgroup float Bs[1024];                                \
        linear_q_fwd_g64<BITS, INTYPE>(                            \
            x, packed, scales, biases, y, fault, M, N, K,          \
            As, Bs, tg, tid, sid);                                 \
    }

#define TESSL_LINEAR_Q_BWD_IN_KERNEL(NAME, BITS, INTYPE)           \
    kernel void NAME(                                              \
        device const INTYPE *gy [[buffer(0)]],                     \
        device const uint *packed [[buffer(1)]],                   \
        device const bfloat *scales [[buffer(2)]],                 \
        device const bfloat *biases [[buffer(3)]],                 \
        device float *dx [[buffer(4)]],                            \
        device atomic_uint *fault [[buffer(5)]],                   \
        constant uint &M [[buffer(6)]],                            \
        constant uint &N [[buffer(7)]],                            \
        constant uint &K [[buffer(8)]],                            \
        uint2 tg [[threadgroup_position_in_grid]],                 \
        uint tid [[thread_index_in_threadgroup]],                  \
        uint sid [[simdgroup_index_in_threadgroup]])               \
    {                                                              \
        threadgroup float As[1024];                                \
        threadgroup float Bs[1024];                                \
        linear_q_bwd_in_g64<BITS, INTYPE>(                         \
            gy, packed, scales, biases, dx, fault, M, N, K,        \
            As, Bs, tg, tid, sid);                                 \
    }

TESSL_LINEAR_Q_FWD_KERNEL(linear_q_fwd_q4_f32_g64, 4, float)
TESSL_LINEAR_Q_FWD_KERNEL(linear_q_fwd_q4_bf16_g64, 4, bfloat)
TESSL_LINEAR_Q_FWD_KERNEL(linear_q_fwd_q8_f32_g64, 8, float)
TESSL_LINEAR_Q_FWD_KERNEL(linear_q_fwd_q8_bf16_g64, 8, bfloat)

TESSL_LINEAR_Q_BWD_IN_KERNEL(linear_q_bwd_in_q4_f32_g64, 4, float)
TESSL_LINEAR_Q_BWD_IN_KERNEL(linear_q_bwd_in_q4_bf16_g64, 4, bfloat)
TESSL_LINEAR_Q_BWD_IN_KERNEL(linear_q_bwd_in_q8_f32_g64, 8, float)
TESSL_LINEAR_Q_BWD_IN_KERNEL(linear_q_bwd_in_q8_bf16_g64, 8, bfloat)
