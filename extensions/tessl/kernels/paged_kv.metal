// Typed & paged KV-cache kernels for tessl / ojas-metal.
//
// Compiled with `-ffp-contract=off` (listed in `disable_fp_contract` in
// `build.rs` and `scripts/check_kernel_ir.sh`) and `#pragma clang fp contract(off)`.
// Follows tessl's fast-math contract: no `INFINITY`, `NAN`, `HUGE_VAL`,
// `MAXFLOAT`, self-compares, or Inf/NaN float bit-cast literals; online softmax
// tracks `l > 0.0f` for non-empty key ranges.
//
// DType encoding shared with `ojas-metal/src/link.rs` (`KvDtype`):
//   0 = F32, 1 = Bf16, 2 = Fp8E4M3.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#define KV_ST_IN 0u
#define KV_ST_OUT 1u
#define KV_ST_WORDS 8u

#define KV_CA_SG 32u
#define KV_CA_THREADS (KV_CA_SG * 32u)
#define KV_CA_MAX_D 256u
#define KV_CA_PER_LANE 8u
#define KV_CA_CHUNK 128u

#define KV_DTYPE_F32 0u
#define KV_DTYPE_BF16 1u
#define KV_DTYPE_FP8 2u

/// Round `f32` to `bf16` bit pattern (nearest-even), matching `ojas_core::f32_to_bf16`.
static inline ushort kv_f32_to_bf16_bits(float v)
{
    const uint bits = as_type<uint>(v);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    const uint round = 0x7fffu + ((bits >> 16u) & 1u);
    return ushort((bits + round) >> 16u);
}

/// Exact widening of `bf16` bits to `f32`, matching `ojas_core::bf16_to_f32`.
static inline float kv_bf16_bits_to_f32(ushort b)
{
    return as_type<float>(uint(b) << 16u);
}

/// Round `f32` to `bf16` and widen back to `f32`.
static inline float kv_bf16(float v)
{
    return kv_bf16_bits_to_f32(kv_f32_to_bf16_bits(v));
}

/// Convert finite OCP FP8 E4M3FN bits to `f32`, matching `ojas_core::fp8_e4m3_to_f32`.
/// Callers flag NaN encodings (`(bits & 0x7fu) == 0x7fu`) via `bad` before use;
/// returning `0.0f` here avoids materializing a NaN float constant under fast math.
static inline float kv_fp8_e4m3_to_f32(uchar bits)
{
    const uint sign_bit = uint(bits & 0x80u) << 24u;
    const uint exp = (uint(bits) >> 3u) & 0x0fu;
    const uint mant = uint(bits) & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) {
        return 0.0f;
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return as_type<float>(sign_bit);
        }
        // (-1)^s * mant * 2^-9; 0x3b000000 is exact IEEE f32 for 2^-9.
        const float mag = float(mant) * as_type<float>(0x3b000000u);
        return as_type<float>(as_type<uint>(mag) | sign_bit);
    }
    const uint f32_exp = (exp + 120u) << 23u;
    const uint f32_mant = mant << 20u;
    return as_type<float>(sign_bit | f32_exp | f32_mant);
}

/// Convert `f32` to OCP FP8 E4M3FN bits (round-to-nearest-even, saturating finite
/// overflows to `448.0` = `0x7e`, mapping NaN/Inf to `sign | 0x7f`), matching
/// `ojas_core::f32_to_fp8_e4m3`.
static inline uchar kv_f32_to_fp8_e4m3(float value)
{
    const uint bits = as_type<uint>(value);
    const uint sign = (bits >> 24u) & 0x80u;
    const uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) {
        return uchar(sign | 0x7fu);
    }
    if (abs_bits == 0u) {
        return uchar(sign);
    }
    // 448.0f in IEEE f32 is 0x43e00000.
    if (abs_bits >= 0x43e00000u) {
        return uchar(sign | 0x7eu);
    }
    // Smallest E4M3 normal is 2^-6 = 0x3c800000.
    if (abs_bits < 0x3c800000u) {
        const float scaled = as_type<float>(abs_bits) * 512.0f;
        uint q = uint(scaled);
        const float frac = scaled - float(q);
        if (frac > 0.5f || (frac == 0.5f && ((q & 1u) != 0u))) {
            q += 1u;
        }
        return uchar(sign | q);
    }
    const uint f32_exp = (abs_bits >> 23u) & 0xffu;
    const uint e4_exp = f32_exp - 120u;
    const uint f32_mant = abs_bits & 0x007fffffu;
    const uint mant = f32_mant >> 20u;
    const uint rem = f32_mant & 0x000fffffu;
    uint code = (e4_exp << 3u) | mant;
    if (rem > 0x00080000u || (rem == 0x00080000u && ((mant & 1u) != 0u))) {
        code += 1u;
    }
    if (code > 0x7eu) {
        code = 0x7eu;
    }
    return uchar(sign | code);
}

static inline float kv_load(
    device const uchar *buf,
    uint dtype,
    ulong idx,
    uint first,
    thread bool &bad)
{
    const ulong elem = idx + (ulong)first;
    if (dtype == KV_DTYPE_F32) {
        const float x = ((device const float *)buf)[elem];
        bad = bad || !isfinite(x);
        return x;
    } else if (dtype == KV_DTYPE_BF16) {
        const ushort b = ((device const ushort *)buf)[elem];
        bad = bad || ((b & 0x7f80u) == 0x7f80u);
        return kv_bf16_bits_to_f32(b);
    } else {
        const uchar b = buf[elem];
        bad = bad || ((b & 0x7fu) == 0x7fu);
        return kv_fp8_e4m3_to_f32(b);
    }
}

static inline void kv_copy_elem(
    device const uchar *src,
    uint src_dtype,
    ulong src_idx,
    uint src_first,
    device uchar *dst,
    uint dst_dtype,
    ulong dst_idx,
    uint dst_first)
{
    const ulong s_elem = src_idx + (ulong)src_first;
    const ulong d_elem = dst_idx + (ulong)dst_first;
    if (src_dtype == dst_dtype) {
        if (dst_dtype == KV_DTYPE_F32) {
            ((device float *)dst)[d_elem] = ((device const float *)src)[s_elem];
        } else if (dst_dtype == KV_DTYPE_BF16) {
            ((device ushort *)dst)[d_elem] = ((device const ushort *)src)[s_elem];
        } else {
            dst[d_elem] = src[s_elem];
        }
        return;
    }
    const float v = ((device const float *)src)[s_elem];
    if (dst_dtype == KV_DTYPE_BF16) {
        ((device ushort *)dst)[d_elem] = kv_f32_to_bf16_bits(v);
    } else if (dst_dtype == KV_DTYPE_FP8) {
        dst[d_elem] = kv_f32_to_fp8_e4m3(v);
    } else {
        ((device float *)dst)[d_elem] = v;
    }
}

/// Finite check of an OCP FP8 E4M3FN window: `n` bytes from element `first` of
/// `x` (a 1-byte element offset under the 4-byte bind alignment). An E4M3FN
/// byte is NaN when its seven magnitude bits are all set (`0x7f` / `0xff`).
kernel void kv_check_finite_fp8(
    device const uchar *x [[buffer(0)]],
    device atomic_uint *st [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &word [[buffer(3)]],
    constant uint &first [[buffer(4)]],
    uint i [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    if (i >= n || word >= KV_ST_WORDS) return;
    bool bad = false;
    for (uint j = i;; j += stride) {
        bad = bad || (x[(ulong)first + (ulong)j] & 0x7fu) == 0x7fu;
        if (n - j <= stride) break;
    }
    if (bad) {
        atomic_store_explicit(&st[word], 1u, memory_order_relaxed);
    }
}

/// Typed ring KV cache write supporting `F32`, `Bf16`, and `Fp8E4M3` caches
/// (with `F32` or matching-dtype `src`). Written only if no status word is set.
kernel void kv_write_typed(
    device const uchar *src [[buffer(0)]],
    device uchar *cache [[buffer(1)]],
    device const uint *st [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &span [[buffer(4)]],
    constant uint &cap_span [[buffer(5)]],
    constant uint &at_slot [[buffer(6)]],
    constant uint &row [[buffer(7)]],
    constant uint &cap [[buffer(8)]],
    constant uint &cache_dtype [[buffer(9)]],
    constant uint &src_dtype [[buffer(10)]],
    constant uint &cache_first [[buffer(11)]],
    constant uint &src_first [[buffer(12)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    if (st[KV_ST_IN] != 0u || st[KV_ST_OUT] != 0u) {
        return;
    }
    const uint b = i / span;
    const uint r = i - b * span;
    const uint t = r / row;
    const uint slot = (at_slot + t) % cap;
    const ulong dst_idx = (ulong)b * cap_span + (ulong)slot * row + (ulong)(r - t * row);
    kv_copy_elem(src, src_dtype, (ulong)i, src_first, cache, cache_dtype, dst_idx, cache_first);
}

/// Typed ring cached attention supporting `F32`, `Bf16`, and `Fp8E4M3` caches
/// with split-KV partials merged by `kv_paged_attn_merge`.
kernel void kv_cached_attn_typed(
    device const float *q [[buffer(0)]],
    device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    device atomic_uint *st [[buffer(4)]],
    constant uint &tq [[buffer(5)]],
    constant uint &heads [[buffer(6)]],
    constant uint &kv_heads [[buffer(7)]],
    constant uint &d [[buffer(8)]],
    constant uint &cap [[buffer(9)]],
    constant uint &kv_len [[buffer(10)]],
    constant float &scale [[buffer(11)]],
    constant uint &splits_raw [[buffer(12)]],
    constant uint &chunk [[buffer(13)]],
    device float *part [[buffer(14)]],
    constant uint &window [[buffer(15)]],
    constant uint &origin [[buffer(16)]],
    constant uint &kv_dtype [[buffer(17)]],
    constant uint &k_first [[buffer(18)]],
    constant uint &v_first [[buffer(19)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float qs[KV_CA_MAX_D];
    threadgroup float sm[KV_CA_SG];
    threadgroup float sl[KV_CA_SG];
    threadgroup float so[KV_CA_SG][KV_CA_CHUNK];
    const bool bf16_acc = (splits_raw & 0x80000000u) != 0u;
    const uint splits = splits_raw & 0x7fffffffu;
    const uint row = tg.x / splits;
    const uint split = tg.x - row * splits;
    const uint i = row / heads;
    const uint hh = row - i * heads;
    const uint b = tg.y;
    if (i >= tq) return;
    if (d > KV_CA_MAX_D) {
        if (tid == 0u) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
        return;
    }
    const uint kh = hh / (heads / kv_heads);
    const uint pos = kv_len - tq + i;
    const ulong qbase = (((ulong)b * tq + i) * heads + hh) * d;
    bool bad = false;
    for (uint c = tid; c < d; c += KV_CA_THREADS) {
        const float x = q[qbase + c];
        bad = bad || !isfinite(x);
        qs[c] = bf16_acc ? kv_bf16(x) : x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = 0.0f;
    float l = 0.0f;
    float o[KV_CA_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint lo = (window > 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint j0 = max(origin + split * chunk, lo);
    const uint j1 = min(origin + split * chunk + chunk, pos + 1u);
    if (bf16_acc) {
        if (sg == 0u) {
            for (uint j = j0; j < j1; ++j) {
                const ulong kb = (((ulong)b * cap + j % cap) * kv_heads + kh) * d;
                float dot = 0.0f;
                for (uint c = 0u; c < d; ++c) {
                    const float kx = kv_load(k, kv_dtype, kb + c, k_first, bad);
                    dot = kv_bf16(dot + kv_bf16(qs[c] * kv_bf16(kx)));
                }
                const float s = kv_bf16(dot * kv_bf16(scale));
                const bool has_prev = (l > 0.0f);
                const float mn = has_prev ? max(m, s) : s;
                const float corr = has_prev ? kv_bf16(precise::exp(m - mn)) : 0.0f;
                const float p = kv_bf16(precise::exp(s - mn));
                l = kv_bf16(kv_bf16(l * corr) + p);
                for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                    const uint c = lane + 32u * t;
                    if (c < d) {
                        const float vx = kv_load(v, kv_dtype, kb + c, v_first, bad);
                        o[t] = kv_bf16(kv_bf16(o[t] * corr) + kv_bf16(p * kv_bf16(vx)));
                    }
                }
                m = mn;
            }
        }
    } else {
        for (uint j = j0 + sg; j < j1; j += KV_CA_SG) {
            const ulong kb = (((ulong)b * cap + j % cap) * kv_heads + kh) * d;
            float part_s = 0.0f;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float kx = kv_load(k, kv_dtype, kb + c, k_first, bad);
                    part_s += qs[c] * kx;
                }
            }
            const float s = simd_sum(part_s) * scale;
            const bool has_prev = (l > 0.0f);
            const float mn = has_prev ? max(m, s) : s;
            const float corr = has_prev ? precise::exp(m - mn) : 0.0f;
            const float p = precise::exp(s - mn);
            l = l * corr + p;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float vx = kv_load(v, kv_dtype, kb + c, v_first, bad);
                    o[t] = o[t] * corr + p * vx;
                }
            }
            m = mn;
        }
    }
    if (bad) atomic_store_explicit(&st[KV_ST_IN], 1u, memory_order_relaxed);
    if (lane == 0u) {
        sm[sg] = m;
        sl[sg] = l;
    }
    for (uint base = 0u; base < d; base += KV_CA_CHUNK) {
        const uint end = min(base + KV_CA_CHUNK, d);
        for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
            const uint c = lane + 32u * t;
            if (base <= c && c < end) so[sg][c - base] = o[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base <= tid && tid < end) {
            float mx = 0.0f;
            bool any = false;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] > 0.0f) {
                    mx = any ? max(mx, sm[s]) : sm[s];
                    any = true;
                }
            }
            float total = 0.0f;
            float acc = 0.0f;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] <= 0.0f) continue;
                const float w = bf16_acc ? kv_bf16(precise::exp(sm[s] - mx)) : precise::exp(sm[s] - mx);
                total = bf16_acc ? kv_bf16(total + kv_bf16(sl[s] * w)) : (total + sl[s] * w);
                acc = bf16_acc ? kv_bf16(acc + kv_bf16(so[s][tid - base] * w)) : (acc + so[s][tid - base] * w);
            }
            if (splits > 1u) {
                const ulong pb = ((((ulong)b * tq + i) * heads + hh) * splits + split) * (d + 2u);
                if (tid == 0u) {
                    part[pb] = mx;
                    part[pb + 1u] = total;
                }
                part[pb + 2u + tid] = acc;
            } else if (!any) {
                atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
                out[qbase + tid] = 0.0f;
            } else {
                const float y_raw = precise::divide(acc, total);
                const float y = bf16_acc ? kv_bf16(y_raw) : y_raw;
                if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
                out[qbase + tid] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Validates `slot_mapping[0..num_tokens)` on device before `kv_paged_write`.
/// Sets `st[KV_ST_IN]` if any slot index is `>= total_slots`, preventing partial writes.
kernel void kv_paged_check(
    device const uint *slot_mapping [[buffer(0)]],
    device atomic_uint *st [[buffer(1)]],
    constant uint &num_tokens [[buffer(2)]],
    constant uint &total_slots [[buffer(3)]],
    uint i [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    if (i >= num_tokens) return;
    bool bad = false;
    for (uint j = i;; j += stride) {
        bad = bad || (slot_mapping[j] >= total_slots);
        if (num_tokens - j <= stride) break;
    }
    if (bad) {
        atomic_store_explicit(&st[KV_ST_IN], 1u, memory_order_relaxed);
    }
}

/// Native paged KV cache write supporting `F32`, `Bf16`, and `Fp8E4M3` pools
/// (`[num_blocks, block_size, Hkv, D]`) and `U32` `slot_mapping [N]`.
/// Writes only if no status word is set by the preceding `src` finite check
/// and `kv_paged_check`.
kernel void kv_paged_write(
    device const uchar *src [[buffer(0)]],
    device const uint *slot_mapping [[buffer(1)]],
    device uchar *pool [[buffer(2)]],
    device const uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &row [[buffer(5)]],
    constant uint &total_slots [[buffer(6)]],
    constant uint &pool_dtype [[buffer(7)]],
    constant uint &src_dtype [[buffer(8)]],
    constant uint &pool_first [[buffer(9)]],
    constant uint &src_first [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    if (st[KV_ST_IN] != 0u || st[KV_ST_OUT] != 0u) {
        return;
    }
    const uint t = i / row;
    const uint col = i - t * row;
    const uint slot = slot_mapping[t];
    if (slot >= total_slots) {
        return;
    }
    const ulong dst_idx = (ulong)slot * row + (ulong)col;
    kv_copy_elem(src, src_dtype, (ulong)i, src_first, pool, pool_dtype, dst_idx, pool_first);
}

/// Native paged KV whole-block copy supporting `F32`, `Bf16`, and `Fp8E4M3`
/// pools (`[num_blocks, block_size, Hkv, D]`) and `U32` `block_mapping [P, 2]`.
/// Destination blocks are unique and disjoint from source blocks (validated
/// before dispatch), so every destination element has a single writer.
kernel void kv_paged_copy_blocks(
    device const uint *block_mapping [[buffer(0)]],
    device uchar *pool [[buffer(1)]],
    constant uint &total_elems [[buffer(2)]],
    constant uint &block_elems [[buffer(3)]],
    constant uint &num_blocks [[buffer(4)]],
    constant uint &pool_dtype [[buffer(5)]],
    constant uint &pool_first [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= total_elems) return;
    const uint pair = i / block_elems;
    const uint off = i - pair * block_elems;
    const ulong pair_off = (ulong)pair * 2u;
    const uint src_blk = block_mapping[pair_off];
    const uint dst_blk = block_mapping[pair_off + 1u];
    if (src_blk >= num_blocks || dst_blk >= num_blocks) {
        return;
    }
    const ulong src_idx = (ulong)src_blk * block_elems + (ulong)off;
    const ulong dst_idx = (ulong)dst_blk * block_elems + (ulong)off;
    kv_copy_elem(pool, pool_dtype, src_idx, pool_first, pool, pool_dtype, dst_idx, pool_first);
}

/// Native paged grouped-query causal attention over `F32`, `Bf16`, or `Fp8E4M3`
/// KV pools `[num_blocks, block_size, Hkv, D]`, with `U32` `block_tables`,
/// `context_lens`, and `query_offsets`, optional sliding window, and split-KV
/// partials merged by `kv_paged_attn_merge`.
///
/// Validates `query_offsets`, `context_lens`, and `block_tables` bounds on
/// device and reports out-of-range or non-finite inputs through `KV_ST_IN` and
/// non-finite outputs through `KV_ST_OUT`.
kernel void kv_paged_attn(
    device const float *q [[buffer(0)]],
    device const uchar *k_pool [[buffer(1)]],
    device const uchar *v_pool [[buffer(2)]],
    device const uint *block_tables [[buffer(3)]],
    device const uint *context_lens [[buffer(4)]],
    device const uint *query_offsets [[buffer(5)]],
    device float *out [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &total_q [[buffer(8)]],
    constant uint &num_seqs [[buffer(9)]],
    constant uint &max_blocks_per_seq [[buffer(10)]],
    constant uint &num_blocks [[buffer(11)]],
    constant uint &block_size [[buffer(12)]],
    constant uint &heads [[buffer(13)]],
    constant uint &kv_heads [[buffer(14)]],
    constant uint &d [[buffer(15)]],
    constant float &scale [[buffer(16)]],
    constant uint &splits_raw [[buffer(17)]],
    device float *part [[buffer(18)]],
    constant uint &window [[buffer(19)]],
    constant uint &kv_dtype [[buffer(20)]],
    constant uint &k_first [[buffer(21)]],
    constant uint &v_first [[buffer(22)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float qs[KV_CA_MAX_D];
    threadgroup float sm[KV_CA_SG];
    threadgroup float sl[KV_CA_SG];
    threadgroup float so[KV_CA_SG][KV_CA_CHUNK];
    threadgroup uint tg_bad;

    const bool bf16_acc = (splits_raw & 0x80000000u) != 0u;
    const uint splits = splits_raw & 0x7fffffffu;
    const uint row = tg.x / splits;
    const uint split = tg.x - row * splits;
    const uint tok = row / heads;
    const uint hh = row - tok * heads;
    if (tok >= total_q) return;
    if (d > KV_CA_MAX_D) {
        if (tid == 0u) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
        return;
    }

    if (tid == 0u) tg_bad = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Validate query_offsets and context_lens bounds on device.
    const ulong max_ctx = (ulong)max_blocks_per_seq * (ulong)block_size;
    bool meta_bad = false;
    if (tid == 0u) {
        if (query_offsets[0u] != 0u || query_offsets[num_seqs] != total_q) {
            meta_bad = true;
        }
    }
    for (uint seq = tid; seq < num_seqs; seq += KV_CA_THREADS) {
        const uint q0 = query_offsets[seq];
        const uint q1 = query_offsets[seq + 1u];
        const uint cl = context_lens[seq];
        if (q1 < q0) {
            meta_bad = true;
        } else {
            const uint tq_seq = q1 - q0;
            if ((ulong)cl < (ulong)tq_seq || (ulong)cl > max_ctx) {
                meta_bad = true;
            }
        }
    }
    if (meta_bad) {
        tg_bad = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_bad != 0u) {
        if (tid == 0u) {
            atomic_store_explicit(&st[KV_ST_IN], 1u, memory_order_relaxed);
            if (splits > 1u) {
                const ulong pb = ((ulong)row * splits + split) * (d + 2u);
                part[pb] = 0.0f;
                part[pb + 1u] = 0.0f;
            }
        }
        return;
    }

    // Binary search for sequence `s` with query_offsets[s] <= tok < query_offsets[s + 1].
    uint lo_s = 0u;
    uint hi_s = num_seqs;
    while (lo_s + 1u < hi_s) {
        const uint mid = lo_s + ((hi_s - lo_s) >> 1u);
        if (query_offsets[mid] <= tok) {
            lo_s = mid;
        } else {
            hi_s = mid;
        }
    }
    const uint s_idx = lo_s;
    const uint q_start = query_offsets[s_idx];
    const uint q_end = query_offsets[s_idx + 1u];
    const uint tq_seq = q_end - q_start;
    const uint qi = tok - q_start;
    const uint ctx_len = context_lens[s_idx];
    const uint q_pos = ctx_len - tq_seq + qi;

    const uint kh = hh / (heads / kv_heads);
    const ulong qbase = (ulong)row * d;
    bool bad = false;
    for (uint c = tid; c < d; c += KV_CA_THREADS) {
        const float x = q[qbase + c];
        bad = bad || !isfinite(x);
        qs[c] = bf16_acc ? kv_bf16(x) : x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = 0.0f;
    float l = 0.0f;
    float o[KV_CA_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint lo = (window > 0u && q_pos + 1u > window) ? q_pos + 1u - window : 0u;
    const uint span_tok = q_pos + 1u - lo;
    const uint chunk = (span_tok + splits - 1u) / splits;
    const uint j0 = lo + split * chunk;
    const uint j1 = min(j0 + chunk, q_pos + 1u);

    if (bf16_acc) {
        if (sg == 0u) {
            for (uint j = j0; j < j1; ++j) {
                const uint log_blk = j / block_size;
                const uint blk_off = j - log_blk * block_size;
                const uint phys_blk = block_tables[(ulong)s_idx * max_blocks_per_seq + log_blk];
                if (phys_blk >= num_blocks) {
                    bad = true;
                    continue;
                }
                const ulong kb = (((ulong)phys_blk * block_size + blk_off) * kv_heads + kh) * d;
                float dot = 0.0f;
                for (uint c = 0u; c < d; ++c) {
                    const float kx = kv_load(k_pool, kv_dtype, kb + c, k_first, bad);
                    dot = kv_bf16(dot + kv_bf16(qs[c] * kv_bf16(kx)));
                }
                const float sc = kv_bf16(dot * kv_bf16(scale));
                const bool has_prev = (l > 0.0f);
                const float mn = has_prev ? max(m, sc) : sc;
                const float corr = has_prev ? kv_bf16(precise::exp(m - mn)) : 0.0f;
                const float p = kv_bf16(precise::exp(sc - mn));
                l = kv_bf16(kv_bf16(l * corr) + p);
                for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                    const uint c = lane + 32u * t;
                    if (c < d) {
                        const float vx = kv_load(v_pool, kv_dtype, kb + c, v_first, bad);
                        o[t] = kv_bf16(kv_bf16(o[t] * corr) + kv_bf16(p * kv_bf16(vx)));
                    }
                }
                m = mn;
            }
        }
    } else {
        for (uint j = j0 + sg; j < j1; j += KV_CA_SG) {
            const uint log_blk = j / block_size;
            const uint blk_off = j - log_blk * block_size;
            const uint phys_blk = block_tables[(ulong)s_idx * max_blocks_per_seq + log_blk];
            if (phys_blk >= num_blocks) {
                bad = true;
                continue;
            }
            const ulong kb = (((ulong)phys_blk * block_size + blk_off) * kv_heads + kh) * d;
            float part_s = 0.0f;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float kx = kv_load(k_pool, kv_dtype, kb + c, k_first, bad);
                    part_s += qs[c] * kx;
                }
            }
            const float sc = simd_sum(part_s) * scale;
            const bool has_prev = (l > 0.0f);
            const float mn = has_prev ? max(m, sc) : sc;
            const float corr = has_prev ? precise::exp(m - mn) : 0.0f;
            const float p = precise::exp(sc - mn);
            l = l * corr + p;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float vx = kv_load(v_pool, kv_dtype, kb + c, v_first, bad);
                    o[t] = o[t] * corr + p * vx;
                }
            }
            m = mn;
        }
    }
    if (bad) atomic_store_explicit(&st[KV_ST_IN], 1u, memory_order_relaxed);
    if (lane == 0u) {
        sm[sg] = m;
        sl[sg] = l;
    }
    for (uint base = 0u; base < d; base += KV_CA_CHUNK) {
        const uint end = min(base + KV_CA_CHUNK, d);
        for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
            const uint c = lane + 32u * t;
            if (base <= c && c < end) so[sg][c - base] = o[t];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base <= tid && tid < end) {
            float mx = 0.0f;
            bool any = false;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] > 0.0f) {
                    mx = any ? max(mx, sm[s]) : sm[s];
                    any = true;
                }
            }
            float total = 0.0f;
            float acc = 0.0f;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] <= 0.0f) continue;
                const float w = bf16_acc ? kv_bf16(precise::exp(sm[s] - mx)) : precise::exp(sm[s] - mx);
                total = bf16_acc ? kv_bf16(total + kv_bf16(sl[s] * w)) : (total + sl[s] * w);
                acc = bf16_acc ? kv_bf16(acc + kv_bf16(so[s][tid - base] * w)) : (acc + so[s][tid - base] * w);
            }
            if (splits > 1u) {
                const ulong pb = ((ulong)row * splits + split) * (d + 2u);
                if (tid == 0u) {
                    part[pb] = mx;
                    part[pb + 1u] = total;
                }
                part[pb + 2u + tid] = acc;
            } else if (!any) {
                atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
                out[qbase + tid] = 0.0f;
            } else {
                const float y_raw = precise::divide(acc, total);
                const float y = bf16_acc ? kv_bf16(y_raw) : y_raw;
                if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
                out[qbase + tid] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Combine split-KV partials from `kv_cached_attn_typed` or `kv_paged_attn`.
/// Uses `part[at + 1u] > 0.0f` (`l > 0.0f`) as the non-empty split predicate so
/// no `-INFINITY` sentinel is needed under `-fmetal-math-mode=fast`.
kernel void kv_paged_attn_merge(
    device const float *part [[buffer(0)]],
    device float *out [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &d [[buffer(3)]],
    constant uint &splits_raw [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= d) return;
    const bool bf16_acc = (splits_raw & 0x80000000u) != 0u;
    const uint splits = splits_raw & 0x7fffffffu;
    const ulong row = (ulong)tg.y * ntg.x + tg.x;
    const ulong pb = row * splits * (d + 2u);
    float mx = 0.0f;
    bool any = false;
    for (uint s = 0u; s < splits; ++s) {
        const ulong at = pb + (ulong)s * (d + 2u);
        if (part[at + 1u] > 0.0f) {
            mx = any ? max(mx, part[at]) : part[at];
            any = true;
        }
    }
    if (!any) {
        atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
        out[row * d + tid] = 0.0f;
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const ulong at = pb + (ulong)s * (d + 2u);
        if (part[at + 1u] <= 0.0f) continue;
        const float w = bf16_acc ? kv_bf16(precise::exp(part[at] - mx)) : precise::exp(part[at] - mx);
        total = bf16_acc ? kv_bf16(total + kv_bf16(part[at + 1u] * w)) : (total + part[at + 1u] * w);
        acc = bf16_acc ? kv_bf16(acc + kv_bf16(part[at + 2u + tid] * w)) : (acc + part[at + 2u + tid] * w);
    }
    const float y_raw = precise::divide(acc, total);
    const float y = bf16_acc ? kv_bf16(y_raw) : y_raw;
    if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
    out[row * d + tid] = y;
}
