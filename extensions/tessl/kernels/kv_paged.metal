// Typed KV cache write, split cached attention, paged KV cache write, and
// paged grouped-query causal attention for F32, BF16, and OCP FP8 E4M3FN caches.
//
// Fast-math safe: uses `-FLT_MAX` with `l > 0.0f` (never `-INFINITY`).
// Status slab contract: `st[0]` = ST_IN (non-finite input), `st[1]` = ST_OUT
// (non-finite output), `ST_WORDS = 8`.
#include "fp8_e4m3.h"

#define KV_ST_IN 0u
#define KV_ST_OUT 1u
#define KV_ST_WORDS 8u

#define KV_CA_SG 32u
#define KV_CA_THREADS (KV_CA_SG * 32u)
#define KV_CA_MAX_D 256u
#define KV_CA_PER_LANE 8u
#define KV_CA_CHUNK 128u

/// Grid-stride finiteness scan over an OCP FP8 E4M3FN window (`n` bytes from
/// `first` under 4-byte bind alignment). `0x7f` and `0xff` are NaN.
kernel void tessl_check_finite_fp8(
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
        bad = bad || ((x[(ulong)first + (ulong)j] & 0x7fu) == 0x7fu);
        if (n - j <= stride) break;
    }
    if (bad) {
        atomic_store_explicit(&st[word], 1u, memory_order_relaxed);
    }
}

/// Typed ring-cache write: writes `src` (`src_dtype`: 0 = F32, 1 = Bf16,
/// 2 = Fp8E4M3) into `cache` (`cache_dtype`: 1 = Bf16, 2 = Fp8E4M3) ring
/// slots `(at_slot + t) % cap`, only if `st[KV_ST_IN] == 0 && st[KV_ST_OUT] == 0`.
kernel void tessl_kv_write_typed(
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
    constant uint &src_first [[buffer(11)]],
    constant uint &cache_first [[buffer(12)]],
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
    const ulong dst_idx = (ulong)cache_first + (ulong)b * cap_span + (ulong)slot * row + (r - t * row);
    const ulong src_idx = (ulong)src_first + (ulong)i;
    if (cache_dtype == 1u) {
        device ushort *dst16 = reinterpret_cast<device ushort *>(cache);
        if (src_dtype == 0u) {
            const float v = reinterpret_cast<device const float *>(src)[src_idx];
            dst16[dst_idx] = tessl_f32_to_bf16_bits(v);
        } else {
            dst16[dst_idx] = reinterpret_cast<device const ushort *>(src)[src_idx];
        }
    } else {
        if (src_dtype == 0u) {
            const float v = reinterpret_cast<device const float *>(src)[src_idx];
            cache[dst_idx] = tessl_f32_to_fp8_e4m3(v);
        } else {
            cache[dst_idx] = src[src_idx];
        }
    }
}

/// Typed split-key cached causal attention reading `Bf16` (1) or `Fp8E4M3` (2)
/// ring caches. When `splits > 1`, writes `(max, sum, unnormalized output)` per
/// split to `part` for `tessl_cached_attn_merge`.
kernel void tessl_cached_attn_typed(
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
    constant uint &cache_dtype [[buffer(17)]],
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
        qs[c] = bf16_acc ? tessl_bf16(x) : x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -FLT_MAX;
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
                    const float kx = tessl_ld_kv(k, (ulong)k_first + kb + c, cache_dtype, bad);
                    dot = tessl_bf16(dot + tessl_bf16(qs[c] * tessl_bf16(kx)));
                }
                const float s = tessl_bf16(dot * tessl_bf16(scale));
                const float mn = (l > 0.0f) ? max(m, s) : s;
                const float corr = (l > 0.0f) ? tessl_bf16(precise::exp(m - mn)) : 0.0f;
                const float p = tessl_bf16(precise::exp(s - mn));
                l = tessl_bf16(tessl_bf16(l * corr) + p);
                for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                    const uint c = lane + 32u * t;
                    if (c < d) {
                        const float vx = tessl_ld_kv(v, (ulong)v_first + kb + c, cache_dtype, bad);
                        o[t] = tessl_bf16(tessl_bf16(o[t] * corr) + tessl_bf16(p * tessl_bf16(vx)));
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
                    const float kx = tessl_ld_kv(k, (ulong)k_first + kb + c, cache_dtype, bad);
                    part_s += qs[c] * kx;
                }
            }
            const float s = simd_sum(part_s) * scale;
            const float mn = (l > 0.0f) ? max(m, s) : s;
            const float corr = (l > 0.0f) ? precise::exp(m - mn) : 0.0f;
            const float p = precise::exp(s - mn);
            l = l * corr + p;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float vx = tessl_ld_kv(v, (ulong)v_first + kb + c, cache_dtype, bad);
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
            float mx = -FLT_MAX;
            bool has_any = false;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] > 0.0f) {
                    mx = has_any ? max(mx, sm[s]) : sm[s];
                    has_any = true;
                }
            }
            float total = 0.0f;
            float acc = 0.0f;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (!(sl[s] > 0.0f)) continue;
                const float w = bf16_acc ? tessl_bf16(precise::exp(sm[s] - mx)) : precise::exp(sm[s] - mx);
                total = bf16_acc ? tessl_bf16(total + tessl_bf16(sl[s] * w)) : (total + sl[s] * w);
                acc = bf16_acc ? tessl_bf16(acc + tessl_bf16(so[s][tid - base] * w)) : (acc + so[s][tid - base] * w);
            }
            if (splits > 1u) {
                const ulong pb = ((((ulong)b * tq + i) * heads + hh) * splits + split) * (d + 2u);
                if (tid == 0u) {
                    part[pb] = mx;
                    part[pb + 1u] = total;
                }
                part[pb + 2u + tid] = acc;
            } else {
                const float y_raw = precise::divide(acc, total);
                const float y = bf16_acc ? tessl_bf16(y_raw) : y_raw;
                if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
                out[qbase + tid] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Combine `tessl_cached_attn_typed` splits in index order. Empty splits have
/// `part[at + 1u] == 0.0f` and contribute nothing.
kernel void tessl_cached_attn_merge(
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
    float mx = -FLT_MAX;
    bool has_any = false;
    for (uint s = 0u; s < splits; ++s) {
        const ulong at = pb + (ulong)s * (d + 2u);
        if (part[at + 1u] > 0.0f) {
            mx = has_any ? max(mx, part[at]) : part[at];
            has_any = true;
        }
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const ulong at = pb + (ulong)s * (d + 2u);
        if (!(part[at + 1u] > 0.0f)) continue;
        const float w = bf16_acc ? tessl_bf16(precise::exp(part[at] - mx)) : precise::exp(part[at] - mx);
        total = bf16_acc ? tessl_bf16(total + tessl_bf16(part[at + 1u] * w)) : (total + part[at + 1u] * w);
        acc = bf16_acc ? tessl_bf16(acc + tessl_bf16(part[at + 2u + tid] * w)) : (acc + part[at + 2u + tid] * w);
    }
    const float y_raw = precise::divide(acc, total);
    const float y = bf16_acc ? tessl_bf16(y_raw) : y_raw;
    if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
    out[row * d + tid] = y;
}

/// Paged KV cache write: scatters `src` (`[N, Hkv, D]`, `src_dtype` in
/// `0 = F32, 1 = Bf16, 2 = Fp8E4M3`) into `pool` (`[num_blocks, block_size,
/// Hkv, D]`, `pool_dtype` in `0/1/2`) via `slot_mapping[N]`, only if
/// `st[KV_ST_IN] == 0 && st[KV_ST_OUT] == 0`.
kernel void tessl_paged_kv_write(
    device const uchar *src [[buffer(0)]],
    device uchar *pool [[buffer(1)]],
    device const uint *slot_mapping [[buffer(2)]],
    device const uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &row [[buffer(5)]],
    constant uint &pool_dtype [[buffer(6)]],
    constant uint &src_dtype [[buffer(7)]],
    constant uint &src_first [[buffer(8)]],
    constant uint &pool_first [[buffer(9)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    if (st[KV_ST_IN] != 0u || st[KV_ST_OUT] != 0u) {
        return;
    }
    const uint tok = i / row;
    const uint col = i - tok * row;
    const uint slot = slot_mapping[tok];
    const ulong dst_idx = (ulong)pool_first + (ulong)slot * row + col;
    const ulong src_idx = (ulong)src_first + (ulong)i;
    if (pool_dtype == 0u) {
        reinterpret_cast<device float *>(pool)[dst_idx] =
            reinterpret_cast<device const float *>(src)[src_idx];
    } else if (pool_dtype == 1u) {
        device ushort *dst16 = reinterpret_cast<device ushort *>(pool);
        if (src_dtype == 0u) {
            const float v = reinterpret_cast<device const float *>(src)[src_idx];
            dst16[dst_idx] = tessl_f32_to_bf16_bits(v);
        } else {
            dst16[dst_idx] = reinterpret_cast<device const ushort *>(src)[src_idx];
        }
    } else {
        if (src_dtype == 0u) {
            const float v = reinterpret_cast<device const float *>(src)[src_idx];
            pool[dst_idx] = tessl_f32_to_fp8_e4m3(v);
        } else {
            pool[dst_idx] = src[src_idx];
        }
    }
}

/// Paged grouped-query causal attention: one threadgroup of `KV_CA_THREADS` per
/// `(head, token)` (`tg.x = h`, `tg.y = tok`) over `k_pool`, `v_pool`
/// (`cache_dtype`: `0 = F32`, `1 = Bf16`, `2 = Fp8E4M3`). Deterministic
/// simdgroup merge in index order, folded `KV_ST_IN` / `KV_ST_OUT` finite checks.
kernel void tessl_paged_attn(
    device const float *q [[buffer(0)]],
    device const uchar *k_pool [[buffer(1)]],
    device const uchar *v_pool [[buffer(2)]],
    device const uint *block_tables [[buffer(3)]],
    device const uint *context_lens [[buffer(4)]],
    device const uint *query_offsets [[buffer(5)]],
    device float *out [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &heads [[buffer(8)]],
    constant uint &kv_heads [[buffer(9)]],
    constant uint &d [[buffer(10)]],
    constant uint &block_size [[buffer(11)]],
    constant uint &max_blocks [[buffer(12)]],
    constant uint &num_seqs [[buffer(13)]],
    constant float &scale [[buffer(14)]],
    constant uint &window [[buffer(15)]],
    constant uint &flags [[buffer(16)]],
    constant uint &k_first [[buffer(17)]],
    constant uint &v_first [[buffer(18)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float qs[KV_CA_MAX_D];
    threadgroup float sm[KV_CA_SG];
    threadgroup float sl[KV_CA_SG];
    threadgroup float so[KV_CA_SG][KV_CA_CHUNK];
    const uint hh = tg.x;
    const uint tok = tg.y;
    const uint cache_dtype = flags & 0x3u;
    const bool bf16_acc = (flags & 0x80000000u) != 0u;
    if (d > KV_CA_MAX_D) {
        if (tid == 0u) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
        return;
    }

    // Binary search `query_offsets[0..=num_seqs]` for the sequence owning `tok`.
    uint lo_s = 0u;
    uint hi_s = num_seqs;
    while (lo_s + 1u < hi_s) {
        const uint mid = (lo_s + hi_s) >> 1u;
        if (query_offsets[mid] <= tok) {
            lo_s = mid;
        } else {
            hi_s = mid;
        }
    }
    const uint seq_id = lo_s;
    const uint q_start = query_offsets[seq_id];
    const uint q_end = query_offsets[seq_id + 1u];
    const uint tq = q_end - q_start;
    const uint ctx_len = context_lens[seq_id];
    const uint pos = ctx_len - tq + (tok - q_start);
    const uint lo = (window > 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint kh = hh / (heads / kv_heads);
    const ulong qbase = ((ulong)tok * heads + hh) * d;
    const ulong row_stride = (ulong)kv_heads * d;
    const ulong bt_base = (ulong)seq_id * max_blocks;

    bool bad = false;
    for (uint c = tid; c < d; c += KV_CA_THREADS) {
        const float x = q[qbase + c];
        bad = bad || !isfinite(x);
        qs[c] = bf16_acc ? tessl_bf16(x) : x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -FLT_MAX;
    float l = 0.0f;
    float o[KV_CA_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint j1 = pos + 1u;
    if (bf16_acc) {
        if (sg == 0u) {
            for (uint j = lo; j < j1; ++j) {
                const uint blk = block_tables[bt_base + j / block_size];
                const uint off = j % block_size;
                const ulong kb = ((ulong)blk * block_size + off) * row_stride + (ulong)kh * d;
                float dot = 0.0f;
                for (uint c = 0u; c < d; ++c) {
                    const float kx = tessl_ld_kv(k_pool, (ulong)k_first + kb + c, cache_dtype, bad);
                    dot = tessl_bf16(dot + tessl_bf16(qs[c] * tessl_bf16(kx)));
                }
                const float s = tessl_bf16(dot * tessl_bf16(scale));
                const float mn = (l > 0.0f) ? max(m, s) : s;
                const float corr = (l > 0.0f) ? tessl_bf16(precise::exp(m - mn)) : 0.0f;
                const float p = tessl_bf16(precise::exp(s - mn));
                l = tessl_bf16(tessl_bf16(l * corr) + p);
                for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                    const uint c = lane + 32u * t;
                    if (c < d) {
                        const float vx = tessl_ld_kv(v_pool, (ulong)v_first + kb + c, cache_dtype, bad);
                        o[t] = tessl_bf16(tessl_bf16(o[t] * corr) + tessl_bf16(p * tessl_bf16(vx)));
                    }
                }
                m = mn;
            }
        }
    } else {
        for (uint j = lo + sg; j < j1; j += KV_CA_SG) {
            const uint blk = block_tables[bt_base + j / block_size];
            const uint off = j % block_size;
            const ulong kb = ((ulong)blk * block_size + off) * row_stride + (ulong)kh * d;
            float part_s = 0.0f;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float kx = tessl_ld_kv(k_pool, (ulong)k_first + kb + c, cache_dtype, bad);
                    part_s += qs[c] * kx;
                }
            }
            const float s = simd_sum(part_s) * scale;
            const float mn = (l > 0.0f) ? max(m, s) : s;
            const float corr = (l > 0.0f) ? precise::exp(m - mn) : 0.0f;
            const float p = precise::exp(s - mn);
            l = l * corr + p;
            for (uint t = 0u; t < KV_CA_PER_LANE; ++t) {
                const uint c = lane + 32u * t;
                if (c < d) {
                    const float vx = tessl_ld_kv(v_pool, (ulong)v_first + kb + c, cache_dtype, bad);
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
            float mx = -FLT_MAX;
            bool has_any = false;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (sl[s] > 0.0f) {
                    mx = has_any ? max(mx, sm[s]) : sm[s];
                    has_any = true;
                }
            }
            float total = 0.0f;
            float acc = 0.0f;
            for (uint s = 0u; s < KV_CA_SG; ++s) {
                if (!(sl[s] > 0.0f)) continue;
                const float w = bf16_acc ? tessl_bf16(precise::exp(sm[s] - mx)) : precise::exp(sm[s] - mx);
                total = bf16_acc ? tessl_bf16(total + tessl_bf16(sl[s] * w)) : (total + sl[s] * w);
                acc = bf16_acc ? tessl_bf16(acc + tessl_bf16(so[s][tid - base] * w)) : (acc + so[s][tid - base] * w);
            }
            const float y_raw = precise::divide(acc, total);
            const float y = bf16_acc ? tessl_bf16(y_raw) : y_raw;
            if (!isfinite(y)) atomic_store_explicit(&st[KV_ST_OUT], 1u, memory_order_relaxed);
            out[qbase + tid] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
