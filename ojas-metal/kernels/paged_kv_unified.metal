// Unified paged-KV Metal kernels:
//   - ojas_paged_kv_write_q8: symmetric per-(token, kv_head) int8 quantization into [num_blocks, block_size, Hkv, 1 + ceil(D/4)] u32 pages
//   - ojas_paged_kv_attn_q8: simdgroup-cooperative single-pass online-softmax paged attention over Q8 pages
//   - ojas_paged_kv_copy_blocks_check / ojas_paged_kv_copy_blocks: fail-closed block copy for F32/Bf16/Fp8E4M3 pools
//
// Compiled with -std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe.
// Status words (matching ojas_backend.metal):
//   0 (ST_IN):  non-finite input or out-of-range slot/block/seq_len
//   1 (ST_OUT): non-finite output

#include <metal_stdlib>
using namespace metal;

#define PKV_ST_IN 0u
#define PKV_ST_OUT 1u
#define PKV_KV_F32 0u
#define PKV_KV_BF16 1u
#define PKV_KV_FP8 2u

inline float pkv_q8_dequant(device const uint *pool, ulong base, uint d, float scale)
{
    const uint word = pool[base + 1ul + ulong(d >> 2u)];
    const uint byte_u = (word >> ((d & 3u) * 8u)) & 0xffu;
    const int q = (byte_u >= 128u) ? (int(byte_u) - 256) : int(byte_u);
    return float(q) * scale;
}

// 1 thread per (t, hkv) pair. Host already ran finite-check on `src` and
// `tessl_paged_kv_check` on `slot_mapping` (if needed).
kernel void ojas_paged_kv_write_q8(
    device const float *src [[buffer(0)]],
    device const uint *slot_mapping [[buffer(1)]],
    device uint *pool [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &num_tokens [[buffer(4)]],
    constant uint &kv_heads [[buffer(5)]],
    constant uint &head_dim [[buffer(6)]],
    constant uint &pool_last [[buffer(7)]],
    constant uint &total_slots [[buffer(8)]],
    constant uint &pool_first [[buffer(9)]],
    constant uint &src_first [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total_rows = num_tokens * kv_heads;
    if (gid >= total_rows) return;
    if (atomic_load_explicit(&st[PKV_ST_IN], memory_order_relaxed) != 0u) return;

    const uint t = gid / kv_heads;
    const uint h = gid % kv_heads;
    const uint slot = slot_mapping[t];
    if (slot == 0xffffffffu) return;
    if (slot >= total_slots) {
        atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
        return;
    }

    const ulong src_base = ulong(src_first) + ulong(gid) * ulong(head_dim);
    float max_abs = 0.0f;
    for (uint d = 0u; d < head_dim; ++d) {
        const float v = src[src_base + ulong(d)];
        if (!isfinite(v)) {
            atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
            return;
        }
        max_abs = max(max_abs, fabs(v));
    }
    const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    const ulong dst_base = ulong(pool_first) + (ulong(slot) * ulong(kv_heads) + ulong(h)) * ulong(pool_last);
    pool[dst_base] = as_type<uint>(scale);

    const uint n_words = (head_dim + 3u) / 4u;
    for (uint w = 0u; w < n_words; ++w) {
        uint packed = 0u;
        for (uint lane = 0u; lane < 4u; ++lane) {
            const uint d = w * 4u + lane;
            int q = 0;
            if (d < head_dim) {
                const float scaled = src[src_base + ulong(d)] * inv_scale;
                const int qi = int(rint(scaled));
                q = clamp(qi, -127, 127);
            }
            const uint byte_u = uint(q & 0xff);
            packed |= (byte_u << (lane * 8u));
        }
        pool[dst_base + 1ul + ulong(w)] = packed;
    }
}

// Simdgroup-cooperative single-pass online-softmax paged attention over Q8 pages.
// Threadgroup: 32 threads (1 simdgroup) per (b, t, h) query row.
// Grid: (batch * tq * heads, 1, 1) threadgroups.
// Supports head_dim <= 256 (8 register slots per lane).
kernel void ojas_paged_kv_attn_q8(
    device const float *q [[buffer(0)]],
    device const uint *k_pool [[buffer(1)]],
    device const uint *v_pool [[buffer(2)]],
    device const uint *block_tables [[buffer(3)]],
    device const uint *seq_lens [[buffer(4)]],
    device float *out [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    constant uint &batch [[buffer(7)]],
    constant uint &tq [[buffer(8)]],
    constant uint &heads [[buffer(9)]],
    constant uint &kv_heads [[buffer(10)]],
    constant uint &head_dim [[buffer(11)]],
    constant uint &block_size [[buffer(12)]],
    constant uint &max_blocks [[buffer(13)]],
    constant uint &num_blocks [[buffer(14)]],
    constant uint &pool_last [[buffer(15)]],
    constant uint &window [[buffer(16)]],
    constant float &scale [[buffer(17)]],
    constant uint &k_first [[buffer(18)]],
    constant uint &v_first [[buffer(19)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint total_rows = batch * tq * heads;
    if (tgid >= total_rows) return;

    const uint h = tgid % heads;
    const uint bt_idx = tgid / heads;
    const uint t = bt_idx % tq;
    const uint b = bt_idx / tq;
    const uint hkv = h / (heads / kv_heads);

    const uint sl = seq_lens[b];
    const uint max_ctx = max_blocks * block_size;
    if (sl < tq || sl > max_ctx) {
        if (lane == 0u) {
            atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
        }
        return;
    }

    const ulong q_base = ulong(tgid) * ulong(head_dim);
    float qr[8];
    float acc[8];
    bool bad_in = false;
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) {
            const float qv = q[q_base + ulong(d)];
            if (!isfinite(qv)) bad_in = true;
            qr[i] = qv;
        } else {
            qr[i] = 0.0f;
        }
        acc[i] = 0.0f;
    }
    if (bad_in) {
        atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
    }

    const uint q_pos = (sl - tq) + t;
    const uint lo = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    const uint hi = q_pos + 1u;

    float m = -INFINITY;
    float l = 0.0f;
    bool bad_blk = false;

    for (uint p = lo; p < hi; ++p) {
        const uint lb = p / block_size;
        const uint bo = p % block_size;
        const uint phys = block_tables[ulong(b) * ulong(max_blocks) + ulong(lb)];
        if (phys >= num_blocks) {
            bad_blk = true;
            break;
        }
        const ulong page_off = ((ulong(phys) * ulong(block_size) + ulong(bo)) * ulong(kv_heads) + ulong(hkv)) * ulong(pool_last);
        const ulong k_base = ulong(k_first) + page_off;
        const ulong v_base = ulong(v_first) + page_off;

        const float k_scale = as_type<float>(k_pool[k_base]);
        const float v_scale = as_type<float>(v_pool[v_base]);
        if (!isfinite(k_scale) || !isfinite(v_scale)) {
            bad_in = true;
        }

        float partial = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) {
                const float kv = pkv_q8_dequant(k_pool, k_base, d, k_scale);
                partial = fma(qr[i], kv, partial);
            }
        }
        const float dot = simd_sum(partial);
        const float score = dot * scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
        const float w = precise::exp(score - m_new);
        l = l * alpha + w;
        m = m_new;

        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) {
                const float vv = pkv_q8_dequant(v_pool, v_base, d, v_scale);
                acc[i] = acc[i] * alpha + w * vv;
            }
        }
    }

    if (bad_blk || bad_in) {
        atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    bool bad_out = false;
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) {
            const float ov = acc[i] * inv_l;
            if (!isfinite(ov)) bad_out = true;
            out[q_base + ulong(d)] = ov;
        }
    }
    if (bad_out) {
        atomic_store_explicit(&st[PKV_ST_OUT], 1u, memory_order_relaxed);
    }
}

// Bounds check for paged_kv_copy_blocks: validates every [src, dst] pair < num_blocks
// before any element is written to cache_pool.
kernel void ojas_paged_kv_copy_blocks_check(
    device const uint *block_mapping [[buffer(0)]],
    device atomic_uint *st [[buffer(1)]],
    constant uint &num_pairs [[buffer(2)]],
    constant uint &num_blocks [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_pairs) return;
    const uint src_blk = block_mapping[ulong(gid) * 2ul];
    const uint dst_blk = block_mapping[ulong(gid) * 2ul + 1ul];
    if (src_blk >= num_blocks || dst_blk >= num_blocks) {
        atomic_store_explicit(&st[PKV_ST_IN], 1u, memory_order_relaxed);
    }
}

// Copy physical blocks inside cache_pool according to block_mapping[num_pairs, 2].
// Grid: num_pairs * block_elems threads.
kernel void ojas_paged_kv_copy_blocks(
    device uchar *pool_raw [[buffer(0)]],
    device const uint *block_mapping [[buffer(1)]],
    device const uint *st [[buffer(2)]],
    constant uint &num_pairs [[buffer(3)]],
    constant uint &block_elems [[buffer(4)]],
    constant uint &dtype_tag [[buffer(5)]],
    constant uint &pool_first [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total = ulong(num_pairs) * ulong(block_elems);
    if (ulong(gid) >= total) return;
    if (st[PKV_ST_IN] != 0u) return;

    const uint pair = gid / block_elems;
    const uint elem = gid % block_elems;
    const uint src_blk = block_mapping[ulong(pair) * 2ul];
    const uint dst_blk = block_mapping[ulong(pair) * 2ul + 1ul];
    if (src_blk == dst_blk) return;

    const ulong src_idx = ulong(pool_first) + ulong(src_blk) * ulong(block_elems) + ulong(elem);
    const ulong dst_idx = ulong(pool_first) + ulong(dst_blk) * ulong(block_elems) + ulong(elem);

    if (dtype_tag == PKV_KV_F32) {
        device float *p = reinterpret_cast<device float *>(pool_raw);
        p[dst_idx] = p[src_idx];
    } else if (dtype_tag == PKV_KV_BF16) {
        device ushort *p = reinterpret_cast<device ushort *>(pool_raw);
        p[dst_idx] = p[src_idx];
    } else {
        pool_raw[dst_idx] = pool_raw[src_idx];
    }
}
