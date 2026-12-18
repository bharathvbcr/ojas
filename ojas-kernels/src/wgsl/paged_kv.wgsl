// Low-precision KV-cache write/read (F32/BF16/FP8 E4M3FN) and paged KV-cache
// write and attention kernels.

@group(0) @binding(2) var<storage, read> p_a: array<f32>;
@group(0) @binding(3) var<storage, read> p_b: array<u32>;
@group(0) @binding(4) var<storage, read> p_c: array<u32>;
@group(0) @binding(5) var<storage, read> p_d: array<u32>;
@group(0) @binding(6) var<storage, read> p_e: array<u32>;
@group(0) @binding(7) var<storage, read> p_f: array<u32>;
@group(0) @binding(8) var<storage, read_write> p_out_u32: array<u32>;
@group(0) @binding(9) var<storage, read_write> p_out_f32: array<f32>;

const P_LANES: u32 = 64u;
const P_MAX_SPLIT: u32 = 1024u;
const P_MAX_D: u32 = 256u;

var<workgroup> pq_s: array<f32, P_MAX_D>;
var<workgroup> pp_s: array<f32, P_MAX_SPLIT>;
var<workgroup> p_red: array<f32, P_LANES>;
var<workgroup> p_red_has: array<u32, P_LANES>;

fn p_wg_max(lane: u32, x: f32, has: bool) -> f32 {
    p_red[lane] = x;
    p_red_has[lane] = select(0u, 1u, has);
    workgroupBarrier();
    for (var w = P_LANES / 2u; w > 0u; w = w / 2u) {
        if (lane < w) {
            if (p_red_has[lane + w] != 0u) {
                if (p_red_has[lane] != 0u) {
                    p_red[lane] = max(p_red[lane], p_red[lane + w]);
                } else {
                    p_red[lane] = p_red[lane + w];
                    p_red_has[lane] = 1u;
                }
            }
        }
        workgroupBarrier();
    }
    let r = p_red[0];
    workgroupBarrier();
    return r;
}

fn p_wg_sum(lane: u32, x: f32) -> f32 {
    p_red[lane] = x;
    workgroupBarrier();
    for (var w = P_LANES / 2u; w > 0u; w = w / 2u) {
        if (lane < w) { p_red[lane] = p_red[lane] + p_red[lane + w]; }
        workgroupBarrier();
    }
    let r = p_red[0];
    workgroupBarrier();
    return r;
}

fn fp8_to_f32(b: u32) -> f32 {
    let sign = (b & 0x80u) << 24u;
    let exp = (b >> 3u) & 0x0fu;
    let mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) { return bitcast<f32>(sign); }
        let v = f32(mant) * (1.0 / 512.0);
        return select(v, -v, sign != 0u);
    }
    if (exp == 0x0fu && mant == 0x07u) {
        raise();
        return bitcast<f32>(sign | 0x7fc00000u);
    }
    return bitcast<f32>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

fn f32_to_fp8(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    let sign = (bits >> 24u) & 0x80u;
    let abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) { return sign | 0x7fu; }
    let abs_x = bitcast<f32>(abs_bits);
    if (abs_x == 0.0) { return sign; }
    if (abs_x >= 448.0) { return sign | 0x7eu; }
    let f32_exp = i32((abs_bits >> 23u) & 0xffu) - 127;
    let f32_mant = abs_bits & 0x007fffffu;
    if (f32_exp >= -6) {
        var e4 = u32(f32_exp + 7);
        let low = f32_mant & 0x000fffffu;
        let half = 0x00080000u;
        var m3 = f32_mant >> 20u;
        if (low > half || (low == half && (m3 & 1u) != 0u)) {
            m3 = m3 + 1u;
            if (m3 == 8u) {
                m3 = 0u;
                e4 = e4 + 1u;
            }
        }
        if (e4 > 15u || (e4 == 15u && m3 >= 7u)) { return sign | 0x7eu; }
        return sign | (e4 << 3u) | m3;
    }
    if (f32_exp < -10) { return sign; }
    let sig = (1u << 23u) | f32_mant;
    let shift = u32(14 - f32_exp);
    let mask = (1u << shift) - 1u;
    let half = 1u << (shift - 1u);
    let low = sig & mask;
    var m = sig >> shift;
    if (low > half || (low == half && (m & 1u) != 0u)) {
        m = m + 1u;
    }
    return sign | m;
}

// Read element `idx` from k_pool (which == 0) or v_pool (which == 1) with
// dtype: 0 = F32, 1 = BF16, 2 = FP8 E4M3FN.
fn ld_kv(which: u32, idx: u32, dtype: u32) -> f32 {
    if (dtype == 0u) {
        let w = select(p_b[idx], p_c[idx], which != 0u);
        if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
        return bitcast<f32>(w);
    }
    if (dtype == 1u) {
        let word = select(p_b[idx >> 1u], p_c[idx >> 1u], which != 0u);
        let w = ((word >> ((idx & 1u) * 16u)) & 0xffffu) << 16u;
        if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
        return bitcast<f32>(w);
    }
    let word = select(p_b[idx >> 2u], p_c[idx >> 2u], which != 0u);
    let b = (word >> ((idx & 3u) * 8u)) & 0xffu;
    return fp8_to_f32(b);
}

// Pack 1 (F32), 2 (BF16), or 4 (FP8) elements starting at `base` in `p_a` into a u32.
fn pack_src_word(base: u32, dtype: u32) -> u32 {
    if (dtype == 0u) {
        return bitcast<u32>(p_a[base]);
    }
    if (dtype == 1u) {
        let lo = bf16_bits(bitcast<u32>(p_a[base]));
        let hi = bf16_bits(bitcast<u32>(p_a[base + 1u]));
        return lo | (hi << 16u);
    }
    let b0 = f32_to_fp8(p_a[base]);
    let b1 = f32_to_fp8(p_a[base + 1u]);
    let b2 = f32_to_fp8(p_a[base + 2u]);
    let b3 = f32_to_fp8(p_a[base + 3u]);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

// kv_write_typed: writes F32 src [B, Tn, row] into BF16 or FP8 ring cache
// dst [B, Tcap, row] in whole u32 words.
// Bindings: p_a (src f32), p_d (status_in), p_out_u32 (cache).
// Words: 0 total_words, 1 per_src_words (Tn * row_words),
// 2 per_dst_words (Tcap * row_words), 3 at % Tcap, 4 row_words, 5 Tcap,
// 6 dtype (1 = BF16, 2 = FP8), 7 elems_per_word (2 or 4).
@compute @workgroup_size(256, 1, 1)
fn kv_write_typed(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if ((p_d[0] | p_d[1] | p_d[2] | p_d[3]) != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let per_src = pw(1u);
    let per_dst = pw(2u);
    let at_mod = pw(3u);
    let row_words = pw(4u);
    let cap = pw(5u);
    let dtype = pw(6u);
    let epw = pw(7u);

    let b = i / per_src;
    let r = i % per_src;
    let t = r / row_words;
    let w = r % row_words;
    let slot = (at_mod + t) % cap;
    let dst_idx = b * per_dst + slot * row_words + w;
    p_out_u32[dst_idx] = pack_src_word(i * epw, dtype);
}

// cattn_typed_split: split-key cached attention reading BF16/FP8 caches.
// Bindings: p_a (q f32), p_b (k_cache u32), p_c (v_cache u32), p_out_f32 (part).
// Words: same 0..12 as cattn_split, plus 13 cache_dtype (1 = BF16, 2 = FP8).
@compute @workgroup_size(64, 1, 1)
fn cattn_typed_split(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tq = pw(1u);
    let heads = pw(2u);
    let kv_heads = pw(3u);
    let dim = pw(4u);
    let cap = pw(5u);
    let kv_len = pw(6u);
    let split = pw(7u);
    let splits = pw(8u);
    let scale = pf(9u);
    let s = wg.x;
    let rh = wg.y + pw(10u);
    let i = rh / heads;
    let h = rh % heads;
    let b = wg.z;
    let lane = lid.x;
    let dtype = pw(13u);

    if (dim > P_MAX_D || kv_heads == 0u || heads == 0u) {
        if (lane == 0u) { raise(); }
        return;
    }
    if ((heads % kv_heads) != 0u) {
        if (lane == 0u) { raise(); }
        return;
    }
    let pos = kv_len - tq + i;
    let window = pw(11u);
    var lo = 0u;
    if (window > 0u && pos + 1u > window) { lo = pos + 1u - window; }
    let first = pw(12u) + s * split;
    let start = max(first, lo);
    let end = min(first + split, pos + 1u);
    let base = (((b * tq + i) * heads + h) * splits + s) * (dim + 2u);
    if (start >= end) {
        if (lane == 0u) {
            p_out_f32[base] = 0.0;
            p_out_f32[base + 1u] = 0.0;
        }
        for (var d = lane; d < dim; d = d + P_LANES) {
            p_out_f32[base + 2u + d] = 0.0;
        }
        return;
    }
    let qbase = ((b * tq + i) * heads + h) * dim;
    for (var d = lane; d < dim; d = d + P_LANES) {
        pq_s[d] = p_a[qbase + d];
    }
    workgroupBarrier();
    let kvh = h / (heads / kv_heads);
    let row = kv_heads * dim;
    let kvbase = (b * cap) * row + kvh * dim;
    var peak = 0.0;
    var has_peak = false;
    for (var j = start + lane; j < end; j = j + P_LANES) {
        let kb = kvbase + (j % cap) * row;
        var dot = 0.0;
        for (var d = 0u; d < dim; d = d + 1u) {
            dot = dot + pq_s[d] * ld_kv(0u, kb + d, dtype);
        }
        let sc = dot * scale;
        report(sc);
        pp_s[j - start] = sc;
        if (has_peak) {
            peak = max(peak, sc);
        } else {
            peak = sc;
            has_peak = true;
        }
    }
    let m = p_wg_max(lane, peak, has_peak);
    var acc_l = 0.0;
    for (var j = start + lane; j < end; j = j + P_LANES) {
        let p = exp(pp_s[j - start] - m);
        pp_s[j - start] = p;
        acc_l = acc_l + p;
    }
    let l = p_wg_sum(lane, acc_l);
    for (var d = lane; d < dim; d = d + P_LANES) {
        var acc = 0.0;
        for (var j = start; j < end; j = j + 1u) {
            acc = acc + pp_s[j - start] * ld_kv(1u, kvbase + (j % cap) * row + d, dtype);
        }
        p_out_f32[base + 2u + d] = acc;
    }
    if (lane == 0u) {
        p_out_f32[base] = m;
        p_out_f32[base + 1u] = l;
    }
}

// paged_kv_write: writes F32 src [n_tokens, kv_heads, head_dim] into paged pool
// [num_blocks, block_size, kv_heads, head_dim] (F32, BF16, or FP8) via slot_mapping.
// Bindings: p_a (src f32), p_b (slot_mapping u32), p_d (status_in), p_out_u32 (pool).
// Words: 0 total_words, 1 row_words, 2 dtype (0/1/2), 3 elems_per_word (1/2/4).
@compute @workgroup_size(256, 1, 1)
fn paged_kv_write(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if ((p_d[0] | p_d[1] | p_d[2] | p_d[3]) != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let row_words = pw(1u);
    let dtype = pw(2u);
    let epw = pw(3u);

    let tok = i / row_words;
    let w = i % row_words;
    let slot = p_b[tok];
    if (slot == 0xffffffffu) { return; }
    p_out_u32[slot * row_words + w] = pack_src_word(i * epw, dtype);
}

// paged_kv_copy_blocks: copies whole physical blocks inside a paged KV pool
// [num_blocks, block_size, kv_heads, head_dim] (F32, BF16, or FP8) in whole u32 words.
// Bindings: p_b (block_mapping u32 [num_pairs, 2]), p_out_u32 (pool).
// Words: 0 total_words (num_pairs * block_words), 1 block_words.
@compute @workgroup_size(256, 1, 1)
fn paged_kv_copy_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let block_words = pw(1u);
    let pair = i / block_words;
    let w = i % block_words;
    let src_blk = p_b[pair * 2u];
    let dst_blk = p_b[pair * 2u + 1u];
    p_out_u32[dst_blk * block_words + w] = p_out_u32[src_blk * block_words + w];
}

// paged_attn: one workgroup per (query_token, head) on a folded grid.
// Bindings: p_a (q f32), p_b (k_pool u32), p_c (v_pool u32),
// p_d (block_tables u32), p_e (context_lens u32), p_f (query_offsets u32),
// p_out_f32 (out f32).
// Words: 0 total_rows (total_q * heads), 1 heads, 2 kv_heads, 3 head_dim,
// 4 block_size, 5 max_blocks_per_seq, 6 scale_bits, 7 window (0 = none),
// 8 dtype (0 = F32, 1 = BF16, 2 = FP8), 9 num_seqs.
@compute @workgroup_size(64, 1, 1)
fn paged_attn(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row_id = flat_group(wg, nwg);
    if (row_id >= pw(0u)) { return; }
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let dim = pw(3u);
    let block_size = pw(4u);
    let max_blocks = pw(5u);
    let scale = pf(6u);
    let window = pw(7u);
    let dtype = pw(8u);
    let num_seqs = pw(9u);
    let lane = lid.x;

    if (dim > P_MAX_D || kv_heads == 0u || heads == 0u || (heads % kv_heads) != 0u || num_seqs == 0u) {
        if (lane == 0u) { raise(); }
        return;
    }

    let tok = row_id / heads;
    let h = row_id % heads;
    let kvh = h / (heads / kv_heads);

    // Binary search query_offsets[0..=num_seqs] for the sequence owning `tok`.
    var lo_s = 0u;
    var hi_s = num_seqs;
    while (lo_s + 1u < hi_s) {
        let mid = (lo_s + hi_s) >> 1u;
        if (p_f[mid] <= tok) {
            lo_s = mid;
        } else {
            hi_s = mid;
        }
    }
    let seq_id = lo_s;
    let q_start = p_f[seq_id];
    let q_end = p_f[seq_id + 1u];
    let tq = q_end - q_start;
    let ctx_len = p_e[seq_id];
    let q_pos = ctx_len - tq + (tok - q_start);
    var lo = 0u;
    if (window > 0u && q_pos + 1u > window) {
        lo = q_pos + 1u - window;
    }
    let qbase = row_id * dim;
    for (var d = lane; d < dim; d = d + P_LANES) {
        pq_s[d] = p_a[qbase + d];
    }
    workgroupBarrier();

    let row_stride = kv_heads * dim;
    let bt_base = seq_id * max_blocks;

    var m = 0.0;
    var has_m = false;
    var l = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;

    let total_keys = q_pos + 1u - lo;
    for (var tile = 0u; tile < total_keys; tile = tile + P_LANES) {
        let j = lo + tile + lane;
        let is_live = j <= q_pos;
        var sc = 0.0;
        if (is_live) {
            let blk = p_d[bt_base + j / block_size];
            let off = j % block_size;
            let kbase = (blk * block_size + off) * row_stride + kvh * dim;
            var dot = 0.0;
            for (var d = 0u; d < dim; d = d + 1u) {
                dot = dot + pq_s[d] * ld_kv(0u, kbase + d, dtype);
            }
            sc = dot * scale;
            report(sc);
        }
        let tile_max = p_wg_max(lane, sc, is_live);
        let new_m = select(tile_max, max(m, tile_max), has_m);
        let alpha = select(0.0, exp(m - new_m), has_m);
        let p = select(0.0, exp(sc - new_m), is_live);
        pp_s[lane] = p;
        let tile_l = p_wg_sum(lane, p);

        l = l * alpha + tile_l;
        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        acc2 = acc2 * alpha;
        acc3 = acc3 * alpha;
        m = new_m;
        has_m = true;

        let tile_end = min(P_LANES, total_keys - tile);
        let d0 = lane;
        let d1 = lane + P_LANES;
        let d2 = lane + 2u * P_LANES;
        let d3 = lane + 3u * P_LANES;
        for (var t = 0u; t < tile_end; t = t + 1u) {
            let pt = pp_s[t];
            let pos = lo + tile + t;
            let blk = p_d[bt_base + pos / block_size];
            let off = pos % block_size;
            let vbase = (blk * block_size + off) * row_stride + kvh * dim;
            if (d0 < dim) { acc0 = acc0 + pt * ld_kv(1u, vbase + d0, dtype); }
            if (d1 < dim) { acc1 = acc1 + pt * ld_kv(1u, vbase + d1, dtype); }
            if (d2 < dim) { acc2 = acc2 + pt * ld_kv(1u, vbase + d2, dtype); }
            if (d3 < dim) { acc3 = acc3 + pt * ld_kv(1u, vbase + d3, dtype); }
        }
        workgroupBarrier();
    }

    let inv_l = 1.0 / l;
    let d0 = lane;
    let d1 = lane + P_LANES;
    let d2 = lane + 2u * P_LANES;
    let d3 = lane + 3u * P_LANES;
    if (d0 < dim) { let o = acc0 * inv_l; report(o); p_out_f32[qbase + d0] = o; }
    if (d1 < dim) { let o = acc1 * inv_l; report(o); p_out_f32[qbase + d1] = o; }
    if (d2 < dim) { let o = acc2 * inv_l; report(o); p_out_f32[qbase + d2] = o; }
    if (d3 < dim) { let o = acc3 * inv_l; report(o); p_out_f32[qbase + d3] = o; }
}
