// Paged KV cache write and paged causal attention kernels (F32, Bf16, Q8).
//
// Bindings:
//   2: pkv_src     (read,  array<f32>) - src [N, Hkv, D] (write) or q [B, Tq, H, D] (attn)
//   3: pkv_k_pool  (read,  array<u32>) - K pool (attn)
//   4: pkv_v_pool  (read,  array<u32>) - V pool (attn)
//   5: pkv_idx0    (read,  array<u32>) - slot_mapping [N] (write) or block_tables [B, max_blk] (attn)
//   6: pkv_idx1    (read,  array<u32>) - status_in (write) or seq_lens [B] (attn)
//   7: pkv_pool_rw (rw,    array<u32>) - mutable pool (write)
//   8: pkv_out     (rw,    array<f32>) - output [B, Tq, H, D] (attn)

@group(0) @binding(2) var<storage, read> pkv_src: array<f32>;
@group(0) @binding(3) var<storage, read> pkv_k_pool: array<u32>;
@group(0) @binding(4) var<storage, read> pkv_v_pool: array<u32>;
@group(0) @binding(5) var<storage, read> pkv_idx0: array<u32>;
@group(0) @binding(6) var<storage, read> pkv_idx1: array<u32>;
@group(0) @binding(7) var<storage, read_write> pkv_pool_rw: array<u32>;
@group(0) @binding(8) var<storage, read_write> pkv_out: array<f32>;

// pw(0) = N * Hkv * D
// pw(1) = Hkv * D (token stride in f32)
// pw(2) = total_slots (num_blocks * block_size)
@compute @workgroup_size(256)
fn paged_kv_write_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = flat_group(wg, nwg) * 256u + lid;
    let total = pw(0u);
    if (idx >= total) { return; }
    // All seven mask words: the op's bit is in word `index >> 5`.
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3] | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6]) != 0u) {
        if (idx == 0u) { raise(); }
        return;
    }
    let tok_stride = pw(1u);
    let total_slots = pw(2u);
    let n = idx / tok_stride;
    let rem = idx % tok_stride;
    let slot = pkv_idx0[n];
    if (slot == 0xffffffffu) { return; }
    if (slot >= total_slots) { raise_range(); return; }
    let v = pkv_src[idx];
    report(v);
    pkv_pool_rw[slot * tok_stride + rem] = bitcast<u32>(v);
}

// pw(0) = N * (Hkv * D / 2) (bf16 pairs; requires (Hkv * D) % 2 == 0)
// pw(1) = Hkv * D / 2 (u32 words per token)
// pw(2) = total_slots
@compute @workgroup_size(256)
fn paged_kv_write_bf16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = flat_group(wg, nwg) * 256u + lid;
    let total_pairs = pw(0u);
    if (idx >= total_pairs) { return; }
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3] | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6]) != 0u) {
        if (idx == 0u) { raise(); }
        return;
    }
    let words_per_tok = pw(1u);
    let total_slots = pw(2u);
    let n = idx / words_per_tok;
    let rem = idx % words_per_tok;
    let slot = pkv_idx0[n];
    if (slot == 0xffffffffu) { return; }
    if (slot >= total_slots) { raise_range(); return; }
    let v0 = pkv_src[idx * 2u];
    let v1 = pkv_src[idx * 2u + 1u];
    report(v0);
    report(v1);
    let b0 = bf16_bits(bitcast<u32>(v0));
    let b1 = bf16_bits(bitcast<u32>(v1));
    pkv_pool_rw[slot * words_per_tok + rem] = (b0 & 0xffffu) | ((b1 & 0xffffu) << 16u);
}

// Correctly rounded (ties to even) a / b for positive, normal, finite f32
// operands whose quotient is normal. WGSL's `/` is only good to 2.5 ULP
// (15.7.4.1), and Metal's `max_abs / 127.0` does miss the CPU's by one, so the
// significands are divided in integers.
fn pkv_div(a: f32, b: f32) -> f32 {
    let a_bits = bitcast<u32>(a);
    let b_bits = bitcast<u32>(b);
    let mb = (b_bits & 0x7fffffu) | 0x800000u;
    var rem = (a_bits & 0x7fffffu) | 0x800000u;
    var e = i32(a_bits >> 23u) - i32(b_bits >> 23u) + 127;
    if (rem < mb) {
        rem = rem << 1u;
        e = e - 1;
    }
    // rem / mb is in [1, 2): 24 significand bits, then the round bit.
    var q = 0u;
    for (var i = 0u; i < 25u; i = i + 1u) {
        q = q << 1u;
        if (rem >= mb) {
            rem = rem - mb;
            q = q | 1u;
        }
        rem = rem << 1u;
    }
    let round_up = (q & 1u) != 0u && (rem != 0u || (q & 2u) != 0u);
    // A carry out of the significand moves into the exponent, as it should.
    let sig = (q >> 1u) + select(0u, 1u, round_up);
    return bitcast<f32>((u32(e) << 23u) + (sig - 0x800000u));
}

// Round to nearest, halves away from zero, as Rust's `f32::round` does. WGSL's
// `round` sends halves to even. `x - trunc(x)` is exact.
fn pkv_round(x: f32) -> f32 {
    let t = trunc(x);
    return t + select(0.0, sign(x), abs(x - t) >= 0.5);
}

// pw(0) = N * Hkv (one thread per (token, kv_head))
// pw(1) = Hkv
// pw(2) = D (head_dim)
// pw(3) = last_dim (1 + ceil(D / 4))
// pw(4) = total_slots
@compute @workgroup_size(256)
fn paged_kv_write_q8(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = flat_group(wg, nwg) * 256u + lid;
    let total = pw(0u);
    if (idx >= total) { return; }
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3] | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6]) != 0u) {
        if (idx == 0u) { raise(); }
        return;
    }
    let hkv = pw(1u);
    let d = pw(2u);
    let last_dim = pw(3u);
    let total_slots = pw(4u);
    let n = idx / hkv;
    let h = idx % hkv;
    let slot = pkv_idx0[n];
    if (slot == 0xffffffffu) { return; }
    if (slot >= total_slots) { raise_range(); return; }
    let src_base = idx * d;
    let dst_base = (slot * hkv + h) * last_dim;
    var max_abs = 0.0;
    for (var k = 0u; k < d; k = k + 1u) {
        let v = pkv_src[src_base + k];
        report(v);
        max_abs = max(max_abs, abs(v));
    }
    // Bit for bit `ojas_core::pack_q8_head`. A maximum below 2^-118 could leave
    // the normal range, where WGSL may flush anyway, so it keeps `/`.
    var scale = 0.0;
    var inv = 0.0;
    if (max_abs >= 0x1p-118) {
        scale = pkv_div(max_abs, 127.0);
        inv = pkv_div(1.0, scale);
    } else if (max_abs > 0.0) {
        scale = max_abs / 127.0;
        inv = select(0.0, 1.0 / scale, scale > 0.0);
    }
    pkv_pool_rw[dst_base] = bitcast<u32>(scale);
    let n_words = (d + 3u) / 4u;
    for (var w = 0u; w < n_words; w = w + 1u) {
        var packed = 0u;
        for (var lane = 0u; lane < 4u; lane = lane + 1u) {
            let k = w * 4u + lane;
            if (k < d) {
                let q = clamp(pkv_round(pkv_src[src_base + k] * inv), -127.0, 127.0);
                let qi = i32(q);
                packed = packed | ((u32(qi) & 0xffu) << (lane * 8u));
            }
        }
        pkv_pool_rw[dst_base + 1u + w] = packed;
    }
}

fn pkv_load_elem(is_k: bool, slot: u32, kv_h: u32, k: u32, hkv: u32, d: u32, page_dtype: u32) -> f32 {
    if (page_dtype == 0u) {
        let idx = (slot * hkv + kv_h) * d + k;
        let w = select(pkv_v_pool[idx], pkv_k_pool[idx], is_k);
        let v = bitcast<f32>(w);
        report(v);
        return v;
    } else if (page_dtype == 1u) {
        let idx = (slot * hkv + kv_h) * d + k;
        let word = select(pkv_v_pool[idx >> 1u], pkv_k_pool[idx >> 1u], is_k);
        let bits = (word >> ((idx & 1u) * 16u)) & 0xffffu;
        let v = bitcast<f32>(bits << 16u);
        report(v);
        return v;
    } else {
        let last_dim = 1u + (d + 3u) / 4u;
        let base = (slot * hkv + kv_h) * last_dim;
        let sc_w = select(pkv_v_pool[base], pkv_k_pool[base], is_k);
        let scale = bitcast<f32>(sc_w);
        report(scale);
        let q_w = select(pkv_v_pool[base + 1u + (k >> 2u)], pkv_k_pool[base + 1u + (k >> 2u)], is_k);
        let byte_u = (q_w >> ((k & 3u) * 8u)) & 0xffu;
        let qi = bitcast<i32>(byte_u << 24u) >> 24u;
        return f32(qi) * scale;
    }
}

const PKV_LANES: u32 = 64u;
const PKV_MAX_D: u32 = 256u;

var<workgroup> pkv_red: array<f32, PKV_LANES>;
var<workgroup> pkv_u_sl: u32;
var<workgroup> pkv_u_phys: u32;

fn pkv_wg_sum(lid: u32, x: f32) -> f32 {
    pkv_red[lid] = x;
    workgroupBarrier();
    for (var s = PKV_LANES / 2u; s > 0u; s = s / 2u) {
        if (lid < s) {
            pkv_red[lid] = pkv_red[lid] + pkv_red[lid + s];
        }
        workgroupBarrier();
    }
    let res = pkv_red[0];
    workgroupBarrier();
    return res;
}

// Single-pass online-softmax workgroup-tiled paged attention forward.
// One 64-lane workgroup per (b, tq, h) query row; Q and output accumulators stay in registers
// (4 elements per lane for head_dim <= 256) and pkv_out is written once at the end.
// pw(0) = B * Tq * H (total query rows; 1 workgroup per row)
// pw(1) = Tq
// pw(2) = H
// pw(3) = Hkv
// pw(4) = D (<= 256)
// pw(5) = block_size
// pw(6) = max_blocks_per_seq
// pw(7) = num_blocks
// pw(8) = page_dtype (0=F32, 1=Bf16, 2=Q8)
// pw(9) = window (0 = no window)
// pw(10) = bitcast<u32>(scale)
@compute @workgroup_size(64, 1, 1)
fn paged_attn_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row = flat_group(wg, nwg);
    let total = pw(0u);
    if (row >= total) { return; }
    let tq = pw(1u);
    let heads = pw(2u);
    let hkv = pw(3u);
    let d = pw(4u);
    if (d > PKV_MAX_D) {
        if (lid == 0u) { raise(); }
        return;
    }
    let block_size = pw(5u);
    let max_blocks = pw(6u);
    let num_blocks = pw(7u);
    let page_dtype = pw(8u);
    let window = pw(9u);
    let scale = pf(10u);

    let h = row % heads;
    let bi = row / heads;
    let i = bi % tq;
    let b = bi / tq;
    let group = heads / hkv;
    let kv_h = h / group;

    // Load Q row once into per-lane registers (up to 4 elements per lane for D <= 256),
    // before the bounds guards, so a bad row cannot hide a non-finite q (NonFinite
    // outranks OutOfRange; see common.wgsl).
    let q_off = row * d;
    let k0 = lid;
    let k1 = lid + 64u;
    let k2 = lid + 128u;
    let k3 = lid + 192u;
    let q0 = select(0.0, pkv_src[q_off + k0], k0 < d);
    let q1 = select(0.0, pkv_src[q_off + k1], k1 < d);
    let q2 = select(0.0, pkv_src[q_off + k2], k2 < d);
    let q3 = select(0.0, pkv_src[q_off + k3], k3 < d);
    if (k0 < d) { report(q0); }
    if (k1 < d) { report(q1); }
    if (k2 < d) { report(q2); }
    if (k3 < d) { report(q3); }

    if (lid == 0u) {
        pkv_u_sl = pkv_idx1[b];
    }
    let sl = workgroupUniformLoad(&pkv_u_sl);
    if (sl < tq) {
        if (lid == 0u) { raise_range(); }
        return;
    }
    let pos = sl - tq + i;
    var start = 0u;
    if (window > 0u && window <= pos) {
        start = pos + 1u - window;
    }

    var m_max = -3.40282347e+38;
    var l_sum = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;

    // Single pass over keys j in [start, pos] with online softmax.
    for (var j = start; j <= pos; j = j + 1u) {
        let lb = j / block_size;
        if (lb >= max_blocks) {
            if (lid == 0u) { raise_range(); }
            return;
        }
        if (lid == 0u) {
            pkv_u_phys = pkv_idx0[b * max_blocks + lb];
        }
        let phys = workgroupUniformLoad(&pkv_u_phys);
        if (phys >= num_blocks) {
            if (lid == 0u) { raise_range(); }
            return;
        }
        let slot = phys * block_size + (j % block_size);

        var partial_dot = 0.0;
        if (k0 < d) { partial_dot = partial_dot + q0 * pkv_load_elem(true, slot, kv_h, k0, hkv, d, page_dtype); }
        if (k1 < d) { partial_dot = partial_dot + q1 * pkv_load_elem(true, slot, kv_h, k1, hkv, d, page_dtype); }
        if (k2 < d) { partial_dot = partial_dot + q2 * pkv_load_elem(true, slot, kv_h, k2, hkv, d, page_dtype); }
        if (k3 < d) { partial_dot = partial_dot + q3 * pkv_load_elem(true, slot, kv_h, k3, hkv, d, page_dtype); }
        let dot = pkv_wg_sum(lid, partial_dot);
        let s = dot * scale;
        if (lid == 0u) { report(s); }

        if (s > m_max) {
            let alpha = select(exp(m_max - s), 0.0, l_sum == 0.0);
            if (k0 < d) { acc0 = acc0 * alpha + pkv_load_elem(false, slot, kv_h, k0, hkv, d, page_dtype); }
            if (k1 < d) { acc1 = acc1 * alpha + pkv_load_elem(false, slot, kv_h, k1, hkv, d, page_dtype); }
            if (k2 < d) { acc2 = acc2 * alpha + pkv_load_elem(false, slot, kv_h, k2, hkv, d, page_dtype); }
            if (k3 < d) { acc3 = acc3 * alpha + pkv_load_elem(false, slot, kv_h, k3, hkv, d, page_dtype); }
            l_sum = l_sum * alpha + 1.0;
            m_max = s;
        } else {
            let p = exp(s - m_max);
            if (k0 < d) { acc0 = acc0 + p * pkv_load_elem(false, slot, kv_h, k0, hkv, d, page_dtype); }
            if (k1 < d) { acc1 = acc1 + p * pkv_load_elem(false, slot, kv_h, k1, hkv, d, page_dtype); }
            if (k2 < d) { acc2 = acc2 + p * pkv_load_elem(false, slot, kv_h, k2, hkv, d, page_dtype); }
            if (k3 < d) { acc3 = acc3 + p * pkv_load_elem(false, slot, kv_h, k3, hkv, d, page_dtype); }
            l_sum = l_sum + p;
        }
    }

    if (lid == 0u) { report(l_sum); }
    let inv_sum = 1.0 / l_sum;
    if (k0 < d) {
        let out0 = acc0 * inv_sum;
        report(out0);
        pkv_out[q_off + k0] = out0;
    }
    if (k1 < d) {
        let out1 = acc1 * inv_sum;
        report(out1);
        pkv_out[q_off + k1] = out1;
    }
    if (k2 < d) {
        let out2 = acc2 * inv_sum;
        report(out2);
        pkv_out[q_off + k2] = out2;
    }
    if (k3 < d) {
        let out3 = acc3 * inv_sum;
        report(out3);
        pkv_out[q_off + k3] = out3;
    }
}
