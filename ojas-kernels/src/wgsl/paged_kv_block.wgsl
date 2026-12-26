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
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3]
         | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6] | pkv_idx1[7]) != 0u) {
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
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3]
         | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6] | pkv_idx1[7]) != 0u) {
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
    if ((pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3]
         | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6] | pkv_idx1[7]) != 0u) {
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
    let scale = select(0.0, max_abs / 127.0, max_abs > 0.0);
    let inv = select(0.0, 1.0 / scale, scale > 0.0);
    pkv_pool_rw[dst_base] = bitcast<u32>(scale);
    let n_words = (d + 3u) / 4u;
    for (var w = 0u; w < n_words; w = w + 1u) {
        var packed = 0u;
        for (var lane = 0u; lane < 4u; lane = lane + 1u) {
            let k = w * 4u + lane;
            if (k < d) {
                let q = clamp(round(pkv_src[src_base + k] * inv), -127.0, 127.0);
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

// pw(0) = B * Tq * H (one thread per query row)
// pw(1) = Tq
// pw(2) = H
// pw(3) = Hkv
// pw(4) = D
// pw(5) = block_size
// pw(6) = max_blocks_per_seq
// pw(7) = num_blocks
// pw(8) = page_dtype (0=F32, 1=Bf16, 2=Q8)
// pw(9) = window (0 = no window)
// pw(10) = bitcast<u32>(scale)
@compute @workgroup_size(256)
fn paged_attn_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let row = flat_group(wg, nwg) * 256u + lid;
    let total = pw(0u);
    if (row >= total) { return; }
    let tq = pw(1u);
    let heads = pw(2u);
    let hkv = pw(3u);
    let d = pw(4u);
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

    // Check q and zero the output before the bounds guards, so a bad row cannot
    // hide a non-finite q (NonFinite outranks OutOfRange; see common.wgsl).
    let q_off = row * d;
    for (var k = 0u; k < d; k = k + 1u) {
        report(pkv_src[q_off + k]);
        pkv_out[q_off + k] = 0.0;
    }

    let sl = pkv_idx1[b];
    if (sl < tq) { raise_range(); return; }
    let pos = sl - tq + i;
    var start = 0u;
    if (window > 0u && window <= pos) {
        start = pos + 1u - window;
    }

    // Pass 1: find max score for numerical stability.
    var max_score = -3.40282347e+38;
    for (var j = start; j <= pos; j = j + 1u) {
        let lb = j / block_size;
        if (lb >= max_blocks) { raise_range(); return; }
        let phys = pkv_idx0[b * max_blocks + lb];
        if (phys >= num_blocks) { raise_range(); return; }
        let slot = phys * block_size + (j % block_size);
        var dot = 0.0;
        for (var k = 0u; k < d; k = k + 1u) {
            let kv = pkv_load_elem(true, slot, kv_h, k, hkv, d, page_dtype);
            dot = dot + pkv_src[q_off + k] * kv;
        }
        let s = dot * scale;
        report(s);
        max_score = max(max_score, s);
    }

    // Pass 2: accumulate unnormalized softmax-weighted values directly into pkv_out.
    var sum_exp = 0.0;
    for (var j = start; j <= pos; j = j + 1u) {
        let lb = j / block_size;
        let phys = pkv_idx0[b * max_blocks + lb];
        let slot = phys * block_size + (j % block_size);
        var dot = 0.0;
        for (var k = 0u; k < d; k = k + 1u) {
            let kv = pkv_load_elem(true, slot, kv_h, k, hkv, d, page_dtype);
            dot = dot + pkv_src[q_off + k] * kv;
        }
        let p = exp(dot * scale - max_score);
        sum_exp = sum_exp + p;
        for (var k = 0u; k < d; k = k + 1u) {
            let vv = pkv_load_elem(false, slot, kv_h, k, hkv, d, page_dtype);
            pkv_out[q_off + k] = pkv_out[q_off + k] + p * vv;
        }
    }
    report(sum_exp);
    let inv_sum = 1.0 / sum_exp;
    for (var k = 0u; k < d; k = k + 1u) {
        let out_v = pkv_out[q_off + k] * inv_sum;
        report(out_v);
        pkv_out[q_off + k] = out_v;
    }
}
