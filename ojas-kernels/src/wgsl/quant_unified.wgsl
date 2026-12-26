// Unified quantization kernels: dequant_affine_bf16 and fused linear_quant_fwd.
//
// Bindings:
//   2: q_in     (read,  array<u32>) - f32 bits or packed bf16 input [M, cols]
//   3: q_packed (read,  array<u32>) - packed quantized weights [rows, words_per_row]
//   4: q_scales (read,  array<u32>) - bf16 scales (Affine) or f32 scales (Int8PerChannel)
//   5: q_biases (read,  array<u32>) - bf16 biases (Affine)
//   6: q_out    (rw,    array<u32>) - packed bf16 (dequant) or f32 bits (linear_quant_fwd)

@group(0) @binding(2) var<storage, read> q_in: array<u32>;
@group(0) @binding(3) var<storage, read> q_packed: array<u32>;
@group(0) @binding(4) var<storage, read> q_scales: array<u32>;
@group(0) @binding(5) var<storage, read> q_biases: array<u32>;
@group(0) @binding(6) var<storage, read_write> q_out: array<u32>;

fn q_flush(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7f800000u) == 0u && (b & 0x007fffffu) != 0u) {
        return bitcast<f32>(b & 0x80000000u);
    }
    return x;
}

fn q_ld_bf16_u16(buf_idx: u32, is_scales: bool) -> u32 {
    let word = select(q_biases[buf_idx >> 1u], q_scales[buf_idx >> 1u], is_scales);
    return (word >> ((buf_idx & 1u) * 16u)) & 0xffffu;
}

fn q_bf16_to_f32(bits: u32) -> f32 {
    return bitcast<f32>((bits & 0xffffu) << 16u);
}

fn q_ld_in(idx: u32, in_bf16: u32) -> f32 {
    if (in_bf16 != 0u) {
        let b = (q_in[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xffffu;
        let v = q_bf16_to_f32(b);
        report(v);
        return v;
    }
    let v = bitcast<f32>(q_in[idx]);
    report(v);
    return v;
}

fn q_f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        var m = mant;
        var e = 113u; // 127 - 14
        loop {
            if ((m & 0x0400u) != 0u) { break; }
            m = m << 1u;
            e = e - 1u;
        }
        m = m & 0x03ffu;
        return bitcast<f32>(sign | (e << 23u) | (m << 13u));
    }
    if (exp == 31u) {
        if (mant == 0u) {
            return bitcast<f32>(sign | 0x7f800000u);
        }
        return bitcast<f32>(sign | 0x7fc00000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn q_read_byte(word_base: u32, byte_off: u32) -> u32 {
    let w = q_packed[word_base + (byte_off >> 2u)];
    return (w >> ((byte_off & 3u) * 8u)) & 0xffu;
}

fn q_dequant_affine_elem(idx: u32, bits: u32, group_size: u32) -> u32 {
    let per_word = 32u / bits;
    let mask = (1u << bits) - 1u;
    let g = idx / group_size;
    let word = q_packed[idx / per_word];
    let lane = idx % per_word;
    let code = f32((word >> (bits * lane)) & mask);
    let s = q_flush(q_bf16_to_f32(q_ld_bf16_u16(g, true)));
    let b = q_flush(q_bf16_to_f32(q_ld_bf16_u16(g, false)));
    let r = q_flush(fma(s, code, b));
    report(r);
    let bf = bf16_bits(bitcast<u32>(r));
    if ((bf & 0x7f80u) == 0x7f80u) {
        raise();
    }
    return bf;
}

// pw(0) = num_pairs (rows * cols / 2)
// pw(1) = bits (4 or 8)
// pw(2) = group_size (32, 64, or 128)
@compute @workgroup_size(256)
fn dequant_affine_bf16_gs(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let pair = flat_group(wg, nwg) * 256u + lid;
    let num_pairs = pw(0u);
    if (pair >= num_pairs) { return; }
    let bits = pw(1u);
    let gs = pw(2u);
    let b0 = q_dequant_affine_elem(pair * 2u, bits, gs);
    let b1 = q_dequant_affine_elem(pair * 2u + 1u, bits, gs);
    q_out[pair] = (b0 & 0xffffu) | ((b1 & 0xffffu) << 16u);
}

const Q_GEMV_LANES: u32 = 64u;
const Q_TILE_M: u32 = 32u;
const Q_TILE_N: u32 = 32u;
const Q_TILE_K: u32 = 32u;

var<workgroup> q_red: array<f32, Q_GEMV_LANES>;
var<workgroup> q_xs: array<f32, 1024>; // 32 x 32
var<workgroup> q_ws: array<f32, 1024>; // 32 x 32

fn q_wg_sum(lid: u32, x: f32) -> f32 {
    q_red[lid] = x;
    workgroupBarrier();
    for (var s = Q_GEMV_LANES / 2u; s > 0u; s = s / 2u) {
        if (lid < s) {
            q_red[lid] = q_red[lid] + q_red[lid + s];
        }
        workgroupBarrier();
    }
    let res = q_red[0];
    workgroupBarrier();
    return res;
}

fn q_dequant_elem(
    o: u32,
    k: u32,
    cols: u32,
    wpr: u32,
    scheme: u32,
    bits: u32,
    gs: u32,
) -> f32 {
    let w_word_base = o * wpr;
    if (scheme == 0u) {
        let per_word = 32u / bits;
        let mask = (1u << bits) - 1u;
        let groups = cols / gs;
        let g = k / gs;
        let s = q_flush(q_bf16_to_f32(q_ld_bf16_u16(o * groups + g, true)));
        let b = q_flush(q_bf16_to_f32(q_ld_bf16_u16(o * groups + g, false)));
        let word = q_packed[w_word_base + (k / per_word)];
        let lane = k % per_word;
        let code = f32((word >> (bits * lane)) & mask);
        let r = q_flush(fma(s, code, b));
        report(r);
        let bf = bf16_bits(bitcast<u32>(r));
        if ((bf & 0x7f80u) == 0x7f80u) { raise(); }
        return q_bf16_to_f32(bf);
    } else if (scheme == 1u) {
        let blk = k >> 8u;
        let in_blk = k & 255u;
        let b_word = w_word_base + blk * 36u;
        let d_u16 = q_read_byte(b_word, 0u) | (q_read_byte(b_word, 1u) << 8u);
        let dmin_u16 = q_read_byte(b_word, 2u) | (q_read_byte(b_word, 3u) << 8u);
        let d = q_f16_to_f32(d_u16);
        let dmin = q_f16_to_f32(dmin_u16);
        report(d);
        report(dmin);
        let grp = in_blk >> 6u;
        let in_grp = in_blk & 63u;
        let is_hi = in_grp >= 32u;
        let l = in_grp & 31u;
        let j = grp * 2u + select(0u, 1u, is_hi);
        var sc: u32;
        var mn: u32;
        if (j < 4u) {
            sc = q_read_byte(b_word, 4u + j) & 63u;
            mn = q_read_byte(b_word, 8u + j) & 63u;
        } else {
            sc = (q_read_byte(b_word, 8u + j) & 0x0fu) | ((q_read_byte(b_word, j) >> 6u) << 4u);
            mn = (q_read_byte(b_word, 8u + j) >> 4u) | ((q_read_byte(b_word, 4u + j) >> 6u) << 4u);
        }
        let qb = q_read_byte(b_word, 16u + grp * 32u + l);
        let nib = select(qb & 0x0fu, qb >> 4u, is_hi);
        return (d * f32(sc)) * f32(nib) - (dmin * f32(mn));
    } else if (scheme == 2u) {
        let blk = k >> 8u;
        let in_blk = k & 255u;
        let byte_base = blk * 210u;
        let d_u16 = q_read_byte(w_word_base, byte_base + 208u)
            | (q_read_byte(w_word_base, byte_base + 209u) << 8u);
        let d = q_f16_to_f32(d_u16);
        report(d);
        let half = in_blk >> 7u;
        let in_half = in_blk & 127u;
        let quarter = in_half >> 5u;
        let l = in_half & 31u;
        let ql_base = byte_base + half * 64u;
        let qh_base = byte_base + 128u + half * 32u;
        let sc_base = byte_base + 192u + half * 8u;
        let is_idx = l >> 4u;
        let ql_byte = q_read_byte(w_word_base, ql_base + l + select(0u, 32u, (quarter & 1u) != 0u));
        let qh_byte = q_read_byte(w_word_base, qh_base + l);
        let lo4 = select(ql_byte & 0x0fu, ql_byte >> 4u, quarter >= 2u);
        let hi2 = (qh_byte >> (quarter * 2u)) & 3u;
        let q_val = f32(i32(lo4 | (hi2 << 4u)) - 32);
        let s_val = f32(bitcast<i32>(q_read_byte(w_word_base, sc_base + is_idx + quarter * 2u) << 24u) >> 24u);
        return d * s_val * q_val;
    } else {
        let scale = bitcast<f32>(q_scales[o]);
        report(scale);
        let word = q_packed[w_word_base + (k >> 2u)];
        let byte_u = (word >> ((k & 3u) * 8u)) & 0xffu;
        let qi = bitcast<i32>(byte_u << 24u) >> 24u;
        return f32(qi) * scale;
    }
}

// Workgroup-reduced quantized linear GEMV for small M (decode, M <= 4).
// One 64-lane workgroup per (m, o) output element; lanes stride across cols and reduce in workgroup memory.
// pw(0) = M (input rows)
// pw(1) = rows (output features)
// pw(2) = cols (input features)
// pw(3) = words_per_row
// pw(4) = scheme_tag: 0=Affine, 1=GgufQ4K, 2=GgufQ6K, 3=Int8PerChannel
// pw(5) = bits (for Affine: 4 or 8)
// pw(6) = group_size (for Affine: 32, 64, or 128)
// pw(7) = in_bf16 (0=F32, 1=Bf16)
@compute @workgroup_size(64, 1, 1)
fn linear_quant_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = flat_group(wg, nwg);
    let m_rows = pw(0u);
    let out_rows = pw(1u);
    let total = m_rows * out_rows;
    if (idx >= total) { return; }
    let m = idx / out_rows;
    let o = idx % out_rows;
    let cols = pw(2u);
    let wpr = pw(3u);
    let scheme = pw(4u);
    let bits = pw(5u);
    let gs = pw(6u);
    let in_bf16 = pw(7u);
    let x_base = m * cols;

    var acc = 0.0;
    for (var k = lid; k < cols; k = k + Q_GEMV_LANES) {
        let wv = q_dequant_elem(o, k, cols, wpr, scheme, bits, gs);
        acc = acc + q_ld_in(x_base + k, in_bf16) * wv;
    }

    let sum = q_wg_sum(lid, acc);
    if (lid == 0u) {
        report(sum);
        q_out[idx] = bitcast<u32>(sum);
    }
}

// Workgroup-tiled quantized linear GEMM for prefill (M > 4): BM=32, BN=32, BK=32.
// Workgroup: (16, 16, 1) = 256 threads, each computing a 2x2 output sub-tile.
// Grid: (ceil(rows / 32), ceil(M / 32), 1).
// Shared memory: q_xs[32x32] + q_ws[32x32] = 8 KiB (<= 16 KiB WGPU minimum limit).
@compute @workgroup_size(16, 16, 1)
fn linear_quant_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let m_rows = pw(0u);
    let out_rows = pw(1u);
    let cols = pw(2u);
    let wpr = pw(3u);
    let scheme = pw(4u);
    let bits = pw(5u);
    let gs = pw(6u);
    let in_bf16 = pw(7u);

    let o0 = wg.x * Q_TILE_N;
    let m0 = wg.y * Q_TILE_M;
    let tx = lid3.x; // 0..15
    let ty = lid3.y; // 0..15

    var acc00 = 0.0;
    var acc01 = 0.0;
    var acc10 = 0.0;
    var acc11 = 0.0;

    for (var k0 = 0u; k0 < cols; k0 = k0 + Q_TILE_K) {
        // Cooperatively load 32x32 X tile and dequantize 32x32 W tile (4 elements per thread).
        for (var step = 0u; step < 4u; step = step + 1u) {
            let flat = lid + step * 256u;
            let r = flat >> 5u;
            let c = flat & 31u;
            let gk = k0 + c;
            let gm = m0 + r;
            if (gm < m_rows && gk < cols) {
                q_xs[flat] = q_ld_in(gm * cols + gk, in_bf16);
            } else {
                q_xs[flat] = 0.0;
            }
            let go = o0 + r;
            if (go < out_rows && gk < cols) {
                q_ws[flat] = q_dequant_elem(go, gk, cols, wpr, scheme, bits, gs);
            } else {
                q_ws[flat] = 0.0;
            }
        }
        workgroupBarrier();

        let x_row0 = ty * 32u;
        let x_row1 = (ty + 16u) * 32u;
        let w_row0 = tx * 32u;
        let w_row1 = (tx + 16u) * 32u;
        for (var p = 0u; p < Q_TILE_K; p = p + 1u) {
            let x0 = q_xs[x_row0 + p];
            let x1 = q_xs[x_row1 + p];
            let w0 = q_ws[w_row0 + p];
            let w1 = q_ws[w_row1 + p];
            acc00 = acc00 + x0 * w0;
            acc01 = acc01 + x0 * w1;
            acc10 = acc10 + x1 * w0;
            acc11 = acc11 + x1 * w1;
        }
        workgroupBarrier();
    }

    let gm0 = m0 + ty;
    let gm1 = m0 + ty + 16u;
    let go0 = o0 + tx;
    let go1 = o0 + tx + 16u;
    if (gm0 < m_rows && go0 < out_rows) {
        report(acc00);
        q_out[gm0 * out_rows + go0] = bitcast<u32>(acc00);
    }
    if (gm0 < m_rows && go1 < out_rows) {
        report(acc01);
        q_out[gm0 * out_rows + go1] = bitcast<u32>(acc01);
    }
    if (gm1 < m_rows && go0 < out_rows) {
        report(acc10);
        q_out[gm1 * out_rows + go0] = bitcast<u32>(acc10);
    }
    if (gm1 < m_rows && go1 < out_rows) {
        report(acc11);
        q_out[gm1 * out_rows + go1] = bitcast<u32>(acc11);
    }
}
