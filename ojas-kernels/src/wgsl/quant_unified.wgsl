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

// Fused quantized linear forward: y[m, o] = sum_k x[m, k] * dequant(W[o, k])
// pw(0) = M (input rows)
// pw(1) = rows (output features)
// pw(2) = cols (input features)
// pw(3) = words_per_row
// pw(4) = scheme_tag: 0=Affine, 1=GgufQ4K, 2=GgufQ6K, 3=Int8PerChannel
// pw(5) = bits (for Affine: 4 or 8)
// pw(6) = group_size (for Affine: 32, 64, or 128)
// pw(7) = in_bf16 (0=F32, 1=Bf16)
@compute @workgroup_size(256)
fn linear_quant_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = flat_group(wg, nwg) * 256u + lid;
    let m_rows = pw(0u);
    let out_rows = pw(1u);
    let total = m_rows * out_rows;
    if (idx >= total) { return; }
    let m = idx / out_rows;
    let o = idx % out_rows;
    let cols = pw(2u);
    let wpr = pw(3u);
    let scheme = pw(4u);
    let in_bf16 = pw(7u);
    let x_base = m * cols;
    let w_word_base = o * wpr;

    var acc = 0.0;

    if (scheme == 0u) {
        let bits = pw(5u);
        let gs = pw(6u);
        let per_word = 32u / bits;
        let mask = (1u << bits) - 1u;
        let groups = cols / gs;
        let wpg = gs / per_word;
        for (var g = 0u; g < groups; g = g + 1u) {
            let s = q_flush(q_bf16_to_f32(q_ld_bf16_u16(o * groups + g, true)));
            let b = q_flush(q_bf16_to_f32(q_ld_bf16_u16(o * groups + g, false)));
            for (var w = 0u; w < wpg; w = w + 1u) {
                let word = q_packed[w_word_base + g * wpg + w];
                for (var lane = 0u; lane < per_word; lane = lane + 1u) {
                    let code = f32((word >> (bits * lane)) & mask);
                    let r = q_flush(fma(s, code, b));
                    report(r);
                    let bf = bf16_bits(bitcast<u32>(r));
                    if ((bf & 0x7f80u) == 0x7f80u) { raise(); }
                    let wv = q_bf16_to_f32(bf);
                    let k = g * gs + w * per_word + lane;
                    acc = acc + q_ld_in(x_base + k, in_bf16) * wv;
                }
            }
        }
    } else if (scheme == 1u) {
        // GGUF Q4_K: 256 elements / 144 bytes (36 u32 words) per super-block
        let blocks = cols / 256u;
        for (var blk = 0u; blk < blocks; blk = blk + 1u) {
            let b_word = w_word_base + blk * 36u;
            let d_u16 = q_read_byte(b_word, 0u) | (q_read_byte(b_word, 1u) << 8u);
            let dmin_u16 = q_read_byte(b_word, 2u) | (q_read_byte(b_word, 3u) << 8u);
            let d = q_f16_to_f32(d_u16);
            let dmin = q_f16_to_f32(dmin_u16);
            report(d);
            report(dmin);
            var sc: array<u32, 12>;
            for (var si = 0u; si < 12u; si = si + 1u) {
                sc[si] = q_read_byte(b_word, 4u + si);
            }
            for (var grp = 0u; grp < 4u; grp = grp + 1u) {
                let is0 = grp * 2u;
                let is1 = is0 + 1u;
                var sc0: u32;
                var m0: u32;
                var sc1: u32;
                var m1: u32;
                if (is0 < 4u) {
                    sc0 = sc[is0] & 63u;
                    m0 = sc[is0 + 4u] & 63u;
                } else {
                    sc0 = (sc[is0 + 4u] & 0x0fu) | ((sc[is0 - 4u] >> 6u) << 4u);
                    m0 = (sc[is0 + 4u] >> 4u) | ((sc[is0] >> 6u) << 4u);
                }
                if (is1 < 4u) {
                    sc1 = sc[is1] & 63u;
                    m1 = sc[is1 + 4u] & 63u;
                } else {
                    sc1 = (sc[is1 + 4u] & 0x0fu) | ((sc[is1 - 4u] >> 6u) << 4u);
                    m1 = (sc[is1 + 4u] >> 4u) | ((sc[is1] >> 6u) << 4u);
                }
                let d1 = d * f32(sc0);
                let mm1 = dmin * f32(m0);
                let d2 = d * f32(sc1);
                let mm2 = dmin * f32(m1);
                let y_off = blk * 256u + grp * 64u;
                let q_off = 16u + grp * 32u;
                for (var l = 0u; l < 32u; l = l + 1u) {
                    let qb = q_read_byte(b_word, q_off + l);
                    let w0 = d1 * f32(qb & 0x0fu) - mm1;
                    let w1 = d2 * f32(qb >> 4u) - mm2;
                    acc = acc + q_ld_in(x_base + y_off + l, in_bf16) * w0;
                    acc = acc + q_ld_in(x_base + y_off + 32u + l, in_bf16) * w1;
                }
            }
        }
    } else if (scheme == 2u) {
        // GGUF Q6_K: 256 elements / 210 bytes per super-block
        let blocks = cols / 256u;
        for (var blk = 0u; blk < blocks; blk = blk + 1u) {
            let byte_base = blk * 210u;
            let d_u16 = q_read_byte(w_word_base, byte_base + 208u)
                | (q_read_byte(w_word_base, byte_base + 209u) << 8u);
            let d = q_f16_to_f32(d_u16);
            report(d);
            for (var n = 0u; n < 2u; n = n + 1u) {
                let ql_base = byte_base + n * 64u;
                let qh_base = byte_base + 128u + n * 32u;
                let sc_base = byte_base + 192u + n * 8u;
                let y_base = blk * 256u + n * 128u;
                for (var l = 0u; l < 32u; l = l + 1u) {
                    let is_idx = l / 16u;
                    let ql0 = q_read_byte(w_word_base, ql_base + l);
                    let ql1 = q_read_byte(w_word_base, ql_base + l + 32u);
                    let qh = q_read_byte(w_word_base, qh_base + l);
                    let q1 = f32(i32((ql0 & 0x0fu) | ((qh & 3u) << 4u)) - 32);
                    let q2 = f32(i32((ql1 & 0x0fu) | (((qh >> 2u) & 3u) << 4u)) - 32);
                    let q3 = f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
                    let q4 = f32(i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
                    let s0 = f32(bitcast<i32>(q_read_byte(w_word_base, sc_base + is_idx) << 24u) >> 24u);
                    let s2 = f32(bitcast<i32>(q_read_byte(w_word_base, sc_base + is_idx + 2u) << 24u) >> 24u);
                    let s4 = f32(bitcast<i32>(q_read_byte(w_word_base, sc_base + is_idx + 4u) << 24u) >> 24u);
                    let s6 = f32(bitcast<i32>(q_read_byte(w_word_base, sc_base + is_idx + 6u) << 24u) >> 24u);
                    acc = acc + q_ld_in(x_base + y_base + l, in_bf16) * (d * s0 * q1);
                    acc = acc + q_ld_in(x_base + y_base + l + 32u, in_bf16) * (d * s2 * q2);
                    acc = acc + q_ld_in(x_base + y_base + l + 64u, in_bf16) * (d * s4 * q3);
                    acc = acc + q_ld_in(x_base + y_base + l + 96u, in_bf16) * (d * s6 * q4);
                }
            }
        }
    } else {
        // Int8PerChannel: 4 signed i8 codes per u32 word, F32 scale per output row
        let scale = bitcast<f32>(q_scales[o]);
        report(scale);
        for (var k = 0u; k < cols; k = k + 1u) {
            let word = q_packed[w_word_base + (k >> 2u)];
            let byte_u = (word >> ((k & 3u) * 8u)) & 0xffu;
            let qi = bitcast<i32>(byte_u << 24u) >> 24u;
            let wv = f32(qi) * scale;
            acc = acc + q_ld_in(x_base + k, in_bf16) * wv;
        }
    }

    report(acc);
    q_out[idx] = bitcast<u32>(acc);
}
