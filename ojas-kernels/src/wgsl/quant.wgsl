// Weight dequantisation kernels (affine Q4/Q8 with configurable group size,
// and OCP FP8 E4M3FN) into packed BF16 storage (2 bf16 values per u32 word).

@group(0) @binding(2) var<storage, read> q_data: array<u32>;
@group(0) @binding(3) var<storage, read> q_scales: array<u32>;
@group(0) @binding(4) var<storage, read> q_biases: array<u32>;
@group(0) @binding(5) var<storage, read_write> q_out: array<u32>;

fn ld_scale_bf16(elem: u32) -> f32 {
    let word = q_scales[elem >> 1u];
    let w = ((word >> ((elem & 1u) * 16u)) & 0xffffu) << 16u;
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    return bitcast<f32>(w);
}

fn ld_bias_bf16(elem: u32) -> f32 {
    let word = q_biases[elem >> 1u];
    let w = ((word >> ((elem & 1u) * 16u)) & 0xffffu) << 16u;
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    return bitcast<f32>(w);
}

// Match MLX / CPU affine dequantisation: flush subnormal f32 to signed zero.
fn flush_subnormal(x: f32) -> f32 {
    let w = bitcast<u32>(x);
    if ((w & 0x7f800000u) == 0u) {
        return bitcast<f32>(w & 0x80000000u);
    }
    return x;
}

// Exact fma(scale, code, bias) for bf16 scale/bias and u8 code.
// scale (<= 8 mantissa bits) * code (<= 8 mantissa bits) fits exactly in f32's
// 24-bit mantissa, so unfused WGSL fma() can only diverge when scale * code
// overflows f32. Shifting exponents by -16/+16 via u32 bitcasts when
// |scale| >= 2^112 prevents both intermediate overflow and fast-math
// reassociation while preserving exact single rounding.
fn exact_fma_bf16(scale: f32, code: f32, bias: f32) -> f32 {
    let s_u = bitcast<u32>(scale);
    let s_exp = s_u & 0x7f800000u;
    if (s_exp >= 0x77800000u && s_exp < 0x7f800000u && code != 0.0) {
        let b_u = bitcast<u32>(bias);
        let b_exp = b_u & 0x7f800000u;
        if (b_exp == 0x7f800000u) {
            return bias;
        }
        let s_scaled = bitcast<f32>(s_u - 0x08000000u);
        var b_scaled = 0.0;
        if (b_exp > 0x08000000u) {
            b_scaled = bitcast<f32>(b_u - 0x08000000u);
        }
        let t = fma(s_scaled, code, b_scaled);
        let t_u = bitcast<u32>(t);
        let t_exp = t_u & 0x7f800000u;
        if (t_exp == 0u) {
            return t;
        }
        if (t_exp >= 0x77800000u) {
            return bitcast<f32>((t_u & 0x80000000u) | 0x7f800000u);
        }
        return bitcast<f32>(t_u + 0x08000000u);
    }
    return fma(scale, code, bias);
}

fn fp8_e4m3_to_f32_checked(b: u32) -> f32 {
    let sign = (b & 0x80u) << 24u;
    let exp = (b >> 3u) & 0x0fu;
    let mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        let v = f32(mant) * (1.0 / 512.0);
        return select(v, -v, sign != 0u);
    }
    if (exp == 0x0fu && mant == 0x07u) {
        raise();
        return bitcast<f32>(sign | 0x7fc00000u);
    }
    let f32_exp = (exp + 120u) << 23u;
    let f32_mant = mant << 20u;
    return bitcast<f32>(sign | f32_exp | f32_mant);
}

// dequant_affine_bf16: one lane per output u32 word (2 bf16 elements).
// Words: 0 total_pairs, 1 rows, 2 cols, 3 bits (4 or 8), 4 group_size,
// 5 packed_cols, 6 groups_per_row, 7 packed_off (u32), 8 scales_off (bf16),
// 9 biases_off (bf16).
@compute @workgroup_size(256, 1, 1)
fn dequant_affine_bf16_flex(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = flat_group(wg, nwg) * 256u + lid.x;
    if (j >= pw(0u)) { return; }
    let cols = pw(2u);
    let bits = pw(3u);
    let group_size = pw(4u);
    let packed_cols = pw(5u);
    let groups_per_row = pw(6u);
    let packed_off = pw(7u);
    let scales_off = pw(8u);
    let biases_off = pw(9u);

    let e0 = 2u * j;
    let r = e0 / cols;
    let c0 = e0 % cols;
    let c1 = c0 + 1u;
    let g = c0 / group_size;
    let sg = r * groups_per_row + g;

    let s = flush_subnormal(ld_scale_bf16(scales_off + sg));
    let b = flush_subnormal(ld_bias_bf16(biases_off + sg));

    let epw = 32u / bits;
    let mask = (1u << bits) - 1u;
    let w = q_data[packed_off + r * packed_cols + c0 / epw];
    let q0 = f32((w >> ((c0 % epw) * bits)) & mask);
    let q1 = f32((w >> ((c1 % epw) * bits)) & mask);

    let v0 = flush_subnormal(exact_fma_bf16(s, q0, b));
    let v1 = flush_subnormal(exact_fma_bf16(s, q1, b));
    let o0 = bf16_bits(bitcast<u32>(v0));
    let o1 = bf16_bits(bitcast<u32>(v1));
    if (nonfinite(v0) || nonfinite(v1) || (o0 & 0x7f80u) == 0x7f80u || (o1 & 0x7f80u) == 0x7f80u) {
        raise();
    }
    q_out[j] = o0 | (o1 << 16u);
}

// dequant_fp8_bf16: one lane per output u32 word (up to 2 bf16 elements).
// Words: 0 total_pairs, 1 total_elems, 2 cols, 3 group_size,
// 4 groups_per_row (0 = per-tensor), 5 data_off (bytes), 6 scales_off (bf16).
@compute @workgroup_size(256, 1, 1)
fn dequant_fp8_bf16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = flat_group(wg, nwg) * 256u + lid.x;
    if (j >= pw(0u)) { return; }
    let total_elems = pw(1u);
    let cols = pw(2u);
    let group_size = pw(3u);
    let groups_per_row = pw(4u);
    let data_off = pw(5u);
    let scales_off = pw(6u);

    let e0 = 2u * j;
    let b0_idx = data_off + e0;
    let fp8_0 = (q_data[b0_idx >> 2u] >> ((b0_idx & 3u) * 8u)) & 0xffu;
    let f0 = fp8_e4m3_to_f32_checked(fp8_0);
    var s0_idx = 0u;
    if (groups_per_row != 0u) {
        s0_idx = (e0 / cols) * groups_per_row + (e0 % cols) / group_size;
    }
    let sc0 = ld_scale_bf16(scales_off + s0_idx);
    let v0 = f0 * sc0;
    report(v0);
    let lo = bf16_bits(bitcast<u32>(v0));

    var hi = 0u;
    let e1 = e0 + 1u;
    if (e1 < total_elems) {
        let b1_idx = data_off + e1;
        let fp8_1 = (q_data[b1_idx >> 2u] >> ((b1_idx & 3u) * 8u)) & 0xffu;
        let f1 = fp8_e4m3_to_f32_checked(fp8_1);
        var s1_idx = 0u;
        if (groups_per_row != 0u) {
            s1_idx = (e1 / cols) * groups_per_row + (e1 % cols) / group_size;
        }
        let sc1 = ld_scale_bf16(scales_off + s1_idx);
        let v1 = f1 * sc1;
        report(v1);
        hi = bf16_bits(bitcast<u32>(v1));
    }
    q_out[j] = lo | (hi << 16u);
}
