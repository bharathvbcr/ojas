// MLX affine BF16 dequantisation and fused tile-dequantising linear ops.
//
// Exact MLX affine rule (ojas_core::dequantize_affine_bf16_tensors):
//   w_bf16 = bf16(flush_subnormal(fma(flush_subnormal(scale), code, flush_subnormal(bias))))
// Any non-finite bf16 result (including NaN/Inf scale or bias, or affine overflow)
// raises the op's fault bit.

@group(0) @binding(2) var<storage, read> q_packed: array<u32>;
@group(0) @binding(3) var<storage, read> q_scales: array<u32>;
@group(0) @binding(4) var<storage, read> q_biases: array<u32>;
@group(0) @binding(5) var<storage, read> q_x: array<u32>;
@group(0) @binding(6) var<storage, read_write> q_out_u32: array<u32>;
@group(0) @binding(7) var<storage, read_write> q_out_f32: array<f32>;

fn flush_subnormal(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if ((b & 0x7f800000u) == 0u) {
        return bitcast<f32>(b & 0x80000000u);
    }
    return x;
}

fn ld_bf16_at(buf_is_scale: bool, elem_idx: u32) -> f32 {
    let word = select(q_biases[elem_idx >> 1u], q_scales[elem_idx >> 1u], buf_is_scale);
    let bits = ((word >> ((elem_idx & 1u) * 16u)) & 0xffffu) << 16u;
    return bitcast<f32>(bits);
}

fn dequant_elem_bf16(
    flat_idx: u32,
    bits: u32,
    group_size: u32,
    packed_off: u32,
    scale_first: u32,
    bias_first: u32,
) -> u32 {
    let per_word = 32u / bits;
    let mask = (1u << bits) - 1u;
    let g = flat_idx / group_size;
    let word = q_packed[packed_off + flat_idx / per_word];
    let lane = flat_idx % per_word;
    let code = f32((word >> (bits * lane)) & mask);
    let s = flush_subnormal(ld_bf16_at(true, scale_first + g));
    let b = flush_subnormal(ld_bf16_at(false, bias_first + g));
    let v = flush_subnormal(fma(s, code, b));
    let out_bits = bf16_bits(bitcast<u32>(v));
    if ((out_bits & 0x7f80u) == 0x7f80u) {
        raise();
    }
    return out_bits;
}

// Standalone dequant_affine_bf16 -> packed BF16 u32 output (2 bf16 values per u32).
// Words: 0 total_elems, 1 bits (4 or 8), 2 group_size (64),
//        3 packed_word_off, 4 scale_first_half, 5 bias_first_half.
@compute @workgroup_size(256, 1, 1)
fn dequant_affine_bf16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let word_i = flat_group(wg, nwg) * 256u + lid.x;
    let total = pw(0u);
    let i0 = word_i * 2u;
    if (i0 >= total) { return; }
    let bits = pw(1u);
    let gs = pw(2u);
    let poff = pw(3u);
    let sfirst = pw(4u);
    let bfirst = pw(5u);
    let lo = dequant_elem_bf16(i0, bits, gs, poff, sfirst, bfirst);
    var hi = 0u;
    if (i0 + 1u < total) {
        hi = dequant_elem_bf16(i0 + 1u, bits, gs, poff, sfirst, bfirst);
    }
    q_out_u32[word_i] = lo | (hi << 16u);
}

// Inline loader for X / dY (F32 or BF16 controlled by pw(9u) bit 0, offset in pw(10u)).
fn ld_x_q(idx: u32) -> f32 {
    if ((pw(9u) & 1u) != 0u) {
        let pos = pw(10u) + idx;
        let w = ((q_x[pos >> 1u] >> ((pos & 1u) * 16u)) & 0xffffu) << 16u;
        if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
        return bitcast<f32>(w);
    }
    let v = bitcast<f32>(q_x[pw(10u) + idx]);
    report(v);
    return v;
}

var<workgroup> q_tile_a: array<vec4<f32>, 256>;
var<workgroup> q_tile_b: array<vec4<f32>, 256>;

fn q_store_row(row: u32, col: u32, m_len: u32, n_len: u32, v: vec4<f32>) {
    if (row >= m_len) { return; }
    let base = row * n_len + col;
    if (col + 3u < n_len) {
        report(v.x);
        report(v.y);
        report(v.z);
        report(v.w);
        q_out_f32[base] = v.x;
        q_out_f32[base + 1u] = v.y;
        q_out_f32[base + 2u] = v.z;
        q_out_f32[base + 3u] = v.w;
        return;
    }
    if (col < n_len) { report(v.x); q_out_f32[base] = v.x; }
    if (col + 1u < n_len) { report(v.y); q_out_f32[base + 1u] = v.y; }
    if (col + 2u < n_len) { report(v.z); q_out_f32[base + 2u] = v.z; }
}

// Fused linear_q_forward: Y[M, N] = X[M, K] @ dequant(W[N, K])^T
// 16x16 workgroup owns a 64x64 tile of Y; W is dequantised on the fly into q_tile_b.
// Words: 0 M, 1 N (out_features), 2 K (in_features),
//        3 bits, 4 group_size, 5 packed_word_off, 6 scale_first_half, 7 bias_first_half,
//        9 x_flags (bit 0 = BF16), 10 x_off (elements for F32 or half-words for BF16).
@compute @workgroup_size(16, 16, 1)
fn linear_q_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m_len = pw(0u);
    let n_len = pw(1u);
    let k_len = pw(2u);
    let bits = pw(3u);
    let gs = pw(4u);
    let poff = pw(5u);
    let sfirst = pw(6u);
    let bfirst = pw(7u);

    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let lane = lid.y * 16u + lid.x;
    let col = col0 + lid.x * 4u;
    let row = row0 + lid.y * 4u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let qa = lane >> 4u;
    let ka = lane & 15u;
    let qb = lane >> 4u;
    let kb = lane & 15u;

    for (var k0 = 0u; k0 < k_len; k0 = k0 + 16u) {
        let gka = k0 + ka;
        var av = vec4<f32>(0.0);
        if (gka < k_len) {
            let gr = row0 + qa * 4u;
            if (gr < m_len) { av.x = ld_x_q(gr * k_len + gka); }
            if (gr + 1u < m_len) { av.y = ld_x_q((gr + 1u) * k_len + gka); }
            if (gr + 2u < m_len) { av.z = ld_x_q((gr + 2u) * k_len + gka); }
            if (gr + 3u < m_len) { av.w = ld_x_q((gr + 3u) * k_len + gka); }
        }
        q_tile_a[ka * 16u + qa] = av;

        let gkb = k0 + kb;
        var bv = vec4<f32>(0.0);
        if (gkb < k_len) {
            let gcol = col0 + qb * 4u;
            if (gcol < n_len) {
                bv.x = bitcast<f32>(dequant_elem_bf16(gcol * k_len + gkb, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 1u < n_len) {
                bv.y = bitcast<f32>(dequant_elem_bf16((gcol + 1u) * k_len + gkb, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 2u < n_len) {
                bv.z = bitcast<f32>(dequant_elem_bf16((gcol + 2u) * k_len + gkb, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 3u < n_len) {
                bv.w = bitcast<f32>(dequant_elem_bf16((gcol + 3u) * k_len + gkb, bits, gs, poff, sfirst, bfirst) << 16u);
            }
        }
        q_tile_b[kb * 16u + qb] = bv;
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a = q_tile_a[kk * 16u + lid.y];
            let b = q_tile_b[kk * 16u + lid.x];
            acc0 = acc0 + a.x * b;
            acc1 = acc1 + a.y * b;
            acc2 = acc2 + a.z * b;
            acc3 = acc3 + a.w * b;
        }
        workgroupBarrier();
    }

    q_store_row(row, col, m_len, n_len, acc0);
    q_store_row(row + 1u, col, m_len, n_len, acc1);
    q_store_row(row + 2u, col, m_len, n_len, acc2);
    q_store_row(row + 3u, col, m_len, n_len, acc3);
}

// Fused linear_q_backward_input: dX[M, K] = dY[M, N] @ dequant(W[N, K])
// 16x16 workgroup owns a 64x64 tile of dX; W is dequantised on the fly into q_tile_b.
// Words: 0 M, 1 K (in_features, cols of dX), 2 N (out_features, contraction dim),
//        3 bits, 4 group_size, 5 packed_word_off, 6 scale_first_half, 7 bias_first_half,
//        9 dy_flags (bit 0 = BF16), 10 dy_off.
@compute @workgroup_size(16, 16, 1)
fn linear_q_bwd_in(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m_len = pw(0u);
    let k_len = pw(1u);
    let n_len = pw(2u);
    let bits = pw(3u);
    let gs = pw(4u);
    let poff = pw(5u);
    let sfirst = pw(6u);
    let bfirst = pw(7u);

    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let lane = lid.y * 16u + lid.x;
    let col = col0 + lid.x * 4u;
    let row = row0 + lid.y * 4u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let qa = lane >> 4u;
    let ka = lane & 15u;
    let qb = lane & 15u;
    let kb = lane >> 4u;

    for (var n0 = 0u; n0 < n_len; n0 = n0 + 16u) {
        let gna = n0 + ka;
        var av = vec4<f32>(0.0);
        if (gna < n_len) {
            let gr = row0 + qa * 4u;
            if (gr < m_len) { av.x = ld_x_q(gr * n_len + gna); }
            if (gr + 1u < m_len) { av.y = ld_x_q((gr + 1u) * n_len + gna); }
            if (gr + 2u < m_len) { av.z = ld_x_q((gr + 2u) * n_len + gna); }
            if (gr + 3u < m_len) { av.w = ld_x_q((gr + 3u) * n_len + gna); }
        }
        q_tile_a[ka * 16u + qa] = av;

        let gnb = n0 + kb;
        var bv = vec4<f32>(0.0);
        if (gnb < n_len) {
            let gcol = col0 + qb * 4u;
            let row_base = gnb * k_len;
            if (gcol < k_len) {
                bv.x = bitcast<f32>(dequant_elem_bf16(row_base + gcol, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 1u < k_len) {
                bv.y = bitcast<f32>(dequant_elem_bf16(row_base + gcol + 1u, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 2u < k_len) {
                bv.z = bitcast<f32>(dequant_elem_bf16(row_base + gcol + 2u, bits, gs, poff, sfirst, bfirst) << 16u);
            }
            if (gcol + 3u < k_len) {
                bv.w = bitcast<f32>(dequant_elem_bf16(row_base + gcol + 3u, bits, gs, poff, sfirst, bfirst) << 16u);
            }
        }
        q_tile_b[kb * 16u + qb] = bv;
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a = q_tile_a[kk * 16u + lid.y];
            let b = q_tile_b[kk * 16u + lid.x];
            acc0 = acc0 + a.x * b;
            acc1 = acc1 + a.y * b;
            acc2 = acc2 + a.z * b;
            acc3 = acc3 + a.w * b;
        }
        workgroupBarrier();
    }

    q_store_row(row, col, m_len, k_len, acc0);
    q_store_row(row + 1u, col, m_len, k_len, acc1);
    q_store_row(row + 2u, col, m_len, k_len, acc2);
    q_store_row(row + 3u, col, m_len, k_len, acc3);
}
