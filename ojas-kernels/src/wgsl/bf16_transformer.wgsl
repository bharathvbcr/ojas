// Native packed-BF16 Transformer kernels for ojas-wgpu.
//
// Packed BF16 tensors are bound as `array<u32>` (two BF16 values per word,
// element 2j in the low 16 bits, 2j+1 in the high 16 bits), with a per-operand
// half-word offset (0 or 1) passed in params for mid-word tensor slices.
// All reductions, norms, activations, and rotary math execute in F32 and round
// to BF16 only on store using IEEE round-to-nearest-even (`bf16_bits`).
// Every entry point binds at most 7 data storage buffers (+ binding 1 fault = 8).

@group(0) @binding(2) var<storage, read> u0: array<u32>;
@group(0) @binding(3) var<storage, read> u1: array<u32>;
@group(0) @binding(4) var<storage, read> u2: array<u32>;
@group(0) @binding(5) var<storage, read> u3: array<u32>;
@group(0) @binding(6) var<storage, read> f0: array<f32>;
@group(0) @binding(7) var<storage, read> f1: array<f32>;
@group(0) @binding(8) var<storage, read_write> yu0: array<u32>;
@group(0) @binding(9) var<storage, read_write> yu1: array<u32>;
@group(0) @binding(10) var<storage, read_write> yf0: array<f32>;
@group(0) @binding(11) var<storage, read_write> yf1: array<f32>;
@group(0) @binding(12) var<storage, read_write> yf2: array<f32>;

fn lane_index(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

fn ld_bf16_word(word: u32, elem: u32) -> f32 {
    let w = ((word >> ((elem & 1u) * 16u)) & 0xffffu) << 16u;
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    return bitcast<f32>(w);
}

fn ld_u0(e: u32) -> f32 { return ld_bf16_word(u0[e >> 1u], e); }
fn ld_u1(e: u32) -> f32 { return ld_bf16_word(u1[e >> 1u], e); }
fn ld_u2(e: u32) -> f32 { return ld_bf16_word(u2[e >> 1u], e); }
fn ld_u3(e: u32) -> f32 { return ld_bf16_word(u3[e >> 1u], e); }

fn pack_bf16(lo_f: f32, hi_f: f32, has_hi: bool) -> u32 {
    report(lo_f);
    let lo = bf16_bits(bitcast<u32>(lo_f));
    report(bitcast<f32>(lo << 16u));
    var hi = 0u;
    if (has_hi) {
        report(hi_f);
        hi = bf16_bits(bitcast<u32>(hi_f));
        report(bitcast<f32>(hi << 16u));
    }
    return lo | (hi << 16u);
}

fn silu_of(a: f32) -> f32 { return a * sigmoid(a); }

fn silu_slope(a: f32) -> f32 {
    let s = sigmoid(a);
    return s * (1.0 + a * (1.0 - s));
}

// ---- SiLU & SwiGLU (one lane per output u32 word = 2 BF16 elements) ----

// Words: 0 n, 1 x_off. u0 = x, yu0 = y.
@compute @workgroup_size(256, 1, 1)
fn silu_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let x_off = pw(1u);
    let r0 = silu_of(ld_u0(x_off + e));
    let has_hi = e + 1u < n;
    var r1 = 0.0;
    if (has_hi) { r1 = silu_of(ld_u0(x_off + e + 1u)); }
    yu0[j] = pack_bf16(r0, r1, has_hi);
}

// Words: 0 n, 1 x_off, 2 gy_off. u0 = x, u1 = gy, yu0 = gx.
@compute @workgroup_size(256, 1, 1)
fn silu_bwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let x_off = pw(1u);
    let gy_off = pw(2u);
    let r0 = ld_u1(gy_off + e) * silu_slope(ld_u0(x_off + e));
    let has_hi = e + 1u < n;
    var r1 = 0.0;
    if (has_hi) {
        r1 = ld_u1(gy_off + e + 1u) * silu_slope(ld_u0(x_off + e + 1u));
    }
    yu0[j] = pack_bf16(r0, r1, has_hi);
}

// Words: 0 n, 1 g_off, 2 u_off. u0 = gate, u1 = up, yu0 = y.
@compute @workgroup_size(256, 1, 1)
fn swiglu_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let g_off = pw(1u);
    let u_off = pw(2u);
    let r0 = silu_of(ld_u0(g_off + e)) * ld_u1(u_off + e);
    let has_hi = e + 1u < n;
    var r1 = 0.0;
    if (has_hi) {
        r1 = silu_of(ld_u0(g_off + e + 1u)) * ld_u1(u_off + e + 1u);
    }
    yu0[j] = pack_bf16(r0, r1, has_hi);
}

// Words: 0 n, 1 g_off, 2 u_off, 3 gy_off. u0 = gate, u1 = up, u2 = gy, yu0 = gg, yu1 = gu.
@compute @workgroup_size(256, 1, 1)
fn swiglu_bwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let g_off = pw(1u);
    let u_off = pw(2u);
    let gy_off = pw(3u);

    let g0 = ld_u0(g_off + e);
    let u0_v = ld_u1(u_off + e);
    let go0 = ld_u2(gy_off + e);
    let s0 = sigmoid(g0);
    let gg0 = go0 * u0_v * (s0 * (1.0 + g0 * (1.0 - s0)));
    let gu0 = go0 * (g0 * s0);

    let has_hi = e + 1u < n;
    var gg1 = 0.0;
    var gu1 = 0.0;
    if (has_hi) {
        let g1 = ld_u0(g_off + e + 1u);
        let u1_v = ld_u1(u_off + e + 1u);
        let go1 = ld_u2(gy_off + e + 1u);
        let s1 = sigmoid(g1);
        gg1 = go1 * u1_v * (s1 * (1.0 + g1 * (1.0 - s1)));
        gu1 = go1 * (g1 * s1);
    }
    yu0[j] = pack_bf16(gg0, gg1, has_hi);
    yu1[j] = pack_bf16(gu0, gu1, has_hi);
}

// ---- RoPE (half-split, partial, interleaved): BF16 x/y, F32 cos/sin ----

fn rope_half_elem(e: u32, dim: u32, half: u32, layout_mode: u32, heads: u32, time: u32, dir: u32, x_off: u32) -> f32 {
    let row = e / dim;
    let col = e % dim;
    var coeff = row * dim;
    if (layout_mode == 1u) {
        coeff = ((row / heads) % time) * dim;
    } else if (layout_mode == 2u) {
        coeff = (row / heads) * dim;
    }
    let own = ld_u0(x_off + e);
    if (col < half) {
        let b = ld_u0(x_off + e + half);
        let c1 = f0[coeff + col];
        let s1 = f1[coeff + col];
        let s2 = f1[coeff + col + half];
        report(c1);
        report(s1);
        report(s2);
        if (dir == 0u) {
            return own * c1 + (-b) * s1;
        }
        return own * c1 + b * s2;
    } else {
        let a = ld_u0(x_off + e - half);
        let c2 = f0[coeff + col];
        let s2 = f1[coeff + col];
        let s1 = f1[coeff + col - half];
        report(c2);
        report(s2);
        report(s1);
        if (dir == 0u) {
            return own * c2 + a * s2;
        }
        return -a * s1 + own * c2;
    }
}

// Words: 0 n (rows*dim), 1 dim, 2 layout, 3 heads, 4 time, 5 dir (0 fwd, 1 bwd), 6 x_off.
// u0 = x, f0 = cos, f1 = sin, yu0 = y.
@compute @workgroup_size(256, 1, 1)
fn rope_half_split_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let dim = pw(1u);
    let half = dim / 2u;
    let layout_mode = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let dir = pw(5u);
    let x_off = pw(6u);
    let r0 = rope_half_elem(e, dim, half, layout_mode, heads, time, dir, x_off);
    let has_hi = e + 1u < n;
    var r1 = 0.0;
    if (has_hi) {
        r1 = rope_half_elem(e + 1u, dim, half, layout_mode, heads, time, dir, x_off);
    }
    yu0[j] = pack_bf16(r0, r1, has_hi);
}

fn rope_partial_elem(e: u32, dim: u32, rotary: u32, half: u32, heads: u32, time: u32, dir: u32, x_off: u32) -> f32 {
    let row = e / dim;
    let col = e % dim;
    let own = ld_u0(x_off + e);
    if (col >= rotary) {
        return own;
    }
    let coeff = ((row / heads) % time) * rotary;
    if (col < half) {
        let b = ld_u0(x_off + e + half);
        let c1 = f0[coeff + col];
        let s1 = f1[coeff + col];
        let s2 = f1[coeff + col + half];
        report(c1);
        report(s1);
        report(s2);
        if (dir == 0u) {
            return own * c1 + (-b) * s1;
        }
        return own * c1 + b * s2;
    } else {
        let a = ld_u0(x_off + e - half);
        let c2 = f0[coeff + col];
        let s2 = f1[coeff + col];
        let s1 = f1[coeff + col - half];
        report(c2);
        report(s2);
        report(s1);
        if (dir == 0u) {
            return own * c2 + a * s2;
        }
        return -a * s1 + own * c2;
    }
}

// Words: 0 n (rows*dim), 1 dim, 2 rotary, 3 heads, 4 time, 5 dir, 6 x_off.
// u0 = x, f0 = cos, f1 = sin, yu0 = y.
@compute @workgroup_size(256, 1, 1)
fn rope_partial_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = lane_index(wg, nwg, lid);
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    let dim = pw(1u);
    let rotary = pw(2u);
    let half = rotary / 2u;
    let heads = pw(3u);
    let time = pw(4u);
    let dir = pw(5u);
    let x_off = pw(6u);
    let r0 = rope_partial_elem(e, dim, rotary, half, heads, time, dir, x_off);
    let has_hi = e + 1u < n;
    var r1 = 0.0;
    if (has_hi) {
        r1 = rope_partial_elem(e + 1u, dim, rotary, half, heads, time, dir, x_off);
    }
    yu0[j] = pack_bf16(r0, r1, has_hi);
}

// Words: 0 rows, 1 time, 2 heads, 3 half, 4 sign_bits, 5 x_off.
// u0 = x, f0 = cos, f1 = sin, yu0 = y (one lane per pair = one output u32 word).
@compute @workgroup_size(256, 1, 1)
fn rope_interleaved_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let rows = pw(0u);
    let half = pw(3u);
    if (idx >= rows * half) { return; }
    let row = idx / half;
    let i = idx - row * half;
    let t = (row / pw(2u)) % pw(1u);
    let c = f0[t * half + i];
    let s = pf(4u) * f1[t * half + i];
    report(c);
    report(s);
    let base = pw(5u) + row * (half * 2u) + 2u * i;
    let a = ld_u0(base);
    let b = ld_u0(base + 1u);
    let y_even = a * c - b * s;
    let y_odd = a * s + b * c;
    yu0[idx] = pack_bf16(y_even, y_odd, true);
}

// ---- Embedding forward (BF16 table -> F32 output) ----

// Words: 0 tokens*dim, 1 dim, 2 table_off. u0 = table (BF16), u1 = ids (U32), yf0 = y (F32).
@compute @workgroup_size(256, 1, 1)
fn embed_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dim = pw(1u);
    let e = pw(2u) + u1[i / dim] * dim + (i % dim);
    let v = ld_u0(e);
    report(v);
    yf0[i] = v;
}

// ---- Row-norm helpers (RMSNorm, LayerNorm, Gated RMSNorm) ----

struct Seg {
    row: u32,
    at: u32,
    live: bool,
}

fn seg_of(wg: vec3<u32>, nwg: vec3<u32>, lane: u32) -> Seg {
    let width = pw(3u);
    let per = 256u / width;
    let row = flat_group(wg, nwg) * per + lane / width;
    return Seg(row, lane & (width - 1u), row < pw(0u));
}

var<workgroup> ovf_flag: atomic<u32>;
var<workgroup> ovf_gate: u32;

fn any_lane(lane: u32, cond: bool) -> bool {
    if (lane == 0u) {
        atomicStore(&ovf_flag, 0u);
    }
    workgroupBarrier();
    if (cond) {
        atomicOr(&ovf_flag, 1u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        ovf_gate = atomicLoad(&ovf_flag);
    }
    return workgroupUniformLoad(&ovf_gate) != 0u;
}

fn strided_rstd_u0(lane: u32, s: Seg, base: u32, count: u32, mean: f32, subtract_mean: bool, x_off: u32) -> f32 {
    let width = pw(3u);
    let eps = pf(2u);
    var sq = 0.0;
    if (s.live) {
        for (var c = s.at; c < count; c = c + width) {
            var d = ld_u0(x_off + base + c);
            if (subtract_mean) {
                d = d - mean;
            }
            sq = sq + d * d;
        }
    }
    let sum_sq = seg_sum(lane, width, sq);
    let denom = sum_sq / f32(count) + eps;
    let need = s.live && nonfinite(denom);
    var rstd = 0.0;
    if (!need) {
        if (s.live && s.at == 0u && !(denom > 0.0)) {
            raise();
        }
        rstd = 1.0 / sqrt(denom);
    }
    if (any_lane(lane, s.at == 0u && need)) {
        var local_max = 0.0;
        if (need) {
            if (subtract_mean && s.at == 0u) {
                report(mean);
            }
            for (var c = s.at; c < count; c = c + width) {
                var d = ld_u0(x_off + base + c);
                if (subtract_mean) {
                    d = d - mean;
                }
                report(d);
                local_max = max(local_max, abs(d));
            }
        }
        let m = seg_max(lane, width, local_max);
        let ok_m = need && !nonfinite(m) && m > 0.0;
        var sq_u = 0.0;
        if (ok_m) {
            for (var c = s.at; c < count; c = c + width) {
                var d = ld_u0(x_off + base + c);
                if (subtract_mean) {
                    d = d - mean;
                }
                let u = d / m;
                sq_u = sq_u + u * u;
            }
        }
        let sum_sq_u = seg_sum(lane, width, sq_u);
        if (need) {
            if (!ok_m || nonfinite(sum_sq_u)) {
                if (s.at == 0u) { raise(); }
            } else {
                let denom_u = sum_sq_u / f32(count) + (eps / m) / m;
                if (nonfinite(denom_u) || !(denom_u > 0.0)) {
                    if (s.at == 0u) { raise(); }
                } else {
                    rstd = (1.0 / sqrt(denom_u)) / m;
                }
            }
        }
    }
    return rstd;
}

// Words: 0 rows, 1 dim, 2 eps_bits, 3 width, 4 x_off, 5 w_off.
// u0 = x (BF16), u1 = weight (BF16), yf0 = y_f32 (narrowed by NARROW_BF16).
@compute @workgroup_size(256, 1, 1)
fn rms_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let x_off = pw(4u);
    let w_off = pw(5u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let rstd = strided_rstd_u0(lid.x, s, base, dim, 0.0, false, x_off);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + pw(3u)) {
        let v = ld_u0(x_off + base + c) * rstd * ld_u1(w_off + c);
        report(v);
        yf0[base + c] = v;
    }
}

// Words: 0 rows, 1 dim, 2 eps_bits, 3 width, 4 x_off, 5 w_off, 6 gy_off.
// u0 = x, u1 = weight, u2 = grad_output (all BF16); yf0 = gx_f32, yf1 = rstd.
@compute @workgroup_size(256, 1, 1)
fn rms_bwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let x_off = pw(4u);
    let w_off = pw(5u);
    let gy_off = pw(6u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let rstd = strided_rstd_u0(lid.x, s, base, dim, 0.0, false, x_off);
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let dxhat = ld_u2(gy_off + base + c) * ld_u1(w_off + c);
            let xhat = ld_u0(x_off + base + c) * rstd;
            acc = acc + dxhat * xhat;
        }
    }
    let dot = seg_sum(lid.x, width, acc);
    if (!s.live) { return; }
    let mean = dot * (1.0 / f32(dim));
    for (var c = s.at; c < dim; c = c + width) {
        let dxhat = ld_u2(gy_off + base + c) * ld_u1(w_off + c);
        let xhat = ld_u0(x_off + base + c) * rstd;
        let v = (dxhat - xhat * mean) * rstd;
        report(v);
        yf0[base + c] = v;
    }
    if (s.at == 0u) {
        yf1[s.row] = rstd;
    }
}

// Words: 0 rows, 1 cols, 2 rows_per_chunk, 3 gy_off, 4 x_off.
// u0 = gy (BF16), u1 = x (BF16), f0 = rstd (F32), yf0 = part_dw (F32).
@compute @workgroup_size(256, 1, 1)
fn rms_col_partial_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let group = flat_group(wg, nwg);
    let rows = pw(0u);
    let cols = pw(1u);
    let per = pw(2u);
    let gy_off = pw(3u);
    let x_off = pw(4u);
    let col_groups = chunks_of(cols, 256u);
    let chunks = chunks_of(rows, per);
    let chunk = group / col_groups;
    let col_tile = group % col_groups;
    if (chunk >= chunks) { return; }
    let c = col_tile * 256u + lid.x;
    if (c >= cols) { return; }
    let r0 = chunk * per;
    let r1 = min(rows, r0 + per);
    var acc = 0.0;
    for (var r = r0; r < r1; r = r + 1u) {
        let i = r * cols + c;
        acc = acc + ld_u0(gy_off + i) * (ld_u1(x_off + i) * f0[r]);
    }
    yf0[chunk * cols + c] = acc;
}

// ---- Gated RMSNorm (BF16) ----

fn gated_rstd_u0(lane: u32, row: u32, dim: u32, x_off: u32) -> f32 {
    var acc = 0.0;
    let base = row * dim;
    for (var c = lane; c < dim; c = c + 256u) {
        let v = ld_u0(x_off + base + c);
        acc = acc + v * v;
    }
    let sum_sq = tree_sum(lane, acc);
    let denom = sum_sq / f32(dim) + pf(2u);
    if (lane == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    return 1.0 / sqrt(denom);
}

// Words: 0 rows, 1 dim, 2 eps_bits, 3 x_off, 4 z_off, 5 w_off.
// u0 = x, u1 = gate, u2 = weight (all BF16), yf0 = y_f32.
@compute @workgroup_size(256, 1, 1)
fn gated_rms_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let x_off = pw(3u);
    let z_off = pw(4u);
    let w_off = pw(5u);
    let r = gated_rstd_u0(lid.x, row, dim, x_off);
    let base = row * dim;
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = ld_u1(z_off + base + c);
        let w = ld_u2(w_off + c);
        let v = (w * (ld_u0(x_off + base + c) * r)) * silu_of(z);
        report(v);
        yf0[base + c] = v;
    }
}

// Words: 0 rows, 1 dim, 2 eps_bits, 3 x_off, 4 z_off, 5 w_off, 6 gy_off.
// u0 = x, u1 = gate, u2 = weight, u3 = gy (all BF16); yf0 = gx_f32, yf1 = gz_f32, yf2 = rstd.
@compute @workgroup_size(256, 1, 1)
fn gated_rms_bwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let x_off = pw(3u);
    let z_off = pw(4u);
    let w_off = pw(5u);
    let gy_off = pw(6u);
    let r = gated_rstd_u0(lid.x, row, dim, x_off);
    let base = row * dim;
    var acc = 0.0;
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = ld_u1(z_off + base + c);
        let w = ld_u2(w_off + c);
        let gy = ld_u3(gy_off + base + c);
        let dn = (gy * w) * silu_of(z);
        acc = acc + dn * (ld_u0(x_off + base + c) * r);
    }
    let mean = tree_sum(lid.x, acc) / f32(dim);
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = ld_u1(z_off + base + c);
        let gw = ld_u3(gy_off + base + c) * ld_u2(w_off + c);
        let n = ld_u0(x_off + base + c) * r;
        let dx = r * ((gw * silu_of(z)) - n * mean);
        let dz = (gw * n) * silu_slope(z);
        report(dx);
        report(dz);
        yf0[base + c] = dx;
        yf1[base + c] = dz;
    }
    if (lid.x == 0u) { yf2[row] = r; }
}

// Words: 0 n, 1 dim, 2 gy_off, 3 z_off, 4 x_off.
// u0 = gy, u1 = gate, u2 = x (all BF16), f0 = rstd (F32), yf0 = term_f32.
@compute @workgroup_size(256, 1, 1)
fn gated_dw_term_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dim = pw(1u);
    let n = ld_u2(pw(4u) + i) * f0[i / dim];
    let v = (ld_u0(pw(2u) + i) * n) * silu_of(ld_u1(pw(3u) + i));
    report(v);
    yf0[i] = v;
}

// ---- LayerNorm (BF16) ----

// Words: 0 rows, 1 dim, 2 eps_bits, 3 width, 4 x_off, 5 w_off, 6 b_off.
// u0 = x, u1 = weight, u2 = bias (all BF16), yf0 = y_f32.
@compute @workgroup_size(256, 1, 1)
fn layer_norm_fwd_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let x_off = pw(4u);
    let w_off = pw(5u);
    let b_off = pw(6u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var sum = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            sum = sum + ld_u0(x_off + base + c);
        }
    }
    let mean = seg_sum(lid.x, width, sum) / f32(dim);
    let rstd = strided_rstd_u0(lid.x, s, base, dim, mean, true, x_off);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let v = (ld_u0(x_off + base + c) - mean) * rstd * ld_u1(w_off + c) + ld_u2(b_off + c);
        report(v);
        yf0[base + c] = v;
    }
}

// Words: 0 rows, 1 dim, 2 eps_bits, 3 width, 4 x_off, 5 w_off, 6 gy_off.
// u0 = x, u1 = weight, u2 = gy (all BF16), yf0 = gx_f32, yf1 = stats [rows * 2].
@compute @workgroup_size(256, 1, 1)
fn layer_norm_bwd_rows_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let x_off = pw(4u);
    let w_off = pw(5u);
    let gy_off = pw(6u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var sum = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            sum = sum + ld_u0(x_off + base + c);
        }
    }
    let mean = seg_sum(lid.x, width, sum) / f32(dim);
    let rstd = strided_rstd_u0(lid.x, s, base, dim, mean, true, x_off);
    var sum_dxhat = 0.0;
    var sum_dxhat_xhat = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let dxhat = ld_u2(gy_off + base + c) * ld_u1(w_off + c);
            let xhat = (ld_u0(x_off + base + c) - mean) * rstd;
            sum_dxhat = sum_dxhat + dxhat;
            sum_dxhat_xhat = sum_dxhat_xhat + dxhat * xhat;
        }
    }
    let m1 = seg_sum(lid.x, width, sum_dxhat) / f32(dim);
    let m2 = seg_sum(lid.x, width, sum_dxhat_xhat) / f32(dim);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let dxhat = ld_u2(gy_off + base + c) * ld_u1(w_off + c);
        let xhat = (ld_u0(x_off + base + c) - mean) * rstd;
        let v = (dxhat - m1 - xhat * m2) * rstd;
        report(v);
        yf0[base + c] = v;
    }
    if (s.at == 0u) {
        yf1[s.row * 2u] = mean;
        yf1[s.row * 2u + 1u] = rstd;
    }
}

// Words: 0 rows, 1 cols, 2 per, 3 gy_off, 4 x_off.
// u0 = gy (BF16), u1 = x (BF16), f0 = stats (F32), yf0 = part_dw (F32), yf1 = part_db (F32).
@compute @workgroup_size(256, 1, 1)
fn ln_col_partial_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = pw(0u);
    let cols = pw(1u);
    let per = pw(2u);
    let gy_off = pw(3u);
    let x_off = pw(4u);
    let c = wg.x * 256u + lid.x;
    if (c >= cols) { return; }
    let r0 = wg.y * per;
    let r1 = min(rows, r0 + per);
    var acc_w = 0.0;
    var acc_b = 0.0;
    for (var r = r0; r < r1; r = r + 1u) {
        let idx = r * cols + c;
        let gy = ld_u0(gy_off + idx);
        let xhat = (ld_u1(x_off + idx) - f0[r * 2u]) * f0[r * 2u + 1u];
        acc_w = acc_w + gy * xhat;
        acc_b = acc_b + gy;
    }
    yf0[wg.y * cols + c] = acc_w;
    yf1[wg.y * cols + c] = acc_b;
}
