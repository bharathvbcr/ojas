// General scaled dot-product attention (bidirectional or causal, Tq != Tk,
// sliding window, bidirectional radius, optional broadcast bias, optional
// per-batch key_lens, GQA, D <= 256). Each entry point uses at most seven
// data storage bindings and zero float atomics.
//
// Words:
//   0 batch (B), 1 heads (H), 2 kv_heads (Hkv), 3 q_len (Tq), 4 kv_len (Tk),
//   5 dim (D), 6 scale bits, 7 flags (bit0 causal, bit1 has_bias,
//   bit2 has_key_lens, bit3 has_window, bit4 has_radius, bit5 write_lse,
//   bit6 has_cu_seqlens),
//   8 window_or_radius, 9 bias_b (Bb), 10 bias_h (Hb), 11 bias_q (Tqb),
//   12 bht (B * H * Tq), 13 num_segs (when has_cu_seqlens).

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> x3: array<f32>;
@group(0) @binding(6) var<storage, read> x4: array<f32>;
@group(0) @binding(7) var<storage, read> x5: array<f32>;
@group(0) @binding(8) var<storage, read> u0: array<u32>;
@group(0) @binding(9) var<storage, read_write> y0: array<f32>;
@group(0) @binding(10) var<storage, read_write> y1: array<f32>;

fn key_range(len_in: u32, i: u32) -> vec2<u32> {
    let tq = pw(3u);
    let tk = pw(4u);
    let len = min(len_in, tk);
    if (tq == tk && i >= len) {
        return vec2<u32>(0u, 0u);
    }
    let flags = pw(7u);
    let causal = (flags & 1u) != 0u;
    let has_window = (flags & 8u) != 0u;
    let has_radius = (flags & 16u) != 0u;
    let wr = pw(8u);
    var lo = 0u;
    var hi = len;
    if (causal) {
        if (i + tk < tq) {
            return vec2<u32>(0u, 0u);
        }
        let seen = (i + tk - tq) + 1u;
        if (has_window && seen > wr) {
            lo = seen - wr;
        }
        hi = min(seen, len);
    } else if (has_radius) {
        if (i > wr) {
            lo = i - wr;
        }
        hi = min(i + wr + 1u, len);
    }
    if (lo < hi) {
        return vec2<u32>(lo, hi);
    }
    return vec2<u32>(0u, 0u);
}

fn cu_segment(pos: u32, num_segs: u32) -> vec2<u32> {
    var lo = 0u;
    var hi = num_segs;
    while (lo + 1u < hi) {
        let mid = (lo + hi) >> 1u;
        if (u0[mid] <= pos) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return vec2<u32>(u0[lo], u0[lo + 1u]);
}

fn packed_key_range(i: u32, seg_start: u32) -> vec2<u32> {
    let flags = pw(7u);
    let has_window = (flags & 8u) != 0u;
    let wr = pw(8u);
    let hi = i + 1u;
    var lo = seg_start;
    if (has_window && hi > wr) {
        lo = max(seg_start, hi - wr);
    }
    return vec2<u32>(lo, hi);
}

fn bias_at(b: u32, h: u32, i: u32, j: u32) -> f32 {
    if ((pw(7u) & 2u) == 0u) {
        return 0.0;
    }
    let bb = pw(9u);
    let bh = pw(10u);
    let bq = pw(11u);
    let tk = pw(4u);
    let bi = select(b, 0u, bb == 1u);
    let hi = select(h, 0u, bh == 1u);
    let qi = select(i, 0u, bq == 1u);
    return x4[((bi * bh + hi) * bq + qi) * tk + j];
}

// Forward: x0 = Q, x1 = K, x2 = V, x4 = bias (dummy if unused), u0 = key_lens (dummy if unused).
// y0 = O, y1 = lse (dummy if write_lse == 0).
// Grid: fold_grid(B * H * Tq), 1 workgroup per query row.
@compute @workgroup_size(256, 1, 1)
fn gen_attn_fwd(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = flat_group(wg, nwg);
    let bht = pw(12u);
    if (row >= bht) { return; }
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);
    let flags = pw(7u);

    let bh = row / tq;
    let i = row - bh * tq;
    let b = bh / heads;
    let h = bh - b * heads;
    let rep = heads / kv_heads;
    let hkv = h / rep;

    var rng = vec2<u32>(0u, 0u);
    if ((flags & 64u) != 0u) {
        let seg = cu_segment(i, pw(13u));
        rng = packed_key_range(i, seg.x);
    } else {
        var len = tk;
        if ((flags & 4u) != 0u) {
            len = min(u0[b], tk);
        }
        rng = key_range(len, i);
    }
    let lo = rng.x;
    let hi = rng.y;

    let d = lid.x;
    let live_d = d < dim;
    let q_base = row * dim;
    if (lo >= hi) {
        if (live_d) {
            y0[q_base + d] = 0.0;
        }
        if ((flags & 32u) != 0u && d == 0u) {
            y1[row] = 0.0;
        }
        return;
    }

    var qv = 0.0;
    if (live_d) {
        qv = x0[q_base + d];
    }
    let kv_plane = (b * kv_heads + hkv) * tk * dim;

    var m = -3.40282347e38;
    var l = 0.0;
    var acc = 0.0;
    for (var j = lo; j < hi; j = j + 1u) {
        let kv_off = kv_plane + j * dim;
        var kv = 0.0;
        var vv = 0.0;
        if (live_d) {
            kv = x1[kv_off + d];
            vv = x2[kv_off + d];
        }
        let dot = tree_sum(d, qv * kv);
        let s = dot * scale + bias_at(b, h, i, j);
        if (d == 0u && nonfinite(s)) {
            raise();
        }
        let new_m = max(m, s);
        let alpha = exp(m - new_m);
        let p = exp(s - new_m);
        l = l * alpha + p;
        acc = acc * alpha + p * vv;
        m = new_m;
    }
    let inv_l = 1.0 / l;
    if (live_d) {
        let v = acc * inv_l;
        report(v);
        y0[q_base + d] = v;
    }
    if ((flags & 32u) != 0u && d == 0u) {
        let lse = m + log(l);
        report(lse);
        y1[row] = lse;
    }
}

// Backward delta + stats packing:
// x0 = O, x1 = dO, x2 = lse, u0 = key_lens (dummy if unused).
// y0 = stats [2 * bht + B]:
//   [0..bht) = lse, [bht..2*bht) = delta, [2*bht..2*bht+B) = f32(min(key_len[b], Tk)).
// Grid: fold_grid(B * H * Tq).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_delta(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = flat_group(wg, nwg);
    let bht = pw(12u);
    if (row >= bht) { return; }
    let heads = pw(1u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let flags = pw(7u);

    let bh = row / tq;
    let i = row - bh * tq;
    let b = bh / heads;
    let h = bh - b * heads;

    let d = lid.x;
    var prod = 0.0;
    if (d < dim) {
        prod = x0[row * dim + d] * x1[row * dim + d];
    }
    let delta = tree_sum(d, prod);
    if (d == 0u) {
        var len = tk;
        var rng = vec2<u32>(0u, 0u);
        if ((flags & 64u) != 0u) {
            let seg = cu_segment(i, pw(13u));
            rng = packed_key_range(i, seg.x);
        } else {
            if ((flags & 4u) != 0u) {
                len = min(u0[b], tk);
            }
            rng = key_range(len, i);
        }
        if (rng.x >= rng.y) {
            y0[row] = 0.0;
            y0[bht + row] = 0.0;
        } else {
            let lse = x2[row];
            report(lse);
            report(delta);
            y0[row] = lse;
            y0[bht + row] = delta;
        }
        if (h == 0u && i == 0u) {
            y0[2u * bht + b] = f32(len);
        }
    }
}

// Backward dQ:
// x0 = Q, x1 = K, x2 = V, x3 = dO, x4 = bias, x5 = stats. y0 = dQ.
// Grid: fold_grid(B * H * Tq).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dq(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = flat_group(wg, nwg);
    let bht = pw(12u);
    if (row >= bht) { return; }
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);

    let bh = row / tq;
    let i = row - bh * tq;
    let b = bh / heads;
    let h = bh - b * heads;
    let rep = heads / kv_heads;
    let hkv = h / rep;

    let len = u32(x5[2u * bht + b]);
    let rng = key_range(len, i);
    let lo = rng.x;
    let hi = rng.y;

    let d = lid.x;
    let live_d = d < dim;
    let q_base = row * dim;
    if (lo >= hi) {
        if (live_d) {
            y0[q_base + d] = 0.0;
        }
        return;
    }

    var qv = 0.0;
    var dov = 0.0;
    if (live_d) {
        qv = x0[q_base + d];
        dov = x3[q_base + d];
    }
    let lse = x5[row];
    let delta = x5[bht + row];
    let kv_plane = (b * kv_heads + hkv) * tk * dim;

    var dq = 0.0;
    for (var j = lo; j < hi; j = j + 1u) {
        let kv_off = kv_plane + j * dim;
        var kv = 0.0;
        var vv = 0.0;
        if (live_d) {
            kv = x1[kv_off + d];
            vv = x2[kv_off + d];
        }
        let dot_s = tree_sum(d, qv * kv);
        let dot_dp = tree_sum(d, dov * vv);
        let s = dot_s * scale + bias_at(b, h, i, j);
        if (d == 0u && nonfinite(s)) {
            raise();
        }
        let p = exp(s - lse);
        let ds = scale * p * (dot_dp - delta);
        dq = dq + ds * kv;
    }
    if (live_d) {
        report(dq);
        y0[q_base + d] = dq;
    }
}

// Backward dV:
// x0 = Q, x1 = K, x3 = dO, x4 = bias, x5 = stats. y0 = dV.
// Grid: fold_grid(B * Hkv * Tk).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let krow = flat_group(wg, nwg);
    let batch = pw(0u);
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);
    let bht = pw(12u);
    if (krow >= batch * kv_heads * tk) { return; }

    let bhkv = krow / tk;
    let j = krow - bhkv * tk;
    let b = bhkv / kv_heads;
    let hkv = bhkv - b * kv_heads;
    let rep = heads / kv_heads;
    let len = u32(x5[2u * bht + b]);

    let d = lid.x;
    let live_d = d < dim;
    let k_base = krow * dim;
    if (j >= len) {
        if (live_d) {
            y0[k_base + d] = 0.0;
        }
        return;
    }

    var kv = 0.0;
    if (live_d) {
        kv = x1[k_base + d];
    }
    var dv = 0.0;
    for (var r = 0u; r < rep; r = r + 1u) {
        let h = hkv * rep + r;
        let q_plane_row = (b * heads + h) * tq;
        for (var i = 0u; i < tq; i = i + 1u) {
            let rng = key_range(len, i);
            if (j < rng.x || j >= rng.y) { continue; }
            let qrow = q_plane_row + i;
            let q_off = qrow * dim;
            var qv = 0.0;
            var dov = 0.0;
            if (live_d) {
                qv = x0[q_off + d];
                dov = x3[q_off + d];
            }
            let dot_s = tree_sum(d, qv * kv);
            let s = dot_s * scale + bias_at(b, h, i, j);
            if (d == 0u && nonfinite(s)) {
                raise();
            }
            let p = exp(s - x5[qrow]);
            dv = dv + p * dov;
        }
    }
    if (live_d) {
        report(dv);
        y0[k_base + d] = dv;
    }
}

// Backward dK:
// x0 = Q, x1 = K, x2 = V, x3 = dO, x4 = bias, x5 = stats. y0 = dK.
// Grid: fold_grid(B * Hkv * Tk).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dk(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let krow = flat_group(wg, nwg);
    let batch = pw(0u);
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);
    let bht = pw(12u);
    if (krow >= batch * kv_heads * tk) { return; }

    let bhkv = krow / tk;
    let j = krow - bhkv * tk;
    let b = bhkv / kv_heads;
    let hkv = bhkv - b * kv_heads;
    let rep = heads / kv_heads;
    let len = u32(x5[2u * bht + b]);

    let d = lid.x;
    let live_d = d < dim;
    let k_base = krow * dim;
    if (j >= len) {
        if (live_d) {
            y0[k_base + d] = 0.0;
        }
        return;
    }

    var kv = 0.0;
    var vv = 0.0;
    if (live_d) {
        kv = x1[k_base + d];
        vv = x2[k_base + d];
    }
    var dk = 0.0;
    for (var r = 0u; r < rep; r = r + 1u) {
        let h = hkv * rep + r;
        let q_plane_row = (b * heads + h) * tq;
        for (var i = 0u; i < tq; i = i + 1u) {
            let rng = key_range(len, i);
            if (j < rng.x || j >= rng.y) { continue; }
            let qrow = q_plane_row + i;
            let q_off = qrow * dim;
            var qv = 0.0;
            var dov = 0.0;
            if (live_d) {
                qv = x0[q_off + d];
                dov = x3[q_off + d];
            }
            let dot_s = tree_sum(d, qv * kv);
            let dot_dp = tree_sum(d, dov * vv);
            let s = dot_s * scale + bias_at(b, h, i, j);
            if (d == 0u && nonfinite(s)) {
                raise();
            }
            let p = exp(s - x5[qrow]);
            let ds = scale * p * (dot_dp - x5[bht + qrow]);
            dk = dk + ds * qv;
        }
    }
    if (live_d) {
        report(dk);
        y0[k_base + d] = dk;
    }
}

// Backward dbias:
// x0 = Q, x1 = K, x2 = V, x3 = dO, x4 = bias, x5 = stats. y0 = dbias [Bb, Hb, Tqb, Tk].
// Grid: fold_grid(Bb * Hb * Tqb * Tk).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dbias(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = flat_group(wg, nwg);
    let bb = pw(9u);
    let bh = pw(10u);
    let bq = pw(11u);
    let tk = pw(4u);
    let total = bb * bh * bq * tk;
    if (idx >= total) { return; }

    let batch = pw(0u);
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let dim = pw(5u);
    let scale = pf(6u);
    let bht = pw(12u);
    let rep = heads / kv_heads;

    var rem = idx;
    let j = rem % tk; rem = rem / tk;
    let qi = rem % bq; rem = rem / bq;
    let hi = rem % bh; rem = rem / bh;
    let bi = rem;

    let b_lo = select(bi, 0u, bb == 1u);
    let b_hi = select(bi + 1u, batch, bb == 1u);
    let h_lo = select(hi, 0u, bh == 1u);
    let h_hi = select(hi + 1u, heads, bh == 1u);
    let q_lo = select(qi, 0u, bq == 1u);
    let q_hi = select(qi + 1u, tq, bq == 1u);

    let d = lid.x;
    let live_d = d < dim;
    let bval = x4[idx];
    var acc = 0.0;
    for (var b = b_lo; b < b_hi; b = b + 1u) {
        let len = u32(x5[2u * bht + b]);
        if (j >= len) { continue; }
        for (var h = h_lo; h < h_hi; h = h + 1u) {
            let hkv = h / rep;
            let k_off = ((b * kv_heads + hkv) * tk + j) * dim;
            var kv = 0.0;
            var vv = 0.0;
            if (live_d) {
                kv = x1[k_off + d];
                vv = x2[k_off + d];
            }
            for (var i = q_lo; i < q_hi; i = i + 1u) {
                let rng = key_range(len, i);
                if (j < rng.x || j >= rng.y) { continue; }
                let qrow = (b * heads + h) * tq + i;
                let q_off = qrow * dim;
                var qv = 0.0;
                var dov = 0.0;
                if (live_d) {
                    qv = x0[q_off + d];
                    dov = x3[q_off + d];
                }
                let dot_s = tree_sum(d, qv * kv);
                let dot_dp = tree_sum(d, dov * vv);
                let s = dot_s * scale + bval;
                if (d == 0u && nonfinite(s)) {
                    raise();
                }
                let p = exp(s - x5[qrow]);
                acc = acc + p * (dot_dp - x5[bht + qrow]);
            }
        }
    }
    if (d == 0u) {
        report(acc);
        y0[idx] = acc;
    }
}

// Packed backward dQ (cu_seqlens in u0, no bias):
// x0 = Q, x1 = K, x2 = V, x3 = dO, x5 = stats, u0 = cu_seqlens. y0 = dQ.
// Grid: fold_grid(B * H * Tq).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dq_packed(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = flat_group(wg, nwg);
    let bht = pw(12u);
    if (row >= bht) { return; }
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);

    let bh = row / tq;
    let i = row - bh * tq;
    let b = bh / heads;
    let h = bh - b * heads;
    let rep = heads / kv_heads;
    let hkv = h / rep;

    let seg = cu_segment(i, pw(13u));
    let rng = packed_key_range(i, seg.x);
    let lo = rng.x;
    let hi = rng.y;

    let d = lid.x;
    let live_d = d < dim;
    let q_base = row * dim;
    var qv = 0.0;
    var dov = 0.0;
    if (live_d) {
        qv = x0[q_base + d];
        dov = x3[q_base + d];
    }
    let lse = x5[row];
    let delta = x5[bht + row];
    let kv_plane = (b * kv_heads + hkv) * tk * dim;

    var dq = 0.0;
    for (var j = lo; j < hi; j = j + 1u) {
        let kv_off = kv_plane + j * dim;
        var kv = 0.0;
        var vv = 0.0;
        if (live_d) {
            kv = x1[kv_off + d];
            vv = x2[kv_off + d];
        }
        let dot_s = tree_sum(d, qv * kv);
        let dot_dp = tree_sum(d, dov * vv);
        let s = dot_s * scale;
        if (d == 0u && nonfinite(s)) {
            raise();
        }
        let p = exp(s - lse);
        let ds = scale * p * (dot_dp - delta);
        dq = dq + ds * kv;
    }
    if (live_d) {
        report(dq);
        y0[q_base + d] = dq;
    }
}

// Packed backward dV (cu_seqlens in u0, no bias):
// x0 = Q, x1 = K, x3 = dO, x5 = stats, u0 = cu_seqlens. y0 = dV.
// Grid: fold_grid(B * Hkv * Tk).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dv_packed(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let krow = flat_group(wg, nwg);
    let batch = pw(0u);
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);
    let flags = pw(7u);
    if (krow >= batch * kv_heads * tk) { return; }

    let bhkv = krow / tk;
    let j = krow - bhkv * tk;
    let b = bhkv / kv_heads;
    let hkv = bhkv - b * kv_heads;
    let rep = heads / kv_heads;
    let seg = cu_segment(j, pw(13u));
    var i_hi = seg.y;
    if ((flags & 8u) != 0u) {
        i_hi = min(i_hi, j + pw(8u));
    }

    let d = lid.x;
    let live_d = d < dim;
    let k_base = krow * dim;
    var kv = 0.0;
    if (live_d) {
        kv = x1[k_base + d];
    }
    var dv = 0.0;
    for (var r = 0u; r < rep; r = r + 1u) {
        let h = hkv * rep + r;
        let q_plane_row = (b * heads + h) * tq;
        for (var i = j; i < i_hi; i = i + 1u) {
            let qrow = q_plane_row + i;
            let q_off = qrow * dim;
            var qv = 0.0;
            var dov = 0.0;
            if (live_d) {
                qv = x0[q_off + d];
                dov = x3[q_off + d];
            }
            let dot_s = tree_sum(d, qv * kv);
            let s = dot_s * scale;
            if (d == 0u && nonfinite(s)) {
                raise();
            }
            let p = exp(s - x5[qrow]);
            dv = dv + p * dov;
        }
    }
    if (live_d) {
        report(dv);
        y0[k_base + d] = dv;
    }
}

// Packed backward dK (cu_seqlens in u0, no bias):
// x0 = Q, x1 = K, x2 = V, x3 = dO, x5 = stats, u0 = cu_seqlens. y0 = dK.
// Grid: fold_grid(B * Hkv * Tk).
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dk_packed(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let krow = flat_group(wg, nwg);
    let batch = pw(0u);
    let heads = pw(1u);
    let kv_heads = pw(2u);
    let tq = pw(3u);
    let tk = pw(4u);
    let dim = pw(5u);
    let scale = pf(6u);
    let flags = pw(7u);
    let bht = pw(12u);
    if (krow >= batch * kv_heads * tk) { return; }

    let bhkv = krow / tk;
    let j = krow - bhkv * tk;
    let b = bhkv / kv_heads;
    let hkv = bhkv - b * kv_heads;
    let rep = heads / kv_heads;
    let seg = cu_segment(j, pw(13u));
    var i_hi = seg.y;
    if ((flags & 8u) != 0u) {
        i_hi = min(i_hi, j + pw(8u));
    }

    let d = lid.x;
    let live_d = d < dim;
    let k_base = krow * dim;
    var kv = 0.0;
    var vv = 0.0;
    if (live_d) {
        kv = x1[k_base + d];
        vv = x2[k_base + d];
    }
    var dk = 0.0;
    for (var r = 0u; r < rep; r = r + 1u) {
        let h = hkv * rep + r;
        let q_plane_row = (b * heads + h) * tq;
        for (var i = j; i < i_hi; i = i + 1u) {
            let qrow = q_plane_row + i;
            let q_off = qrow * dim;
            var qv = 0.0;
            var dov = 0.0;
            if (live_d) {
                qv = x0[q_off + d];
                dov = x3[q_off + d];
            }
            let dot_s = tree_sum(d, qv * kv);
            let dot_dp = tree_sum(d, dov * vv);
            let s = dot_s * scale;
            if (d == 0u && nonfinite(s)) {
                raise();
            }
            let p = exp(s - x5[qrow]);
            let ds = scale * p * (dot_dp - x5[bht + qrow]);
            dk = dk + ds * qv;
        }
    }
    if (live_d) {
        report(dk);
        y0[k_base + d] = dk;
    }
}
