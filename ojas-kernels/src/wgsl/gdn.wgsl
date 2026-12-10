// The gated delta rule (Qwen3.5 GatedDeltaNet), forward and backward, one
// entry point per stage so no kernel binds more than seven data buffers
// (eight storage buffers with the fault words, the WebGPU default). See the
// stage-3 design note. Per (b, h) the state S is [Dk, Dv]; a state column j
// evolves independently of the others, so the forward and the state replay
// take one lane per (b, h, j) and keep S in global memory.
//
// tok [rows, TS], TS = 2 Dk + Dv + 2, row = (b * T + t) * H + h:
//   [ y_q (Dk) | y_k (Dk) | v (Dv) | g | beta ]
// where y = l2norm(q or k) WITHOUT the 1 / sqrt(Dk) scale, which is applied
// where used (the CPU's backward also uses the unscaled value). dtok has the
// same layout and holds the gradients before the l2norm backward.
//
// l2norm(x) = x / sqrt(|x|^2 + 1e-6). WGSL has no f64, and an f32 sum of
// squares overflows above about 1.8e19 (and 1 / sqrt of it is subnormal, which
// a device that flushes subnormals turns into 0, normalising the row to
// zeros), so the row is scaled by an exact power of two from its peak (see
// l2_row), and rs keeps (e, sq) so the backward can undo the scale in one exact
// multiplication. A row whose peak is below 1e-18 has |x|^2 below 1e-34
// against eps 1e-6: e = 0, sq = sqrt(eps).

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> x3: array<f32>;
@group(0) @binding(6) var<storage, read> x4: array<f32>;
@group(0) @binding(7) var<storage, read_write> y0: array<f32>;
@group(0) @binding(8) var<storage, read_write> y1: array<f32>;
@group(0) @binding(9) var<storage, read_write> y2: array<f32>;

const CK: u32 = 64u;
const EPS: f32 = 1.0e-6;

fn lane_index(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

fn put0(i: u32, v: f32) {
    report(v);
    y0[i] = v;
}

fn put1(i: u32, v: f32) {
    report(v);
    y1[i] = v;
}

fn put2(i: u32, v: f32) {
    report(v);
    y2[i] = v;
}

fn src_qk(which: u32, i: u32) -> f32 {
    if (which == 0u) { return x0[i]; }
    return x1[i];
}

// 2^h as a normal f32 for h in [-126, 127], by its exponent bits.
fn pow2(h: i32) -> f32 { return bitcast<f32>(u32(127 + h) << 23u); }

// The unbiased exponent of a normal f32.
fn peak_exp(m: f32) -> i32 { return i32((bitcast<u32>(m) >> 23u) & 0xffu) - 127; }

// y of one row of q (which 0) or k (which 1) into y0 at dst; returns (e, sq).
// The row is scaled by the exact power of two f = 2^-e, e the exponent of its
// peak capped at 126, so every |x f| is below 4 and f is a NORMAL f32 (2^-126
// is the smallest): one multiplication by one normal factor. An earlier form
// applied two half-exponent factors, and a compiler that hoists their product
// forms the subnormal 2^-127, which a device that flushes subnormals turns
// into 0 (xs = 0, sq = 0, y = 0 / 0). No reciprocal of m is formed either.
// sq = sqrt(sum(xs^2) + eps f^2), y = xs / sq. A row whose peak is below 1e-18
// uses e = 0 and sq = sqrt(eps). Every lane of the workgroup must call it
// (tree reductions).
fn l2_row(lane: u32, which: u32, row: u32, dk: u32, dst: u32) -> vec2<f32> {
    let base = row * dk;
    var peak = 0.0;
    for (var c = lane; c < dk; c = c + 256u) {
        let v = src_qk(which, base + c);
        report(v);
        peak = max(peak, abs(v));
    }
    let m = tree_max(lane, peak);
    let scaled = m >= 1.0e-18;
    var e = 0;
    if (scaled) { e = min(peak_exp(m), 126); }
    let f = pow2(-e);
    var acc = 0.0;
    if (scaled) {
        for (var c = lane; c < dk; c = c + 256u) {
            let xs = src_qk(which, base + c) * f;
            acc = acc + xs * xs;
        }
    }
    let total = tree_sum(lane, acc);
    var sq = sqrt(EPS);
    if (scaled) { sq = sqrt(total + (EPS * f) * f); }
    for (var c = lane; c < dk; c = c + 256u) {
        put0(dst + c, (src_qk(which, base + c) * f) / sq);
    }
    return vec2<f32>(f32(e), sq);
}

// Words: 0 rows, 1 dk, 2 dv. x0 = q, x1 = k, x2 = v, x3 = g, x4 = beta.
// y0 = tok, y1 = rs [rows, 4] = (e_q, sq_q, e_k, sq_k), e the scale exponent. One workgroup a row.
@compute @workgroup_size(256, 1, 1)
fn gdn_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let tb = row * (2u * dk + dv + 2u);
    let a = l2_row(lid.x, 0u, row, dk, tb);
    let b = l2_row(lid.x, 1u, row, dk, tb + dk);
    for (var c = lid.x; c < dv; c = c + 256u) {
        put0(tb + 2u * dk + c, x2[row * dv + c]);
    }
    if (lid.x == 0u) {
        y1[row * 4u] = a.x;
        y1[row * 4u + 1u] = a.y;
        y1[row * 4u + 2u] = b.x;
        y1[row * 4u + 3u] = b.y;
        put0(tb + 2u * dk + dv, x3[row]);
        put0(tb + 2u * dk + dv + 1u, x4[row]);
    }
}

// Words: 0 elements, 1 has source (1: copy x0, 0: zeros). y0 = dst. Checks the
// source finite, which is how an initial state or a final-state gradient is
// refused when it is not.
@compute @workgroup_size(256, 1, 1)
fn gdn_init_state(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    if (pw(1u) == 1u) {
        put0(i, x0[i]);
    } else {
        y0[i] = 0.0;
    }
}

// The forward over tokens [t0, t1) of one 64-token chunk. Words: 0 lanes
// (B * H * Dv), 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1, 7 chunks, 8 scale bits.
// x0 = tok. y0 = the state, updated in place (initialised from s0 or zeros),
// y1 = out [B, T, H, Dv], y2 = checkpoints [B, H, chunks, Dk, Dv]. Lane i is
// (bh = i / Dv, column j = i % Dv). Every state value produced is reported, so
// the final state and the checkpoints (earlier states) are checked.
@compute @workgroup_size(256, 1, 1)
fn gdn_fwd_step(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let bh = i / dv;
    let j = i % dv;
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    let scale = pf(8u);
    for (var ti = pw(5u); ti < pw(6u); ti = ti + 1u) {
        let row = (b * time + ti) * heads + h;
        let tb = row * ts;
        if (ti % CK == 0u) {
            let c = ti / CK;
            for (var ik = 0u; ik < dk; ik = ik + 1u) {
                y2[((bh * pw(7u) + c) * dk + ik) * dv + j] = y0[(bh * dk + ik) * dv + j];
            }
        }
        let a = exp(x0[tb + 2u * dk + dv]);
        var acc = 0.0;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            let at = (bh * dk + ik) * dv + j;
            let s = y0[at] * a;
            y0[at] = s;
            acc = acc + s * x0[tb + dk + ik];
        }
        let u = x0[tb + 2u * dk + j] - acc;
        let delta = x0[tb + 2u * dk + dv + 1u] * u;
        var o = 0.0;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            let at = (bh * dk + ik) * dv + j;
            let s = y0[at] + x0[tb + dk + ik] * delta;
            report(s);
            y0[at] = s;
            o = o + s * (x0[tb + ik] * scale);
        }
        put1(row * dv + j, o);
    }
}

// Recurrent forward over tokens [t0, t1) without backward checkpoints.
// Words: 0 lanes (B * H * Dv), 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1, 7 scale bits.
// x0 = tok. y0 = state [B, H, Dk, Dv] updated in place, y1 = out [B, T, H, Dv].
@compute @workgroup_size(256, 1, 1)
fn gdn_step_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let bh = i / dv;
    let j = i % dv;
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    let scale = pf(7u);
    for (var ti = pw(5u); ti < pw(6u); ti = ti + 1u) {
        let row = (b * time + ti) * heads + h;
        let tb = row * ts;
        let a = exp(x0[tb + 2u * dk + dv]);
        var acc = 0.0;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            let at = (bh * dk + ik) * dv + j;
            let s = y0[at] * a;
            y0[at] = s;
            acc = acc + s * x0[tb + dk + ik];
        }
        let u = x0[tb + 2u * dk + j] - acc;
        let delta = x0[tb + 2u * dk + dv + 1u] * u;
        var o = 0.0;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            let at = (bh * dk + ik) * dv + j;
            let s = y0[at] + x0[tb + dk + ik] * delta;
            report(s);
            y0[at] = s;
            o = o + s * (x0[tb + ik] * scale);
        }
        put1(row * dv + j, o);
    }
}

// The state entering each token of chunk c, from its checkpoint, for the
// backward. Words: 0 lanes, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1, 7 chunks,
// 8 chunk index, 9 ws tokens (min(T, 64)). x0 = tok, x1 = checkpoints.
// y0 = ws [B*H, ws tokens, Dk, Dv].
@compute @workgroup_size(256, 1, 1)
fn gdn_bwd_states(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let bh = i / dv;
    let j = i % dv;
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    for (var ik = 0u; ik < dk; ik = ik + 1u) {
        let c = x1[((bh * pw(7u) + pw(8u)) * dk + ik) * dv + j];
        report(c);
        y0[(bh * pw(9u) * dk + ik) * dv + j] = c;
    }
    let len = pw(6u) - pw(5u);
    for (var tt = 0u; tt + 1u < len; tt = tt + 1u) {
        let row = (b * time + pw(5u) + tt) * heads + h;
        let tb = row * ts;
        let a = exp(x0[tb + 2u * dk + dv]);
        let cur = (bh * pw(9u) + tt) * dk;
        let nxt = (bh * pw(9u) + tt + 1u) * dk;
        var acc = 0.0;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            acc = acc + (y0[(cur + ik) * dv + j] * a) * x0[tb + dk + ik];
        }
        let u = x0[tb + 2u * dk + j] - acc;
        let delta = x0[tb + 2u * dk + dv + 1u] * u;
        for (var ik = 0u; ik < dk; ik = ik + 1u) {
            y0[(nxt + ik) * dv + j] = y0[(cur + ik) * dv + j] * a + x0[tb + dk + ik] * delta;
        }
    }
}

var<workgroup> wk: array<f32, 256>;
var<workgroup> wq: array<f32, 256>;
var<workgroup> wu: array<f32, 256>;
var<workgroup> wd: array<f32, 256>;
var<workgroup> wdd: array<f32, 256>;
var<workgroup> wdq: array<f32, 256>;
var<workgroup> wdk: array<f32, 256>;

// The reverse recurrence over tokens [t0, t1) of one chunk, last token first.
// Words: 0 B*H (workgroups), 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1,
// 7 scale bits, 8 ws tokens (min(T, 64)). x0 = tok, x1 = grad_output,
// x2 = ws (the states entering the
// chunk's tokens). y0 = ds [B*H, Dk, Dv], the running state gradient, carried
// across chunk dispatches (it is the ds0 output when the forward had an
// initial state); y1 = dtok (dq^ * scale, dk^, dv, dg, dbeta per row).
// One workgroup per (b, h), 256 lanes striding the columns j and the rows i.
// Each token runs five phases separated by barriers, because dq_i and dk_i
// reduce over j while u, delta and ddelta are per column: columns (u, delta),
// rows (dq, and ds += q o^T), columns (ddelta, dv, dbeta), rows (dk, dS^, dg,
// ds = a dS^), then the writes. The state-gradient tile lives in global
// memory, written by one lane layout and read by the other, so the phases
// that change layout are separated by storageBarrier() and workgroupBarrier().
// dbeta and dg are tree sums. The CPU's expression order is kept per term.
@compute @workgroup_size(256, 1, 1)
fn gdn_bwd_chunk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let t1 = pw(6u);
    let scale = pf(7u);
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    for (var stp = 0u; stp < t1 - t0; stp = stp + 1u) {
        let ti = t1 - 1u - stp;
        let row = (b * time + ti) * heads + h;
        let tb = row * ts;
        let w0 = (bh * pw(8u) + (ti - t0)) * dk * dv;
        let a = exp(x0[tb + 2u * dk + dv]);
        let beta = x0[tb + 2u * dk + dv + 1u];
        let ob = row * dv;
        for (var c = lane; c < dk; c = c + 256u) {
            wk[c] = x0[tb + dk + c];
            wq[c] = x0[tb + c] * scale;
        }
        workgroupBarrier();
        // Columns: u = v - S^T k, delta = beta u.
        for (var j = lane; j < dv; j = j + 256u) {
            report(x1[ob + j]);
            var acc = 0.0;
            for (var i = 0u; i < dk; i = i + 1u) {
                acc = acc + (x2[w0 + i * dv + j] * a) * wk[i];
            }
            let u = x0[tb + 2u * dk + j] - acc;
            wu[j] = u;
            wd[j] = beta * u;
        }
        workgroupBarrier();
        // Rows: dq_i = sum_j (S^_ij + k_i delta_j) do_j; ds_ij += q_i do_j.
        for (var i = lane; i < dk; i = i + 256u) {
            var acc = 0.0;
            let qi = wq[i];
            let ki = wk[i];
            for (var j = 0u; j < dv; j = j + 1u) {
                let d = x1[ob + j];
                let s = x2[w0 + i * dv + j] * a + ki * wd[j];
                acc = acc + s * d;
                let at = (bh * dk + i) * dv + j;
                y0[at] = y0[at] + qi * d;
            }
            wdq[i] = acc;
        }
        storageBarrier();
        workgroupBarrier();
        // Columns: ddelta_j = sum_i ds_ij k_i; dv = beta ddelta; dbeta.
        var dbacc = 0.0;
        for (var j = lane; j < dv; j = j + 256u) {
            var acc = 0.0;
            for (var i = 0u; i < dk; i = i + 1u) {
                acc = acc + y0[(bh * dk + i) * dv + j] * wk[i];
            }
            wdd[j] = acc;
            put1(tb + 2u * dk + j, beta * acc);
            dbacc = dbacc + acc * wu[j];
        }
        storageBarrier();
        let dbeta = tree_sum(lane, dbacc);
        // Rows: dk_i = sum_j ds_ij delta_j - beta sum_j S^_ij ddelta_j;
        // dS^ = ds - beta k ddelta^T; dg = <dS^, S^>; ds = a dS^.
        var dgacc = 0.0;
        for (var i = lane; i < dk; i = i + 256u) {
            var dkh = 0.0;
            for (var j = 0u; j < dv; j = j + 1u) {
                dkh = dkh + y0[(bh * dk + i) * dv + j] * wd[j];
            }
            let bk = beta * wk[i];
            var acc = dkh;
            var rowg = 0.0;
            for (var j = 0u; j < dv; j = j + 1u) {
                let at = (bh * dk + i) * dv + j;
                let sh = x2[w0 + i * dv + j] * a;
                let dsh = y0[at] - bk * wdd[j];
                acc = acc - beta * sh * wdd[j];
                rowg = rowg + dsh * sh;
                y0[at] = a * dsh;
            }
            wdk[i] = acc;
            dgacc = dgacc + rowg;
        }
        let dg = tree_sum(lane, dgacc);
        for (var c = lane; c < dk; c = c + 256u) {
            put1(tb + c, wdq[c] * scale);
            put1(tb + dk + c, wdk[c]);
        }
        if (lane == 0u) {
            put1(tb + 2u * dk + dv, dg);
            put1(tb + 2u * dk + dv + 1u, dbeta);
        }
        storageBarrier();
        workgroupBarrier();
    }
}

// The l2norm backward: dx = r (dy - y (y . dy)) with r = 1 / (2^e sq), taken
// as one division and one exact power-of-two multiplication. Words: 0 rows, 1 dk, 2 dv. x0 = tok, x1 = dtok, x2 = rs.
// y0 = dq, y1 = dk. One workgroup a row.
@compute @workgroup_size(256, 1, 1)
fn gdn_l2_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dk = pw(1u);
    let tb = row * (2u * dk + pw(2u) + 2u);
    var aq = 0.0;
    var ak = 0.0;
    for (var c = lid.x; c < dk; c = c + 256u) {
        aq = aq + x0[tb + c] * x1[tb + c];
        ak = ak + x0[tb + dk + c] * x1[tb + dk + c];
    }
    let dq_dot = tree_sum(lid.x, aq);
    let dk_dot = tree_sum(lid.x, ak);
    let eq = i32(x2[row * 4u]);
    let ek = i32(x2[row * 4u + 2u]);
    let fq = pow2(-eq);
    let fk = pow2(-ek);
    for (var c = lid.x; c < dk; c = c + 256u) {
        put0(row * dk + c, ((x1[tb + c] - x0[tb + c] * dq_dot) / x2[row * 4u + 1u]) * fq);
        put1(row * dk + c, ((x1[tb + dk + c] - x0[tb + dk + c] * dk_dot) / x2[row * 4u + 3u]) * fk);
    }
}

// Words: 0 elements (rows * Dv), 1 dk, 2 dv. x0 = dtok. y0 = dv, y1 = dg,
// y2 = dbeta.
@compute @workgroup_size(256, 1, 1)
fn gdn_unpack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let row = i / dv;
    let c = i % dv;
    let tb = row * (2u * dk + dv + 2u);
    put0(i, x0[tb + 2u * dk + c]);
    if (c == 0u) {
        put1(row, x0[tb + 2u * dk + dv]);
        put2(row, x0[tb + 2u * dk + dv + 1u]);
    }
}
