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

// Words: 0 elements, 1 has source (1: copy x0, 0: zeros), 2 src_off, 3 dst_off.
// y0 = dst. Checks the source finite, which is how an initial state or a
// final-state gradient is refused when it is not.
@compute @workgroup_size(256, 1, 1)
fn gdn_init_state(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dst = pw(3u) + i;
    if (pw(1u) == 1u) {
        put0(dst, x0[pw(2u) + i]);
    } else {
        y0[dst] = 0.0;
    }
}

// The forward over tokens [t0, t1) of one 64-token chunk. Words: 0 lanes
// (B * H * Dv), 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1, 7 chunks, 8 scale bits,
// 9 predicated (0 = unconditional, 1 = run only when x1[bh * 256] < 0),
// 10 chunk_idx (checkpoint slot written at ti == t0).
// x0 = tok, x1 = gc_bt (dummy when word 9 == 0). y0 = the state, updated in
// place (initialised from s0 or zeros), y1 = out [B, T, H, Dv],
// y2 = checkpoints [B, H, chunks, Dk, Dv]. Lane i is (bh = i / Dv, column j = i % Dv).
// Every state value produced is reported, so the final state and the
// checkpoints (earlier states) are checked.
@compute @workgroup_size(256, 1, 1)
fn gdn_fwd_step(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let bh = i / dv;
    if (pw(9u) != 0u && x1[bh * 256u] >= 0.0) { return; }
    let j = i % dv;
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    let scale = pf(8u);
    for (var ti = pw(5u); ti < pw(6u); ti = ti + 1u) {
        let row = (b * time + ti) * heads + h;
        let tb = row * ts;
        if (ti == pw(5u)) {
            let c = pw(10u);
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

// The state entering each token of chunk c, from its checkpoint, for the
// backward. Words: 0 lanes, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1, 7 chunks,
// 8 chunk index, 9 ws tokens (min(T, 64)), 10 predicated, 11 bh_off.
// x0 = tok, x1 = checkpoints, x2 = gc_bt (dummy when word 10 == 0).
// y0 = ws [ws_heads, ws tokens, Dk, Dv].
@compute @workgroup_size(256, 1, 1)
fn gdn_bwd_states(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let local_bh = i / dv;
    let bh = pw(11u) + local_bh;
    if (pw(10u) != 0u && x2[bh * 256u] >= 0.0) { return; }
    let j = i % dv;
    let b = bh / heads;
    let h = bh % heads;
    let ts = 2u * dk + dv + 2u;
    for (var ik = 0u; ik < dk; ik = ik + 1u) {
        let c = x1[((bh * pw(7u) + pw(8u)) * dk + ik) * dv + j];
        report(c);
        y0[(local_bh * pw(9u) * dk + ik) * dv + j] = c;
    }
    let len = pw(6u) - pw(5u);
    for (var tt = 0u; tt + 1u < len; tt = tt + 1u) {
        let row = (b * time + pw(5u) + tt) * heads + h;
        let tb = row * ts;
        let a = exp(x0[tb + 2u * dk + dv]);
        let cur = (local_bh * pw(9u) + tt) * dk;
        let nxt = (local_bh * pw(9u) + tt + 1u) * dk;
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
var<workgroup> wskip: u32;

// The reverse recurrence over tokens [t0, t1) of one chunk, last token first.
// Words: 0 batch_bh (workgroups), 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 t1,
// 7 scale bits, 8 ws tokens (min(T, 64)), 9 predicated, 10 bh_off.
// x0 = tok, x1 = grad_output, x2 = ws (the states entering the chunk's tokens),
// x3 = gc_bt (dummy when word 9 == 0). y0 = ds [B*H, Dk, Dv], the running state
// gradient, carried across chunk dispatches (it is the ds0 output when the
// forward had an initial state); y1 = dtok (dq^ * scale, dk^, dv, dg, dbeta per row).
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
    let local_bh = flat_group(wg, nwg);
    if (local_bh >= pw(0u)) { return; }
    let bh = pw(10u) + local_bh;
    let lane = lid.x;
    if (pw(9u) != 0u) {
        if (lane == 0u) {
            wskip = select(0u, 1u, x3[bh * 256u] >= 0.0);
        }
        if (workgroupUniformLoad(&wskip) != 0u) { return; }
    }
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
        let w0 = (local_bh * pw(8u) + (ti - t0)) * dk * dv;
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

// ============================================================================
// 64-token chunked WY compute shaders (reusing wk, wq, wu, wd workgroup tiles;
// <= 7 data storage buffers per dispatch, 1 workgroup of 256 threads per bh).
// ============================================================================

fn wy_row_base(bh: u32, heads: u32, time: u32, t0: u32, ri: u32, ts: u32) -> u32 {
    let b = bh / heads;
    let h = bh % heads;
    return ((b * time + t0 + ri) * heads + h) * ts;
}

fn wy_out_row(bh: u32, heads: u32, time: u32, t0: u32, ri: u32) -> u32 {
    let b = bh / heads;
    let h = bh % heads;
    return (b * time + t0 + ri) * heads + h;
}

// Stage 1 (fwd & bwd): build chunk-local G, exp(G), exp(G_last - G), beta,
// M = lower_incl((Q K^T) * E), and W = (I + A)^-1 (unit lower triangular).
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 scale_bits.
// x0 = tok. y0 = gc_bt [bh, 256], y1 = aq [bh, 64, 64], y2 = wm [bh, 64, 64].
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let scale = pf(7u);
    let ts = 2u * dk + dv + 2u;
    let gb_off = bh * 256u;
    let mat_off = bh * 4096u;

    // Compute per-token decays d[i] = exp(gv), forward products es[i], backward
    // products ws[i], and beta[i] in lane 0 (len <= 64). If any gv > 0.0, flag
    // this head with -1.0 in gc_bt[bh * 256] and wm[bh * 4096] so WY stages skip
    // it and the predicated sequential fallback processes it.
    if (lane == 0u) {
        var has_pos = false;
        for (var i = 0u; i < len; i = i + 1u) {
            let tb = wy_row_base(bh, heads, time, t0, i, ts);
            if (x0[tb + 2u * dk + dv] > 0.0) {
                has_pos = true;
            }
        }
        wskip = select(0u, 1u, has_pos);
        if (!has_pos) {
            var es_acc = 1.0;
            for (var i = 0u; i < CK; i = i + 1u) {
                if (i < len) {
                    let tb = wy_row_base(bh, heads, time, t0, i, ts);
                    let gv = x0[tb + 2u * dk + dv];
                    let bv = x0[tb + 2u * dk + dv + 1u];
                    let d_i = exp(gv);
                    es_acc = es_acc * d_i;
                    wu[i] = d_i;
                    wu[64u + i] = es_acc;
                    wu[192u + i] = bv;
                } else {
                    wu[i] = 0.0;
                    wu[64u + i] = 0.0;
                    wu[192u + i] = 0.0;
                }
            }
            for (var i = 0u; i < CK; i = i + 1u) {
                wu[128u + i] = 0.0;
            }
            wu[128u + len - 1u] = 1.0;
            var ws_acc = 1.0;
            for (var s = 1u; s < len; s = s + 1u) {
                let i = len - 1u - s;
                ws_acc = ws_acc * wu[i + 1u];
                wu[128u + i] = ws_acc;
            }
        }
    }
    if (workgroupUniformLoad(&wskip) != 0u) {
        if (lane == 0u) {
            y0[gb_off] = -1.0;
            y2[mat_off] = -1.0;
        }
        return;
    }
    y0[gb_off + lane] = wu[lane];

    // 16x16 tiled Q K^T -> M in aq, and K K^T -> A^T in upper triangle of wm.
    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < CK; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < CK; mc = mc + 16u) {
            let c = mc + tx;
            var acc_qk = 0.0;
            var acc_kk = 0.0;
            for (var kk = 0u; kk < dk; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dk) {
                    let tb_r = wy_row_base(bh, heads, time, t0, r, ts);
                    wk[ty * 16u + tx] = x0[tb_r + kr] * scale;
                    wd[ty * 16u + tx] = x0[tb_r + dk + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                    wd[ty * 16u + tx] = 0.0;
                }
                if (c < len && kc < dk) {
                    let tb_c = wy_row_base(bh, heads, time, t0, c, ts);
                    wq[ty * 16u + tx] = x0[tb_c + dk + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    let kb = wq[p * 16u + tx];
                    acc_qk = acc_qk + wk[ty * 16u + p] * kb;
                    acc_kk = acc_kk + wd[ty * 16u + p] * kb;
                }
                workgroupBarrier();
            }
            if (r < len && c <= r) {
                var e = 1.0;
                if (c < r) {
                    for (var k = c + 1u; k <= r; k = k + 1u) {
                        e = e * wu[k];
                    }
                }
                y1[mat_off + r * CK + c] = acc_qk * e;
                if (c < r) {
                    // Store A[r, c] in upper triangle wm[c, r] so forward sub can write W[r, c] into lower triangle.
                    y2[mat_off + c * CK + r] = (wu[192u + r] * e) * acc_kk;
                }
            } else {
                y1[mat_off + r * CK + c] = 0.0;
            }
            if (r == c) {
                y2[mat_off + r * CK + c] = 1.0;
            } else if (c < r) {
                y2[mat_off + r * CK + c] = 0.0;
            }
        }
    }
    storageBarrier();
    workgroupBarrier();

    // Forward substitution for W = (I + A)^-1 in lower triangle of y2 (wm).
    for (var i = 1u; i < len; i = i + 1u) {
        if (lane < i) {
            let j = lane;
            var s = 0.0;
            for (var k = j; k < i; k = k + 1u) {
                // A[i, k] is at y2[k * CK + i]; W[k, j] is at y2[k * CK + j].
                s = s + y2[mat_off + k * CK + i] * y2[mat_off + k * CK + j];
            }
            y2[mat_off + i * CK + j] = -s;
        }
        storageBarrier();
        workgroupBarrier();
    }

    // Zero strict upper triangle and out-of-range rows/cols of wm.
    for (var idx = lane; idx < 4096u; idx = idx + 256u) {
        let r = idx / CK;
        let c = idx % CK;
        if (c > r || r >= len) {
            y2[mat_off + idx] = 0.0;
        }
    }
}

// Forward stage 2: save S -> ckpt[c], compute X = K S and R = beta (V - exp(G) X).
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 chunks, 8 c, 9 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = finb (S). y0 = rbuf [bh, ck_stride, dv], y1 = ckptb.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_fwd_r(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let chunks = pw(7u);
    let ch = pw(8u);
    let ck_stride = pw(9u);
    let ts = 2u * dk + dv + 2u;
    let s_off = bh * dk * dv;
    let ck_off = (bh * chunks + ch) * dk * dv;
    let r_off = bh * ck_stride * dv;

    wu[lane] = x1[bh * 256u + lane];
    for (var idx = lane; idx < dk * dv; idx = idx + 256u) {
        y1[ck_off + idx] = x2[s_off + idx];
    }
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < dk; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, r, ts);
                    wk[ty * 16u + tx] = x0[tb + dk + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < dk && c < dv) {
                    wq[ty * 16u + tx] = x2[s_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                let tb = wy_row_base(bh, heads, time, t0, r, ts);
                let v = x0[tb + 2u * dk + c];
                y0[r_off + r * dv + c] = wu[192u + r] * (v - wu[64u + r] * acc);
            }
        }
    }
}

// Forward & backward stage 3: D = W R ([len, len] * [len, dv]).
// Words: 0 bh_count, 1 len, 2 dv, 3 ck_stride.
// x0 = wm [bh, 64, 64], x1 = rbuf [bh, ck_stride, dv]. y0 = dbuf [bh, ck_stride, dv].
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_fwd_d(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    let mat_off = bh * 4096u;
    if (lane == 0u) {
        wskip = select(0u, 1u, x0[mat_off] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let len = pw(1u);
    let dv = pw(2u);
    let ck_stride = pw(3u);
    let buf_off = bh * ck_stride * dv;
    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    wk[ty * 16u + tx] = x0[mat_off + r * CK + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    wq[ty * 16u + tx] = x1[buf_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                y0[buf_off + r * dv + c] = acc;
            }
        }
    }
}

// Forward stage 4: O = exp(G) (Q S) + M D.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 scale_bits, 8 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = finb (S), x3 = aq (M), x4 = dbuf (D). y0 = outb.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_fwd_o(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let scale = pf(7u);
    let ck_stride = pw(8u);
    let ts = 2u * dk + dv + 2u;
    let s_off = bh * dk * dv;
    let mat_off = bh * 4096u;
    let d_off = bh * ck_stride * dv;
    wu[lane] = x1[bh * 256u + lane];
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc_y = 0.0;
            for (var kk = 0u; kk < dk; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, r, ts);
                    wk[ty * 16u + tx] = x0[tb + kr] * scale;
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < dk && c < dv) {
                    wq[ty * 16u + tx] = x2[s_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc_y = acc_y + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            var acc_m = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    wk[ty * 16u + tx] = x3[mat_off + r * CK + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    wq[ty * 16u + tx] = x4[d_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc_m = acc_m + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                let row = wy_out_row(bh, heads, time, t0, r);
                put0(row * dv + c, wu[64u + r] * acc_y + acc_m);
            }
        }
    }
}

// Forward stage 5: S = exp(G_last) S + K^T (exp(G_last - G) D).
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = dbuf (D). y0 = finb (S in place).
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_fwd_s(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let ck_stride = pw(7u);
    let ts = 2u * dk + dv + 2u;
    let s_off = bh * dk * dv;
    let d_off = bh * ck_stride * dv;
    wu[lane] = x1[bh * 256u + lane];
    workgroupBarrier();
    let e_last = wu[64u + len - 1u];

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < dk; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < dk && kr < len) {
                    let tb = wy_row_base(bh, heads, time, t0, kr, ts);
                    wk[ty * 16u + tx] = x0[tb + dk + r];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    wq[ty * 16u + tx] = x2[d_off + kc * dv + c] * wu[128u + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < dk && c < dv) {
                let at = s_off + r * dv + c;
                put0(at, y0[at] * e_last + acc);
            }
        }
    }
}

// Backward stage 2: X = K S0, Y = Q S0, R = beta (V - exp(G) X); reports S0 finite.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 chunks, 8 c, 9 scale_bits, 10 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = ckpt. y0 = xbuf, y1 = ybuf, y2 = rbuf.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_xyr(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let chunks = pw(7u);
    let ch = pw(8u);
    let scale = pf(9u);
    let ck_stride = pw(10u);
    let ts = 2u * dk + dv + 2u;
    let ck_off = (bh * chunks + ch) * dk * dv;
    let buf_off = bh * ck_stride * dv;
    wu[lane] = x1[bh * 256u + lane];
    for (var idx = lane; idx < dk * dv; idx = idx + 256u) {
        report(x2[ck_off + idx]);
    }
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc_x = 0.0;
            var acc_y = 0.0;
            for (var kk = 0u; kk < dk; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, r, ts);
                    wk[ty * 16u + tx] = x0[tb + dk + kr];
                    wd[ty * 16u + tx] = x0[tb + kr] * scale;
                } else {
                    wk[ty * 16u + tx] = 0.0;
                    wd[ty * 16u + tx] = 0.0;
                }
                if (kc < dk && c < dv) {
                    wq[ty * 16u + tx] = x2[ck_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    let sv = wq[p * 16u + tx];
                    acc_x = acc_x + wk[ty * 16u + p] * sv;
                    acc_y = acc_y + wd[ty * 16u + p] * sv;
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                let tb = wy_row_base(bh, heads, time, t0, r, ts);
                let v = x0[tb + 2u * dk + c];
                let out_i = buf_off + r * dv + c;
                y0[out_i] = acc_x;
                y1[out_i] = acc_y;
                y2[out_i] = wu[192u + r] * (v - wu[64u + r] * acc_x);
            }
        }
    }
}

// Backward stage 4: kds = K dS, dD = M^T dO + exp(G_last - G) kds; reports dO finite.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = dob, x3 = aq (M), x4 = ds. y0 = rbuf (dD), y1 = kds.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_dd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let ck_stride = pw(7u);
    let ts = 2u * dk + dv + 2u;
    let s_off = bh * dk * dv;
    let mat_off = bh * 4096u;
    let buf_off = bh * ck_stride * dv;
    wu[lane] = x1[bh * 256u + lane];
    for (var idx = lane; idx < len * dv; idx = idx + 256u) {
        let r = idx / dv;
        let c = idx % dv;
        let row = wy_out_row(bh, heads, time, t0, r);
        report(x2[row * dv + c]);
    }
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc_k = 0.0;
            for (var kk = 0u; kk < dk; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, r, ts);
                    wk[ty * 16u + tx] = x0[tb + dk + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < dk && c < dv) {
                    wq[ty * 16u + tx] = x4[s_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc_k = acc_k + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            var acc_m = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    // M^T[r, kr] = M[kr, r]
                    wk[ty * 16u + tx] = x3[mat_off + kr * CK + r];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    let row = wy_out_row(bh, heads, time, t0, kc);
                    wq[ty * 16u + tx] = x2[row * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc_m = acc_m + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                let out_i = buf_off + r * dv + c;
                y1[out_i] = acc_k;
                y0[out_i] = acc_m + wu[128u + r] * acc_k;
            }
        }
    }
}

// Backward stage 5: dR = W^T dD.
// Words: 0 bh_count, 1 len, 2 dv, 3 ck_stride.
// x0 = wm [bh, 64, 64], x1 = rbuf (dD). y0 = drbuf (dR).
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_dr(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    let mat_off = bh * 4096u;
    if (lane == 0u) {
        wskip = select(0u, 1u, x0[mat_off] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let len = pw(1u);
    let dv = pw(2u);
    let ck_stride = pw(3u);
    let buf_off = bh * ck_stride * dv;
    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    wk[ty * 16u + tx] = x0[mat_off + kr * CK + r];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    wq[ty * 16u + tx] = x1[buf_off + kc * dv + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dv) {
                y0[buf_off + r * dv + c] = acc;
            }
        }
    }
}

// Backward stage 6a: P = dO D^T -> dscore = E * P (lower-incl), gbuf[t, i] = M[t, i] * P[t, i] (strict lower).
// Words: 0 bh_count, 1 dv, 2 heads, 3 T, 4 t0, 5 len, 6 ck_stride.
// x0 = dob, x1 = dbuf (D), x2 = gc_bt, x3 = aq (M). y0 = dscore, y1 = gbuf.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_p_o(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x2[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dv = pw(1u);
    let heads = pw(2u);
    let time = pw(3u);
    let t0 = pw(4u);
    let len = pw(5u);
    let ck_stride = pw(6u);
    let mat_off = bh * 4096u;
    let buf_off = bh * ck_stride * dv;
    wu[lane] = x2[bh * 256u + lane];
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < CK; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < CK; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < dv; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dv) {
                    let row = wy_out_row(bh, heads, time, t0, r);
                    wk[ty * 16u + tx] = x0[row * dv + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (c < len && kc < dv) {
                    wq[ty * 16u + tx] = x1[buf_off + c * dv + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c <= r) {
                var e = 1.0;
                if (c < r) {
                    for (var k = c + 1u; k <= r; k = k + 1u) {
                        e = e * wu[k];
                    }
                }
                y0[mat_off + r * CK + c] = e * acc;
                if (c < r) {
                    y1[mat_off + r * CK + c] = x3[mat_off + r * CK + c] * acc;
                } else {
                    y1[mat_off + r * CK + c] = 0.0;
                }
            } else {
                y0[mat_off + r * CK + c] = 0.0;
                if (r >= len || c >= len) {
                    y1[mat_off + r * CK + c] = 0.0;
                }
            }
        }
    }
}

// Backward stage 6b: dP = dR D^T -> das_sym[r, c] = das_sym[c, r] = (-dP * beta[r]) * E (c < r),
// and gbuf[c, r] = -dP * E (strict upper triangle of gbuf).
// Words: 0 bh_count, 1 dv, 2 len, 3 ck_stride.
// x0 = drbuf (dR), x1 = dbuf (D), x2 = gc_bt. y0 = das_sym, y1 = gbuf.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_p_r(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x2[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dv = pw(1u);
    let len = pw(2u);
    let ck_stride = pw(3u);
    let mat_off = bh * 4096u;
    let buf_off = bh * ck_stride * dv;
    wu[lane] = x2[bh * 256u + lane];
    for (var idx = lane; idx < 4096u; idx = idx + 256u) {
        y0[mat_off + idx] = 0.0;
    }
    storageBarrier();
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < len; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < dv; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dv) {
                    wk[ty * 16u + tx] = x0[buf_off + r * dv + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (c < len && kc < dv) {
                    wq[ty * 16u + tx] = x1[buf_off + c * dv + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < r) {
                var e = 1.0;
                for (var k = c + 1u; k <= r; k = k + 1u) {
                    e = e * wu[k];
                }
                let dae = (-acc) * e;
                let das_v = dae * wu[192u + r];
                y0[mat_off + r * CK + c] = das_v;
                y0[mat_off + c * CK + r] = das_v;
                y1[mat_off + c * CK + r] = dae;
            }
        }
    }
}

// Backward stage 7a: per-row dbr = <dR, V - exp(G) X>, xr = -(exp(G) beta) <X, dR>, and dv = beta dR.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = xbuf, x3 = drbuf. y0 = gterms [bh, 256], y1 = dtok.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_gterms_a(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let ck_stride = pw(7u);
    let ts = 2u * dk + dv + 2u;
    let buf_off = bh * ck_stride * dv;
    let gt_off = bh * 256u;
    wu[lane] = x1[bh * 256u + lane];
    workgroupBarrier();

    // Write dv = beta * dR
    for (var idx = lane; idx < len * dv; idx = idx + 256u) {
        let r = idx / dv;
        let c = idx % dv;
        let tb = wy_row_base(bh, heads, time, t0, r, ts);
        put1(tb + 2u * dk + c, wu[192u + r] * x3[buf_off + idx]);
    }
    // One lane per row r < len reduces over dv (dv <= 256).
    if (lane < len) {
        let r = lane;
        let e = wu[64u + r];
        let b = wu[192u + r];
        let tb = wy_row_base(bh, heads, time, t0, r, ts);
        var dbr = 0.0;
        var xr = 0.0;
        for (var j = 0u; j < dv; j = j + 1u) {
            let xv = x2[buf_off + r * dv + j];
            let drv = x3[buf_off + r * dv + j];
            let z = x0[tb + 2u * dk + j] - e * xv;
            dbr = dbr + drv * z;
            xr = xr + xv * drv;
        }
        y0[gt_off + r] = -(e * b) * xr;
        y0[gt_off + 64u + r] = dbr;
    } else if (lane < CK) {
        y0[gt_off + lane] = 0.0;
        y0[gt_off + 64u + lane] = 0.0;
    }
}

// Backward stage 7b: add exp(G) <Y, dO> to gterms[0..64], write xs = exp(G_last - G) <kds, D> to gterms[128..192].
// Words: 0 bh_count, 1 dv, 2 heads, 3 T, 4 t0, 5 len, 6 ck_stride.
// x0 = dob, x1 = ybuf, x2 = kds, x3 = dbuf, x4 = gc_bt. y0 = gterms [bh, 256].
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_gterms_b(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x4[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dv = pw(1u);
    let heads = pw(2u);
    let time = pw(3u);
    let t0 = pw(4u);
    let len = pw(5u);
    let ck_stride = pw(6u);
    let buf_off = bh * ck_stride * dv;
    let gt_off = bh * 256u;
    wu[lane] = x4[bh * 256u + lane];
    workgroupBarrier();

    if (lane < len) {
        let r = lane;
        let row = wy_out_row(bh, heads, time, t0, r);
        var ydot = 0.0;
        var xacc = 0.0;
        for (var j = 0u; j < dv; j = j + 1u) {
            ydot = ydot + x1[buf_off + r * dv + j] * x0[row * dv + j];
            xacc = xacc + x2[buf_off + r * dv + j] * x3[buf_off + r * dv + j];
        }
        y0[gt_off + r] = y0[gt_off + r] + wu[64u + r] * ydot;
        y0[gt_off + 128u + r] = wu[128u + r] * xacc;
    } else if (lane < CK) {
        y0[gt_off + 128u + lane] = 0.0;
    }
}

// Backward stage 8a: dqh = (dscore K + exp(G) (dO S0^T)) * scale -> dtok[0..dk].
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 chunks, 8 c, 9 scale_bits.
// x0 = tok, x1 = gc_bt, x2 = dscore, x3 = dob, x4 = ckpt. y0 = dtok.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let chunks = pw(7u);
    let ch = pw(8u);
    let scale = pf(9u);
    let ts = 2u * dk + dv + 2u;
    let mat_off = bh * 4096u;
    let ck_off = (bh * chunks + ch) * dk * dv;
    wu[lane] = x1[bh * 256u + lane];
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dk; mc = mc + 16u) {
            let c = mc + tx;
            var acc1 = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    wk[ty * 16u + tx] = x2[mat_off + r * CK + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, kc, ts);
                    wq[ty * 16u + tx] = x0[tb + dk + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc1 = acc1 + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            var acc2 = 0.0;
            for (var kk = 0u; kk < dv; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dv) {
                    let row = wy_out_row(bh, heads, time, t0, r);
                    wk[ty * 16u + tx] = x3[row * dv + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                }
                if (c < dk && kc < dv) {
                    wq[ty * 16u + tx] = x4[ck_off + c * dv + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc2 = acc2 + wk[ty * 16u + p] * wq[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dk) {
                let tb = wy_row_base(bh, heads, time, t0, r, ts);
                put0(tb + c, (acc1 + wu[64u + r] * acc2) * scale);
            }
        }
    }
}

// Backward stage 8b: dkh part 1 = dscore^T Q + das_sym K -> dtok[dk..2*dk].
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 scale_bits.
// x0 = tok, x1 = dscore, x2 = das_sym, x3 = gc_bt. y0 = dtok.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_dk1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x3[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let scale = pf(7u);
    let ts = 2u * dk + dv + 2u;
    let mat_off = bh * 4096u;
    let ty = lane / 16u;
    let tx = lane % 16u;

    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dk; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < len) {
                    wk[ty * 16u + tx] = x1[mat_off + kr * CK + r];
                    wd[ty * 16u + tx] = x2[mat_off + r * CK + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                    wd[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dk) {
                    let tb = wy_row_base(bh, heads, time, t0, kc, ts);
                    wq[ty * 16u + tx] = x0[tb + c] * scale;
                    wu[ty * 16u + tx] = x0[tb + dk + c];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                    wu[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx] + wd[ty * 16u + p] * wu[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dk) {
                let tb = wy_row_base(bh, heads, time, t0, r, ts);
                y0[tb + dk + c] = acc;
            }
        }
    }
}

// Backward stage 8c: dkh += exp(G_last - G) (D dS^T) - exp(G) beta (dR S0^T),
// and sdot = <S0, dS> -> gterms[bh, 192].
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 chunks, 8 c, 9 ck_stride.
// x0 = gc_bt, x1 = dbuf (D), x2 = drbuf (dR), x3 = ckpt (S0), x4 = ds. y0 = dtok, y1 = gterms.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_dk2(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x0[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let chunks = pw(7u);
    let ch = pw(8u);
    let ck_stride = pw(9u);
    let ts = 2u * dk + dv + 2u;
    let ck_off = (bh * chunks + ch) * dk * dv;
    let s_off = bh * dk * dv;
    let buf_off = bh * ck_stride * dv;

    var sdot_part = 0.0;
    for (var idx = lane; idx < dk * dv; idx = idx + 256u) {
        sdot_part = sdot_part + x3[ck_off + idx] * x4[s_off + idx];
    }
    let sdot = tree_sum(lane, sdot_part);
    if (lane == 0u) {
        y1[bh * 256u + 192u] = sdot;
    }
    wu[lane] = x0[bh * 256u + lane];
    workgroupBarrier();

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < len; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dk; mc = mc + 16u) {
            let c = mc + tx;
            var acc_d = 0.0;
            var acc_r = 0.0;
            for (var kk = 0u; kk < dv; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < len && kr < dv) {
                    wk[ty * 16u + tx] = x1[buf_off + r * dv + kr];
                    wd[ty * 16u + tx] = x2[buf_off + r * dv + kr];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                    wd[ty * 16u + tx] = 0.0;
                }
                if (c < dk && kc < dv) {
                    wq[ty * 16u + tx] = x4[s_off + c * dv + kc];
                    wdd[ty * 16u + tx] = x3[ck_off + c * dv + kc];
                } else {
                    wq[ty * 16u + tx] = 0.0;
                    wdd[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc_d = acc_d + wk[ty * 16u + p] * wq[p * 16u + tx];
                    acc_r = acc_r + wd[ty * 16u + p] * wdd[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < len && c < dk) {
                let tb = wy_row_base(bh, heads, time, t0, r, ts);
                let prev = y0[tb + dk + c];
                let eb = wu[64u + r] * wu[192u + r];
                put0(tb + dk + c, prev + wu[128u + r] * acc_d - eb * acc_r);
            }
        }
    }
}

// Backward stage 9: reduce gbuf (M*P lower, dae upper) * KK + gterms -> dg, dbeta in dtok.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len.
// x0 = tok, x1 = gc_bt, x2 = gbuf, x3 = gterms. y0 = dtok.
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_gates(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let ts = 2u * dk + dv + 2u;
    let mat_off = bh * 4096u;
    let gt_off = bh * 256u;
    wu[lane] = x1[bh * 256u + lane];
    wd[lane] = x3[gt_off + lane];
    workgroupBarrier();

    // One lane per row i < len computes row sum rs, col sum cs of gtot, and row sum db of dbs.
    if (lane < len) {
        let i = lane;
        let tb_i = wy_row_base(bh, heads, time, t0, i, ts);
        let bi = wu[192u + i];
        var rs = 0.0;
        var db = 0.0;
        for (var j = 0u; j < i; j = j + 1u) {
            let tb_j = wy_row_base(bh, heads, time, t0, j, ts);
            var kk = 0.0;
            for (var d = 0u; d < dk; d = d + 1u) {
                kk = kk + x0[tb_i + dk + d] * x0[tb_j + dk + d];
            }
            let gm = x2[mat_off + i * CK + j];
            let dae = x2[mat_off + j * CK + i];
            rs = rs + gm + (dae * bi) * kk;
            db = db + dae * kk;
        }
        var cs = 0.0;
        for (var r = i + 1u; r < len; r = r + 1u) {
            let tb_r = wy_row_base(bh, heads, time, t0, r, ts);
            var kk = 0.0;
            for (var d = 0u; d < dk; d = d + 1u) {
                kk = kk + x0[tb_r + dk + d] * x0[tb_i + dk + d];
            }
            let gm = x2[mat_off + r * CK + i];
            let dae = x2[mat_off + i * CK + r];
            cs = cs + gm + (dae * wu[192u + r]) * kk;
        }
        var dg_i = (rs - cs) + wd[i];
        if (i + 1u == len) {
            dg_i = dg_i + wu[64u + len - 1u] * wd[192u];
        }
        wdq[i] = dg_i;
        wdk[i] = db + wd[64u + i];
    }
    workgroupBarrier();

    if (lane < len) {
        let i = lane;
        var cum = 0.0;
        for (var u = len; u > i; u = u - 1u) {
            cum = cum + wdq[u - 1u];
        }
        var pre = 0.0;
        for (var j = 0u; j < i; j = j + 1u) {
            pre = pre + wd[128u + j];
        }
        let tb = wy_row_base(bh, heads, time, t0, i, ts);
        put0(tb + 2u * dk + dv, cum + pre);
        put0(tb + 2u * dk + dv + 1u, wdk[i]);
    }
}

// Backward stage 10: dS = exp(G_last) dS + Q^T (exp(G) dO) - K^T (exp(G) beta dR).
// Does NOT call report on dS: ds0 finiteness is checked by the host only when s0 was given.
// Words: 0 bh_count, 1 dk, 2 dv, 3 heads, 4 T, 5 t0, 6 len, 7 scale_bits, 8 ck_stride.
// x0 = tok, x1 = gc_bt, x2 = dob, x3 = drbuf. y0 = ds (in place).
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_bwd_ds(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bh = flat_group(wg, nwg);
    if (bh >= pw(0u)) { return; }
    let lane = lid.x;
    if (lane == 0u) {
        wskip = select(0u, 1u, x1[bh * 256u] < 0.0);
    }
    if (workgroupUniformLoad(&wskip) != 0u) { return; }
    let dk = pw(1u);
    let dv = pw(2u);
    let heads = pw(3u);
    let time = pw(4u);
    let t0 = pw(5u);
    let len = pw(6u);
    let scale = pf(7u);
    let ck_stride = pw(8u);
    let ts = 2u * dk + dv + 2u;
    let s_off = bh * dk * dv;
    let buf_off = bh * ck_stride * dv;
    wu[lane] = x1[bh * 256u + lane];
    workgroupBarrier();
    let e_last = wu[64u + len - 1u];

    let ty = lane / 16u;
    let tx = lane % 16u;
    for (var mr = 0u; mr < dk; mr = mr + 16u) {
        let r = mr + ty;
        for (var mc = 0u; mc < dv; mc = mc + 16u) {
            let c = mc + tx;
            var acc = 0.0;
            for (var kk = 0u; kk < len; kk = kk + 16u) {
                let kr = kk + tx;
                let kc = kk + ty;
                if (r < dk && kr < len) {
                    let tb = wy_row_base(bh, heads, time, t0, kr, ts);
                    wk[ty * 16u + tx] = x0[tb + r] * scale;
                    wd[ty * 16u + tx] = x0[tb + dk + r];
                } else {
                    wk[ty * 16u + tx] = 0.0;
                    wd[ty * 16u + tx] = 0.0;
                }
                if (kc < len && c < dv) {
                    let row = wy_out_row(bh, heads, time, t0, kc);
                    let e = wu[64u + kc];
                    wq[ty * 16u + tx] = x2[row * dv + c] * e;
                    wdd[ty * 16u + tx] = x3[buf_off + kc * dv + c] * (-(e * wu[192u + kc]));
                } else {
                    wq[ty * 16u + tx] = 0.0;
                    wdd[ty * 16u + tx] = 0.0;
                }
                workgroupBarrier();
                for (var p = 0u; p < 16u; p = p + 1u) {
                    acc = acc + wk[ty * 16u + p] * wq[p * 16u + tx] + wd[ty * 16u + p] * wdd[p * 16u + tx];
                }
                workgroupBarrier();
            }
            if (r < dk && c < dv) {
                let at = s_off + r * dv + c;
                y0[at] = y0[at] * e_last + acc;
            }
        }
    }
}
