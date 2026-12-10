// Minimal Gated DeltaNet (GDN) WY primitives backing `ojas_core::chunked_gdn_forward_wy`
// and `ojas_core::chunked_gdn_backward_wy`:
//   1. `gdn_wy_prep`, `gdn_wy_solve_w`, `gdn_wy_mask_m` — chunk-local cumulative
//      log-decay, decay masking, and lower-triangular `(I + A)^{-1}` solve.
//   2. `gdn_state_fwd`, `gdn_state_bwd` — inter-chunk state recurrence
//      (`S_0 -> S_C` forward and `dS_C -> dS_0` backward).
//   3. `gdn_init_state` — initialize a state or buffer from a source or zeros.
//
// Every entry point uses at most 7 data storage bindings (+ fault = 8, the
// WebGPU default limit) and at most 512 bytes of workgroup memory.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> x3: array<f32>;
@group(0) @binding(7) var<storage, read_write> y0: array<f32>;
@group(0) @binding(8) var<storage, read_write> y1: array<f32>;
@group(0) @binding(9) var<storage, read_write> y2: array<f32>;

const CK: u32 = 64u;

var<workgroup> sh_gc: array<f32, 64>;
var<workgroup> sh_row: array<f32, 64>;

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

// Words: 0 elements, 1 has source (1: copy x0, 0: zeros). y0 = dst.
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

// Stage 1 of gdn_wy_tril_solve: per-chunk cumulative log-decay G_t, gamma = exp(G_t),
// and e_last = exp(G_{63} - G_t). One 64-lane workgroup per chunk.
// Words: 0 total_chunks. x0 = g, y0 = g_cum, y1 = gamma, y2 = e_last.
@compute @workgroup_size(64, 1, 1)
fn gdn_wy_prep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ch = flat_group(wg, nwg);
    if (ch >= pw(0u)) { return; }
    let base = ch * CK;
    let gv = x0[base + lid.x];
    report(gv);
    sh_row[lid.x] = gv;
    workgroupBarrier();
    if (lid.x == 0u) {
        var acc = 0.0;
        for (var i = 0u; i < CK; i = i + 1u) {
            acc = acc + sh_row[i];
            sh_gc[i] = acc;
        }
    }
    workgroupBarrier();
    let gc = sh_gc[lid.x];
    let g_last = sh_gc[CK - 1u];
    put0(base + lid.x, gc);
    put1(base + lid.x, exp(gc));
    put2(base + lid.x, exp(g_last - gc));
}

// Stage 2 of gdn_wy_tril_solve: lower-triangular forward substitution W = (I + A)^{-1}.
// One 64-lane workgroup per chunk. Lane j owns column j of W.
// Words: 0 total_chunks, 1 save_e (0 or 1).
// x0 = kk, x1 = g_cum, x2 = beta; y0 = w, y1 = e_strict_kk (only written when save_e != 0).
@compute @workgroup_size(64, 1, 1)
fn gdn_wy_solve_w(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ch = flat_group(wg, nwg);
    if (ch >= pw(0u)) { return; }
    let save_e = pw(1u) != 0u;
    let cbase = ch * CK;
    let mbase = ch * (CK * CK);
    let j = lid.x;

    sh_gc[j] = x1[cbase + j];
    let b_j = x2[cbase + j];
    report(b_j);
    workgroupBarrier();

    // Initialize diagonal to 1.0 and strict upper triangle to 0.0.
    for (var i = 0u; i <= j; i = i + 1u) {
        let idx = mbase + i * CK + j;
        if (i == j) {
            y0[idx] = 1.0;
        } else {
            y0[idx] = 0.0;
        }
        if (save_e) {
            y1[idx] = 0.0;
        }
    }
    workgroupBarrier();

    // Forward substitution for rows i = 1..64.
    for (var i = 1u; i < CK; i = i + 1u) {
        if (j < i) {
            let e = exp(sh_gc[i] - sh_gc[j]);
            let kk_ij = x0[mbase + i * CK + j];
            report(kk_ij);
            let ekk = e * kk_ij;
            let a_ij = x2[cbase + i] * ekk;
            report(a_ij);
            sh_row[j] = a_ij;
            if (save_e) {
                put1(mbase + i * CK + j, ekk);
            }
        }
        workgroupBarrier();

        if (j < i) {
            var sum = sh_row[j];
            for (var p = j + 1u; p < i; p = p + 1u) {
                sum = sum + sh_row[p] * y0[mbase + p * CK + j];
            }
            put0(mbase + i * CK + j, -sum);
        }
        workgroupBarrier();
    }
}

// Stage 3 of gdn_wy_tril_solve: causal decay mask M = tril(E * QK^T), and optional e_tril.
// Words: 0 total_elems (total_chunks * 4096), 1 save_e (0 or 1).
// x0 = qk, x1 = g_cum; y0 = m, y1 = e_tril (only written when save_e != 0).
@compute @workgroup_size(256, 1, 1)
fn gdn_wy_mask_m(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    if (idx >= pw(0u)) { return; }
    let save_e = pw(1u) != 0u;
    let cc = CK * CK;
    let ch = idx / cc;
    let rem = idx % cc;
    let i = rem / CK;
    let j = rem % CK;
    if (j <= i) {
        let cbase = ch * CK;
        let e = exp(x1[cbase + i] - x1[cbase + j]);
        let qk_ij = x0[idx];
        report(qk_ij);
        put0(idx, e * qk_ij);
        if (save_e) {
            put1(idx, e);
        }
    } else {
        y0[idx] = 0.0;
        if (save_e) {
            y1[idx] = 0.0;
        }
    }
}

// Inter-chunk state recurrence forward: S_0 -> S_C.
// One lane per (bh, j) column of state S [Dk, Dv].
// Words: 0 lanes (B * H * Dv), 1 chunks, 2 dk, 3 dv.
// x0 = k_e_last [B*H*NC, C, Dk], x1 = u [B*H*NC, C, Dv],
// x2 = w_k [B*H*NC, C, Dk], x3 = gamma_last [B*H, NC].
// y0 = checkpoints [B*H, NC, Dk, Dv], y1 = final_state [B*H, Dk, Dv] (initialized from s0 or 0),
// y2 = d_buf [B*H*NC, C, Dv].
@compute @workgroup_size(256, 1, 1)
fn gdn_state_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lane_index(wg, nwg, lid);
    if (lane >= pw(0u)) { return; }
    let chunks = pw(1u);
    let dk = pw(2u);
    let dv = pw(3u);
    let bh = lane / dv;
    let j = lane % dv;
    let per = dk * dv;
    let s_base = bh * per + j;

    for (var c = 0u; c < chunks; c = c + 1u) {
        let ch = bh * chunks + c;
        let ck_base = ch * per + j;
        for (var r = 0u; r < dk; r = r + 1u) {
            y0[ck_base + r * dv] = y1[s_base + r * dv];
        }

        let wk_base = ch * CK * dk;
        let u_base = ch * CK * dv + j;
        for (var t = 0u; t < CK; t = t + 1u) {
            var dot = 0.0;
            let wk_row = wk_base + t * dk;
            for (var r = 0u; r < dk; r = r + 1u) {
                dot = dot + x2[wk_row + r] * y1[s_base + r * dv];
            }
            let d_val = x1[u_base + t * dv] - dot;
            put2(u_base + t * dv, d_val);
        }

        let gl = x3[bh * chunks + c];
        report(gl);
        let ke_base = ch * CK * dk;
        for (var r = 0u; r < dk; r = r + 1u) {
            var acc = gl * y1[s_base + r * dv];
            for (var t = 0u; t < CK; t = t + 1u) {
                acc = acc + x0[ke_base + t * dk + r] * y2[u_base + t * dv];
            }
            put1(s_base + r * dv, acc);
        }
    }
}

// Inter-chunk state recurrence backward: dS_C -> dS_0.
// One lane per (bh, j) column of dS [Dk, Dv].
// Words: 0 lanes (B * H * Dv), 1 chunks, 2 dk, 3 dv, 4 need_ds0 (0 or 1).
// x0 = bgk [B*H*NC, C, Dk], x1 = q_do [B*H, NC, Dk, Dv],
// x2 = w_ke [B*H*NC, C, Dk], x3 = gamma_last [B*H, NC].
// y0 = ds_chunks [B*H, NC, Dk, Dv], y1 = ds_work [B*H, Dk, Dv] (initialized from dfin or 0),
// y2 = dr [B*H*NC, C, Dv] (initialized from dr_intra).
@compute @workgroup_size(256, 1, 1)
fn gdn_state_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lane_index(wg, nwg, lid);
    if (lane >= pw(0u)) { return; }
    let chunks = pw(1u);
    let dk = pw(2u);
    let dv = pw(3u);
    let need_ds0 = pw(4u) != 0u;
    let bh = lane / dv;
    let j = lane % dv;
    let per = dk * dv;
    let s_base = bh * per + j;

    for (var rev = 0u; rev < chunks; rev = rev + 1u) {
        let c = chunks - 1u - rev;
        let ch = bh * chunks + c;
        let dsc_base = ch * per + j;
        for (var r = 0u; r < dk; r = r + 1u) {
            y0[dsc_base + r * dv] = y1[s_base + r * dv];
        }

        let wke_base = ch * CK * dk;
        let dr_base = ch * CK * dv + j;
        for (var t = 0u; t < CK; t = t + 1u) {
            var dot = 0.0;
            let wke_row = wke_base + t * dk;
            for (var r = 0u; r < dk; r = r + 1u) {
                dot = dot + x2[wke_row + r] * y1[s_base + r * dv];
            }
            let dr_val = y2[dr_base + t * dv] + dot;
            put2(dr_base + t * dv, dr_val);
        }

        if (c > 0u || need_ds0) {
            let gl = x3[bh * chunks + c];
            report(gl);
            let bgk_base = ch * CK * dk;
            for (var r = 0u; r < dk; r = r + 1u) {
                var bgk_dr = 0.0;
                for (var t = 0u; t < CK; t = t + 1u) {
                    bgk_dr = bgk_dr + x0[bgk_base + t * dk + r] * y2[dr_base + t * dv];
                }
                let next_ds = gl * y1[s_base + r * dv] + x1[dsc_base + r * dv] - bgk_dr;
                put1(s_base + r * dv, next_ds);
            }
        }
    }
}
