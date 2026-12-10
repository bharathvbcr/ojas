// General scaled dot-product attention in plain WGSL: bidirectional or
// causal, sliding window or symmetric radius, cross-attention (Tq != Tk),
// GQA, optional broadcast score bias [Bb, Hb, Tqb, Tk], and optional
// per-batch key_lens [B].
//
// Every entry point stays within the WebGPU minimum of 8 storage bindings
// (binding 1 `fault` + at most 7 data bindings). `gen_attn_bwd_dr` packs
// the clamped per-batch key lengths as exact f32 values at the tail of
// `stats` (`2 * bht + b`) so the backward passes read lse, Dr, and key_lens
// from one buffer without exceeding 8 storage bindings.
//
// Words:
//   0: tq (query length)
//   1: scale bits (f32)
//   2: bht (B * H * Tq)
//   3: d (real head_dim)
//   4: rep (H / Hkv)
//   5: window (causal) or radius (non-causal when flags & 8 != 0)
//   6: tk (key/value length)
//   7: heads (H)
//   8: flags (bit 0: causal, bit 1: has_bias, bit 2: has_klens, bit 3: has_radius)
//   9: bb (bias batch extent, 1 or B)
//  10: hb (bias heads extent, 1 or H)
//  11: tqb (bias query extent, 1 or Tq)
//  12: batch (B)
//  13: kv_heads (Hkv)

const DP4: u32 = {{DP4}}u;
const SP: u32 = {{SP}}u;
const PARTS: u32 = 4u;
const CV: u32 = {{CV}}u;
const FQ: u32 = {{FQ}}u;
const FK: u32 = {{FK}}u;
const FKP: u32 = {{FKP}}u;
const FKPT: u32 = {{FKPT}}u;
const FWG: u32 = {{FWG}}u;
const BB: u32 = {{BB}}u;
const BBP: u32 = {{BBP}}u;
const BKPT: u32 = {{BKPT}}u;
const BWG: u32 = {{BWG}}u;
const NEG: f32 = -3.0e38;

@group(0) @binding(2) var<storage, read> aq: array<f32>;
@group(0) @binding(3) var<storage, read> ak: array<f32>;
@group(0) @binding(4) var<storage, read> av: array<f32>;
@group(0) @binding(5) var<storage, read> abias: array<f32>;
@group(0) @binding(6) var<storage, read> aklens: array<u32>;
@group(0) @binding(7) var<storage, read_write> out0: array<f32>;
@group(0) @binding(8) var<storage, read_write> out1: array<f32>;
@group(0) @binding(9) var<storage, read> ado: array<f32>;
@group(0) @binding(10) var<storage, read> astats: array<f32>;

// Forward tiles: Q block, K then V block, P, and two per-row reductions.
var<workgroup> f_q: array<vec4<f32>, {{FQ_SP}}>;
var<workgroup> f_kv: array<vec4<f32>, {{FK_SP}}>;
var<workgroup> f_p: array<f32, {{FQ_FKP}}>;
var<workgroup> f_red: array<f32, {{FQ_PARTS}}>;
var<workgroup> f_red2: array<f32, {{FQ_PARTS}}>;

// Backward tiles: three row blocks, P^T and dS tiles, and row statistics.
var<workgroup> b_a: array<vec4<f32>, {{BB_SP}}>;
var<workgroup> b_b: array<vec4<f32>, {{BB_SP}}>;
var<workgroup> b_c: array<vec4<f32>, {{BB_SP}}>;
var<workgroup> b_p: array<f32, {{BB_BBP}}>;
var<workgroup> b_s: array<f32, {{BB_BBP}}>;
var<workgroup> b_st: array<f32, {{BB2}}>;

// Contiguous half-open range [lo, hi) of keys visible to query `i` in a
// batch row whose clamped key length is `len`. Matches ojas-cpu's Geom::keys.
fn gen_key_range(len: u32, i: u32) -> vec2<u32> {
    let tq = pw(0u);
    let tk = pw(6u);
    let flags = pw(8u);
    let clen = min(len, tk);
    if (tq == tk && i >= clen) {
        return vec2<u32>(0u, 0u);
    }
    var lo = 0u;
    var hi = clen;
    if ((flags & 1u) != 0u) {
        if (i + tk < tq) {
            return vec2<u32>(0u, 0u);
        }
        let seen = (i + tk - tq) + 1u;
        let w = pw(5u);
        if (w != 0u && seen > w) {
            lo = seen - w;
        }
        hi = min(seen, clen);
    } else if ((flags & 8u) != 0u) {
        let r = pw(5u);
        if (i > r) {
            lo = i - r;
        }
        if (r < clen && i < clen - r) {
            hi = min(i + r + 1u, clen);
        } else {
            hi = clen;
        }
    }
    if (lo < hi) {
        return vec2<u32>(lo, hi);
    }
    return vec2<u32>(0u, 0u);
}

fn bias_val(b: u32, h: u32, i: u32, j: u32) -> f32 {
    if ((pw(8u) & 2u) == 0u) {
        return 0.0;
    }
    let bb = pw(9u);
    let hb = pw(10u);
    let tqb = pw(11u);
    let tk = pw(6u);
    let bi = select(b, 0u, bb == 1u);
    let hi = select(h, 0u, hb == 1u);
    let qi = select(i, 0u, tqb == 1u);
    return abias[((bi * hb + hi) * tqb + qi) * tk + j];
}

fn kv_base(bh: u32) -> u32 {
    return (bh / pw(4u)) * pw(6u) * pw(3u);
}

fn ld4_q(base: u32, row: u32, c: u32) -> vec4<f32> {
    if (row >= pw(0u)) {
        return vec4<f32>(0.0);
    }
    let d = pw(3u);
    let i = base + row * d + c;
    if (c + 3u < d) {
        return vec4<f32>(aq[i], aq[i + 1u], aq[i + 2u], aq[i + 3u]);
    }
    var v = vec4<f32>(0.0);
    if (c < d) { v.x = aq[i]; }
    if (c + 1u < d) { v.y = aq[i + 1u]; }
    if (c + 2u < d) { v.z = aq[i + 2u]; }
    return v;
}

fn ld4_k(base: u32, row: u32, c: u32) -> vec4<f32> {
    if (row >= pw(6u)) {
        return vec4<f32>(0.0);
    }
    let d = pw(3u);
    let i = base + row * d + c;
    if (c + 3u < d) {
        return vec4<f32>(ak[i], ak[i + 1u], ak[i + 2u], ak[i + 3u]);
    }
    var v = vec4<f32>(0.0);
    if (c < d) { v.x = ak[i]; }
    if (c + 1u < d) { v.y = ak[i + 1u]; }
    if (c + 2u < d) { v.z = ak[i + 2u]; }
    return v;
}

fn ld4_v(base: u32, row: u32, c: u32) -> vec4<f32> {
    if (row >= pw(6u)) {
        return vec4<f32>(0.0);
    }
    let d = pw(3u);
    let i = base + row * d + c;
    if (c + 3u < d) {
        return vec4<f32>(av[i], av[i + 1u], av[i + 2u], av[i + 3u]);
    }
    var v = vec4<f32>(0.0);
    if (c < d) { v.x = av[i]; }
    if (c + 1u < d) { v.y = av[i + 1u]; }
    if (c + 2u < d) { v.z = av[i + 2u]; }
    return v;
}

fn ld4_do(base: u32, row: u32, c: u32) -> vec4<f32> {
    if (row >= pw(0u)) {
        return vec4<f32>(0.0);
    }
    let d = pw(3u);
    let i = base + row * d + c;
    if (c + 3u < d) {
        return vec4<f32>(ado[i], ado[i + 1u], ado[i + 2u], ado[i + 3u]);
    }
    var v = vec4<f32>(0.0);
    if (c < d) { v.x = ado[i]; }
    if (c + 1u < d) { v.y = ado[i + 1u]; }
    if (c + 2u < d) { v.z = ado[i + 2u]; }
    return v;
}

fn hsum(v: vec4<f32>) -> f32 {
    return (v.x + v.y) + (v.z + v.w);
}

fn st4_0(base: u32, row: u32, c: u32, v: vec4<f32>) {
    let d = pw(3u);
    let i = base + row * d + c;
    if (c + 3u < d) {
        report(v.x);
        out0[i] = v.x;
        report(v.y);
        out0[i + 1u] = v.y;
        report(v.z);
        out0[i + 2u] = v.z;
        report(v.w);
        out0[i + 3u] = v.w;
        return;
    }
    if (c < d) {
        report(v.x);
        out0[i] = v.x;
    }
    if (c + 1u < d) {
        report(v.y);
        out0[i + 1u] = v.y;
    }
    if (c + 2u < d) {
        report(v.z);
        out0[i + 2u] = v.z;
    }
}

struct Fwd {
    m: f32,
    l: f32,
{{FWD_ACC_FIELDS}}}

// Forward pass: out0 = O [B, H, Tq, D], out1 = lse [B, H, Tq].
// Grid: (ceil(Tq / FQ), B * H).
@compute @workgroup_size({{FWG}}, 1, 1)
fn gen_attn_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(0u);
    let scale = pf(1u);
    let tk = pw(6u);
    let heads = pw(7u);
    let flags = pw(8u);
    let lane = lid.x;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let q0 = wg.x * FQ;
    let qi = q0 + r;
    let live_row = qi < tq;
    let bh = wg.y;
    let b = bh / heads;
    let h = bh % heads;
    var len = tk;
    if ((flags & 4u) != 0u) {
        len = min(aklens[b], tk);
    }
    let rng = select(vec2<u32>(0u, 0u), gen_key_range(len, qi), live_row);
    let base = bh * tq * pw(3u);
    let kvb = kv_base(bh);
    for (var e = lane; e < FQ * DP4; e = e + FWG) {
        f_q[(e / DP4) * SP + e % DP4] = ld4_q(base, q0 + e / DP4, (e % DP4) * 4u);
    }
    var st: Fwd;
    st.m = NEG;
    st.l = 0.0;
{{FWD_ACC_INIT}}    for (var kb = 0u; kb < len; kb = kb + FK) {
        workgroupBarrier();
        for (var e = lane; e < FK * DP4; e = e + FWG) {
            f_kv[(e / DP4) * SP + e % DP4] = ld4_k(kvb, kb + e / DP4, (e % DP4) * 4u);
        }
        workgroupBarrier();
        var bmax = NEG;
        let q_row = r * SP;
{{GEN_FWD_DOTS}}        f_red[r * PARTS + part] = bmax;
        workgroupBarrier();
        var m_new = st.m;
        for (var p = 0u; p < PARTS; p = p + 1u) {
            m_new = max(m_new, f_red[r * PARTS + p]);
        }
        var alpha = 0.0;
        if (st.m != NEG) {
            alpha = exp(st.m - m_new);
        }
        var psum = 0.0;
        for (var c = 0u; c < FKPT; c = c + 1u) {
            let jj = part * FKPT + c;
            let sv = f_p[r * FKP + jj];
            var p = 0.0;
            if (sv != NEG) {
                p = exp(sv - m_new);
            }
            f_p[r * FKP + jj] = p;
            psum = psum + p;
        }
        f_red2[r * PARTS + part] = psum;
        workgroupBarrier();
        for (var e = lane; e < FK * DP4; e = e + FWG) {
            f_kv[(e / DP4) * SP + e % DP4] = ld4_v(kvb, kb + e / DP4, (e % DP4) * 4u);
        }
        workgroupBarrier();
        var bsum = 0.0;
        for (var p = 0u; p < PARTS; p = p + 1u) {
            bsum = bsum + f_red2[r * PARTS + p];
        }
        st.l = st.l * alpha + bsum;
        st.m = m_new;
{{FWD_ACC_SCALE}}        if (live_row && rng.x < rng.y && rng.x < kb + FK && rng.y > kb) {
            let jstart = select(0u, rng.x - kb, rng.x > kb);
            let jlim = min(FK, rng.y - kb);
            for (var jj = jstart; jj < jlim; jj = jj + 1u) {
                let p = f_p[r * FKP + jj];
                let kv_col = jj * SP + part * CV;
{{FWD_ACC_MADD}}            }
        }
    }
    if (live_row) {
        var inv = 0.0;
        if (st.l > 0.0) {
            inv = 1.0 / st.l;
        }
{{FWD_ACC_STORE}}        if (part == 0u) {
            var lse = 0.0;
            if (st.l > 0.0) {
                lse = st.m + log(st.l);
            }
            report(lse);
            out1[bh * tq + qi] = lse;
        }
    }
}

// Backward prep: packs lse [0..bht], Dr = dO.O [bht..2*bht], and clamped
// per-batch key_lens as exact f32 [2*bht..2*bht+B] into out0.
// Bindings: aq = O, ak = dO, av = lse, aklens = key_lens, out0 = stats.
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dr(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bht = pw(2u);
    let row = flat_group(wg, nwg) * 256u + lid.x;
    if (row >= bht) {
        return;
    }
    let d = pw(3u);
    let at = row * d;
    var acc = 0.0;
    for (var c = 0u; c < d; c = c + 1u) {
        acc = acc + ak[at + c] * aq[at + c];
    }
    let lse = av[row];
    report(lse);
    report(acc);
    out0[row] = lse;
    out0[bht + row] = acc;
    let batch = pw(12u);
    if (row < batch) {
        var len = pw(6u);
        if ((pw(8u) & 4u) != 0u) {
            len = min(aklens[row], len);
        }
        out0[2u * bht + row] = f32(len);
    }
}

// Backward dQ: out0 = grad_q [B, H, Tq, D].
// Grid: (ceil(Tq / BB), B * H).
@compute @workgroup_size({{BWG}}, 1, 1)
fn gen_attn_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(0u);
    let scale = pf(1u);
    let bht = pw(2u);
    let heads = pw(7u);
    let lane = lid.x;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let q0 = wg.x * BB;
    let qi = q0 + r;
    let live_row = qi < tq;
    let bh = wg.y;
    let b = bh / heads;
    let h = bh % heads;
    let len = u32(astats[2u * bht + b]);
    let rng = select(vec2<u32>(0u, 0u), gen_key_range(len, qi), live_row);
    let base = bh * tq * pw(3u);
    let kvb = kv_base(bh);
    for (var e = lane; e < BB * DP4; e = e + BWG) {
        let at = (e / DP4) * SP + e % DP4;
        b_a[at] = ld4_q(base, q0 + e / DP4, (e % DP4) * 4u);
        b_b[at] = ld4_do(base, q0 + e / DP4, (e % DP4) * 4u);
    }
    var lse = 0.0;
    var delta = 0.0;
    if (live_row) {
        lse = astats[bh * tq + qi];
        delta = astats[bht + bh * tq + qi];
    }
{{DQ_ACC_INIT}}    let q_row = r * SP;
    for (var kb = 0u; kb < len; kb = kb + BB) {
        workgroupBarrier();
        for (var e = lane; e < BB * DP4; e = e + BWG) {
            b_c[(e / DP4) * SP + e % DP4] = ld4_v(kvb, kb + e / DP4, (e % DP4) * 4u);
        }
        workgroupBarrier();
{{GEN_DQ_DP_DOTS}}        workgroupBarrier();
        for (var e = lane; e < BB * DP4; e = e + BWG) {
            b_c[(e / DP4) * SP + e % DP4] = ld4_k(kvb, kb + e / DP4, (e % DP4) * 4u);
        }
        workgroupBarrier();
{{GEN_DQ_S_DOTS}}        workgroupBarrier();
        if (live_row && rng.x < rng.y && rng.x < kb + BB && rng.y > kb) {
            let jstart = select(0u, rng.x - kb, rng.x > kb);
            let jlim = min(BB, rng.y - kb);
            for (var jj = jstart; jj < jlim; jj = jj + 1u) {
                let ds = b_s[r * BBP + jj];
                let kv_col = jj * SP + part * CV;
{{DQ_ACC_MADD}}            }
        }
    }
    if (live_row) {
{{DQ_ACC_STORE}}    }
}

// Backward dK: out0 = grad_k [B, Hkv, Tk, D].
// Grid: (ceil(Tk / BB), B * Hkv).
@compute @workgroup_size({{BWG}}, 1, 1)
fn gen_attn_bwd_dk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(0u);
    let scale = pf(1u);
    let bht = pw(2u);
    let rep = pw(4u);
    let tk = pw(6u);
    let heads = pw(7u);
    let kv_heads = pw(13u);
    let lane = lid.x;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let k0 = wg.x * BB;
    let kj = k0 + r;
    let live_key_row = kj < tk;
    let kv_bh = wg.y;
    let b = kv_bh / kv_heads;
    let len = u32(astats[2u * bht + b]);
    let kvb = kv_bh * tk * pw(3u);
{{GEN_DK_ACC_INIT}}    if (k0 < len) {
        for (var e = lane; e < BB * DP4; e = e + BWG) {
            let at = (e / DP4) * SP + e % DP4;
            b_b[at] = ld4_k(kvb, k0 + e / DP4, (e % DP4) * 4u);
            b_c[at] = ld4_v(kvb, k0 + e / DP4, (e % DP4) * 4u);
        }
        let kv_row = r * SP;
        for (var hh = 0u; hh < rep; hh = hh + 1u) {
            let bh = kv_bh * rep + hh;
            let h = bh % heads;
            let base = bh * tq * pw(3u);
            let srow = bh * tq;
            for (var qb = 0u; qb < tq; qb = qb + BB) {
                workgroupBarrier();
{{DKV_Q_LOAD}}                if (lane < BB) {
                    let i = qb + lane;
                    var lse = 0.0;
                    var dr = 0.0;
                    if (i < tq) {
                        lse = astats[srow + i];
                        dr = astats[bht + srow + i];
                    }
                    b_st[lane] = lse;
                    b_st[BB + lane] = dr;
                }
                workgroupBarrier();
{{GEN_DK_S_DOTS}}                workgroupBarrier();
                for (var e = lane; e < BB * DP4; e = e + BWG) {
                    b_a[(e / DP4) * SP + e % DP4] = ld4_do(base, qb + e / DP4, (e % DP4) * 4u);
                }
                workgroupBarrier();
{{GEN_DK_DP_DOTS}}                workgroupBarrier();
{{DKV_Q_RELOAD}}                workgroupBarrier();
                if (live_key_row && kj < len) {
                    let iend = min(BB, tq - qb);
                    for (var ii = 0u; ii < iend; ii = ii + 1u) {
                        let rng = gen_key_range(len, qb + ii);
                        if (kj >= rng.x && kj < rng.y) {
                            let ds = b_s[r * BBP + ii];
                            let q_col = ii * SP + part * CV;
{{DK_ACC_MADD}}                        }
                    }
                }
            }
        }
    }
    if (live_key_row) {
{{GEN_DK_ACC_STORE}}    }
}

// Backward dV: out0 = grad_v [B, Hkv, Tk, D].
// Grid: (ceil(Tk / BB), B * Hkv).
@compute @workgroup_size({{BWG}}, 1, 1)
fn gen_attn_bwd_dv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(0u);
    let scale = pf(1u);
    let bht = pw(2u);
    let rep = pw(4u);
    let tk = pw(6u);
    let heads = pw(7u);
    let kv_heads = pw(13u);
    let lane = lid.x;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let k0 = wg.x * BB;
    let kj = k0 + r;
    let live_key_row = kj < tk;
    let kv_bh = wg.y;
    let b = kv_bh / kv_heads;
    let len = u32(astats[2u * bht + b]);
    let kvb = kv_bh * tk * pw(3u);
{{GEN_DV_ACC_INIT}}    if (k0 < len) {
        for (var e = lane; e < BB * DP4; e = e + BWG) {
            let at = (e / DP4) * SP + e % DP4;
            b_b[at] = ld4_k(kvb, k0 + e / DP4, (e % DP4) * 4u);
        }
        let kv_row = r * SP;
        for (var hh = 0u; hh < rep; hh = hh + 1u) {
            let bh = kv_bh * rep + hh;
            let h = bh % heads;
            let base = bh * tq * pw(3u);
            let srow = bh * tq;
            for (var qb = 0u; qb < tq; qb = qb + BB) {
                workgroupBarrier();
                for (var e = lane; e < BB * DP4; e = e + BWG) {
                    b_a[(e / DP4) * SP + e % DP4] = ld4_q(base, qb + e / DP4, (e % DP4) * 4u);
                }
                if (lane < BB) {
                    let i = qb + lane;
                    var lse = 0.0;
                    if (i < tq) {
                        lse = astats[srow + i];
                    }
                    b_st[lane] = lse;
                }
                workgroupBarrier();
{{GEN_DK_S_DOTS}}                workgroupBarrier();
                for (var e = lane; e < BB * DP4; e = e + BWG) {
                    b_a[(e / DP4) * SP + e % DP4] = ld4_do(base, qb + e / DP4, (e % DP4) * 4u);
                }
                workgroupBarrier();
                if (live_key_row && kj < len) {
                    let iend = min(BB, tq - qb);
                    for (var ii = 0u; ii < iend; ii = ii + 1u) {
                        let rng = gen_key_range(len, qb + ii);
                        if (kj >= rng.x && kj < rng.y) {
                            let pv = b_p[r * BBP + ii];
                            let q_col = ii * SP + part * CV;
{{DV_ACC_MADD}}                        }
                    }
                }
            }
        }
    }
    if (live_key_row) {
{{GEN_DV_ACC_STORE}}    }
}

// Backward dBias: one thread per element of grad_bias [Bb, Hb, Tqb, Tk],
// summing P * (dP - Dr) across any broadcast batch/head/query extents.
// Folded 1D grid over Bb * Hb * Tqb * Tk.
@compute @workgroup_size(256, 1, 1)
fn gen_attn_bwd_dbias(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bb = pw(9u);
    let hb = pw(10u);
    let tqb = pw(11u);
    let tk = pw(6u);
    let total = bb * hb * tqb * tk;
    let idx = flat_group(wg, nwg) * 256u + lid.x;
    if (idx >= total) {
        return;
    }
    let tq = pw(0u);
    let scale = pf(1u);
    let bht = pw(2u);
    let d = pw(3u);
    let rep = pw(4u);
    let heads = pw(7u);
    let batch = pw(12u);

    let j = idx % tk;
    let t0 = idx / tk;
    let qi = t0 % tqb;
    let t1 = t0 / tqb;
    let hi = t1 % hb;
    let bi = t1 / hb;

    let b_start = select(bi, 0u, bb == 1u);
    let b_end = select(bi + 1u, batch, bb == 1u);
    let h_start = select(hi, 0u, hb == 1u);
    let h_end = select(hi + 1u, heads, hb == 1u);
    let q_start = select(qi, 0u, tqb == 1u);
    let q_end = select(qi + 1u, tq, tqb == 1u);

    let bval = abias[idx];
    var acc = 0.0;
    for (var b = b_start; b < b_end; b = b + 1u) {
        let len = u32(astats[2u * bht + b]);
        if (j >= len) {
            continue;
        }
        for (var h = h_start; h < h_end; h = h + 1u) {
            let bh = b * heads + h;
            let kv_bh = bh / rep;
            let q_base = bh * tq * d;
            let kv_off = (kv_bh * tk + j) * d;
            let srow = bh * tq;
            for (var i = q_start; i < q_end; i = i + 1u) {
                let rng = gen_key_range(len, i);
                if (j < rng.x || j >= rng.y) {
                    continue;
                }
                let q_off = q_base + i * d;
                var qk = 0.0;
                var dov = 0.0;
                for (var c = 0u; c < d; c = c + 1u) {
                    qk = qk + aq[q_off + c] * ak[kv_off + c];
                    dov = dov + ado[q_off + c] * av[kv_off + c];
                }
                let s = qk * scale + bval;
                report(s);
                let p = exp(s - astats[srow + i]);
                report(p);
                let dr = astats[bht + srow + i];
                acc = acc + p * (dov - dr);
            }
        }
    }
    report(acc);
    out0[idx] = acc;
}
