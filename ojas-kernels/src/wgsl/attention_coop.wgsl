// Cooperative-matrix causal FlashAttention-2 with native GQA, exact sliding-
// window masking, saved-LSE backward, inline BF16 unpacking, and deferred
// non-finite fault reporting.
//
// Words: 0 time, 1 scale bits, 2 batch * heads * time, 3 D, 4 rep (query
// heads per KV head), 5 window (0: every earlier key), 6 bf16_mask
// (bit 0 = aq/O, bit 1 = ak, bit 2 = av, bit 3 = ado), 7..10 first_q/k/v/do
// (0 or 1 half-word offset for BF16 views).
//
// Each simdgroup (32 threads) owns 8 rows of a block: 4 threads per row
// (PARTS = 4) hold output/gradient accumulators in f32 registers while matrix
// multiplies run on 8x8 cooperative matrix units. A workgroup non-finite flag
// on boundary blocks ensures masked 0 * NaN never pollutes non-seeing rows.

const DP: u32 = {{DP}}u;
const SQ: u32 = {{SQ}}u;
const PARTS: u32 = 4u;
const CV: u32 = {{CV}}u;
const FQ: u32 = {{FQ}}u;
const FK: u32 = {{FK}}u;
const FKP: u32 = {{FKP}}u;
const FWG: u32 = {{FWG}}u;
const BB: u32 = {{BB}}u;
const BBP: u32 = {{BBP}}u;
const BWG: u32 = {{BWG}}u;
const NEG: f32 = -3.0e38;

// aq/ak/av/ado are u32 arrays so F32 (bitcast) and BF16 (inline unpack) share
// one binding layout with zero widening scratch.
@group(0) @binding(2) var<storage, read> aq: array<u32>;
@group(0) @binding(3) var<storage, read> ak: array<u32>;
@group(0) @binding(4) var<storage, read> av: array<u32>;
@group(0) @binding(5) var<storage, read> ado: array<u32>;
@group(0) @binding(6) var<storage, read> astats: array<f32>;
@group(0) @binding(7) var<storage, read_write> out0: array<f32>;
@group(0) @binding(8) var<storage, read_write> out1: array<f32>;

// Forward workgroup tiles.
var<workgroup> f_q: array<f32, {{FQ_SQ}}>;
var<workgroup> f_kv: array<f32, {{FK_SQ}}>;
var<workgroup> f_p: array<f32, {{FQ_FKP}}>;
var<workgroup> f_tmp: array<f32, {{FQ_8}}>;
var<workgroup> f_alpha: array<f32, {{FQ}}>;
var<workgroup> f_l: array<f32, {{FQ}}>;
var<workgroup> f_m: array<f32, {{FQ}}>;
var<workgroup> f_nf: atomic<u32>;

// Backward workgroup tiles.
var<workgroup> b_a: array<f32, {{BB_SQ}}>;
var<workgroup> b_b: array<f32, {{BB_SQ}}>;
var<workgroup> b_c: array<f32, {{BB_SQ}}>;
var<workgroup> b_p: array<f32, {{BB_BBP}}>;
var<workgroup> b_s: array<f32, {{BB_BBP}}>;
var<workgroup> b_st: array<f32, {{BB2}}>;
var<workgroup> b_tmp: array<f32, {{BB_8}}>;
var<workgroup> b_nf: atomic<u32>;

fn live_key(i: u32, j: u32) -> bool {
    let w = pw(5u);
    return j <= i && (w == 0u || j + w > i);
}

fn first_key(i: u32) -> u32 {
    let w = pw(5u);
    if (w == 0u || i + 1u <= w) {
        return 0u;
    }
    return i + 1u - w;
}

fn kv_base(bh: u32) -> u32 {
    return (bh / pw(4u)) * pw(0u) * pw(3u);
}

fn ld_q(idx: u32) -> f32 {
    if ((pw(6u) & 1u) == 0u) {
        return bitcast<f32>(aq[idx]);
    }
    let h = pw(7u) + idx;
    let w = aq[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn ld_k(idx: u32) -> f32 {
    if ((pw(6u) & 2u) == 0u) {
        return bitcast<f32>(ak[idx]);
    }
    let h = pw(8u) + idx;
    let w = ak[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn ld_v(idx: u32) -> f32 {
    if ((pw(6u) & 4u) == 0u) {
        return bitcast<f32>(av[idx]);
    }
    let h = pw(9u) + idx;
    let w = av[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn ld_do(idx: u32) -> f32 {
    if ((pw(6u) & 8u) == 0u) {
        return bitcast<f32>(ado[idx]);
    }
    let h = pw(10u) + idx;
    let w = ado[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn st_0(base: u32, row: u32, col: u32, v: f32) {
    let d = pw(3u);
    if (col < d) {
        report(v);
        out0[base + row * d + col] = v;
    }
}

fn st_1(base: u32, row: u32, col: u32, v: f32) {
    let d = pw(3u);
    if (col < d) {
        report(v);
        out1[base + row * d + col] = v;
    }
}

// out0 = O, out1 = row log-sum-exp m + log l.
@compute @workgroup_size({{FWG}}, 1, 1)
fn attn_coop_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let time = P.w[0u][0u];
    let scale = bitcast<f32>(P.w[0u][1u]);
    let d = P.w[0u][3u];
    let win = P.w[1u][1u];
    let lane = lid.x;
    let sg = lane >> 5u;
    let sg_r = sg * 8u;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let q0 = wg.x * FQ;
    let qi = q0 + r;
    let live_row = qi < time;
    let base = wg.y * time * d;
    let kvb = (wg.y / P.w[1u][0u]) * time * d;

    // Load Q block [q0..q0+FQ, 0..DP] into f_q.
    for (var e = lane; e < FQ * DP; e = e + FWG) {
        let rr = e / DP;
        let cc = e % DP;
        var v = 0.0;
        if (q0 + rr < time && cc < d) {
            v = ld_q(base + (q0 + rr) * d + cc);
        }
        f_q[rr * SQ + cc] = v;
    }
    if (lane < FQ) {
        f_m[lane] = NEG;
        f_l[lane] = 0.0;
        f_alpha[lane] = 0.0;
    }

    var acc: array<f32, {{CV}}>;
    for (var c = 0u; c < CV; c = c + 1u) {
        acc[c] = 0.0;
    }

    let kend = min(time, q0 + FQ);
    let row_first = first_key(qi);
    let q0_first = select(q0 + 1u - win, 0u, win == 0u || q0 + 1u <= win);

    for (var kb = (q0_first / FK) * FK; kb < kend; kb = kb + FK) {
        workgroupBarrier();
        // Load K[kb..kb+FK, 0..DP] into f_kv.
        for (var e = lane; e < FK * DP; e = e + FWG) {
            let rr = e / DP;
            let cc = e % DP;
            var v = 0.0;
            if (kb + rr < time && cc < d) {
                v = ld_k(kvb + (kb + rr) * d + cc);
            }
            f_kv[rr * SQ + cc] = v;
        }
        workgroupBarrier();

        // S = Q @ K^T using 8x8 cooperative matrices.
        for (var j0 = 0u; j0 < FK; j0 = j0 + 8u) {
            var s_acc = coop_mat8x8<f32, C>();
            for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                let qm = coopLoadT<coop_mat8x8<f32, A>>(&f_q[sg_r * SQ + d0], SQ);
                let km = coopLoad<coop_mat8x8<f32, B>>(&f_kv[j0 * SQ + d0], SQ);
                s_acc = coopMultiplyAdd(qm, km, s_acc);
            }
            coopStoreT(s_acc, &f_p[sg_r * FKP + j0], FKP);
        }
        workgroupBarrier();

        // Per-row online softmax (one thread per query row in the block).
        if (lane < FQ) {
            let qrow = q0 + lane;
            var bmax = NEG;
            if (qrow < time) {
                for (var jj = 0u; jj < FK; jj = jj + 1u) {
                    var sv = NEG;
                    if (live_key(qrow, kb + jj)) {
                        sv = f_p[lane * FKP + jj] * scale;
                        if (nonfinite(sv)) {
                            raise();
                            sv = NEG;
                        }
                    }
                    f_p[lane * FKP + jj] = sv;
                    bmax = max(bmax, sv);
                }
                let m_old = f_m[lane];
                let m_new = max(m_old, bmax);
                var alpha = 0.0;
                if (m_old != NEG) {
                    alpha = exp(m_old - m_new);
                }
                var bsum = 0.0;
                for (var jj = 0u; jj < FK; jj = jj + 1u) {
                    let sv = f_p[lane * FKP + jj];
                    var pv = 0.0;
                    if (sv != NEG) {
                        pv = exp(sv - m_new);
                    }
                    f_p[lane * FKP + jj] = pv;
                    bsum = bsum + pv;
                }
                f_alpha[lane] = alpha;
                f_l[lane] = f_l[lane] * alpha + bsum;
                f_m[lane] = m_new;
            } else {
                for (var jj = 0u; jj < FK; jj = jj + 1u) {
                    f_p[lane * FKP + jj] = 0.0;
                }
                f_alpha[lane] = 0.0;
            }
        }
        if (lane == 0u) {
            atomicStore(&f_nf, 0u);
        }
        workgroupBarrier();

        // Load V[kb..kb+FK, 0..DP] into f_kv and track any non-finite element.
        for (var e = lane; e < FK * DP; e = e + FWG) {
            let rr = e / DP;
            let cc = e % DP;
            var v = 0.0;
            if (kb + rr < time && cc < d) {
                v = ld_v(kvb + (kb + rr) * d + cc);
                if (nonfinite(v)) {
                    atomicStore(&f_nf, 1u);
                }
            }
            f_kv[rr * SQ + cc] = v;
        }
        workgroupBarrier();

        let alpha = f_alpha[r];
        for (var c = 0u; c < CV; c = c + 1u) {
            acc[c] = acc[c] * alpha;
        }

        let has_nf = atomicLoad(&f_nf) != 0u;
        // P @ V in 8-column strips using cooperative matrix multiply.
        // Always executed in uniform control flow; when V contains a non-finite
        // element, each row instead runs its exact masked window loop so a
        // masked 0 never multiplies NaN.
        for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
            var pv_acc = coop_mat8x8<f32, C>();
            for (var j0 = 0u; j0 < FK; j0 = j0 + 8u) {
                let pm = coopLoadT<coop_mat8x8<f32, A>>(&f_p[sg_r * FKP + j0], FKP);
                let vm = coopLoadT<coop_mat8x8<f32, B>>(&f_kv[j0 * SQ + d0], SQ);
                pv_acc = coopMultiplyAdd(pm, vm, pv_acc);
            }
            coopStoreT(pv_acc, &f_tmp[sg * 64u], 8u);
            workgroupBarrier();
            let base_c = d0 / PARTS;
            let row_in_sg = r - sg_r;
            if (!has_nf) {
                acc[base_c] = acc[base_c] + f_tmp[sg * 64u + row_in_sg * 8u + part * 2u];
                acc[base_c + 1u] = acc[base_c + 1u] + f_tmp[sg * 64u + row_in_sg * 8u + part * 2u + 1u];
            } else if (live_row && qi >= kb && row_first < kb + FK) {
                var jstart = 0u;
                if (row_first > kb) {
                    jstart = row_first - kb;
                }
                let jlim = min(FK, qi - kb + 1u);
                let col0 = d0 + part * 2u;
                var s0 = 0.0;
                var s1 = 0.0;
                for (var jj = jstart; jj < jlim; jj = jj + 1u) {
                    let pv = f_p[r * FKP + jj];
                    s0 = s0 + pv * f_kv[jj * SQ + col0];
                    s1 = s1 + pv * f_kv[jj * SQ + col0 + 1u];
                }
                acc[base_c] = acc[base_c] + s0;
                acc[base_c + 1u] = acc[base_c + 1u] + s1;
            }
            workgroupBarrier();
        }
    }

    if (live_row) {
        let lval = f_l[r];
        var inv = 0.0;
        if (lval > 0.0) {
            inv = 1.0 / lval;
        }
        for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
            let base_c = d0 / PARTS;
            st_0(base, qi, d0 + part * 2u, acc[base_c] * inv);
            st_0(base, qi, d0 + part * 2u + 1u, acc[base_c + 1u] * inv);
        }
        if (part == 0u) {
            let lse = f_m[r] + log(lval);
            report(lse);
            out1[wg.y * time + qi] = lse;
        }
    }
}

// One thread per query row: Dr = dO . O (with inline BF16 unpack) and a copy
// of lse into stats (out0).
@compute @workgroup_size(256, 1, 1)
fn attn_coop_bwd_dr(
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
        acc = acc + ld_do(at + c) * ld_q(at + c);
    }
    let lse = astats[row];
    report(lse);
    report(acc);
    out0[row] = lse;
    out0[bht + row] = acc;
}

// dQ for one block of BB query rows. b_a = Q, b_b = dO, b_c = V then K of
// the current key block, b_s = dP then dS. out0 = grad_q.
@compute @workgroup_size({{BWG}}, 1, 1)
fn attn_coop_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let time = P.w[0u][0u];
    let scale = bitcast<f32>(P.w[0u][1u]);
    let bht = P.w[0u][2u];
    let d = P.w[0u][3u];
    let win = P.w[1u][1u];
    let lane = lid.x;
    let sg = lane >> 5u;
    let sg_r = sg * 8u;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let q0 = wg.x * BB;
    let qi = q0 + r;
    let live_row = qi < time;
    let base = wg.y * time * d;
    let kvb = (wg.y / P.w[1u][0u]) * time * d;

    for (var e = lane; e < BB * DP; e = e + BWG) {
        let rr = e / DP;
        let cc = e % DP;
        var qv = 0.0;
        var dov = 0.0;
        if (q0 + rr < time && cc < d) {
            let idx = base + (q0 + rr) * d + cc;
            qv = ld_q(idx);
            dov = ld_do(idx);
        }
        b_a[rr * SQ + cc] = qv;
        b_b[rr * SQ + cc] = dov;
    }
    if (lane < BB) {
        let qrow = q0 + lane;
        var lse = 0.0;
        var dr = 0.0;
        if (qrow < time) {
            lse = astats[wg.y * time + qrow];
            dr = astats[bht + wg.y * time + qrow];
        }
        b_st[lane] = lse;
        b_st[BB + lane] = dr;
    }

    var acc: array<f32, {{CV}}>;
    for (var c = 0u; c < CV; c = c + 1u) {
        acc[c] = 0.0;
    }

    let kend = min(time, q0 + BB);
    let row_first = first_key(qi);
    let q0_first = select(q0 + 1u - win, 0u, win == 0u || q0 + 1u <= win);

    for (var kb = (q0_first / BB) * BB; kb < kend; kb = kb + BB) {
        if (lane == 0u) {
            atomicStore(&b_nf, 0u);
        }
        workgroupBarrier();
        // Load V into b_c.
        for (var e = lane; e < BB * DP; e = e + BWG) {
            let rr = e / DP;
            let cc = e % DP;
            var v = 0.0;
            if (kb + rr < time && cc < d) {
                v = ld_v(kvb + (kb + rr) * d + cc);
                if (nonfinite(v)) {
                    atomicStore(&b_nf, 1u);
                }
            }
            b_c[rr * SQ + cc] = v;
        }
        workgroupBarrier();

        // dP = dO @ V^T into b_p.
        for (var j0 = 0u; j0 < BB; j0 = j0 + 8u) {
            var dp_acc = coop_mat8x8<f32, C>();
            for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                let dom = coopLoadT<coop_mat8x8<f32, A>>(&b_b[sg_r * SQ + d0], SQ);
                let vm = coopLoad<coop_mat8x8<f32, B>>(&b_c[j0 * SQ + d0], SQ);
                dp_acc = coopMultiplyAdd(dom, vm, dp_acc);
            }
            coopStoreT(dp_acc, &b_p[sg_r * BBP + j0], BBP);
        }
        workgroupBarrier();

        // Load K into b_c (and track non-finite K as well).
        for (var e = lane; e < BB * DP; e = e + BWG) {
            let rr = e / DP;
            let cc = e % DP;
            var v = 0.0;
            if (kb + rr < time && cc < d) {
                v = ld_k(kvb + (kb + rr) * d + cc);
                if (nonfinite(v)) {
                    atomicStore(&b_nf, 1u);
                }
            }
            b_c[rr * SQ + cc] = v;
        }
        workgroupBarrier();

        // S = Q @ K^T into b_s.
        for (var j0 = 0u; j0 < BB; j0 = j0 + 8u) {
            var s_acc = coop_mat8x8<f32, C>();
            for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                let qm = coopLoadT<coop_mat8x8<f32, A>>(&b_a[sg_r * SQ + d0], SQ);
                let km = coopLoad<coop_mat8x8<f32, B>>(&b_c[j0 * SQ + d0], SQ);
                s_acc = coopMultiplyAdd(qm, km, s_acc);
            }
            coopStoreT(s_acc, &b_s[sg_r * BBP + j0], BBP);
        }
        workgroupBarrier();

        // Form dS = scale * exp(S - lse) * (dP - Dr) in b_s.
        for (var e = lane; e < BB * BB; e = e + BWG) {
            let rr = e / BB;
            let jj = e % BB;
            let qrow = q0 + rr;
            var ds = 0.0;
            if (qrow < time && live_key(qrow, kb + jj)) {
                let s = b_s[rr * BBP + jj] * scale;
                report(s);
                let p = exp(s - b_st[rr]);
                let dpv = b_p[rr * BBP + jj];
                ds = scale * (p * (dpv - b_st[BB + rr]));
            }
            b_s[rr * BBP + jj] = ds;
        }
        workgroupBarrier();

        let has_nf = atomicLoad(&b_nf) != 0u;
        // dQ += dS @ K.
        for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
            var dq_acc = coop_mat8x8<f32, C>();
            for (var j0 = 0u; j0 < BB; j0 = j0 + 8u) {
                let dsm = coopLoadT<coop_mat8x8<f32, A>>(&b_s[sg_r * BBP + j0], BBP);
                let km = coopLoadT<coop_mat8x8<f32, B>>(&b_c[j0 * SQ + d0], SQ);
                dq_acc = coopMultiplyAdd(dsm, km, dq_acc);
            }
            coopStoreT(dq_acc, &b_tmp[sg * 64u], 8u);
            workgroupBarrier();
            let base_c = d0 / PARTS;
            let row_in_sg = r - sg_r;
            if (!has_nf) {
                acc[base_c] = acc[base_c] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u];
                acc[base_c + 1u] = acc[base_c + 1u] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u + 1u];
            } else if (live_row && qi >= kb && row_first < kb + BB) {
                var jstart = 0u;
                if (row_first > kb) {
                    jstart = row_first - kb;
                }
                let jlim = min(BB, qi - kb + 1u);
                let col0 = d0 + part * 2u;
                var s0 = 0.0;
                var s1 = 0.0;
                for (var jj = jstart; jj < jlim; jj = jj + 1u) {
                    let ds = b_s[r * BBP + jj];
                    s0 = s0 + ds * b_c[jj * SQ + col0];
                    s1 = s1 + ds * b_c[jj * SQ + col0 + 1u];
                }
                acc[base_c] = acc[base_c] + s0;
                acc[base_c + 1u] = acc[base_c + 1u] + s1;
            }
            workgroupBarrier();
        }
    }

    if (live_row) {
        for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
            let base_c = d0 / PARTS;
            st_0(base, qi, d0 + part * 2u, acc[base_c]);
            st_0(base, qi, d0 + part * 2u + 1u, acc[base_c + 1u]);
        }
    }
}

// dK and dV for one block of BB key rows of KV plane wg.y.
// b_b = K, b_c = V (fixed), b_a = Q then dO then Q of current query block;
// b_p = P^T, b_s = dS^T, b_st = lse and Dr. out0 = grad_k, out1 = grad_v.
@compute @workgroup_size({{BWG}}, 1, 1)
fn attn_coop_bwd_dkv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let time = P.w[0u][0u];
    let scale = bitcast<f32>(P.w[0u][1u]);
    let bht = P.w[0u][2u];
    let d = P.w[0u][3u];
    let rep = P.w[1u][0u];
    let w = P.w[1u][1u];
    let lane = lid.x;
    let sg = lane >> 5u;
    let sg_r = sg * 8u;
    let r = lane / PARTS;
    let part = lane % PARTS;
    let k0 = wg.x * BB;
    let kj = k0 + r;
    let live_key_row = kj < time;
    let kvb = wg.y * time * d;

    let q_end = select(min(time, min(k0 + BB, time) - 1u + w), time, w == 0u);
    let kj_end = select(min(time, kj + w), time, w == 0u);

    for (var e = lane; e < BB * DP; e = e + BWG) {
        let rr = e / DP;
        let cc = e % DP;
        var kv = 0.0;
        var vv = 0.0;
        if (k0 + rr < time && cc < d) {
            let idx = kvb + (k0 + rr) * d + cc;
            kv = ld_k(idx);
            vv = ld_v(idx);
        }
        b_b[rr * SQ + cc] = kv;
        b_c[rr * SQ + cc] = vv;
    }

    var dk: array<f32, {{CV}}>;
    var dv: array<f32, {{CV}}>;
    for (var c = 0u; c < CV; c = c + 1u) {
        dk[c] = 0.0;
        dv[c] = 0.0;
    }

    for (var h = 0u; h < rep; h = h + 1u) {
        let bh = wg.y * rep + h;
        let base = bh * time * d;
        let srow = bh * time;
        for (var qb = k0; qb < q_end; qb = qb + BB) {
            if (lane == 0u) {
                atomicStore(&b_nf, 0u);
            }
            workgroupBarrier();
            // Load Q[qb..qb+BB] into b_a.
            for (var e = lane; e < BB * DP; e = e + BWG) {
                let rr = e / DP;
                let cc = e % DP;
                var qv = 0.0;
                if (qb + rr < time && cc < d) {
                    qv = ld_q(base + (qb + rr) * d + cc);
                    if (nonfinite(qv)) {
                        atomicStore(&b_nf, 1u);
                    }
                }
                b_a[rr * SQ + cc] = qv;
            }
            if (lane < BB) {
                let i = qb + lane;
                var lse = 0.0;
                var dr = 0.0;
                if (i < time) {
                    lse = astats[srow + i];
                    dr = astats[bht + srow + i];
                }
                b_st[lane] = lse;
                b_st[BB + lane] = dr;
            }
            workgroupBarrier();

            // S^T = K @ Q^T into b_p.
            for (var i0 = 0u; i0 < BB; i0 = i0 + 8u) {
                var st_acc = coop_mat8x8<f32, C>();
                for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                    let km = coopLoadT<coop_mat8x8<f32, A>>(&b_b[sg_r * SQ + d0], SQ);
                    let qm = coopLoad<coop_mat8x8<f32, B>>(&b_a[i0 * SQ + d0], SQ);
                    st_acc = coopMultiplyAdd(km, qm, st_acc);
                }
                coopStoreT(st_acc, &b_p[sg_r * BBP + i0], BBP);
            }
            workgroupBarrier();

            // P^T = exp(S^T - lse) in b_p.
            for (var e = lane; e < BB * BB; e = e + BWG) {
                let rr = e / BB;
                let ii = e % BB;
                let krow = k0 + rr;
                let qrow = qb + ii;
                var pv = 0.0;
                if (krow < time && qrow < time && live_key(qrow, krow)) {
                    let s = b_p[rr * BBP + ii] * scale;
                    report(s);
                    pv = exp(s - b_st[ii]);
                }
                b_p[rr * BBP + ii] = pv;
            }
            workgroupBarrier();

            // Load dO[qb..qb+BB] into b_a.
            for (var e = lane; e < BB * DP; e = e + BWG) {
                let rr = e / DP;
                let cc = e % DP;
                var dov = 0.0;
                if (qb + rr < time && cc < d) {
                    dov = ld_do(base + (qb + rr) * d + cc);
                    if (nonfinite(dov)) {
                        atomicStore(&b_nf, 1u);
                    }
                }
                b_a[rr * SQ + cc] = dov;
            }
            workgroupBarrier();

            // dP^T = V @ dO^T into b_s.
            for (var i0 = 0u; i0 < BB; i0 = i0 + 8u) {
                var dpt_acc = coop_mat8x8<f32, C>();
                for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                    let vm = coopLoadT<coop_mat8x8<f32, A>>(&b_c[sg_r * SQ + d0], SQ);
                    let dom = coopLoad<coop_mat8x8<f32, B>>(&b_a[i0 * SQ + d0], SQ);
                    dpt_acc = coopMultiplyAdd(vm, dom, dpt_acc);
                }
                coopStoreT(dpt_acc, &b_s[sg_r * BBP + i0], BBP);
            }
            workgroupBarrier();

            // dS^T = scale * P^T * (dP^T - Dr) in b_s.
            for (var e = lane; e < BB * BB; e = e + BWG) {
                let rr = e / BB;
                let ii = e % BB;
                let krow = k0 + rr;
                let qrow = qb + ii;
                var ds = 0.0;
                if (krow < time && qrow < time && live_key(qrow, krow)) {
                    let pv = b_p[rr * BBP + ii];
                    ds = scale * (pv * (b_s[rr * BBP + ii] - b_st[BB + ii]));
                }
                b_s[rr * BBP + ii] = ds;
            }
            workgroupBarrier();

            var istart = 0u;
            if (kj > qb) {
                istart = kj - qb;
            }
            var iend = min(BB, time - qb);
            if (kj_end < qb + iend) {
                iend = select(0u, kj_end - qb, kj_end > qb);
            }

            let has_nf = atomicLoad(&b_nf) != 0u;
            // dV += P^T @ dO.
            for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                var dv_acc = coop_mat8x8<f32, C>();
                for (var i0 = 0u; i0 < BB; i0 = i0 + 8u) {
                    let pm = coopLoadT<coop_mat8x8<f32, A>>(&b_p[sg_r * BBP + i0], BBP);
                    let dom = coopLoadT<coop_mat8x8<f32, B>>(&b_a[i0 * SQ + d0], SQ);
                    dv_acc = coopMultiplyAdd(pm, dom, dv_acc);
                }
                coopStoreT(dv_acc, &b_tmp[sg * 64u], 8u);
                workgroupBarrier();
                let base_c = d0 / PARTS;
                let row_in_sg = r - sg_r;
                if (!has_nf) {
                    dv[base_c] = dv[base_c] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u];
                    dv[base_c + 1u] = dv[base_c + 1u] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u + 1u];
                } else if (live_key_row) {
                    let col0 = d0 + part * 2u;
                    var s0 = 0.0;
                    var s1 = 0.0;
                    for (var ii = istart; ii < iend; ii = ii + 1u) {
                        let pv = b_p[r * BBP + ii];
                        s0 = s0 + pv * b_a[ii * SQ + col0];
                        s1 = s1 + pv * b_a[ii * SQ + col0 + 1u];
                    }
                    dv[base_c] = dv[base_c] + s0;
                    dv[base_c + 1u] = dv[base_c + 1u] + s1;
                }
                workgroupBarrier();
            }

            // Reload Q[qb..qb+BB] into b_a for dK += dS^T @ Q.
            for (var e = lane; e < BB * DP; e = e + BWG) {
                let rr = e / DP;
                let cc = e % DP;
                var qv = 0.0;
                if (qb + rr < time && cc < d) {
                    qv = ld_q(base + (qb + rr) * d + cc);
                }
                b_a[rr * SQ + cc] = qv;
            }
            workgroupBarrier();

            // dK += dS^T @ Q.
            for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
                var dk_acc = coop_mat8x8<f32, C>();
                for (var i0 = 0u; i0 < BB; i0 = i0 + 8u) {
                    let dsm = coopLoadT<coop_mat8x8<f32, A>>(&b_s[sg_r * BBP + i0], BBP);
                    let qm = coopLoadT<coop_mat8x8<f32, B>>(&b_a[i0 * SQ + d0], SQ);
                    dk_acc = coopMultiplyAdd(dsm, qm, dk_acc);
                }
                coopStoreT(dk_acc, &b_tmp[sg * 64u], 8u);
                workgroupBarrier();
                let base_c = d0 / PARTS;
                let row_in_sg = r - sg_r;
                if (!has_nf) {
                    dk[base_c] = dk[base_c] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u];
                    dk[base_c + 1u] = dk[base_c + 1u] + b_tmp[sg * 64u + row_in_sg * 8u + part * 2u + 1u];
                } else if (live_key_row) {
                    let col0 = d0 + part * 2u;
                    var s0 = 0.0;
                    var s1 = 0.0;
                    for (var ii = istart; ii < iend; ii = ii + 1u) {
                        let ds = b_s[r * BBP + ii];
                        s0 = s0 + ds * b_a[ii * SQ + col0];
                        s1 = s1 + ds * b_a[ii * SQ + col0 + 1u];
                    }
                    dk[base_c] = dk[base_c] + s0;
                    dk[base_c + 1u] = dk[base_c + 1u] + s1;
                }
                workgroupBarrier();
            }
        }
    }

    if (live_key_row) {
        for (var d0 = 0u; d0 < DP; d0 = d0 + 8u) {
            let base_c = d0 / PARTS;
            st_0(kvb, kj, d0 + part * 2u, dk[base_c]);
            st_0(kvb, kj, d0 + part * 2u + 1u, dk[base_c + 1u]);
            st_1(kvb, kj, d0 + part * 2u, dv[base_c]);
            st_1(kvb, kj, d0 + part * 2u + 1u, dv[base_c + 1u]);
        }
    }
}
