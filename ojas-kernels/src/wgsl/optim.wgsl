// AdamW and Muon. The global norm both use (clip_grad_norm, Muon's
// normalization) is the multi-tensor pass in clip.wgsl.
//
// AdamW runs in f32; WGSL has no f64. The host forms the step scalars in f64
// and rounds each once. Transactional without copies, as Metal's
// ojas_adamw_check / ojas_adamw_apply: adam_check computes every element and
// only flags status[0]; adam_apply, recorded after it, recomputes with the
// same function and writes in place only if no lane flagged, so a bad step
// is never applied in part and what is written is what was checked.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> y0: array<f32>;
@group(0) @binding(6) var<storage, read_write> y1: array<f32>;
@group(0) @binding(7) var<storage, read_write> y2: array<f32>;
@group(0) @binding(8) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> status_in: array<u32>;
@group(0) @binding(10) var<storage, read_write> y3: array<f32>;

// Words: 0 n, 1 step_size, 2 sqrt(bias_correction2), 3 eps, 4 the lerp
// high-weight coefficient 1f - f32(1 - beta1) (torch's `1 - weight` in f32,
// as Metal's `1.0f - lerp_w`; not f32(beta1)), 5 1 - beta1, 6 beta2,
// 7 1 - beta2, 8 decay (1 - lr * wd), 9 flags (bit 0 weight decay is
// non-zero, bit 1 lerp uses the low-weight form, chosen on the f32 word 5).
// x0 = grad. y0, y1, y2 = param, moment1, moment2.
struct AdamOut { p: f32, m: f32, v: f32, bad: bool, }

// Element i's new state, and whether the step is non-finite there.
fn adam_elem(i: u32) -> AdamOut {
    let flags = pw(9u);
    let decays = (flags & 1u) == 1u;
    let g = x0[i];
    let p0 = y0[i];
    var p = p0;
    var m = y1[i];
    var v = y2[i];
    if (decays) {
        p = p * pf(8u);
    }
    if ((flags & 2u) == 2u) {
        m = m + pf(5u) * (g - m);
    } else {
        m = g - (g - m) * pf(4u);
    }
    v = pf(6u) * v + pf(7u) * g * g;
    let denom = sqrt(v) / pf(2u) + pf(3u);
    let delta = (-pf(1u)) * m / denom;
    var bad = nonfinite(p0) || nonfinite(g) || nonfinite(m) || nonfinite(v) || nonfinite(denom) || nonfinite(delta);
    if (!decays && delta == 0.0) {
        p = p0;
    } else {
        p = p + delta;
        bad = bad || nonfinite(p);
    }
    return AdamOut(p, m, v, bad);
}

// Writes nothing but status[0], set when any element's step is non-finite.
@compute @workgroup_size(256, 1, 1)
fn adam_check(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (adam_elem(i).bad) {
        atomicOr(&status[0], 1u);
    }
}

// status_in[0] != 0 (adam_check flagged): nothing is written and the op's
// fault bit is raised. Otherwise every element is updated in place.
@compute @workgroup_size(256, 1, 1)
fn adam_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (status_in[0] != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let o = adam_elem(i);
    y0[i] = o.p;
    y1[i] = o.m;
    y2[i] = o.v;
}

// Muon NS5 in f32, the CPU reference's order of operations. The host runs
// every kernel before muon_commit with a per-call fault word bound at
// binding 1, so `raise` there marks only this call; muon_commit then reads
// that word as status_in and runs against the context's fault word.

// Words: 0 n, 1 momentum, 2 nesterov. x0 = grad, x1 = momentum.
// y0 = buf = momentum * m + g; y1 = update (g + momentum * buf, or buf).
@compute @workgroup_size(256, 1, 1)
fn muon_momentum(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let mom = pf(1u);
    let g = x0[i];
    let b = mom * x1[i] + g;
    report(b);
    var upd = b;
    if (pw(2u) != 0u) {
        upd = g + mom * b;
        report(upd);
    }
    y0[i] = b;
    y1[i] = upd;
}

// Words: 0 n, 1 eps. x0 = update, status_in = the norm words of
// clip_finish (0 norm, 1 non-finite flag). y0 = x0 / (norm + eps).
@compute @workgroup_size(256, 1, 1)
fn muon_normalize(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let denom = bitcast<f32>(status_in[0]) + pf(1u);
    if (status_in[1] != 0u || nonfinite(denom) || denom == 0.0) {
        raise();
        return;
    }
    let v = x0[i] / denom;
    report(v);
    y0[i] = v;
}

// Ns5Precision::Bf16, nanolab's `X = G.bfloat16()` iteration: every value
// is rounded to bf16 where torch's eager bf16 op rounds it (the CPU
// reference, ojas-cpu/src/optim.rs `newton_schulz`). The GEMMs stay the f32
// ones: their operands are bf16 values, whose products are exact in f32.
//
// muon_normalize_bf16: words and bindings as muon_normalize, with
// denom = r(r(norm) + eps) and y0 = r(x0 / denom).
@compute @workgroup_size(256, 1, 1)
fn muon_normalize_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let denom = bf16_round(bf16_round(bitcast<f32>(status_in[0])) + pf(1u));
    if (status_in[1] != 0u || nonfinite(denom) || denom == 0.0) {
        raise();
        return;
    }
    let v = bf16_round(x0[i] / denom);
    report(v);
    y0[i] = v;
}

// Words: 0 n. y0 = r(y0), in place.
@compute @workgroup_size(256, 1, 1)
fn muon_round(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let v = bf16_round(y0[i]);
    report(v);
    y0[i] = v;
}

// Words: 0 n, 1 s0, 2 s1. y0 = r(r(s0 * x0) + r(s1 * x1)). With s1 = 1 and
// x1 already bf16, r(s1 * x1) = x1: the `a X + B X` step.
@compute @workgroup_size(256, 1, 1)
fn muon_lincomb_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let v = bf16_round(bf16_round(pf(1u) * x0[i]) + bf16_round(pf(2u) * x1[i]));
    report(v);
    y0[i] = v;
}

// Words: 0 n, 1 s0, 2 s1. y0 = s0 * x0 + s1 * x1.
@compute @workgroup_size(256, 1, 1)
fn muon_lincomb(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let v = pf(1u) * x0[i] + pf(2u) * x1[i];
    report(v);
    y0[i] = v;
}

// Words: 0 n, 1 alpha (-lr * scale), 2 decay (1 - lr * wd), 3 decays.
// x0 = param, x1 = orthogonalized update. y0 = new param.
@compute @workgroup_size(256, 1, 1)
fn muon_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    var p = x0[i];
    if (pw(3u) != 0u) {
        p = p * pf(2u);
    }
    let v = p + pf(1u) * x1[i];
    report(v);
    y0[i] = v;
}

// Words: 0 n. x0 = new param, x1 = new momentum, status_in = this call's
// fault word. Clean: y0 = param, y1 = momentum are overwritten. Otherwise
// nothing is written and the op's bit is raised in the context's word.
@compute @workgroup_size(256, 1, 1)
fn muon_commit(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    // All four mask words: the op's bit is in word `index >> 5`.
    if ((status_in[0] | status_in[1] | status_in[2] | status_in[3]) != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    y0[i] = x0[i];
    y1[i] = x1[i];
}

// --- SGD (torch.optim.SGD) ---
// Words: 0 n, 1 lr, 2 momentum, 3 one_minus_dampening, 4 weight_decay,
// 5 flags (bit0 wd!=0, bit1 mom!=0, bit2 nesterov, bit3 first_step).
// x0 = grad, y0 = param, y1 = momentum (or scratch when mom==0).
struct SgdOut { p: f32, m: f32, bad: bool, }

fn sgd_elem(i: u32) -> SgdOut {
    let flags = pw(5u);
    let has_wd = (flags & 1u) != 0u;
    let has_mom = (flags & 2u) != 0u;
    let nesterov = (flags & 4u) != 0u;
    let first_step = (flags & 8u) != 0u;
    let p0 = y0[i];
    let g0 = x0[i];
    var bad = nonfinite(p0) || nonfinite(g0);
    var d_p = g0;
    if (has_wd) {
        d_p = d_p + pf(4u) * p0;
    }
    var m_out = 0.0;
    if (has_mom) {
        let m0 = y1[i];
        bad = bad || nonfinite(m0);
        if (first_step) {
            m_out = d_p;
        } else {
            m_out = pf(2u) * m0 + pf(3u) * d_p;
        }
        if (nesterov) {
            d_p = d_p + pf(2u) * m_out;
        } else {
            d_p = m_out;
        }
        bad = bad || nonfinite(m_out);
    }
    let p_out = p0 - pf(1u) * d_p;
    bad = bad || nonfinite(d_p) || nonfinite(p_out);
    return SgdOut(p_out, m_out, bad);
}

@compute @workgroup_size(256, 1, 1)
fn sgd_check(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (sgd_elem(i).bad) {
        atomicOr(&status[0], 1u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn sgd_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (status_in[0] != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let o = sgd_elem(i);
    y0[i] = o.p;
    if ((pw(5u) & 2u) != 0u) {
        y1[i] = o.m;
    }
}

// --- Adam (coupled L2 weight decay, torch.optim.Adam) ---
// Words: 0 n, 1 step_size, 2 bc2_sqrt, 3 eps, 4 beta1, 5 one_minus_b1,
// 6 beta2, 7 one_minus_b2, 8 weight_decay, 9 flags (bit0 wd!=0).
fn adam_std_elem(i: u32) -> AdamOut {
    let has_wd = (pw(9u) & 1u) != 0u;
    let p0 = y0[i];
    let g0 = x0[i];
    let m0 = y1[i];
    let v0 = y2[i];
    var bad = nonfinite(p0) || nonfinite(g0) || nonfinite(m0) || nonfinite(v0);
    var g = g0;
    if (has_wd) {
        g = g + pf(8u) * p0;
    }
    let m = pf(4u) * m0 + pf(5u) * g;
    let v = pf(6u) * v0 + pf(7u) * g * g;
    let denom = sqrt(v) / pf(2u) + pf(3u);
    let delta = (-pf(1u)) * m / denom;
    let p = p0 + delta;
    bad = bad || nonfinite(g) || nonfinite(m) || nonfinite(v) || nonfinite(denom) || nonfinite(delta) || nonfinite(p);
    return AdamOut(p, m, v, bad);
}

@compute @workgroup_size(256, 1, 1)
fn adam_std_check(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (adam_std_elem(i).bad) {
        atomicOr(&status[0], 1u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn adam_std_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (status_in[0] != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let o = adam_std_elem(i);
    y0[i] = o.p;
    y1[i] = o.m;
    y2[i] = o.v;
}

// --- RMSprop (torch.optim.RMSprop) ---
// Words: 0 n, 1 lr, 2 alpha, 3 one_minus_alpha, 4 eps, 5 weight_decay, 6 momentum,
// 7 flags (bit0 wd!=0, bit1 mom>0, bit2 centered).
// x0 = grad, y0 = param, y1 = square_avg, y2 = momentum (or scratch), y3 = grad_avg (or scratch).
struct RmspropOut { p: f32, sq: f32, m: f32, ga: f32, bad: bool, }

fn rmsprop_elem(i: u32) -> RmspropOut {
    let flags = pw(7u);
    let has_wd = (flags & 1u) != 0u;
    let has_mom = (flags & 2u) != 0u;
    let centered = (flags & 4u) != 0u;
    let p0 = y0[i];
    let g0 = x0[i];
    let sq0 = y1[i];
    var bad = nonfinite(p0) || nonfinite(g0) || nonfinite(sq0);
    var g = g0;
    if (has_wd) {
        g = g + pf(5u) * p0;
    }
    let sq = pf(2u) * sq0 + pf(3u) * g * g;
    var avg = 0.0;
    var ga_out = 0.0;
    if (centered) {
        let ga0 = y3[i];
        bad = bad || nonfinite(ga0);
        ga_out = pf(2u) * ga0 + pf(3u) * g;
        let v = max(sq - ga_out * ga_out, 0.0);
        avg = sqrt(v) + pf(4u);
        bad = bad || nonfinite(ga_out);
    } else {
        avg = sqrt(sq) + pf(4u);
    }
    var m_out = 0.0;
    var p_out = 0.0;
    if (has_mom) {
        let m0 = y2[i];
        bad = bad || nonfinite(m0);
        m_out = pf(6u) * m0 + g / avg;
        p_out = p0 - pf(1u) * m_out;
        bad = bad || nonfinite(m_out);
    } else {
        p_out = p0 - pf(1u) * g / avg;
    }
    bad = bad || nonfinite(g) || nonfinite(sq) || nonfinite(avg) || nonfinite(p_out);
    return RmspropOut(p_out, sq, m_out, ga_out, bad);
}

@compute @workgroup_size(256, 1, 1)
fn rmsprop_check(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (rmsprop_elem(i).bad) {
        atomicOr(&status[0], 1u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn rmsprop_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    if (status_in[0] != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let o = rmsprop_elem(i);
    y0[i] = o.p;
    y1[i] = o.sq;
    let flags = pw(7u);
    if ((flags & 2u) != 0u) {
        y2[i] = o.m;
    }
    if ((flags & 4u) != 0u) {
        y3[i] = o.ga;
    }
}
