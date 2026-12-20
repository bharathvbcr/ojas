// Multi-tensor global L2 norm and in-place scale, for clip_grad_norm and
// Muon's normalization. One dispatch binds up to {{K}} gradients (g0.. for
// the norm, w0.. for the scale); `tbl` holds every gradient of the call as
// (element count, index of its first CHUNK-element chunk among all the
// call's chunks). Words: 0 the dispatch's first gradient, 1 gradients bound,
// 2 the dispatch's first chunk, then the chunk end: one past the dispatch's
// last chunk (word 3 of norm_partial, word 4 of scale_multi, whose word 3 is
// the scale). Workgroup g takes chunk word2 + g, finds its slot (uniform
// across the workgroup) and reads its chunk once; a workgroup whose chunk is
// at or past the chunk end is a spare one of a folded grid and does nothing.
//
// The norm is p * sqrt(sum((g / p)^2)) for a chunk scale p, so the f32 sum
// of squares cannot overflow while the norm is finite: each chunk keeps its
// own p and its sum of (g / p)^2, and the finish rescales every chunk to the
// largest p. p is the chunk's max |g| below 2^126, divided by with the
// target's `/` as before; from 2^126 up it is 2^126 (pow2_scale) and the
// division is exact on the exponent. There fast math's `g * (1 / max)` was
// zero, and turned a norm past FLT_MAX into a reported 0. `status` is four
// words per call: 0 norm bits, 1 non-finite flag, 2 the largest p's bits.

const CHUNK: u32 = 4096u;
const PER: u32 = 16u; // CHUNK / 256

@group(0) @binding(2) var<storage, read_write> part: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> tbl: array<u32>;
@group(0) @binding(4) var<storage, read_write> status: array<atomic<u32>>;
{{DECLS}}

fn load(s: u32, i: u32) -> f32 {
    switch s {
{{LOAD}}
        default: { return 0.0; }
    }
}

fn scale_at(s: u32, i: u32, k: f32) {
    switch s {
{{STORE}}
        default: {}
    }
}

// The slot of the dispatch chunk `c` falls in: the last bound gradient
// whose first chunk is at or before it.
fn slot_of(c: u32) -> u32 {
    let t0 = pw(0u);
    var s = 0u;
    for (var k = 1u; k < pw(1u); k = k + 1u) {
        if (c >= tbl[2u * (t0 + k) + 1u]) {
            s = k;
        }
    }
    return s;
}

// part[c] = (p, sum (g / p)^2) of chunk c, p its max |g| (2^126 from 2^126
// up). A non-finite element sets status[1] and is left out of both.
@compute @workgroup_size(256, 1, 1)
fn norm_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = pw(2u) + flat_group(wg, nwg);
    // `fold_grid` rounds the grid up to a rectangle: the flat ids at and past
    // the word-3 chunk end are spare workgroups. They return before they
    // read the table or touch a gradient or `part`; under the Restrict
    // bounds policy an out-of-range write would be clamped onto the last
    // real entry and race with its owner. `c` is the same for every lane, so
    // the barriers below stay in uniform control flow.
    if (c >= pw(3u)) { return; }
    let s = slot_of(c);
    let t = pw(0u) + s;
    let n = tbl[2u * t];
    let lo = (c - tbl[2u * t + 1u]) * CHUNK;
    var v: array<f32, 16>;
    var peak = 0.0;
    var bad = false;
    for (var j = 0u; j < PER; j = j + 1u) {
        let i = lo + j * 256u + lid.x;
        var a = 0.0;
        if (i < n) {
            a = load(s, i);
        }
        if (nonfinite(a)) {
            bad = true;
            a = 0.0;
        }
        v[j] = a;
        peak = max(peak, abs(a));
    }
    if (bad) {
        atomicOr(&status[1], 1u);
    }
    let m = tree_max(lid.x, peak);
    // Below 2^126 the chunk keeps its max as the scale and the target's
    // divide (its bits are what Muon's normalization was tuned against);
    // from 2^126 up, where 1 / m leaves the normal range, the scale is
    // pow2_scale's 2^126 and the division is its exact reciprocal.
    var p = m;
    var acc = 0.0;
    if (bitcast<u32>(m) >= 0x7e800000u) {
        let ps = pow2_scale(m);
        p = ps.x;
        for (var j = 0u; j < PER; j = j + 1u) {
            let r = v[j] * ps.y;
            acc = acc + r * r;
        }
    } else if (m > 0.0) {
        for (var j = 0u; j < PER; j = j + 1u) {
            let r = v[j] / m;
            acc = acc + r * r;
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        part[c] = vec2<f32>(p, total);
    }
}

// Words: 0 chunk count. One workgroup: the largest p, then every chunk's sum
// rescaled to it. status[0] = norm bits, status[2] = big's bits.
@compute @workgroup_size(256, 1, 1)
fn norm_finish(@builtin(local_invocation_id) lid: vec3<u32>) {
    let count = pw(0u);
    var peak = 0.0;
    for (var i = lid.x; i < count; i = i + 256u) {
        peak = max(peak, part[i].x);
    }
    let big = tree_max(lid.x, peak);
    var acc = 0.0;
    if (bitcast<u32>(big) >= 0x7e800000u) {
        // big is 2^126 (norm_partial), so div_pow2 divides by it exactly.
        for (var i = lid.x; i < count; i = i + 256u) {
            let r = div_pow2(part[i].x, big);
            acc = acc + part[i].y * (r * r);
        }
    } else if (big > 0.0) {
        for (var i = lid.x; i < count; i = i + 256u) {
            let r = part[i].x / big;
            acc = acc + part[i].y * (r * r);
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        atomicStore(&status[2], bitcast<u32>(big));
        atomicStore(&status[0], bitcast<u32>(big * sqrt(total)));
    }
}

// Words 3 the scale, 4 the chunk end. Every bound gradient times it, in place; a non-finite
// product raises the op's fault bit.
@compute @workgroup_size(256, 1, 1)
fn scale_multi(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = pw(2u) + flat_group(wg, nwg);
    // A spare workgroup of a folded grid (word 4 is the chunk end) returns
    // before it reads the table or writes a gradient.
    if (c >= pw(4u)) { return; }
    let s = slot_of(c);
    let t = pw(0u) + s;
    let n = tbl[2u * t];
    let lo = (c - tbl[2u * t + 1u]) * CHUNK;
    let k = pf(3u);
    for (var j = 0u; j < PER; j = j + 1u) {
        let i = lo + j * 256u + lid.x;
        if (i < n) {
            scale_at(s, i, k);
        }
    }
}
