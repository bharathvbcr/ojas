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
// The norm is amax * sqrt(sum((g / amax)^2)), so the f32 sum of squares
// cannot overflow while the norm is finite: each chunk keeps its own max m
// and its sum of (g / m)^2, and the finish rescales every chunk to the
// global max. `status` is four words per call: 0 norm bits, 1 non-finite
// flag, 2 amax bits.

const CHUNK: u32 = 4096u;
const PER: u32 = 16u; // CHUNK / 256

@group(0) @binding(2) var<storage, read_write> part: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> tbl: array<u32>;
@group(0) @binding(4) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> scan_part: array<u32>;
@group(0) @binding(6) var<storage, read_write> scan_out: array<u32>;
{{DECLS}}

var<workgroup> red_u: array<u32, 256>;

fn tree_max_u32(lane: u32, value: u32) -> u32 {
    red_u[lane] = value;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            red_u[lane] = max(red_u[lane], red_u[lane + s]);
        }
        workgroupBarrier();
    }
    let peak = red_u[0];
    workgroupBarrier();
    return peak;
}

fn tree_or_u32(lane: u32, value: u32) -> u32 {
    red_u[lane] = value;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            red_u[lane] = red_u[lane] | red_u[lane + s];
        }
        workgroupBarrier();
    }
    let mask = red_u[0];
    workgroupBarrier();
    return mask;
}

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

// part[c] = (max |g|, sum (g / max)^2) of chunk c. A non-finite element sets
// status[1] and is left out of both.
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
    var acc = 0.0;
    if (m > 0.0) {
        for (var j = 0u; j < PER; j = j + 1u) {
            let r = v[j] / m;
            acc = acc + r * r;
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        part[c] = vec2<f32>(m, total);
    }
}

// Words: 0 chunk count. One workgroup: the global max, then every chunk's
// sum rescaled to it. status[0] = norm bits, status[2] = amax bits.
@compute @workgroup_size(256, 1, 1)
fn norm_finish(@builtin(local_invocation_id) lid: vec3<u32>) {
    let count = pw(0u);
    var peak = 0.0;
    for (var i = lid.x; i < count; i = i + 256u) {
        peak = max(peak, part[i].x);
    }
    let big = tree_max(lid.x, peak);
    var acc = 0.0;
    if (big > 0.0) {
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

// Per-chunk gradient scan: records bit-exact max(|x|) bits, non-finite flags
// (bit 0 = Inf, bit 1 = NaN), max finite |x|, and scaled sum of squares
// (when pw(4u) != 0u) into scan_part[4 * c .. 4 * c + 4].
@compute @workgroup_size(256, 1, 1)
fn scan_partial(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = pw(2u) + flat_group(wg, nwg);
    if (c >= pw(3u)) { return; }
    let s = slot_of(c);
    let t = pw(0u) + s;
    let n = tbl[2u * t];
    let lo = (c - tbl[2u * t + 1u]) * CHUNK;
    let want_norm = pw(4u) != 0u;
    var v: array<f32, 16>;
    var max_b = 0u;
    var flags = 0u;
    var peak = 0.0;
    for (var j = 0u; j < PER; j = j + 1u) {
        let i = lo + j * 256u + lid.x;
        var a = 0.0;
        if (i < n) {
            a = load(s, i);
            let ab = bitcast<u32>(a) & 0x7fffffffu;
            max_b = max(max_b, ab);
            if (ab == 0x7f800000u) {
                flags = flags | 1u;
                a = 0.0;
            } else if (ab > 0x7f800000u) {
                flags = flags | 2u;
                a = 0.0;
            } else {
                peak = max(peak, abs(a));
            }
        }
        v[j] = a;
    }
    let max_b_all = tree_max_u32(lid.x, max_b);
    let flags_all = tree_or_u32(lid.x, flags);
    var m = 0.0;
    var total = 0.0;
    if (want_norm) {
        m = tree_max(lid.x, peak);
        var acc = 0.0;
        if (m > 0.0) {
            for (var j = 0u; j < PER; j = j + 1u) {
                let r = v[j] / m;
                acc = acc + r * r;
            }
        }
        total = tree_sum(lid.x, acc);
    }
    if (lid.x == 0u) {
        scan_part[4u * c + 0u] = max_b_all;
        scan_part[4u * c + 1u] = flags_all;
        scan_part[4u * c + 2u] = bitcast<u32>(m);
        scan_part[4u * c + 3u] = bitcast<u32>(total);
    }
}

// Per-tensor finish: one workgroup per tensor t reduces its chunks in
// scan_part[c0..c1) into scan_out[4 * t .. 4 * t + 4].
// Words: 0 num_tensors, 1 total_chunks, 2 want_norm.
@compute @workgroup_size(256, 1, 1)
fn scan_finish(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = flat_group(wg, nwg);
    let num_t = pw(0u);
    if (t >= num_t) { return; }
    let c0 = tbl[2u * t + 1u];
    var c1 = pw(1u);
    if (t + 1u < num_t) {
        c1 = tbl[2u * (t + 1u) + 1u];
    }
    let want_norm = pw(2u) != 0u;
    var max_b = 0u;
    var flags = 0u;
    var peak = 0.0;
    for (var c = c0 + lid.x; c < c1; c = c + 256u) {
        max_b = max(max_b, scan_part[4u * c + 0u]);
        flags = flags | scan_part[4u * c + 1u];
        if (want_norm) {
            peak = max(peak, bitcast<f32>(scan_part[4u * c + 2u]));
        }
    }
    let max_b_all = tree_max_u32(lid.x, max_b);
    let flags_all = tree_or_u32(lid.x, flags);
    var big = 0.0;
    var total = 0.0;
    if (want_norm) {
        big = tree_max(lid.x, peak);
        var acc = 0.0;
        if (big > 0.0) {
            for (var c = c0 + lid.x; c < c1; c = c + 256u) {
                let cm = bitcast<f32>(scan_part[4u * c + 2u]);
                let cs = bitcast<f32>(scan_part[4u * c + 3u]);
                let r = cm / big;
                acc = acc + cs * (r * r);
            }
        }
        total = tree_sum(lid.x, acc);
    }
    if (lid.x == 0u) {
        scan_out[4u * t + 0u] = max_b_all;
        scan_out[4u * t + 1u] = flags_all;
        scan_out[4u * t + 2u] = bitcast<u32>(big);
        scan_out[4u * t + 3u] = bitcast<u32>(total);
    }
}
