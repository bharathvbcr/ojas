// Causal attention of Tq new queries against the kv_len positions written to
// a time-major ring KV cache, split over the keys so a single decode query
// still fills the GPU.
//
// q is [B, Tq, H, D]; k and v are [B, Tcap, Hkv, D], position j in slot
// j % Tcap. Query i sits at position pos = kv_len - Tq + i and reads
// positions lo..=pos, lo = pos + 1 - window under a window (word 11 > 0) and
// 0 without; head h reads KV head h / (H / Hkv). No other slot is read, so
// values there (stale or never written) cannot reach the output.
//
// cattn_split: one workgroup per (split, query row * head, batch) computes,
// over its key range, the running max m, the sum l of exp(score - m) and the
// unnormalised output acc[d] = sum exp(score - m) * v[d], in ascending key
// order. cattn_merge: one workgroup per (query row * head, batch) combines
// the splits in ascending order, so results are identical run to run. Every
// score is reported, so a -inf key (whose exp is a clean 0) still faults.
//
// Words: 0 B, 1 Tq, 2 H, 3 Hkv, 4 D, 5 Tcap, 6 kv_len, 7 split length S
// (multiple of 64, at most MAX_SPLIT), 8 split count, 9 scale bits, 10 the
// first (query row * head) index of this dispatch: the host splits that axis
// into dispatches of at most max_compute_workgroups_per_dimension groups,
// 11 the window (0: none), 12 origin, query 0's lo: split s covers
// positions origin + s * S .. origin + (s + 1) * S.
// Partial layout per (b, i, h, split): [m, l, acc[0..D]], D + 2 words.

@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kc: array<f32>;
@group(0) @binding(4) var<storage, read> vc: array<f32>;
@group(0) @binding(5) var<storage, read_write> part: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> part_in: array<f32>;

const LANES: u32 = 64u;
const MAX_SPLIT: u32 = 1024u;
const MAX_D: u32 = 256u;

var<workgroup> q_s: array<f32, MAX_D>;
var<workgroup> p_s: array<f32, MAX_SPLIT>;
var<workgroup> red: array<f32, LANES>;
var<workgroup> red_has: array<u32, LANES>;

fn wg_max(lane: u32, x: f32, has: bool) -> f32 {
    red[lane] = x;
    red_has[lane] = select(0u, 1u, has);
    workgroupBarrier();
    for (var w = LANES / 2u; w > 0u; w = w / 2u) {
        if (lane < w) {
            if (red_has[lane + w] != 0u) {
                if (red_has[lane] != 0u) {
                    red[lane] = max(red[lane], red[lane + w]);
                } else {
                    red[lane] = red[lane + w];
                    red_has[lane] = 1u;
                }
            }
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

fn wg_sum(lane: u32, x: f32) -> f32 {
    red[lane] = x;
    workgroupBarrier();
    for (var w = LANES / 2u; w > 0u; w = w / 2u) {
        if (lane < w) { red[lane] = red[lane] + red[lane + w]; }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(64, 1, 1)
fn cattn_split(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(1u);
    let heads = pw(2u);
    let kv_heads = pw(3u);
    let dim = pw(4u);
    let cap = pw(5u);
    let kv_len = pw(6u);
    let split = pw(7u);
    let splits = pw(8u);
    let scale = pf(9u);
    let s = wg.x;
    let rh = wg.y + pw(10u);
    let i = rh / heads;
    let h = rh % heads;
    let b = wg.z;
    let lane = lid.x;
    // Before any barrier, and before `heads % kv_heads`. A dim past MAX_D
    // would write off the end of `q_s`. The host refuses these first.
    if (dim > MAX_D || kv_heads == 0u || heads == 0u) {
        if (lane == 0u) { raise(); }
        return;
    }
    if ((heads % kv_heads) != 0u) {
        if (lane == 0u) { raise(); }
        return;
    }
    let pos = kv_len - tq + i;
    let window = pw(11u);
    var lo = 0u;
    if (window > 0u && pos + 1u > window) { lo = pos + 1u - window; }
    let first = pw(12u) + s * split;
    let start = max(first, lo);
    let end = min(first + split, pos + 1u);
    let base = (((b * tq + i) * heads + h) * splits + s) * (dim + 2u);
    if (start >= end) {
        // Outside this row's keys: an empty split.
        if (lane == 0u) {
            part[base] = 0.0;
            part[base + 1u] = 0.0;
        }
        for (var d = lane; d < dim; d = d + LANES) {
            part[base + 2u + d] = 0.0;
        }
        return;
    }
    let qbase = ((b * tq + i) * heads + h) * dim;
    for (var d = lane; d < dim; d = d + LANES) {
        q_s[d] = q[qbase + d];
    }
    workgroupBarrier();
    let kvh = h / (heads / kv_heads);
    let row = kv_heads * dim;
    let kvbase = (b * cap) * row + kvh * dim;
    var peak = 0.0;
    var has_peak = false;
    for (var j = start + lane; j < end; j = j + LANES) {
        let kb = kvbase + (j % cap) * row;
        var dot = 0.0;
        for (var d = 0u; d < dim; d = d + 1u) {
            dot = dot + q_s[d] * kc[kb + d];
        }
        let sc = dot * scale;
        report(sc);
        p_s[j - start] = sc;
        if (has_peak) {
            peak = max(peak, sc);
        } else {
            peak = sc;
            has_peak = true;
        }
    }
    let m = wg_max(lane, peak, has_peak);
    var acc_l = 0.0;
    for (var j = start + lane; j < end; j = j + LANES) {
        let p = exp(p_s[j - start] - m);
        p_s[j - start] = p;
        acc_l = acc_l + p;
    }
    let l = wg_sum(lane, acc_l);
    for (var d = lane; d < dim; d = d + LANES) {
        var acc = 0.0;
        for (var j = start; j < end; j = j + 1u) {
            acc = acc + p_s[j - start] * vc[kvbase + (j % cap) * row + d];
        }
        part[base + 2u + d] = acc;
    }
    if (lane == 0u) {
        part[base] = m;
        part[base + 1u] = l;
    }
}

@compute @workgroup_size(256, 1, 1)
fn cattn_merge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = pw(1u);
    let heads = pw(2u);
    let dim = pw(4u);
    let splits = pw(8u);
    let d = lid.x;
    if (d >= dim) { return; }
    let rh = wg.x + pw(10u);
    let i = rh / heads;
    let h = rh % heads;
    let b = wg.y;
    let rowpart = ((b * tq + i) * heads + h) * splits;
    var m = 0.0;
    var has_m = false;
    for (var s = 0u; s < splits; s = s + 1u) {
        let at = (rowpart + s) * (dim + 2u);
        if (part_in[at + 1u] == 0.0) { continue; }
        let sm = part_in[at];
        if (has_m) {
            m = max(m, sm);
        } else {
            m = sm;
            has_m = true;
        }
    }
    var l = 0.0;
    var acc = 0.0;
    for (var s = 0u; s < splits; s = s + 1u) {
        let at = (rowpart + s) * (dim + 2u);
        let sl = part_in[at + 1u];
        if (sl == 0.0) { continue; }
        let w = exp(part_in[at] - m);
        l = l + w * sl;
        acc = acc + w * part_in[at + 2u + d];
    }
    let o = acc / l;
    report(o);
    out[((b * tq + i) * heads + h) * dim + d] = o;
}
