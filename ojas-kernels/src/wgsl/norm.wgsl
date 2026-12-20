// RMSNorm. A 256-lane workgroup holds 256 / width rows, `width` lanes each,
// where width is the row length rounded up to a power of two and capped at
// 256: a 64-wide row uses 64 lanes, so four rows share a workgroup instead of
// one row leaving 192 lanes idle. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// Each lane sums the squares of its strided columns and the segment is
// reduced with seg_sum, which pairs lanes as tree_sum does; the lanes a row
// does not reach contribute zeros, so the result is the bits one row per
// workgroup would give.
//
// rstd = 1 / sqrt(mean(x^2) + eps), as the CPU reference forms it (not
// inverseSqrt). A non-positive or non-finite denominator raises the fault
// bit. Lanes past the last row run the reductions with zeros (every lane
// must reach the barriers) and write nothing.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> y0: array<f32>;
@group(0) @binding(6) var<storage, read_write> y1: array<f32>;
@group(0) @binding(7) var<storage, read> x3: array<f32>;
@group(0) @binding(8) var<storage, read> x4: array<f32>;
@group(0) @binding(9) var<storage, read> x5: array<f32>;
@group(0) @binding(10) var<storage, read_write> y2: array<f32>;

struct Seg {
    row: u32,
    at: u32,
    live: bool,
}

fn seg_of(wg: vec3<u32>, nwg: vec3<u32>, lane: u32) -> Seg {
    let width = pw(3u);
    let per = 256u / width;
    let row = flat_group(wg, nwg) * per + lane / width;
    return Seg(row, lane & (width - 1u), row < pw(0u));
}

var<workgroup> ovf_flag: atomic<u32>;
var<workgroup> ovf_gate: u32;

// Workgroup-uniform OR of `cond` across all 256 lanes. Must be called from
// uniform control flow; the returned bool is uniform to the compiler so a
// guarded reduction block behind `if (any_lane(..))` is legal.
fn any_lane(lane: u32, cond: bool) -> bool {
    if (lane == 0u) {
        atomicStore(&ovf_flag, 0u);
    }
    workgroupBarrier();
    if (cond) {
        atomicOr(&ovf_flag, 1u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        ovf_gate = atomicLoad(&ovf_flag);
    }
    return workgroupUniformLoad(&ovf_gate) != 0u;
}

// `cond` as lane 0 holds it, made workgroup-uniform with one barrier where
// any_lane takes three: for a condition every lane computes alike from a
// tree_sum result. Called at most once per kernel, from uniform control flow.
fn lane0_flag(lane: u32, cond: bool) -> bool {
    if (lane == 0u) {
        ovf_gate = select(0u, 1u, cond);
    }
    return workgroupUniformLoad(&ovf_gate) != 0u;
}

// The row's rstd as (r, m) with rstd = r / m. m is 1 unless the f32 sum of
// squares overflowed and the row was rescaled by m, pow2_scale's power of
// two at most its max |d|; then r / m can fall below the normal range (and
// flush to zero) while every d / m * r is a normal f32, so callers apply it
// through rstd_apply, or take the f32 value through rstd_value.
fn strided_rstd(lane: u32, s: Seg, base: u32, stride: u32, count: u32, mean: f32, subtract_mean: bool) -> vec2<f32> {
    let width = pw(3u);
    let eps = pf(2u);
    var sq = 0.0;
    if (s.live) {
        for (var c = s.at; c < count; c = c + width) {
            var d = x0[base + c * stride];
            if (subtract_mean) {
                d = d - mean;
            }
            sq = sq + d * d;
        }
    }
    let sum_sq = seg_sum(lane, width, sq);
    let denom = sum_sq / f32(count) + eps;
    let need = s.live && nonfinite(denom);
    var rstd = 0.0;
    var row_scale = 1.0;
    if (!need) {
        if (s.live && s.at == 0u && !(denom > 0.0)) {
            raise();
        }
        rstd = 1.0 / sqrt(denom);
    }
    if (any_lane(lane, s.at == 0u && need)) {
        var local_max = 0.0;
        if (need) {
            if (subtract_mean && s.at == 0u) {
                report(mean);
            }
            for (var c = s.at; c < count; c = c + width) {
                var d = x0[base + c * stride];
                if (subtract_mean) {
                    d = d - mean;
                }
                report(d);
                local_max = max(local_max, abs(d));
            }
        }
        let m = seg_max(lane, width, local_max);
        let ok_m = need && !nonfinite(m) && m > 0.0;
        // p: pow2_scale's power of two at most m, so d * (1 / p) is exact.
        let ps = pow2_scale(m);
        var sq_u = 0.0;
        if (ok_m) {
            for (var c = s.at; c < count; c = c + width) {
                var d = x0[base + c * stride];
                if (subtract_mean) {
                    d = d - mean;
                }
                let u = d * ps.y;
                sq_u = sq_u + u * u;
            }
        }
        let sum_sq_u = seg_sum(lane, width, sq_u);
        if (need) {
            if (!ok_m || nonfinite(sum_sq_u)) {
                if (s.at == 0u) {
                    raise();
                }
            } else {
                let denom_u = sum_sq_u / f32(count) + div_pow2(div_pow2(eps, ps.x), ps.x);
                if (nonfinite(denom_u) || !(denom_u > 0.0)) {
                    if (s.at == 0u) {
                        raise();
                    }
                } else {
                    rstd = 1.0 / sqrt(denom_u);
                    row_scale = ps.x;
                }
            }
        }
    }
    return vec2<f32>(rstd, row_scale);
}

// d * rstd for a row whose rstd is rs.x / rs.y (see strided_rstd).
fn rstd_apply(d: f32, rs: vec2<f32>) -> f32 {
    if (rs.y == 1.0) {
        return d * rs.x;
    }
    return div_pow2(d, rs.y) * rs.x;
}

// The f32 rstd: below the normal range it flushes to zero.
fn rstd_value(rs: vec2<f32>) -> f32 {
    if (rs.y == 1.0) {
        return rs.x;
    }
    return div_pow2(rs.x, rs.y);
}

// k with 2^k >= count, so that a sum of count finite values each scaled by
// 2^-k cannot overflow. Scaling by a power of two is exact for every value
// whose scaled form stays normal; one that flushes is below 2^(k - 126),
// negligible next to a sum that overflowed.
fn sum_shift(count: u32) -> i32 {
    return i32(32u - countLeadingZeros(max(count, 1u) - 1u));
}

// The row mean, sum(x) / count. When that f32 sum overflowed the mean is
// formed again from sum(x * 2^-k) (see sum_shift) and scaled back, so a row
// of large finite values whose sum passes FLT_MAX keeps its finite mean; a
// non-finite x leaves it non-finite. Rows that did not overflow keep their
// bits.
fn row_mean(lane: u32, s: Seg, base: u32, stride: u32, count: u32) -> f32 {
    let width = pw(3u);
    var sum = 0.0;
    if (s.live) {
        for (var c = s.at; c < count; c = c + width) {
            sum = sum + x0[base + c * stride];
        }
    }
    var mean = seg_sum(lane, width, sum) / f32(count);
    let over = s.live && nonfinite(mean);
    if (any_lane(lane, s.at == 0u && over)) {
        let k = sum_shift(count);
        let down = ldexp(1.0, -k);
        var scaled = 0.0;
        if (over) {
            for (var c = s.at; c < count; c = c + width) {
                scaled = scaled + x0[base + c * stride] * down;
            }
        }
        let mean_scaled = seg_sum(lane, width, scaled) / f32(count);
        if (over) {
            mean = ldexp(mean_scaled, k);
        }
    }
    return mean;
}

// x0 = x, x1 = weight. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn rms_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let rs = strided_rstd(lid.x, s, base, 1u, dim, 0.0, false);
    if (!s.live) { return; }
    // The rescaled row's loop is kept apart so the ordinary one stays a
    // plain multiply.
    if (rs.y == 1.0) {
        for (var c = s.at; c < dim; c = c + pw(3u)) {
            let v = x0[base + c] * rs.x * x1[c];
            report(v);
            y0[base + c] = v;
        }
    } else {
        for (var c = s.at; c < dim; c = c + pw(3u)) {
            let v = rstd_apply(x0[base + c], rs) * x1[c];
            report(v);
            y0[base + c] = v;
        }
    }
}

// x0 = x, x1 = weight, x2 = grad_output. y0 = grad_x, y1 = rstd per row.
@compute @workgroup_size(256, 1, 1)
fn rms_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let rstd = rstd_value(strided_rstd(lid.x, s, base, 1u, dim, 0.0, false));
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let dxhat = x2[base + c] * x1[c];
            let xhat = x0[base + c] * rstd;
            acc = acc + dxhat * xhat;
        }
    }
    let dot = seg_sum(lid.x, width, acc);
    if (!s.live) { return; }
    let mean = dot * (1.0 / f32(dim));
    for (var c = s.at; c < dim; c = c + width) {
        let dxhat = x2[base + c] * x1[c];
        let xhat = x0[base + c] * rstd;
        let v = (dxhat - xhat * mean) * rstd;
        report(v);
        y0[base + c] = v;
    }
    if (s.at == 0u) {
        y1[s.row] = rstd;
    }
}

// LayerNorm. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = x, x1 = weight, x2 = bias. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn layer_norm_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let mean = row_mean(lid.x, s, base, 1u, dim);
    let rs = strided_rstd(lid.x, s, base, 1u, dim, mean, true);
    if (!s.live) { return; }
    if (rs.y == 1.0) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = (x0[base + c] - mean) * rs.x * x1[c] + x2[c];
            report(v);
            y0[base + c] = v;
        }
    } else {
        for (var c = s.at; c < dim; c = c + width) {
            let v = rstd_apply(x0[base + c] - mean, rs) * x1[c] + x2[c];
            report(v);
            y0[base + c] = v;
        }
    }
}

// LayerNorm backward (dx + saved mean/rstd interleaved). Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = x, x1 = weight, x2 = grad_output. y0 = dx, y1 = stats [rows * 2] (mean, rstd).
@compute @workgroup_size(256, 1, 1)
fn layer_norm_bwd_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    let mean = row_mean(lid.x, s, base, 1u, dim);
    let rstd = rstd_value(strided_rstd(lid.x, s, base, 1u, dim, mean, true));
    var sum_dxhat = 0.0;
    var sum_dxhat_xhat = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let dxhat = x2[base + c] * x1[c];
            let xhat = (x0[base + c] - mean) * rstd;
            sum_dxhat = sum_dxhat + dxhat;
            sum_dxhat_xhat = sum_dxhat_xhat + dxhat * xhat;
        }
    }
    let m1 = seg_sum(lid.x, width, sum_dxhat) / f32(dim);
    let m2 = seg_sum(lid.x, width, sum_dxhat_xhat) / f32(dim);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let dxhat = x2[base + c] * x1[c];
        let xhat = (x0[base + c] - mean) * rstd;
        let v = (dxhat - m1 - xhat * m2) * rstd;
        report(v);
        y0[base + c] = v;
    }
    if (s.at == 0u) {
        y1[s.row * 2u] = mean;
        y1[s.row * 2u + 1u] = rstd;
    }
}

// Softmax forward. Words: 0 rows, 1 dim, 3 width. x0 = x. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn softmax_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var local_max = -3.40282347e38;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            local_max = max(local_max, v);
        }
    }
    let m = seg_max(lid.x, width, local_max);
    var sum_e = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            sum_e = sum_e + exp(x0[base + c] - m);
        }
    }
    let denom = seg_sum(lid.x, width, sum_e);
    if (s.live && s.at == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let v = exp(x0[base + c] - m) / denom;
        report(v);
        y0[base + c] = v;
    }
}

// Softmax backward. Words: 0 rows, 1 dim, 3 width. x0 = y, x1 = dy. y0 = dx.
@compute @workgroup_size(256, 1, 1)
fn softmax_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            acc = acc + x0[base + c] * x1[base + c];
        }
    }
    let dot = seg_sum(lid.x, width, acc);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let v = x0[base + c] * (x1[base + c] - dot);
        report(v);
        y0[base + c] = v;
    }
}

// L2 normalize forward. Words: 0 rows, 1 dim, 2 eps bits, 3 width. x0 = x. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn l2_norm_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let eps = pf(2u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            acc = acc + v * v;
        }
    }
    let sum_sq = seg_sum(lid.x, width, acc);
    let need = s.live && nonfinite(sum_sq);
    var denom = 0.0;
    var scale_m = 1.0;
    var bad = false;
    if (!need) {
        denom = max(sqrt(sum_sq), eps);
        if (s.live && s.at == 0u && (nonfinite(denom) || !(denom > 0.0))) {
            raise();
        }
    }
    if (any_lane(lid.x, s.at == 0u && need)) {
        var local_max = 0.0;
        if (need) {
            for (var c = s.at; c < dim; c = c + width) {
                let xv = x0[base + c];
                report(xv);
                local_max = max(local_max, abs(xv));
            }
        }
        let m = seg_max(lid.x, width, local_max);
        let ok_m = need && !nonfinite(m) && m > 0.0;
        // As in strided_rstd: scaled by pow2_scale's power of two.
        let ps = pow2_scale(m);
        var sq_u = 0.0;
        if (ok_m) {
            for (var c = s.at; c < dim; c = c + width) {
                let u = x0[base + c] * ps.y;
                sq_u = sq_u + u * u;
            }
        }
        let sum_sq_u = seg_sum(lid.x, width, sq_u);
        if (need) {
            if (!ok_m || nonfinite(sum_sq_u)) {
                if (s.at == 0u) {
                    raise();
                }
                bad = true;
            } else {
                let denom_u = max(sqrt(sum_sq_u), div_pow2(eps, ps.x));
                if (nonfinite(denom_u) || !(denom_u > 0.0)) {
                    if (s.at == 0u) {
                        raise();
                    }
                    bad = true;
                } else {
                    scale_m = ps.x;
                    denom = denom_u;
                }
            }
        }
    }
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        var v: f32;
        if (bad) {
            v = 0.0;
        } else if (need) {
            v = div_pow2(x0[base + c], scale_m) / denom;
        } else {
            v = x0[base + c] / denom;
        }
        report(v);
        y0[base + c] = v;
    }
}

// L2 normalize backward. Words: 0 rows, 1 dim, 2 eps bits, 3 width. x0 = x, x1 = dy. y0 = dx.
@compute @workgroup_size(256, 1, 1)
fn l2_norm_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let eps = pf(2u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            acc = acc + v * v;
        }
    }
    let sum_sq = seg_sum(lid.x, width, acc);
    let need = s.live && nonfinite(sum_sq);
    var norm = 0.0;
    var scale_m = 1.0;
    var clamped = false;
    var bad = false;
    if (!need) {
        norm = sqrt(sum_sq);
        clamped = norm <= eps;
        if (s.live && s.at == 0u && nonfinite(norm)) {
            raise();
        }
    }
    if (any_lane(lid.x, s.at == 0u && need)) {
        var local_max = 0.0;
        if (need) {
            for (var c = s.at; c < dim; c = c + width) {
                let xv = x0[base + c];
                report(xv);
                local_max = max(local_max, abs(xv));
            }
        }
        let m = seg_max(lid.x, width, local_max);
        let ok_m = need && !nonfinite(m) && m > 0.0;
        let ps = pow2_scale(m);
        var sq_u = 0.0;
        if (ok_m) {
            for (var c = s.at; c < dim; c = c + width) {
                let u = x0[base + c] * ps.y;
                sq_u = sq_u + u * u;
            }
        }
        let sum_sq_u = seg_sum(lid.x, width, sq_u);
        if (need) {
            if (!ok_m || nonfinite(sum_sq_u)) {
                if (s.at == 0u) {
                    raise();
                }
                bad = true;
            } else {
                let norm_u = sqrt(sum_sq_u);
                if (nonfinite(norm_u)) {
                    if (s.at == 0u) {
                        raise();
                    }
                    bad = true;
                } else {
                    scale_m = ps.x;
                    norm = norm_u;
                    clamped = norm_u <= div_pow2(eps, ps.x);
                }
            }
        }
    }
    var dot_acc = 0.0;
    if (s.live && !clamped && !bad) {
        for (var c = s.at; c < dim; c = c + width) {
            var y: f32;
            if (need) {
                y = div_pow2(x0[base + c], scale_m) / norm;
            } else {
                y = x0[base + c] / norm;
            }
            dot_acc = dot_acc + y * x1[base + c];
        }
    }
    let dot = seg_sum(lid.x, width, dot_acc);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        var v: f32;
        if (bad) {
            v = 0.0;
        } else if (clamped) {
            v = x1[base + c] / eps;
        } else if (need) {
            let y = div_pow2(x0[base + c], scale_m) / norm;
            v = div_pow2((x1[base + c] - y * dot) / norm, scale_m);
        } else {
            v = (x1[base + c] - (x0[base + c] / norm) * dot) / norm;
        }
        report(v);
        y0[base + c] = v;
    }
}

// ---- BatchNorm2d ([N, C, S]) ----
// Words for partial reductions: 0 batch, 1 channels, 2 spatial, 3 chunks.
// Grid: (chunks, channels, 1). Each workgroup reduces one chunk of N*S elements for channel c.

@compute @workgroup_size(256, 1, 1)
fn bn_sum_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    var acc = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        acc = acc + x0[(img * ch + c) * sp + s];
    }
    let sum = tree_sum(lid.x, acc);
    // As in gn_sum_partial: the sum scaled by 2^-k, formed again from the
    // scaled values only when this chunk's sum overflowed.
    let down = ldexp(1.0, -sum_shift(count));
    var sum_scaled = sum * down;
    if (lane0_flag(lid.x, nonfinite(sum))) {
        var acc_scaled = 0.0;
        for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
            let img = idx / sp;
            let s = idx - img * sp;
            acc_scaled = acc_scaled + x0[(img * ch + c) * sp + s] * down;
        }
        sum_scaled = tree_sum(lid.x, acc_scaled);
    }
    if (lid.x == 0u) {
        y0[c * chunks + chunk] = sum;
        y0[(ch + c) * chunks + chunk] = sum_scaled;
    }
}

// Words: 0 channels, 1 chunks, 2 count (N*S), 3 momentum bits.
// x0 = partials [2, C, chunks] (sums, then sums scaled by 2^-k, see
// sum_shift), x1 = running_mean [C].
// y0 = saved_mean [C], y1 = new_running_mean [C].
@compute @workgroup_size(256, 1, 1)
fn bn_mean_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg);
    if (c >= pw(0u)) { return; }
    let chunks = pw(1u);
    let base = c * chunks;
    let scaled_base = (pw(0u) + c) * chunks;
    var acc = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        acc = acc + x0[base + k];
    }
    let sum = tree_sum(lid.x, acc);
    var mean = sum / f32(pw(2u));
    if (lane0_flag(lid.x, nonfinite(mean))) {
        var acc_scaled = 0.0;
        for (var k = lid.x; k < chunks; k = k + 256u) {
            acc_scaled = acc_scaled + x0[scaled_base + k];
        }
        let sum_scaled = tree_sum(lid.x, acc_scaled);
        mean = ldexp(sum_scaled / f32(pw(2u)), sum_shift(pw(2u)));
    }
    if (lid.x == 0u) {
        let mom = pf(3u);
        let new_rm = (1.0 - mom) * x1[c] + mom * mean;
        report(mean);
        report(new_rm);
        y0[c] = mean;
        y1[c] = new_rm;
    }
}

// Words: 0 batch, 1 channels, 2 spatial, 3 chunks.
// x0 = x, x1 = saved_mean [C]. y0 = partials [C, chunks, 2] of (scale, scaled_sum_sq).
@compute @workgroup_size(256, 1, 1)
fn bn_var_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    let mean = x1[c];
    if (lid.x == 0u) {
        report(mean);
    }
    var peak = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        let d = x0[(img * ch + c) * sp + s] - mean;
        report(d);
        peak = max(peak, abs(d));
    }
    // The scale is pow2_scale's power of two at most max |d|: a zero or
    // non-finite max passes through for bn_stats_finish to judge.
    var scale = tree_max(lid.x, peak);
    var acc = 0.0;
    if (!nonfinite(scale) && scale > 0.0) {
        let ps = pow2_scale(scale);
        scale = ps.x;
        for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
            let img = idx / sp;
            let s = idx - img * sp;
            let d = (x0[(img * ch + c) * sp + s] - mean) * ps.y;
            acc = acc + d * d;
        }
    }
    let sum = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        let out_idx = (c * chunks + chunk) * 2u;
        y0[out_idx] = scale;
        y0[out_idx + 1u] = sum;
    }
}

// Words: 0 channels, 1 chunks, 2 count (N*S), 3 momentum bits, 4 eps bits.
// x0 = var_partials [C, chunks, 2] of (scale, scaled_sum_sq), x1 = running_var [C].
// y0 = saved_invstd [C], y1 = new_running_var [C].
@compute @workgroup_size(256, 1, 1)
fn bn_stats_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg);
    if (c >= pw(0u)) { return; }
    let chunks = pw(1u);
    let base = c * chunks * 2u;
    var peak = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        peak = max(peak, x0[base + k * 2u]);
    }
    let M = tree_max(lid.x, peak);
    var acc = 0.0;
    if (!nonfinite(M) && M > 0.0) {
        for (var k = lid.x; k < chunks; k = k + 256u) {
            let r = div_pow2(x0[base + k * 2u], M);
            acc = acc + x0[base + k * 2u + 1u] * (r * r);
        }
    }
    let total_ssq_u = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        let nf = f32(pw(2u));
        let mom = pf(3u);
        let eps = pf(4u);
        var invstd = 0.0;
        var new_rv = 0.0;
        if (nonfinite(M) || nonfinite(total_ssq_u)) {
            raise();
        } else if (M == 0.0) {
            if (nonfinite(eps) || !(eps > 0.0)) {
                raise();
            }
            invstd = 1.0 / sqrt(eps);
            new_rv = (1.0 - mom) * x1[c];
        } else {
            // M is the largest chunk's power of two (bn_var_partial).
            let denom_u = total_ssq_u / nf + div_pow2(div_pow2(eps, M), M);
            if (M < 1.0 && nonfinite(denom_u) && !nonfinite(eps) && eps > 0.0) {
                // eps / M^2 overflowed: the variance (below 16 M^2) is
                // negligible next to eps here, so form var + eps unscaled.
                invstd = 1.0 / sqrt(gen_rescale3(total_ssq_u / nf, M, M) + eps);
            } else {
                if (nonfinite(denom_u) || !(denom_u > 0.0)) {
                    raise();
                }
                invstd = div_pow2(1.0 / sqrt(denom_u), M);
            }
            let var_u_scaled = total_ssq_u / (nf - 1.0);
            // Fast math reassociates the products into M * M, which
            // overflows once M reaches 2^64; from 2^63 up they are formed
            // in the extended-range float, below it as before.
            let rv_u = mom * var_u_scaled;
            let rv_new = select(
                (rv_u * M) * M,
                gen_rescale3(rv_u, M, M),
                bitcast<u32>(M) >= 0x5f000000u,
            );
            new_rv = (1.0 - mom) * x1[c] + rv_new;
        }
        report(invstd);
        report(new_rv);
        y0[c] = invstd;
        y1[c] = new_rv;
    }
}

// Eval stats: words 0 channels, 1 eps bits.
// x0 = running_mean, x1 = running_var. y0 = saved_mean, y1 = saved_invstd.
@compute @workgroup_size(256, 1, 1)
fn bn_eval_stats(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg) * 256u + lid.x;
    if (c >= pw(0u)) { return; }
    let rm = x0[c];
    let denom = x1[c] + pf(1u);
    if (nonfinite(denom) || !(denom > 0.0)) {
        raise();
    }
    let invstd = 1.0 / sqrt(denom);
    report(rm);
    report(invstd);
    y0[c] = rm;
    y1[c] = invstd;
}

// Words: 0 total, 1 channels, 2 spatial.
// x0 = x, x1 = saved_mean, x2 = saved_invstd, x3 = weight, x4 = bias. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn bn_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let ch = pw(1u);
    let sp = pw(2u);
    let c = (i / sp) % ch;
    let v = (x0[i] - x1[c]) * x2[c] * x3[c] + x4[c];
    report(v);
    y0[i] = v;
}

// BatchNorm backward partials: words 0 batch, 1 channels, 2 spatial, 3 chunks.
// x0 = x, x1 = dy, x2 = saved_mean, x3 = saved_invstd.
// y0 = part_dy [C, chunks], y1 = part_dxhat [C, chunks].
@compute @workgroup_size(256, 1, 1)
fn bn_bwd_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    let mean = x2[c];
    let invstd = x3[c];
    var s_dy = 0.0;
    var s_dxhat = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        let off = (img * ch + c) * sp + s;
        let g = x1[off];
        let xhat = (x0[off] - mean) * invstd;
        s_dy = s_dy + g;
        s_dxhat = s_dxhat + g * xhat;
    }
    let r_dy = tree_sum(lid.x, s_dy);
    let r_dxhat = tree_sum(lid.x, s_dxhat);
    if (lid.x == 0u) {
        y0[c * chunks + chunk] = r_dy;
        y1[c * chunks + chunk] = r_dxhat;
    }
}

// Words: 0 channels, 1 chunks.
// x0 = part_dy [C, chunks], x1 = part_dxhat [C, chunks].
// y0 = db [C], y1 = dw [C], y2 = packed [2 * C] (db then dw).
@compute @workgroup_size(256, 1, 1)
fn bn_bwd_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg);
    let ch = pw(0u);
    if (c >= ch) { return; }
    let chunks = pw(1u);
    let base = c * chunks;
    var s0 = 0.0;
    var s1 = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        s0 = s0 + x0[base + k];
        s1 = s1 + x1[base + k];
    }
    let db = tree_sum(lid.x, s0);
    let dw = tree_sum(lid.x, s1);
    if (lid.x == 0u) {
        report(db);
        report(dw);
        y0[c] = db;
        y1[c] = dw;
        y2[c] = db;
        y2[ch + c] = dw;
    }
}

// Words: 0 total, 1 channels, 2 spatial, 3 count (N*S), 4 training (0/1).
// x0 = x, x1 = dy, x2 = weight, x3 = saved_mean, x4 = saved_invstd, x5 = packed [2*C].
// y0 = dx.
@compute @workgroup_size(256, 1, 1)
fn bn_bwd_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let ch = pw(1u);
    let sp = pw(2u);
    let c = (i / sp) % ch;
    let invstd = x4[c];
    let scale = x2[c] * invstd;
    var v: f32;
    if (pw(4u) != 0u) {
        let xhat = (x0[i] - x3[c]) * invstd;
        let sum_dy = x5[c];
        let sum_dxhat = x5[ch + c];
        let inv_n = 1.0 / f32(pw(3u));
        v = (x1[i] - (sum_dy + xhat * sum_dxhat) * inv_n) * scale;
    } else {
        v = x1[i] * scale;
    }
    report(v);
    y0[i] = v;
}

// ---- GroupNorm ([N, G, C_per_G * S]) ----
// Each (n, g) is one contiguous row of length group_size = (C / G) * S.
// Words: 0 ng (N*G), 1 group_size, 2 chunks. Grid: (chunks, ng, 1).
// y0 = part [2, ng, chunks]: each chunk's sum of x, then its sum of x * 2^-k
// with k = sum_shift(group_size) (summed again only for a chunk whose sum
// overflowed), which gn_mean_finish uses only when the group's sum of x
// overflowed.

@compute @workgroup_size(256, 1, 1)
fn gn_sum_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = pw(0u);
    let gs = pw(1u);
    let chunks = pw(2u);
    let chunk = wg.x;
    let row = wg.y;
    if (row >= ng || chunk >= chunks) { return; }
    let per = (gs + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, gs);
    let base = row * gs;
    var acc = 0.0;
    for (var j = lo + lid.x; j < hi; j = j + 256u) {
        acc = acc + x0[base + j];
    }
    let sum = tree_sum(lid.x, acc);
    // sum * 2^-k is exact unless the sum overflowed (or the scaled sum
    // flushes, where it is negligible next to any sum that overflowed).
    let down = ldexp(1.0, -sum_shift(gs));
    var sum_scaled = sum * down;
    if (lane0_flag(lid.x, nonfinite(sum))) {
        var acc_scaled = 0.0;
        for (var j = lo + lid.x; j < hi; j = j + 256u) {
            acc_scaled = acc_scaled + x0[base + j] * down;
        }
        sum_scaled = tree_sum(lid.x, acc_scaled);
    }
    if (lid.x == 0u) {
        y0[row * chunks + chunk] = sum;
        y0[(ng + row) * chunks + chunk] = sum_scaled;
    }
}

// Words: 0 ng, 1 chunks, 2 group_size. x0 = part [2, ng, chunks]. y0 = mean [ng].
// A group of large finite values whose f32 sum overflows takes its mean from
// the sums scaled by 2^-k (see sum_shift), scaled back; a non-finite x leaves
// both sums non-finite.
@compute @workgroup_size(256, 1, 1)
fn gn_mean_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    let ng = pw(0u);
    if (row >= ng) { return; }
    let chunks = pw(1u);
    let base = row * chunks;
    let scaled_base = (ng + row) * chunks;
    var acc = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        acc = acc + x0[base + k];
    }
    let sum = tree_sum(lid.x, acc);
    var m = sum / f32(pw(2u));
    if (lane0_flag(lid.x, nonfinite(m))) {
        var acc_scaled = 0.0;
        for (var k = lid.x; k < chunks; k = k + 256u) {
            acc_scaled = acc_scaled + x0[scaled_base + k];
        }
        let sum_scaled = tree_sum(lid.x, acc_scaled);
        m = ldexp(sum_scaled / f32(pw(2u)), sum_shift(pw(2u)));
    }
    if (lid.x == 0u) {
        report(m);
        y0[row] = m;
    }
}

// Words: 0 ng, 1 group_size, 2 chunks. x0 = x, x1 = mean [ng]. y0 = part [ng, chunks, 2] of (scale, scaled_sum_sq).
@compute @workgroup_size(256, 1, 1)
fn gn_var_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = pw(0u);
    let gs = pw(1u);
    let chunks = pw(2u);
    let chunk = wg.x;
    let row = wg.y;
    if (row >= ng || chunk >= chunks) { return; }
    let per = (gs + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, gs);
    let base = row * gs;
    let mean = x1[row];
    if (lid.x == 0u) {
        report(mean);
    }
    var peak = 0.0;
    for (var j = lo + lid.x; j < hi; j = j + 256u) {
        let d = x0[base + j] - mean;
        report(d);
        peak = max(peak, abs(d));
    }
    // As in bn_var_partial: pow2_scale's power of two at most max |d|.
    var scale = tree_max(lid.x, peak);
    var acc = 0.0;
    if (!nonfinite(scale) && scale > 0.0) {
        let ps = pow2_scale(scale);
        scale = ps.x;
        for (var j = lo + lid.x; j < hi; j = j + 256u) {
            let d = (x0[base + j] - mean) * ps.y;
            acc = acc + d * d;
        }
    }
    let sum = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        let out_idx = (row * chunks + chunk) * 2u;
        y0[out_idx] = scale;
        y0[out_idx + 1u] = sum;
    }
}

// Words: 0 ng, 1 chunks, 2 group_size, 3 eps bits. x0 = part [ng, chunks, 2] of (scale, scaled_sum_sq).
// y0 = rstd [3, ng]: the f32 rstd (what the backward kernels read), then the
// (r, m) pair gn_apply scales by, rstd = r / m. m is 1 and r the rstd unless
// the f32 rstd fell below the normal range (a group whose max |x - mean| is
// past about 1e38), where gn_apply forms (x - mean) / m * r instead (m is a
// power of two, so div_pow2 divides by it exactly).
@compute @workgroup_size(256, 1, 1)
fn gn_rstd_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    let ng = pw(0u);
    if (row >= ng) { return; }
    let chunks = pw(1u);
    let base = row * chunks * 2u;
    var peak = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        peak = max(peak, x0[base + k * 2u]);
    }
    let M = tree_max(lid.x, peak);
    var acc = 0.0;
    if (!nonfinite(M) && M > 0.0) {
        for (var k = lid.x; k < chunks; k = k + 256u) {
            let r = div_pow2(x0[base + k * 2u], M);
            acc = acc + x0[base + k * 2u + 1u] * (r * r);
        }
    }
    let total_ssq_u = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        let eps = pf(3u);
        var r = 0.0;
        var r_apply = 0.0;
        var m_apply = 1.0;
        if (nonfinite(M) || nonfinite(total_ssq_u)) {
            raise();
        } else if (M == 0.0) {
            if (nonfinite(eps) || !(eps > 0.0)) {
                raise();
            }
            r = 1.0 / sqrt(eps);
            r_apply = r;
        } else {
            // M is the largest chunk's power of two (gn_var_partial).
            let denom_u = total_ssq_u / f32(pw(2u)) + div_pow2(div_pow2(eps, M), M);
            if (M < 1.0 && nonfinite(denom_u) && !nonfinite(eps) && eps > 0.0) {
                // eps / M^2 overflowed: the variance (below 16 M^2) is
                // negligible next to eps here, so form var + eps unscaled.
                r = 1.0 / sqrt(gen_rescale3(total_ssq_u / f32(pw(2u)), M, M) + eps);
                r_apply = r;
            } else {
                if (nonfinite(denom_u) || !(denom_u > 0.0)) {
                    raise();
                }
                let r_u = 1.0 / sqrt(denom_u);
                r = div_pow2(r_u, M);
                r_apply = r;
                if ((bitcast<u32>(r) & 0x7f800000u) == 0u) {
                    r_apply = r_u;
                    m_apply = M;
                }
            }
        }
        report(r);
        y0[row] = r;
        y0[ng + row] = r_apply;
        y0[2u * ng + row] = m_apply;
    }
}

// Words: 0 total, 1 channels, 2 spatial, 3 group_size, 4 ng.
// x0 = x, x1 = mean [ng], x2 = rstd [3, ng] (see gn_rstd_finish), x3 = weight [C], x4 = bias [C]. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn gn_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let ch = pw(1u);
    let sp = pw(2u);
    let gs = pw(3u);
    let ng = pw(4u);
    let c = (i / sp) % ch;
    let row = i / gs;
    let d = x0[i] - x1[row];
    // The f32 rstd is zero only where gn_rstd_finish stored a rescaled
    // (r, m) pair (or where it faulted, with m = 1 and r = 0), so the
    // ordinary group reads nothing beyond it.
    let r = x2[row];
    var xhat: f32;
    if (r != 0.0) {
        xhat = d * r;
    } else {
        xhat = div_pow2(d, x2[2u * ng + row]) * x2[ng + row];
    }
    let v = xhat * x3[c] + x4[c];
    report(v);
    y0[i] = v;
}

// GroupNorm backward group partials.
// Words: 0 ng, 1 group_size, 2 chunks, 3 channels, 4 spatial.
// x0 = x, x1 = dy, x2 = weight [C], x3 = mean [ng], x4 = rstd [ng].
// y0 = part_a [ng, chunks], y1 = part_b [ng, chunks].
@compute @workgroup_size(256, 1, 1)
fn gn_bwd_group_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = pw(0u);
    let gs = pw(1u);
    let chunks = pw(2u);
    let ch = pw(3u);
    let sp = pw(4u);
    let chunk = wg.x;
    let row = wg.y;
    if (row >= ng || chunk >= chunks) { return; }
    let per = (gs + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, gs);
    let base = row * gs;
    let mean = x3[row];
    let rstd = x4[row];
    var sa = 0.0;
    var sb = 0.0;
    for (var j = lo + lid.x; j < hi; j = j + 256u) {
        let idx = base + j;
        let c = (idx / sp) % ch;
        let dxhat = x1[idx] * x2[c];
        let xhat = (x0[idx] - mean) * rstd;
        sa = sa + dxhat;
        sb = sb + dxhat * xhat;
    }
    let ra = tree_sum(lid.x, sa);
    let rb = tree_sum(lid.x, sb);
    if (lid.x == 0u) {
        y0[row * chunks + chunk] = ra;
        y1[row * chunks + chunk] = rb;
    }
}

// Words: 0 ng, 1 chunks.
// x0 = part_a [ng, chunks], x1 = part_b [ng, chunks]. y0 = packed [2 * ng].
@compute @workgroup_size(256, 1, 1)
fn gn_bwd_group_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    let ng = pw(0u);
    if (row >= ng) { return; }
    let chunks = pw(1u);
    let base = row * chunks;
    var sa = 0.0;
    var sb = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        sa = sa + x0[base + k];
        sb = sb + x1[base + k];
    }
    let a = tree_sum(lid.x, sa);
    let b = tree_sum(lid.x, sb);
    if (lid.x == 0u) {
        y0[row] = a;
        y0[ng + row] = b;
    }
}

// Words: 0 total, 1 channels, 2 spatial, 3 group_size, 4 ng.
// x0 = x, x1 = dy, x2 = weight [C], x3 = mean [ng], x4 = rstd [ng], x5 = packed [2 * ng].
// y0 = dx.
@compute @workgroup_size(256, 1, 1)
fn gn_bwd_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let ch = pw(1u);
    let sp = pw(2u);
    let gs = pw(3u);
    let ng = pw(4u);
    let c = (i / sp) % ch;
    let row = i / gs;
    let rstd = x4[row];
    let xhat = (x0[i] - x3[row]) * rstd;
    let dxhat = x1[i] * x2[c];
    let a = x5[row];
    let b = x5[ng + row];
    let v = (dxhat - (a + xhat * b) / f32(gs)) * rstd;
    report(v);
    y0[i] = v;
}

// GroupNorm backward channel partials for dw, db.
// Words: 0 batch, 1 channels, 2 spatial, 3 chunks, 4 c_per_g, 5 groups.
// x0 = x, x1 = dy, x2 = mean [N*G], x3 = rstd [N*G].
// y0 = part_dw [C, chunks], y1 = part_db [C, chunks].
@compute @workgroup_size(256, 1, 1)
fn gn_bwd_chan_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let cpg = pw(4u);
    let groups = pw(5u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let g = c / cpg;
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    var s_dw = 0.0;
    var s_db = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        let off = (img * ch + c) * sp + s;
        let ng = img * groups + g;
        let dy = x1[off];
        let xhat = (x0[off] - x2[ng]) * x3[ng];
        s_dw = s_dw + dy * xhat;
        s_db = s_db + dy;
    }
    let r_dw = tree_sum(lid.x, s_dw);
    let r_db = tree_sum(lid.x, s_db);
    if (lid.x == 0u) {
        y0[c * chunks + chunk] = r_dw;
        y1[c * chunks + chunk] = r_db;
    }
}

// Words: 0 channels, 1 chunks.
// x0 = part_dw [C, chunks], x1 = part_db [C, chunks]. y0 = dw [C], y1 = db [C].
@compute @workgroup_size(256, 1, 1)
fn chan_pair_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg);
    if (c >= pw(0u)) { return; }
    let chunks = pw(1u);
    let base = c * chunks;
    var s0 = 0.0;
    var s1 = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        s0 = s0 + x0[base + k];
        s1 = s1 + x1[base + k];
    }
    let r0 = tree_sum(lid.x, s0);
    let r1 = tree_sum(lid.x, s1);
    if (lid.x == 0u) {
        report(r0);
        report(r1);
        y0[c] = r0;
        y1[c] = r1;
    }
}

// ---- ChannelLayerNorm ([N, C, H, W], normalize across C at each (n, s)) ----
// Words: 0 rows (N*S), 1 channels (C), 2 eps bits, 3 width, 4 spatial (S).
// x0 = x, x1 = weight [C], x2 = bias [C]. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn cln_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let ch = pw(1u);
    let width = pw(3u);
    let sp = pw(4u);
    let s = seg_of(wg, nwg, lid.x);
    let img = s.row / sp;
    let pos = s.row - img * sp;
    let img_base = img * ch * sp + pos;
    let mean = row_mean(lid.x, s, img_base, sp, ch);
    let rs = strided_rstd(lid.x, s, img_base, sp, ch, mean, true);
    if (!s.live) { return; }
    if (rs.y == 1.0) {
        for (var c = s.at; c < ch; c = c + width) {
            let off = img_base + c * sp;
            let v = (x0[off] - mean) * rs.x * x1[c] + x2[c];
            report(v);
            y0[off] = v;
        }
    } else {
        for (var c = s.at; c < ch; c = c + width) {
            let off = img_base + c * sp;
            let v = rstd_apply(x0[off] - mean, rs) * x1[c] + x2[c];
            report(v);
            y0[off] = v;
        }
    }
}

// ChannelLayerNorm backward (dx + saved mean/rstd per (n, s)).
// Words: 0 rows (N*S), 1 channels (C), 2 eps bits, 3 width, 4 spatial (S).
// x0 = x, x1 = weight [C], x2 = dy. y0 = dx, y1 = mean [N*S], y2 = rstd [N*S].
@compute @workgroup_size(256, 1, 1)
fn cln_bwd_pos(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let ch = pw(1u);
    let width = pw(3u);
    let sp = pw(4u);
    let s = seg_of(wg, nwg, lid.x);
    let img = s.row / sp;
    let pos = s.row - img * sp;
    let img_base = img * ch * sp + pos;
    let mean = row_mean(lid.x, s, img_base, sp, ch);
    let rstd = rstd_value(strided_rstd(lid.x, s, img_base, sp, ch, mean, true));
    var sum_dxhat = 0.0;
    var sum_dxhat_xhat = 0.0;
    if (s.live) {
        for (var c = s.at; c < ch; c = c + width) {
            let off = img_base + c * sp;
            let dxhat = x2[off] * x1[c];
            let xhat = (x0[off] - mean) * rstd;
            sum_dxhat = sum_dxhat + dxhat;
            sum_dxhat_xhat = sum_dxhat_xhat + dxhat * xhat;
        }
    }
    let m1 = seg_sum(lid.x, width, sum_dxhat) / f32(ch);
    let m2 = seg_sum(lid.x, width, sum_dxhat_xhat) / f32(ch);
    if (!s.live) { return; }
    for (var c = s.at; c < ch; c = c + width) {
        let off = img_base + c * sp;
        let dxhat = x2[off] * x1[c];
        let xhat = (x0[off] - mean) * rstd;
        let v = (dxhat - m1 - xhat * m2) * rstd;
        report(v);
        y0[off] = v;
    }
    if (s.at == 0u) {
        y1[s.row] = mean;
        y2[s.row] = rstd;
    }
}

// ChannelLayerNorm backward channel partials for dw, db.
// Words: 0 batch, 1 channels, 2 spatial, 3 chunks.
// x0 = x, x1 = dy, x2 = mean [N*S], x3 = rstd [N*S].
// y0 = part_dw [C, chunks], y1 = part_db [C, chunks].
@compute @workgroup_size(256, 1, 1)
fn cln_bwd_chan_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    var s_dw = 0.0;
    var s_db = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        let off = (img * ch + c) * sp + s;
        let dy = x1[off];
        let xhat = (x0[off] - x2[idx]) * x3[idx];
        s_dw = s_dw + dy * xhat;
        s_db = s_db + dy;
    }
    let r_dw = tree_sum(lid.x, s_dw);
    let r_db = tree_sum(lid.x, s_db);
    if (lid.x == 0u) {
        y0[c * chunks + chunk] = r_dw;
        y1[c * chunks + chunk] = r_db;
    }
}
