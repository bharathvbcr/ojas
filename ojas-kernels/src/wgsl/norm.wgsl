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

fn row_rstd(lane: u32, s: Seg, dim: u32) -> f32 {
    let width = pw(3u);
    var acc = 0.0;
    if (s.live) {
        let base = s.row * dim;
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            acc = acc + v * v;
        }
    }
    let sum_sq = seg_sum(lane, width, acc);
    let denom = sum_sq / f32(dim) + pf(2u);
    if (s.live && s.at == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    return 1.0 / sqrt(denom);
}

// x0 = x, x1 = weight. y0 = y.
@compute @workgroup_size(256, 1, 1)
fn rms_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let s = seg_of(wg, nwg, lid.x);
    let rstd = row_rstd(lid.x, s, dim);
    if (!s.live) { return; }
    let base = s.row * dim;
    for (var c = s.at; c < dim; c = c + pw(3u)) {
        let v = x0[base + c] * rstd * x1[c];
        report(v);
        y0[base + c] = v;
    }
}

// x0 = x, x1 = weight, x2 = grad_output. y0 = grad_x, y1 = rstd per row.
@compute @workgroup_size(256, 1, 1)
fn rms_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let rstd = row_rstd(lid.x, s, dim);
    let base = s.row * dim;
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

// LayerNorm forward. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = input, x1 = weight, x2 = bias. y0 = output.
@compute @workgroup_size(256, 1, 1)
fn ln_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var sum = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            sum = sum + v;
        }
    }
    let mean = seg_sum(lid.x, width, sum) / f32(dim);
    var sq = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let d = x0[base + c] - mean;
            sq = sq + d * d;
        }
    }
    let var_val = seg_sum(lid.x, width, sq) / f32(dim);
    let denom = var_val + pf(2u);
    if (s.live && s.at == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    let rstd = 1.0 / sqrt(denom);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let w = x1[c];
        let b = x2[c];
        report(w);
        report(b);
        let v = (x0[base + c] - mean) * rstd * w + b;
        report(v);
        y0[base + c] = v;
    }
}

// LayerNorm backward row pass. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = input, x1 = weight, x2 = grad_output.
// y0 = grad_x, y1 = [rows * 2] storing (mean, rstd) per row for grad_weight.
@compute @workgroup_size(256, 1, 1)
fn ln_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var sum = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            sum = sum + v;
        }
    }
    let mean = seg_sum(lid.x, width, sum) / f32(dim);
    var sq = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let d = x0[base + c] - mean;
            sq = sq + d * d;
        }
    }
    let var_val = seg_sum(lid.x, width, sq) / f32(dim);
    let denom = var_val + pf(2u);
    if (s.live && s.at == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    let rstd = 1.0 / sqrt(denom);
    var acc_g = 0.0;
    var acc_gx = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let w = x1[c];
            let g = x2[base + c];
            report(w);
            report(g);
            let dxhat = g * w;
            let xhat = (x0[base + c] - mean) * rstd;
            acc_g = acc_g + dxhat;
            acc_gx = acc_gx + dxhat * xhat;
        }
    }
    let mean_g = seg_sum(lid.x, width, acc_g) / f32(dim);
    let mean_gx = seg_sum(lid.x, width, acc_gx) / f32(dim);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let dxhat = x2[base + c] * x1[c];
        let xhat = (x0[base + c] - mean) * rstd;
        let v = (dxhat - mean_g - xhat * mean_gx) * rstd;
        report(v);
        y0[base + c] = v;
    }
    if (s.at == 0u) {
        y1[2u * s.row] = mean;
        y1[2u * s.row + 1u] = rstd;
    }
}

// Softmax forward over the last axis. Words: 0 rows, 1 dim, 2 unused, 3 width.
// x0 = input, y0 = output.
@compute @workgroup_size(256, 1, 1)
fn softmax_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var local_max = -3.4028234663852886e38;
    if (s.live) {
        local_max = x0[base];
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            local_max = max(local_max, v);
        }
    }
    let row_max = seg_max(lid.x, width, local_max);
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            acc = acc + exp(x0[base + c] - row_max);
        }
    }
    let row_sum = seg_sum(lid.x, width, acc);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let v = exp(x0[base + c] - row_max) / row_sum;
        report(v);
        y0[base + c] = v;
    }
}

// Softmax backward over the last axis. Words: 0 rows, 1 dim, 2 unused, 3 width.
// x0 = forward output (y), x1 = grad_output (g), y0 = grad_x = y * (g - sum(y * g)).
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
            let p = x0[base + c];
            let g = x1[base + c];
            report(p);
            report(g);
            acc = acc + p * g;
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

// L2 normalize forward. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = x, y0 = x / max(||x||_2, eps).
@compute @workgroup_size(256, 1, 1)
fn l2_norm_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let eps = pf(2u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var acc = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            acc = acc + v * v;
        }
    }
    let sum_sq = seg_sum(lid.x, width, acc);
    let denom = max(sqrt(sum_sq), eps);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let v = x0[base + c] / denom;
        report(v);
        y0[base + c] = v;
    }
}

// L2 normalize backward. Words: 0 rows, 1 dim, 2 eps bits, 3 width.
// x0 = x, x1 = grad_output, y0 = grad_x.
@compute @workgroup_size(256, 1, 1)
fn l2_norm_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) * (256u / pw(3u)) >= pw(0u)) { return; }
    let dim = pw(1u);
    let eps = pf(2u);
    let width = pw(3u);
    let s = seg_of(wg, nwg, lid.x);
    let base = s.row * dim;
    var acc_sq = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let v = x0[base + c];
            report(v);
            acc_sq = acc_sq + v * v;
        }
    }
    let norm = sqrt(seg_sum(lid.x, width, acc_sq));
    var acc_dot = 0.0;
    if (s.live) {
        for (var c = s.at; c < dim; c = c + width) {
            let g = x1[base + c];
            report(g);
            if (norm > eps) {
                acc_dot = acc_dot + (x0[base + c] / norm) * g;
            }
        }
    }
    let dot = seg_sum(lid.x, width, acc_dot);
    if (!s.live) { return; }
    for (var c = s.at; c < dim; c = c + width) {
        let g = x1[base + c];
        var out = 0.0;
        if (norm <= eps) {
            out = g / eps;
        } else {
            out = (g - (x0[base + c] / norm) * dot) / norm;
        }
        report(out);
        y0[base + c] = out;
    }
}
