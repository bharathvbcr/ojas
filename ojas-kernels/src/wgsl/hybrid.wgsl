// Qwen3.5 hybrid-layer kernels: the depthwise causal conv with SiLU, gated
// RMSNorm, and partial RoPE. Words and bindings are per entry point; no entry
// binds more than seven data buffers (eight storage buffers with the fault
// words, the WebGPU default). Every operand value read is checked finite, as
// the CPU refuses a non-finite operand, and every output goes through report.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> x3: array<f32>;
@group(0) @binding(6) var<storage, read_write> y0: array<f32>;
@group(0) @binding(7) var<storage, read_write> y1: array<f32>;
@group(0) @binding(8) var<storage, read_write> y2: array<f32>;
@group(0) @binding(9) var<storage, read> u0: array<u32>;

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

fn silu_of(a: f32) -> f32 { return a * sigmoid(a); }

// d silu / d a, in the CPU's expression.
fn silu_slope(a: f32) -> f32 {
    let s = sigmoid(a);
    return s * (1.0 + a * (1.0 - s));
}

// ---- causal conv1d + SiLU. Words: 0 elements (B*T*C), 1 time, 2 channels,
// 3 width. Lane i is (row = i / C, c = i % C), row = b * T + t. Taps j
// ascend; input before time 0 is zero (the CPU's order).

// The pre-activation at lane i. x = x0, weight = x1 [C, K].
fn conv_pre(i: u32) -> f32 {
    let time = pw(1u);
    let channels = pw(2u);
    let width = pw(3u);
    let row = i / channels;
    let c = i % channels;
    let t = row % time;
    let first = row - t;
    var acc = 0.0;
    for (var j = 0u; j < width; j = j + 1u) {
        let w = x1[c * width + j];
        report(w);
        if (t + j >= width - 1u) {
            let v = x0[(first + t + j - (width - 1u)) * channels + c];
            report(v);
            acc = acc + w * v;
        }
    }
    return acc;
}

// x0 = x, x1 = weight. y0 = silu(conv).
@compute @workgroup_size(256, 1, 1)
fn conv1d_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    put0(i, silu_of(conv_pre(i)));
}

// x0 = x, x1 = weight, x2 = grad_output. y0 = da = gy * silu'(pre).
@compute @workgroup_size(256, 1, 1)
fn conv1d_dpre(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let gy = x2[i];
    report(gy);
    put0(i, gy * silu_slope(conv_pre(i)));
}

// x0 = da, x1 = weight. y0 = gx[b, s, c] = sum_j w[c, j] * da[b, s + (K - 1) - j, c].
@compute @workgroup_size(256, 1, 1)
fn conv1d_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let time = pw(1u);
    let channels = pw(2u);
    let width = pw(3u);
    let row = i / channels;
    let c = i % channels;
    let s = row % time;
    let first = row - s;
    var acc = 0.0;
    for (var j = 0u; j < width; j = j + 1u) {
        let t = s + (width - 1u) - j;
        if (t < time) {
            acc = acc + x1[c * width + j] * x0[(first + t) * channels + c];
        }
    }
    put0(i, acc);
}

// Words: 0 elements (C*K), 1 time, 2 channels, 3 width, 4 batch.
// x0 = da, x1 = x. y0 = gw[c, j] = sum over (b, t) ascending of
// da[b, t, c] * x[b, t + j - (K - 1), c]. Lane i is (j = i / C, c = i % C), so
// neighbouring lanes read neighbouring channels; it writes gw[c * K + j].
@compute @workgroup_size(256, 1, 1)
fn conv1d_dw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let time = pw(1u);
    let channels = pw(2u);
    let width = pw(3u);
    let j = i / channels;
    let c = i % channels;
    var acc = 0.0;
    for (var b = 0u; b < pw(4u); b = b + 1u) {
        for (var t = 0u; t < time; t = t + 1u) {
            if (t + j >= width - 1u) {
                let src = t + j - (width - 1u);
                acc = acc + x0[(b * time + t) * channels + c] * x1[(b * time + src) * channels + c];
            }
        }
    }
    report(acc);
    y0[c * width + j] = acc;
}

// ---- packed causal conv1d + SiLU (batch == 1, cu_seqlens in u0).
// Words: 0 elements, 1 time, 2 channels, 3 width, 4 num_segs.

fn cu_segment(pos: u32, num_segs: u32) -> vec2<u32> {
    var lo = 0u;
    var hi = num_segs;
    while (lo + 1u < hi) {
        let mid = (lo + hi) >> 1u;
        if (u0[mid] <= pos) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return vec2<u32>(u0[lo], u0[lo + 1u]);
}

fn conv_pre_packed(i: u32) -> f32 {
    let channels = pw(2u);
    let width = pw(3u);
    let num_segs = pw(4u);
    let t = i / channels;
    let c = i % channels;
    let seg = cu_segment(t, num_segs);
    let seg_start = seg.x;
    var acc = 0.0;
    for (var j = 0u; j < width; j = j + 1u) {
        let w = x1[c * width + j];
        report(w);
        if (t + j >= width - 1u) {
            let src = t + j - (width - 1u);
            if (src >= seg_start) {
                let v = x0[src * channels + c];
                report(v);
                acc = acc + w * v;
            }
        }
    }
    return acc;
}

// x0 = x, x1 = weight, u0 = cu_seqlens. y0 = silu(conv_packed).
@compute @workgroup_size(256, 1, 1)
fn conv1d_packed_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    put0(i, silu_of(conv_pre_packed(i)));
}

// x0 = x, x1 = weight, x2 = grad_output, u0 = cu_seqlens. y0 = da.
@compute @workgroup_size(256, 1, 1)
fn conv1d_packed_dpre(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let gy = x2[i];
    report(gy);
    put0(i, gy * silu_slope(conv_pre_packed(i)));
}

// x0 = da, x1 = weight, u0 = cu_seqlens. y0 = gx.
@compute @workgroup_size(256, 1, 1)
fn conv1d_packed_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let channels = pw(2u);
    let width = pw(3u);
    let num_segs = pw(4u);
    let s = i / channels;
    let c = i % channels;
    let seg = cu_segment(s, num_segs);
    let seg_end = seg.y;
    var acc = 0.0;
    for (var j = 0u; j < width; j = j + 1u) {
        let t = s + (width - 1u) - j;
        if (t < seg_end) {
            acc = acc + x1[c * width + j] * x0[t * channels + c];
        }
    }
    put0(i, acc);
}

// Words: 0 elements (C*K), 1 time, 2 channels, 3 width, 4 num_segs.
// x0 = da, x1 = x, u0 = cu_seqlens. y0 = gw.
@compute @workgroup_size(256, 1, 1)
fn conv1d_packed_dw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let channels = pw(2u);
    let width = pw(3u);
    let num_segs = pw(4u);
    let j = i / channels;
    let c = i % channels;
    var acc = 0.0;
    for (var seg = 0u; seg < num_segs; seg = seg + 1u) {
        let seg_start = u0[seg];
        let seg_end = u0[seg + 1u];
        for (var t = seg_start; t < seg_end; t = t + 1u) {
            if (t + j >= width - 1u) {
                let src = t + j - (width - 1u);
                if (src >= seg_start) {
                    acc = acc + x0[t * channels + c] * x1[src * channels + c];
                }
            }
        }
    }
    report(acc);
    y0[c * width + j] = acc;
}

// ---- gated RMSNorm. Words: 0 rows, 1 dim, 2 eps bits. One workgroup a row,
// 256 lanes striding the columns, the row's sum of squares by tree_sum.
// rstd = 1 / sqrt(mean(x^2) + eps) as the CPU forms it; a non-positive or
// non-finite denominator raises the fault bit.

// The row's rstd. x = x0.
fn gated_rstd(lane: u32, row: u32, dim: u32) -> f32 {
    var acc = 0.0;
    let base = row * dim;
    for (var c = lane; c < dim; c = c + 256u) {
        let v = x0[base + c];
        report(v);
        acc = acc + v * v;
    }
    let sum_sq = tree_sum(lane, acc);
    let denom = sum_sq / f32(dim) + pf(2u);
    if (lane == 0u && (nonfinite(denom) || !(denom > 0.0))) {
        raise();
    }
    return 1.0 / sqrt(denom);
}

// x0 = x, x1 = gate, x2 = weight. y0 = (w * (x * rstd)) * silu(gate).
@compute @workgroup_size(256, 1, 1)
fn gated_rms_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let r = gated_rstd(lid.x, row, dim);
    let base = row * dim;
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = x1[base + c];
        let w = x2[c];
        report(z);
        report(w);
        put0(base + c, (w * (x0[base + c] * r)) * silu_of(z));
    }
}

// x0 = x, x1 = gate, x2 = weight, x3 = grad_output. y0 = dx, y1 = dgate,
// y2 = rstd per row. With n = x * rstd, dn = (gy * w) * silu(gate):
// dx = rstd * (dn - n * mean(dn * n)), dgate = ((gy * w) * n) * silu'(gate).
@compute @workgroup_size(256, 1, 1)
fn gated_rms_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let r = gated_rstd(lid.x, row, dim);
    let base = row * dim;
    var acc = 0.0;
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = x1[base + c];
        let w = x2[c];
        let gy = x3[base + c];
        report(z);
        report(w);
        report(gy);
        let dn = (gy * w) * silu_of(z);
        acc = acc + dn * (x0[base + c] * r);
    }
    let mean = tree_sum(lid.x, acc) / f32(dim);
    for (var c = lid.x; c < dim; c = c + 256u) {
        let z = x1[base + c];
        let gw = x3[base + c] * x2[c];
        let n = x0[base + c] * r;
        put0(base + c, r * ((gw * silu_of(z)) - n * mean));
        put1(base + c, (gw * n) * silu_slope(z));
    }
    if (lid.x == 0u) { y2[row] = r; }
}

// Words: 0 elements, 1 dim. x0 = grad_output, x1 = gate, x2 = x, x3 = rstd per
// row. y0 = (gy * (x * rstd)) * silu(gate): the CPU's own dweight term, in its
// association (no gy * silu intermediate the CPU never forms), which the host
// sums over rows with a plain column sum.
@compute @workgroup_size(256, 1, 1)
fn gated_dw_term(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let n = x2[i] * x3[i / pw(1u)];
    put0(i, (x0[i] * n) * silu_of(x1[i]));
}

// ---- partial RoPE. Words: 0 elements (rows * dim), 1 dim, 2 rotary, 3 heads,
// 4 time, 5 flags (bit 0: 0 forward / 1 backward; bit 1: 0 [time, rotary] / 2 [batch, time, rotary]).
// x0 = x or grad_output, x1 = cos, x2 = sin. One lane per element: columns past
// rotary copy, the others compute their pair's half in the CPU's expressions.
@compute @workgroup_size(256, 1, 1)
fn rope_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dim = pw(1u);
    let rotary = pw(2u);
    let half = rotary / 2u;
    let row = i / dim;
    let col = i % dim;
    let own = x0[i];
    report(own);
    if (col >= rotary) {
        put0(i, own);
    } else {
        let flags = pw(5u);
        let direction = flags & 1u;
        var coeff = ((row / pw(3u)) % pw(4u)) * rotary;
        if ((flags & 2u) != 0u) {
            coeff = (row / pw(3u)) * rotary;
        }
        if (col < half) {
            let b = x0[i + half];
            let c1 = x1[coeff + col];
            let s1 = x2[coeff + col];
            let s2 = x2[coeff + col + half];
            report(c1);
            report(s1);
            report(s2);
            if (direction == 0u) {
                put0(i, own * c1 + (-b) * s1);
            } else {
                put0(i, own * c1 + b * s2);
            }
        } else {
            let a = x0[i - half];
            let c2 = x1[coeff + col];
            let s2 = x2[coeff + col];
            let s1 = x2[coeff + col - half];
            report(c2);
            report(s2);
            report(s1);
            if (direction == 0u) {
                put0(i, own * c2 + a * s2);
            } else {
                put0(i, -a * s1 + own * c2);
            }
        }
    }
}
