// Elementwise and per-row-of-heads kernels. One lane per element, 256 lanes a
// workgroup, groups folded into (x, y) so a large tensor stays inside the
// per-dimension dispatch limit. Word 0 is the lane count.
//
// x0..x3 are inputs and y0, y1 outputs. Each entry point's pipeline layout
// lists only the bindings that entry point uses.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> x3: array<f32>;
@group(0) @binding(6) var<storage, read_write> y0: array<f32>;
@group(0) @binding(7) var<storage, read_write> y1: array<f32>;
@group(0) @binding(8) var<storage, read> u0: array<u32>;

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

// Round to bf16 and widen back. Writes y0 directly: a NaN is a defined
// result, so this entry never calls report or raise.
@compute @workgroup_size(256, 1, 1)
fn round_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    y0[i] = bf16_round(x0[i]);
}

@compute @workgroup_size(256, 1, 1)
fn silu_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    put0(i, v * sigmoid(v));
}

// x0 = input, x1 = grad_output.
@compute @workgroup_size(256, 1, 1)
fn silu_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let s = sigmoid(v);
    put0(i, x1[i] * s * (1.0 + v * (1.0 - s)));
}

@compute @workgroup_size(256, 1, 1)
fn mul_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    put0(i, x0[i] * x1[i]);
}

// x0 = a, x1 = b, x2 = grad_output. y0 = grad_a, y1 = grad_b.
@compute @workgroup_size(256, 1, 1)
fn mul_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let g = x2[i];
    put0(i, g * x1[i]);
    put1(i, g * x0[i]);
}

@compute @workgroup_size(256, 1, 1)
fn add_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    put0(i, x0[i] + x1[i]);
}

// y0 = y1 = x2. x0 and x1 are read only for their checks: the backward of an
// add refuses a non-finite forward input like every other op (Metal's
// ojas_add_bwd).
@compute @workgroup_size(256, 1, 1)
fn add_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    report(x0[i]);
    report(x1[i]);
    let g = x2[i];
    report(g);
    y0[i] = g;
    y1[i] = g;
}

// y0 += x0, in place (accumulate_grad): the CPU's `acc + grad`.
@compute @workgroup_size(256, 1, 1)
fn add_inplace(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    put0(i, y0[i] + x0[i]);
}

// Reads x0 and raises the fault bit on a non-finite value. Writes nothing.
@compute @workgroup_size(256, 1, 1)
fn check_finite(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    report(x0[i]);
}

// y0 = x0 * word 1.
@compute @workgroup_size(256, 1, 1)
fn scale(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    put0(i, v * pf(1u));
}

// x0 = value, x1 = value0, x2 = [lambda].
@compute @workgroup_size(256, 1, 1)
fn vr_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let s = sigmoid(x2[0]);
    put0(i, (1.0 - s) * x0[i] + s * x1[i]);
}

// x0 = grad_output, x2 = [lambda]. y0 = grad_value, y1 = grad_value0.
@compute @workgroup_size(256, 1, 1)
fn vr_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let s = sigmoid(x2[0]);
    let g = x0[i];
    put0(i, (1.0 - s) * g);
    put1(i, s * g);
}

// Words: 0 rows*heads*head_dim, 1 heads, 2 head_dim.
// x0 = z [rows, heads] (x @ W^T), x1 = bias [heads], x2 = attn.
@compute @workgroup_size(256, 1, 1)
fn gate_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rh = i / pw(2u);
    let z = x0[rh] + x1[rh % pw(1u)];
    report(z);
    put0(i, x2[i] * sigmoid(z));
}

// gate_fwd, and y1 = the sigmoid [rows, heads] it multiplied by, written by
// the lane of each (row, head)'s first element. The same sigmoid of the same
// sum gate_bwd forms, so the saved backward reads exactly that value.
@compute @workgroup_size(256, 1, 1)
fn gate_fwd_save(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rh = i / pw(2u);
    let z = x0[rh] + x1[rh % pw(1u)];
    report(z);
    let g = sigmoid(z);
    put0(i, x2[i] * g);
    if (i % pw(2u) == 0u) { y1[rh] = g; }
}

// gate_bwd with g read from gate_fwd_save's y1 instead of recomputed: no
// logits, no bias. One lane per (row, head). Words: 0 rows*heads, 1 heads,
// 2 head_dim. x0 = saved sigmoid [rows, heads], x2 = attn, x3 = grad_output.
// y0 = grad_attn, y1 = grad_z.
@compute @workgroup_size(256, 1, 1)
fn gate_bwd_saved(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rh = lane_index(wg, nwg, lid);
    if (rh >= pw(0u)) { return; }
    let dh = pw(2u);
    let g = x0[rh];
    report(g);
    var grad_g = 0.0;
    let base = rh * dh;
    for (var d = 0u; d < dh; d = d + 1u) {
        let gy = x3[base + d];
        put0(base + d, gy * g);
        grad_g = grad_g + gy * x2[base + d];
    }
    put1(rh, grad_g * g * (1.0 - g));
}

// One lane per (row, head). Words: 0 rows*heads, 1 heads, 2 head_dim.
// x0 = z, x1 = bias, x2 = attn, x3 = grad_output.
// y0 = grad_attn (rows*heads*head_dim), y1 = grad_z (rows*heads).
@compute @workgroup_size(256, 1, 1)
fn gate_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rh = lane_index(wg, nwg, lid);
    if (rh >= pw(0u)) { return; }
    let dh = pw(2u);
    let z = x0[rh] + x1[rh % pw(1u)];
    report(z);
    let g = sigmoid(z);
    var grad_g = 0.0;
    let base = rh * dh;
    for (var d = 0u; d < dh; d = d + 1u) {
        let gy = x3[base + d];
        put0(base + d, gy * g);
        grad_g = grad_g + gy * x2[base + d];
    }
    put1(rh, grad_g * g * (1.0 - g));
}

// Half-split RoPE. One lane per (row, column < half).
// Words: 0 rows*half, 1 dim, 2 layout (0 same shape, 1 [time, dim] tables),
// 3 heads, 4 time, 5 direction (0 forward, 1 backward).
// x0 = x or grad_output, x1 = cos, x2 = sin.
@compute @workgroup_size(256, 1, 1)
fn rope(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let dim = pw(1u);
    let half = dim / 2u;
    let row = i / half;
    let col = i % half;
    var coeff = row * dim;
    if (pw(2u) == 1u) {
        coeff = ((row / pw(3u)) % pw(4u)) * dim;
    }
    let base = row * dim;
    let a = x0[base + col];
    let b = x0[base + col + half];
    let c1 = x1[coeff + col];
    let s1 = x2[coeff + col];
    let c2 = x1[coeff + col + half];
    let s2 = x2[coeff + col + half];
    if (pw(5u) == 0u) {
        put0(base + col, a * c1 + (-b) * s1);
        put0(base + col + half, b * c2 + a * s2);
    } else {
        put0(base + col, a * c1 + b * s2);
        put0(base + col + half, -a * s1 + b * c2);
    }
}

// Sigmoid, and the Qwen3.5 gated delta rule's log decay. Every input value read
// is checked finite, as the CPU refuses a non-finite operand, so an infinity
// that a saturating sigmoid would absorb still raises the op's fault bit.

// y0 = sigmoid(x0).
@compute @workgroup_size(256, 1, 1)
fn sigmoid_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    put0(i, sigmoid(v));
}

// x0 = input, x1 = grad_output. y0 = g * s(x) * s(-x): the CPU's form, which
// keeps the slope where s(x) rounds to 1 and 1 - s(x) to 0.
@compute @workgroup_size(256, 1, 1)
fn sigmoid_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let g = x1[i];
    report(v);
    report(g);
    put0(i, g * sigmoid(v) * sigmoid(-v));
}

// ln(1 + z) for z >= 0 as 2 atanh(z / (2 + z)), the odd series to t^15 (exact
// to f32 rounding for t <= 1/3, that is z <= 1), and ln(1 + z) itself above 1.
// WGSL has no log1p, and the log of 1.0 + z loses most of a z near 3e-7, where
// a + dt_bias sits (around -2 to -15) once exp is taken. Only additions of
// positive terms, so a fast-math rewrite has nothing to cancel.
fn log1p_pos(z: f32) -> f32 {
    if (z > 1.0) { return log(1.0 + z); }
    let t = z / (2.0 + z);
    let t2 = t * t;
    var p = 1.0 / 15.0;
    p = p * t2 + 1.0 / 13.0;
    p = p * t2 + 1.0 / 11.0;
    p = p * t2 + 1.0 / 9.0;
    p = p * t2 + 1.0 / 7.0;
    p = p * t2 + 1.0 / 5.0;
    p = p * t2 + 1.0 / 3.0;
    p = p * t2 + 1.0;
    return 2.0 * t * p;
}

// torch's softplus at its defaults: x above 20, ln(1 + e^x) otherwise.
fn softplus(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    return log1p_pos(exp(x));
}

// Words: 0 elements, 1 heads. x0 = a [rows, heads], x1 = a_log [heads],
// x2 = dt_bias [heads]. y0 = -exp(a_log[h]) * softplus(a + dt_bias[h]).
@compute @workgroup_size(256, 1, 1)
fn decay_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let h = i % pw(1u);
    let a = x0[i];
    let l = x1[h];
    let d = x2[h];
    report(a);
    report(l);
    report(d);
    put0(i, -exp(l) * softplus(a + d));
}

// Words: 0 elements, 1 heads. x0 = a, x1 = a_log, x2 = dt_bias,
// x3 = grad_output. y0 = da = gy * -exp(a_log) * softplus'(a + dt_bias), with
// softplus' = 1 above 20 and sigmoid below; y1 = gy * g, the term the host
// sums over rows into da_log (da itself is summed into ddt_bias).
@compute @workgroup_size(256, 1, 1)
fn decay_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let h = i % pw(1u);
    let a = x0[i];
    let l = x1[h];
    let d = x2[h];
    let gy = x3[i];
    report(a);
    report(l);
    report(d);
    report(gy);
    let rate = -exp(l);
    let x = a + d;
    var slope = 1.0;
    if (!(x > 20.0)) { slope = sigmoid(x); }
    put0(i, gy * rate * slope);
    put1(i, gy * (rate * softplus(x)));
}

// Clamped tanh: exact +/-1.0 in f32 past |x| = 10, avoiding exp(2x) overflow
// in drivers that expand tanh(x) without range reduction.
fn tanh_safe(x: f32) -> f32 {
    if (x >= 10.0) { return 1.0; }
    if (x <= -10.0) { return -1.0; }
    return tanh(x);
}

// Abramowitz & Stegun 7.1.26 approximation to erf(x), max error 1.5e-7.
fn erf_approx(x: f32) -> f32 {
    let ax = abs(x);
    if (ax >= 6.0) {
        return select(-1.0, 1.0, x >= 0.0);
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let y = 1.0 - p * exp(-ax * ax);
    return select(-y, y, x >= 0.0);
}

// y0 = max(x0, 0) (preserving +0.0 for negative values).
@compute @workgroup_size(256, 1, 1)
fn relu_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    put0(i, select(v, 0.0, v < 0.0));
}

// x0 = input, x1 = grad_output. y0 = x > 0 ? g : 0.
@compute @workgroup_size(256, 1, 1)
fn relu_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let g = x1[i];
    report(v);
    report(g);
    put0(i, select(0.0, g, v > 0.0));
}

// y0 = 0.5 * x * (1 + erf(x / sqrt(2))).
@compute @workgroup_size(256, 1, 1)
fn gelu_erf_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    var out = 0.0;
    if (v >= 10.0) {
        out = v;
    } else if (v > -10.0) {
        out = 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865475));
    }
    put0(i, out);
}

// x0 = input, x1 = grad_output.
@compute @workgroup_size(256, 1, 1)
fn gelu_erf_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let g = x1[i];
    report(v);
    report(g);
    var deriv = 0.0;
    if (v >= 13.5) {
        deriv = 1.0;
    } else if (v > -13.5) {
        let cdf = 0.5 * (1.0 + erf_approx(v * 0.7071067811865475));
        let pdf = 0.3989422804014327 * exp(-0.5 * v * v);
        deriv = cdf + v * pdf;
    }
    put0(i, g * deriv);
}

const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
const GELU_TANH_COEFF: f32 = 0.044715;

// y0 = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
@compute @workgroup_size(256, 1, 1)
fn gelu_tanh_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    var out = 0.0;
    if (v >= 10.0) {
        out = v;
    } else if (v > -10.0) {
        let u = SQRT_2_OVER_PI * (v + GELU_TANH_COEFF * v * v * v);
        out = 0.5 * v * (1.0 + tanh_safe(u));
    }
    put0(i, out);
}

// x0 = input, x1 = grad_output.
@compute @workgroup_size(256, 1, 1)
fn gelu_tanh_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let g = x1[i];
    report(v);
    report(g);
    var deriv = 0.0;
    if (v >= 10.0) {
        deriv = 1.0;
    } else if (v > -10.0) {
        let u = SQRT_2_OVER_PI * (v + GELU_TANH_COEFF * v * v * v);
        let t = tanh_safe(u);
        let sech2 = 1.0 - t * t;
        let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_TANH_COEFF * v * v);
        deriv = 0.5 * (1.0 + t) + 0.5 * v * sech2 * du;
    }
    put0(i, g * deriv);
}

// y0 = tanh(x0).
@compute @workgroup_size(256, 1, 1)
fn tanh_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    put0(i, tanh_safe(v));
}

// x0 = output (y = tanh(x)), x1 = grad_output. y0 = g * (1 - y^2).
@compute @workgroup_size(256, 1, 1)
fn tanh_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let y = x0[i];
    let g = x1[i];
    report(y);
    report(g);
    put0(i, g * (1.0 - y * y));
}

// Broadcast binary op: y0[i] = op(x0[ai], x1[bi]).
// Words: 0 n, 1 rank, 2 mode (0 add, 1 mul).
// u0 holds rank out_extents, rank a_strides, rank b_strides.
@compute @workgroup_size(256, 1, 1)
fn bcast_binary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var ai = 0u;
    var bi = 0u;
    for (var a = rank; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = u0[ax];
        let coord = rem % ext;
        rem = rem / ext;
        ai = ai + coord * u0[rank + ax];
        bi = bi + coord * u0[2u * rank + ax];
    }
    let av = x0[ai];
    let bv = x1[bi];
    report(av);
    report(bv);
    if (pw(2u) == 0u) {
        put0(i, av + bv);
    } else {
        put0(i, av * bv);
    }
}

// Add 1-D bias x0 [cols] in place to every row of y0 [rows, cols].
// Words: 0 rows*cols, 1 cols.
@compute @workgroup_size(256, 1, 1)
fn bias_add_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lane_index(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let b = x0[i % pw(1u)];
    report(b);
    put0(i, y0[i] + b);
}
