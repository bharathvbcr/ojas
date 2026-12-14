// Strided/broadcasted F32/F16 elementwise kernels, math ops (sub, div, pow,
// sqrt, exp, log), counter-based dropout, and regression losses (mse, l1, huber).
// Each entry point's pipeline layout binds only the buffers it references.

@group(0) @binding(2) var<storage, read> raw_a: array<u32>;
@group(0) @binding(3) var<storage, read> raw_b: array<u32>;
@group(0) @binding(4) var<storage, read> geom: array<u32>;
@group(0) @binding(5) var<storage, read> x0: array<f32>;
@group(0) @binding(6) var<storage, read> x1: array<f32>;
@group(0) @binding(7) var<storage, read> x2: array<f32>;
@group(0) @binding(8) var<storage, read_write> y0: array<f32>;
@group(0) @binding(9) var<storage, read_write> y1: array<f32>;

const LOSS_CHUNK: u32 = 4096u;
const SQRT_2_OVER_PI_M: f32 = 0.7978845608028654;
const GELU_K_M: f32 = 0.044715;

fn m_lane(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

fn m_put0(i: u32, v: f32) {
    report(v);
    y0[i] = v;
}

fn m_put1(i: u32, v: f32) {
    report(v);
    y1[i] = v;
}

fn m_f16_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        var m = mant;
        var e: u32 = 113u;
        for (var k = 0u; k < 10u; k = k + 1u) {
            if ((m & 0x0400u) != 0u) { break; }
            m = m << 1u;
            e = e - 1u;
        }
        return bitcast<f32>(sign | (e << 23u) | ((m & 0x03ffu) << 13u));
    }
    if (exp == 0x1fu) {
        if (mant == 0u) {
            return bitcast<f32>(sign | 0x7f800000u);
        }
        return bitcast<f32>(sign | 0x7fc00000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn load_a(elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let h = (raw_a[elem_idx >> 1u] >> ((elem_idx & 1u) * 16u)) & 0xffffu;
        return m_f16_to_f32(h);
    }
    return bitcast<f32>(raw_a[elem_idx]);
}

fn load_b(elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let h = (raw_b[elem_idx >> 1u] >> ((elem_idx & 1u) * 16u)) & 0xffffu;
        return m_f16_to_f32(h);
    }
    return bitcast<f32>(raw_b[elem_idx]);
}

fn m_tanh_safe(x: f32) -> f32 {
    let ax = abs(x);
    if (ax >= 10.0) { return select(-1.0, 1.0, x >= 0.0); }
    if (ax < 0.05) {
        let x2 = x * x;
        return x * (1.0 - x2 * (0.33333334 - x2 * (0.13333334 - x2 * 0.053968254)));
    }
    let e = exp(-2.0 * ax);
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, x >= 0.0);
}

fn m_erf_approx(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 0.05) {
        let x2 = x * x;
        return 1.1283791670955126 * x * (1.0 - x2 * (0.33333334 - x2 * (0.1 - x2 * 0.023809524)));
    }
    if (ax >= 4.0) { return select(-1.0, 1.0, x >= 0.0); }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let r = 1.0 - poly * exp(-ax * ax);
    return select(-r, r, x >= 0.0);
}

fn pow_safe(x: f32, e: f32) -> f32 {
    if (e == 0.0) { return 1.0; }
    if (e == 1.0) { return x; }
    if (e == 2.0) { return x * x; }
    if (e == -1.0) {
        if (x == 0.0) {
            raise();
            return bitcast<f32>(0x7fc00000u);
        }
        return 1.0 / x;
    }
    if (e == 0.5) {
        if (x < 0.0) {
            raise();
            return bitcast<f32>(0x7fc00000u);
        }
        return sqrt(x);
    }
    if (x > 0.0) {
        let l = log(x) * e;
        if (l > 88.72284) {
            raise();
            return bitcast<f32>(0x7f800000u);
        }
        return exp(l);
    }
    if (x == 0.0) {
        if (e > 0.0) { return 0.0; }
        raise();
        return bitcast<f32>(0x7fc00000u);
    }
    // x < 0.0: defined only for integer exponents.
    if (floor(e) != e) {
        raise();
        return bitcast<f32>(0x7fc00000u);
    }
    let l = log(-x) * e;
    if (l > 88.72284) {
        raise();
        return bitcast<f32>(0x7f800000u);
    }
    let mag = exp(l);
    let half_e = e * 0.5;
    let is_odd = floor(half_e) != half_e;
    return select(mag, -mag, is_odd);
}

// ---- Zero-copy strided + broadcasted F32/F16 binary forward ----
// Words: 0 elems, 1 rank, 2 op (0=add, 1=mul, 2=sub, 3=div),
//        3 a_elem_offset, 4 b_elem_offset, 5 dtype_flags (bit0=a_f16, bit1=b_f16).
// geom holds [out_shape[0..rank], a_strides[0..rank], b_strides[0..rank]].
@compute @workgroup_size(256, 1, 1)
fn strided_binary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var ai = pw(3u);
    var bi = pw(4u);
    for (var a = rank; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = geom[ax];
        let coord = rem % ext;
        rem = rem / ext;
        ai = ai + coord * geom[rank + ax];
        bi = bi + coord * geom[2u * rank + ax];
    }
    let flags = pw(5u);
    let va = load_a(ai, flags & 1u);
    let vb = load_b(bi, (flags >> 1u) & 1u);
    report(va);
    report(vb);
    let mode = pw(2u);
    var out = 0.0;
    if (mode == 0u) {
        out = va + vb;
    } else if (mode == 1u) {
        out = va * vb;
    } else if (mode == 2u) {
        out = va - vb;
    } else {
        if (vb == 0.0) {
            raise();
            out = bitcast<f32>(0x7fc00000u);
        } else {
            out = va / vb;
        }
    }
    m_put0(i, out);
}

// ---- Zero-copy strided F32/F16 unary forward ----
// Words: 0 elems, 1 rank, 2 op:
//   0=relu, 1=silu, 2=sigmoid, 3=gelu_erf, 4=gelu_tanh, 5=tanh,
//   6=scale, 7=pow, 8=sqrt, 9=exp, 10=log.
// 3 a_elem_offset, 4 is_f16, 5 scalar_bits (for scale / pow).
// geom holds [shape[0..rank], strides[0..rank]].
@compute @workgroup_size(256, 1, 1)
fn strided_unary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var ai = pw(3u);
    for (var a = rank; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = geom[ax];
        let coord = rem % ext;
        rem = rem / ext;
        ai = ai + coord * geom[rank + ax];
    }
    let v = load_a(ai, pw(4u));
    report(v);
    let mode = pw(2u);
    var out = 0.0;
    switch (mode) {
        case 0u: { out = select(v, 0.0, v < 0.0); }
        case 1u: { out = v * sigmoid(v); }
        case 2u: { out = sigmoid(v); }
        case 3u: { out = 0.5 * v * (1.0 + m_erf_approx(v * 0.7071067811865476)); }
        case 4u: {
            let u = SQRT_2_OVER_PI_M * (v + GELU_K_M * v * v * v);
            out = 0.5 * v * (1.0 + m_tanh_safe(u));
        }
        case 5u: { out = m_tanh_safe(v); }
        case 6u: { out = v * pf(5u); }
        case 7u: { out = pow_safe(v, pf(5u)); }
        case 8u: {
            if (v < 0.0) {
                raise();
                out = bitcast<f32>(0x7fc00000u);
            } else {
                out = sqrt(v);
            }
        }
        case 9u: {
            if (v > 88.72284) {
                raise();
                out = bitcast<f32>(0x7f800000u);
            } else {
                out = exp(v);
            }
        }
        default: {
            if (v <= 0.0) {
                raise();
                out = bitcast<f32>(0x7fc00000u);
            } else {
                out = log(v);
            }
        }
    }
    m_put0(i, out);
}

// ---- Math backward kernels (contiguous F32 fast paths) ----

// sub_bwd: x0 = a, x1 = b, x2 = grad_output -> y0 = g, y1 = -g.
@compute @workgroup_size(256, 1, 1)
fn sub_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    report(x0[i]);
    report(x1[i]);
    let g = x2[i];
    m_put0(i, g);
    m_put1(i, -g);
}

// div_bwd: x0 = a, x1 = b, x2 = grad_output -> y0 = g/b, y1 = -g*a/(b*b).
@compute @workgroup_size(256, 1, 1)
fn div_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let a = x0[i];
    let b = x1[i];
    let g = x2[i];
    report(a);
    report(b);
    report(g);
    if (b == 0.0) {
        raise();
        let qnan = bitcast<f32>(0x7fc00000u);
        y0[i] = qnan;
        y1[i] = qnan;
        return;
    }
    m_put0(i, g / b);
    m_put1(i, -g * a / (b * b));
}

// pow_bwd: x0 = input, x1 = grad_output, pf(1u) = exponent.
@compute @workgroup_size(256, 1, 1)
fn pow_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let x = x0[i];
    let g = x1[i];
    let e = pf(1u);
    report(x);
    report(g);
    if (e == 0.0) {
        m_put0(i, 0.0);
    } else {
        m_put0(i, g * e * pow_safe(x, e - 1.0));
    }
}

// sqrt_bwd: x0 = output y, x1 = grad_output -> y0 = g / (2 * y).
@compute @workgroup_size(256, 1, 1)
fn sqrt_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let y = x0[i];
    let g = x1[i];
    report(y);
    report(g);
    if (y <= 0.0) {
        raise();
        y0[i] = bitcast<f32>(0x7fc00000u);
        return;
    }
    m_put0(i, g / (2.0 * y));
}

// exp_bwd: x0 = output y, x1 = grad_output -> y0 = g * y.
@compute @workgroup_size(256, 1, 1)
fn exp_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let y = x0[i];
    let g = x1[i];
    report(y);
    report(g);
    m_put0(i, g * y);
}

// log_bwd: x0 = input x, x1 = grad_output -> y0 = g / x.
@compute @workgroup_size(256, 1, 1)
fn log_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let x = x0[i];
    let g = x1[i];
    report(x);
    report(g);
    if (x <= 0.0) {
        raise();
        y0[i] = bitcast<f32>(0x7fc00000u);
        return;
    }
    m_put0(i, g / x);
}

// ---- Exact 64-bit SplitMix64 counter PRNG for dropout ----

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xffffu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xffffu;
    let b1 = b.x >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid1 = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid1 & 0xffffu) << 16u);
    let hi_from_lo = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid1 >> 16u);
    let hi = hi_from_lo + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}

fn splitmix64_counter_u64(base: vec2<u32>, counter: u32) -> vec2<u32> {
    // state = base + (counter + 1) * 0x9e3779b9_7f4a7c15
    let c1 = u64_add(vec2<u32>(counter, 0u), vec2<u32>(1u, 0u));
    let gamma = vec2<u32>(0x7f4a7c15u, 0x9e3779b9u);
    var z = u64_add(base, u64_mul(c1, gamma));
    z = u64_mul(z ^ u64_shr(z, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = u64_mul(z ^ u64_shr(z, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    return z ^ u64_shr(z, 31u);
}

// dropout_fwd: Words: 0 elems, 1 p bits, 2 scale bits, 3 base_lo, 4 base_hi.
// x0 = input, y0 = output, y1 = mask (0.0 or scale).
@compute @workgroup_size(256, 1, 1)
fn dropout_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let x = x0[i];
    report(x);
    let p = pf(1u);
    if (p == 0.0) {
        m_put0(i, x);
        m_put1(i, 1.0);
        return;
    }
    let scale = pf(2u);
    let word = splitmix64_counter_u64(vec2<u32>(pw(3u), pw(4u)), i);
    // (word >> 40) == (word.y >> 8)
    let u = f32(word.y >> 8u) / 16777216.0;
    if (u >= p) {
        m_put0(i, x * scale);
        m_put1(i, scale);
    } else {
        m_put0(i, 0.0);
        m_put1(i, 0.0);
    }
}

// dropout_bwd: x0 = mask, x1 = grad_output -> y0 = select(g * m, 0.0, m == 0.0).
@compute @workgroup_size(256, 1, 1)
fn dropout_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let m = x0[i];
    let g = x1[i];
    report(m);
    report(g);
    if (m == 0.0) {
        m_put0(i, 0.0);
    } else {
        m_put0(i, g * m);
    }
}

// ---- Regression losses: MSE (mode 0), L1 (mode 1), Huber (mode 2) ----

// Two-stage deterministic loss reduction: stage 1 sums fixed 4096-element chunks.
// Words: 0 n, 1 mode (0=mse, 1=l1, 2=huber), 2 delta bits (for huber).
// x0 = pred, x1 = target, y0 = partials.
@compute @workgroup_size(256, 1, 1)
fn loss_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let group = flat_group(wg, nwg);
    let n = pw(0u);
    let mode = pw(1u);
    let delta = pf(2u);
    if (group >= chunks_of(n, LOSS_CHUNK)) { return; }
    let start = group * LOSS_CHUNK;
    var acc = 0.0;
    for (var j = 0u; j < LOSS_CHUNK / 256u; j = j + 1u) {
        let i = start + j * 256u + lid.x;
        if (i < n) {
            let p = x0[i];
            let t = x1[i];
            report(p);
            report(t);
            let d = p - t;
            if (mode == 0u) {
                acc = acc + d * d;
            } else if (mode == 1u) {
                acc = acc + abs(d);
            } else {
                let ad = abs(d);
                if (ad <= delta) {
                    acc = acc + 0.5 * ad * ad;
                } else {
                    acc = acc + delta * (ad - 0.5 * delta);
                }
            }
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        report(total);
        y0[group] = total;
    }
}

// loss_bwd: Words: 0 n, 1 mode (0=mse, 1=l1, 2=huber), 2 delta bits, 3 inv_n bits.
// x0 = pred, x1 = target, y0 = grad_pred.
@compute @workgroup_size(256, 1, 1)
fn loss_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = m_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let p = x0[i];
    let t = x1[i];
    report(p);
    report(t);
    let d = p - t;
    let mode = pw(1u);
    let delta = pf(2u);
    let inv_n = pf(3u);
    var g = 0.0;
    if (mode == 0u) {
        g = 2.0 * d * inv_n;
    } else if (mode == 1u) {
        if (d > 0.0) {
            g = inv_n;
        } else if (d < 0.0) {
            g = -inv_n;
        } else {
            g = 0.0;
        }
    } else {
        if (abs(d) <= delta) {
            g = d * inv_n;
        } else if (d > 0.0) {
            g = delta * inv_n;
        } else {
            g = -delta * inv_n;
        }
    }
    m_put0(i, g);
}
