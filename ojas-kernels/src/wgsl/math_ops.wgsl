// Strided/broadcasted F32/F16 elementwise kernels.
// Each entry point's pipeline layout binds only the buffers it references.

@group(0) @binding(2) var<storage, read> raw_a: array<u32>;
@group(0) @binding(3) var<storage, read> raw_b: array<u32>;
@group(0) @binding(4) var<storage, read> geom: array<u32>;
@group(0) @binding(8) var<storage, read_write> y0: array<f32>;

const SQRT_2_OVER_PI_M: f32 = 0.7978845608028654;
const GELU_K_M: f32 = 0.044715;

fn m_lane(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

fn m_put0(i: u32, v: f32) {
    report(v);
    y0[i] = v;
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
