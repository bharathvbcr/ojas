// Fixed-order, safe-math, non-contracted Numerics::Exact kernels for tessl.
//
// Compiled with `-fmetal-math-mode=safe -ffp-contract=off` (listed in
// `disable_fp_contract` in build.rs; never in `FAST_MATH_ALLOWLIST`).
// Every reduction walks ascending from index 0 in a single thread with
// separate multiply and add statements. Transcendentals, softmax backward,
// and AdamW use pure-uint IEEE-754 binary64 (F64) arithmetic so they match
// `ojas-core` / `ojas-cpu` Exact bit-for-bit on all non-subnormal values.
// (Apple GPU hardware flushes f32 subnormals to zero; see BackendCapabilities::subnormals.)

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off) reassociate(off)

struct U64 {
    uint hi;
    uint lo;
};

struct F64 {
    uint hi;
    uint lo;
};

static inline bool f32_nonfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u;
}

static inline void exact_raise(device atomic_uint *status) {
    atomic_store_explicit(status, 1u, memory_order_relaxed);
}

static inline void exact_report(device atomic_uint *status, float x) {
    if (f32_nonfinite(x)) {
        exact_raise(status);
    }
}

static inline U64 u64_add(U64 a, U64 b) {
    uint lo = a.lo + b.lo;
    uint carry = (lo < a.lo) ? 1u : 0u;
    return U64{a.hi + b.hi + carry, lo};
}

static inline U64 u64_add_u32(U64 a, uint b) {
    uint lo = a.lo + b;
    uint carry = (lo < a.lo) ? 1u : 0u;
    return U64{a.hi + carry, lo};
}

static inline U64 u64_sub(U64 a, U64 b) {
    uint borrow = (a.lo < b.lo) ? 1u : 0u;
    return U64{a.hi - b.hi - borrow, a.lo - b.lo};
}

static inline bool u64_ge(U64 a, U64 b) {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

static inline U64 u64_shl(U64 a, uint s) {
    if (s == 0u) return a;
    if (s >= 64u) return U64{0u, 0u};
    if (s >= 32u) return U64{a.lo << (s - 32u), 0u};
    return U64{(a.hi << s) | (a.lo >> (32u - s)), a.lo << s};
}

static inline U64 u64_shr(U64 a, uint s) {
    if (s == 0u) return a;
    if (s >= 64u) return U64{0u, 0u};
    if (s >= 32u) return U64{0u, a.hi >> (s - 32u)};
    return U64{a.hi >> s, (a.lo >> s) | (a.hi << (32u - s))};
}

static inline U64 u64_shr_sticky(U64 a, uint s) {
    if (s == 0u) return a;
    if (s >= 64u) {
        return U64{0u, ((a.hi | a.lo) != 0u) ? 1u : 0u};
    }
    U64 r = u64_shr(a, s);
    bool lost = false;
    if (s >= 32u) {
        uint m = s - 32u;
        lost = (a.lo != 0u) || (m > 0u && (a.hi & ((1u << m) - 1u)) != 0u);
    } else {
        lost = (a.lo & ((1u << s) - 1u)) != 0u;
    }
    if (lost) r.lo |= 1u;
    return r;
}

static inline uint u64_clz(U64 a) {
    if (a.hi != 0u) return clz(a.hi);
    return 32u + clz(a.lo);
}

static inline bool f64_is_nan(F64 a) {
    uint e = (a.hi >> 20u) & 0x7ffu;
    return e == 0x7ffu && (((a.hi & 0x000fffffu) | a.lo) != 0u);
}

static inline bool f64_is_inf(F64 a) {
    uint e = (a.hi >> 20u) & 0x7ffu;
    return e == 0x7ffu && (((a.hi & 0x000fffffu) | a.lo) == 0u);
}

static inline bool f64_is_finite(F64 a) {
    return ((a.hi >> 20u) & 0x7ffu) != 0x7ffu;
}

static inline bool f64_is_zero(F64 a) {
    return ((a.hi & 0x7fffffffu) | a.lo) == 0u;
}

static inline F64 f64_neg(F64 a) {
    return F64{a.hi ^ 0x80000000u, a.lo};
}

static inline F64 f64_from_f32(float x) {
    uint b = as_type<uint>(x);
    uint sign = b & 0x80000000u;
    uint exp = (b >> 23u) & 0xffu;
    uint frac = b & 0x007fffffu;
    if (exp == 0u) {
        if (frac == 0u) return F64{sign, 0u};
        uint lz = clz(frac) - 8u;
        uint norm = (frac << lz) & 0x007fffffu;
        return F64{sign | ((897u - lz) << 20u) | (norm >> 3u), norm << 29u};
    }
    if (exp == 0xffu) {
        if (frac == 0u) return F64{sign | 0x7ff00000u, 0u};
        return F64{sign | 0x7ff80000u | (frac >> 3u), frac << 29u};
    }
    return F64{sign | ((exp + 896u) << 20u) | (frac >> 3u), frac << 29u};
}

static inline float f64_to_f32(F64 a) {
    uint sign = a.hi & 0x80000000u;
    uint exp = (a.hi >> 20u) & 0x7ffu;
    uint frac_hi = a.hi & 0x000fffffu;
    if (exp == 0x7ffu) {
        if ((frac_hi | a.lo) == 0u) return as_type<float>(sign | 0x7f800000u);
        return as_type<float>(sign | 0x7fc00000u | (frac_hi << 3u) | (a.lo >> 29u));
    }
    if (exp == 0u) return as_type<float>(sign);
    int e32 = int(exp) - 896;
    if (e32 >= 255) return as_type<float>(sign | 0x7f800000u);
    uint sig24 = 0x00800000u | (frac_hi << 3u) | (a.lo >> 29u);
    uint rem29 = a.lo & 0x1fffffffu;
    if (e32 > 0) {
        uint half_ulp = 0x10000000u;
        uint inc = (rem29 > half_ulp || (rem29 == half_ulp && (sig24 & 1u) != 0u)) ? 1u : 0u;
        uint m = (sig24 & 0x007fffffu) + inc;
        return as_type<float>(sign | ((uint(e32) << 23u) + m));
    }
    uint shift = uint(1 - e32);
    if (shift >= 25u) return as_type<float>(sign);
    uint q = sig24 >> shift;
    uint lost = sig24 & ((1u << shift) - 1u);
    uint half_ulp = 1u << (shift - 1u);
    uint inc = (lost > half_ulp || (lost == half_ulp && (rem29 != 0u || (q & 1u) != 0u))) ? 1u : 0u;
    return as_type<float>(sign | (q + inc));
}

static inline F64 f64_pack_round(uint sign, int exp, U64 sig, bool round_bit, bool sticky) {
    if (round_bit && (sticky || (sig.lo & 1u) != 0u)) {
        sig = u64_add(sig, U64{0u, 1u});
        if ((sig.hi & 0x00200000u) != 0u) {
            sig = u64_shr(sig, 1u);
            exp += 1;
        }
    }
    if (exp >= 2047) return F64{sign | 0x7ff00000u, 0u};
    if (exp <= 0) return F64{sign, 0u};
    return F64{sign | (uint(exp) << 20u) | (sig.hi & 0x000fffffu), sig.lo};
}

static inline F64 f64_add(F64 a, F64 b) {
    if (f64_is_nan(a)) return a;
    if (f64_is_nan(b)) return b;
    bool a_inf = f64_is_inf(a);
    bool b_inf = f64_is_inf(b);
    if (a_inf || b_inf) {
        if (a_inf && b_inf && ((a.hi ^ b.hi) & 0x80000000u) != 0u) {
            return F64{0x7ff80000u, 0u};
        }
        return a_inf ? a : b;
    }
    if (f64_is_zero(a)) {
        if (f64_is_zero(b)) return F64{a.hi & b.hi & 0x80000000u, 0u};
        return b;
    }
    if (f64_is_zero(b)) return a;
    U64 mag_a{a.hi & 0x7fffffffu, a.lo};
    U64 mag_b{b.hi & 0x7fffffffu, b.lo};
    if (!u64_ge(mag_a, mag_b)) {
        F64 tmp = a;
        a = b;
        b = tmp;
    }
    uint sa = a.hi & 0x80000000u;
    uint sb = b.hi & 0x80000000u;
    int exp = int((a.hi >> 20u) & 0x7ffu);
    int eb = int((b.hi >> 20u) & 0x7ffu);
    U64 ma = u64_shl(U64{0x00100000u | (a.hi & 0x000fffffu), a.lo}, 3u);
    U64 mb0 = u64_shl(U64{0x00100000u | (b.hi & 0x000fffffu), b.lo}, 3u);
    U64 mb = u64_shr_sticky(mb0, uint(exp - eb));
    U64 sum{0u, 0u};
    if (sa == sb) {
        sum = u64_add(ma, mb);
        if ((sum.hi & 0x01000000u) != 0u) {
            sum = u64_shr_sticky(sum, 1u);
            exp += 1;
        }
    } else {
        sum = u64_sub(ma, mb);
        if ((sum.hi | sum.lo) == 0u) return F64{0u, 0u};
        uint lz = u64_clz(sum);
        if (lz > 8u) {
            uint sh = lz - 8u;
            sum = u64_shl(sum, sh);
            exp -= int(sh);
        }
    }
    bool round_bit = (sum.lo & 4u) != 0u;
    bool sticky = (sum.lo & 3u) != 0u;
    U64 sig = u64_shr(sum, 3u);
    return f64_pack_round(sa, exp, sig, round_bit, sticky);
}

static inline F64 f64_sub(F64 a, F64 b) {
    return f64_add(a, f64_neg(b));
}

static inline F64 f64_mul(F64 a, F64 b) {
    uint sign = (a.hi ^ b.hi) & 0x80000000u;
    if (f64_is_nan(a)) return a;
    if (f64_is_nan(b)) return b;
    bool a_inf = f64_is_inf(a);
    bool b_inf = f64_is_inf(b);
    bool a_zero = f64_is_zero(a);
    bool b_zero = f64_is_zero(b);
    if ((a_inf && b_zero) || (b_inf && a_zero)) return F64{0x7ff80000u, 0u};
    if (a_inf || b_inf) return F64{sign | 0x7ff00000u, 0u};
    if (a_zero || b_zero) return F64{sign, 0u};
    int ea = int((a.hi >> 20u) & 0x7ffu);
    int eb = int((b.hi >> 20u) & 0x7ffu);
    U64 ma{0x00100000u | (a.hi & 0x000fffffu), a.lo};
    U64 mb{0x00100000u | (b.hi & 0x000fffffu), b.lo};
    uint a0 = ma.lo & 0xffffu;
    uint a1 = ma.lo >> 16u;
    uint a2 = ma.hi & 0xffffu;
    uint a3 = ma.hi >> 16u;
    uint b0 = mb.lo & 0xffffu;
    uint b1 = mb.lo >> 16u;
    uint b2 = mb.hi & 0xffffu;
    uint b3 = mb.hi >> 16u;
    U64 col = u64_add_u32(U64{0u, 0u}, a0 * b0);
    uint w0 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a0 * b1);
    col = u64_add_u32(col, a1 * b0);
    uint w1 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a0 * b2);
    col = u64_add_u32(col, a1 * b1);
    col = u64_add_u32(col, a2 * b0);
    uint w2 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a0 * b3);
    col = u64_add_u32(col, a1 * b2);
    col = u64_add_u32(col, a2 * b1);
    col = u64_add_u32(col, a3 * b0);
    uint w3 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a1 * b3);
    col = u64_add_u32(col, a2 * b2);
    col = u64_add_u32(col, a3 * b1);
    uint w4 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a2 * b3);
    col = u64_add_u32(col, a3 * b2);
    uint w5 = col.lo & 0xffffu; col = u64_shr(col, 16u);
    col = u64_add_u32(col, a3 * b3);
    uint w6 = col.lo & 0xffffu;
    uint w7 = (col.lo >> 16u) | (col.hi << 16u);
    U64 p_lo{(w3 << 16u) | w2, (w1 << 16u) | w0};
    U64 p_hi{(w7 << 16u) | w6, (w5 << 16u) | w4};
    int exp = ea + eb - 1023;
    U64 sig{0u, 0u};
    bool round_bit = false;
    bool sticky = false;
    if ((p_hi.hi & 0x0200u) != 0u) {
        exp += 1;
        sig = U64{(p_hi.hi << 11u) | (p_hi.lo >> 21u), (p_hi.lo << 11u) | (p_lo.hi >> 21u)};
        round_bit = (p_lo.hi & 0x00100000u) != 0u;
        sticky = ((p_lo.hi & 0x000fffffu) | p_lo.lo) != 0u;
    } else {
        sig = U64{(p_hi.hi << 12u) | (p_hi.lo >> 20u), (p_hi.lo << 12u) | (p_lo.hi >> 20u)};
        round_bit = (p_lo.hi & 0x00080000u) != 0u;
        sticky = ((p_lo.hi & 0x0007ffffu) | p_lo.lo) != 0u;
    }
    return f64_pack_round(sign, exp, sig, round_bit, sticky);
}

static inline F64 f64_div(F64 a, F64 b) {
    uint sign = (a.hi ^ b.hi) & 0x80000000u;
    if (f64_is_nan(a)) return a;
    if (f64_is_nan(b)) return b;
    bool a_inf = f64_is_inf(a);
    bool b_inf = f64_is_inf(b);
    bool a_zero = f64_is_zero(a);
    bool b_zero = f64_is_zero(b);
    if ((a_inf && b_inf) || (a_zero && b_zero)) return F64{0x7ff80000u, 0u};
    if (a_inf || b_zero) return F64{sign | 0x7ff00000u, 0u};
    if (a_zero || b_inf) return F64{sign, 0u};
    int ea = int((a.hi >> 20u) & 0x7ffu);
    int eb = int((b.hi >> 20u) & 0x7ffu);
    U64 r{0x00100000u | (a.hi & 0x000fffffu), a.lo};
    U64 d{0x00100000u | (b.hi & 0x000fffffu), b.lo};
    int exp = ea - eb + 1023;
    if (!u64_ge(r, d)) {
        r = u64_shl(r, 1u);
        exp -= 1;
    }
    U64 q{0u, 0u};
    for (uint i = 0u; i < 54u; ++i) {
        q = u64_shl(q, 1u);
        if (u64_ge(r, d)) {
            r = u64_sub(r, d);
            q.lo |= 1u;
        }
        r = u64_shl(r, 1u);
    }
    bool round_bit = (q.lo & 1u) != 0u;
    bool sticky = (r.hi | r.lo) != 0u;
    U64 sig = u64_shr(q, 1u);
    return f64_pack_round(sign, exp, sig, round_bit, sticky);
}

static inline F64 f64_sqrt(F64 a) {
    if (f64_is_nan(a)) return a;
    if (f64_is_zero(a)) return a;
    if ((a.hi & 0x80000000u) != 0u) return F64{0x7ff80000u, 0u};
    if (f64_is_inf(a)) return a;
    int e = int((a.hi >> 20u) & 0x7ffu) - 1023;
    U64 m{0x00100000u | (a.hi & 0x000fffffu), a.lo};
    if ((e & 1) != 0) {
        m = u64_shl(m, 1u);
        e -= 1;
    }
    int exp = (e >> 1) + 1023;
    U64 rem{0u, 0u};
    U64 root{0u, 0u};
    for (uint i = 0u; i < 54u; ++i) {
        uint pair = 0u;
        if (i < 27u) {
            uint bit_pos = 52u - 2u * i;
            pair = u64_shr(m, bit_pos).lo & 3u;
        }
        rem = u64_shl(rem, 2u);
        rem.lo |= pair;
        U64 trial{(root.hi << 2u) | (root.lo >> 30u), (root.lo << 2u) | 1u};
        root = u64_shl(root, 1u);
        if (u64_ge(rem, trial)) {
            rem = u64_sub(rem, trial);
            root.lo |= 1u;
        }
    }
    bool round_bit = (root.lo & 1u) != 0u;
    bool sticky = (rem.hi | rem.lo) != 0u;
    U64 sig = u64_shr(root, 1u);
    return f64_pack_round(0u, exp, sig, round_bit, sticky);
}

static inline F64 f64_ldexp(F64 a, int q) {
    if (f64_is_zero(a) || !f64_is_finite(a)) return a;
    int e = int((a.hi >> 20u) & 0x7ffu) + q;
    if (e >= 2047) return F64{(a.hi & 0x80000000u) | 0x7ff00000u, 0u};
    if (e <= 0) return F64{a.hi & 0x80000000u, 0u};
    return F64{(a.hi & 0x800fffffu) | (uint(e) << 20u), a.lo};
}

constant F64 EXP2_J16[16] = {
    {0x3ff00000u, 0x00000000u}, {0x3ff0b558u, 0x6cf9890fu},
    {0x3ff172b8u, 0x3c7d517bu}, {0x3ff2387au, 0x6e756238u},
    {0x3ff306feu, 0x0a31b715u}, {0x3ff3dea6u, 0x4c123422u},
    {0x3ff4bfdau, 0xd5362a27u}, {0x3ff5ab07u, 0xdd485429u},
    {0x3ff6a09eu, 0x667f3bcdu}, {0x3ff7a114u, 0x73eb0187u},
    {0x3ff8ace5u, 0x422aa0dbu}, {0x3ff9c491u, 0x82a3f090u},
    {0x3ffae89fu, 0x995ad3adu}, {0x3ffc199bu, 0xdd85529cu},
    {0x3ffd5818u, 0xdcfba487u}, {0x3ffea4afu, 0xa2a490dau},
};

static inline float exp_exact_f32(float x) {
    if (f32_nonfinite(x)) {
        if ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) return x;
        return (x > 0.0f) ? f64_to_f32(F64{0x7ff00000u, 0u}) : 0.0f;
    }
    if (x > 89.0f) return f64_to_f32(F64{0x7ff00000u, 0u});
    if (x < -104.0f) return 0.0f;
    F64 xd = f64_from_f32(x);
    F64 inv_ln2_16{0x40371547u, 0x652b82feu};
    float kf_f32 = f64_to_f32(f64_mul(xd, inv_ln2_16));
    int k = int(round(kf_f32));
    F64 kf = f64_from_f32(float(k));
    F64 ln2_16{0x3fa62e42u, 0xfefa39efu};
    F64 r = f64_sub(xd, f64_mul(kf, ln2_16));
    F64 r2 = f64_mul(r, r);
    F64 c5{0x3f811111u, 0x11111111u};
    F64 c4{0x3fa55555u, 0x55555555u};
    F64 c3{0x3fc55555u, 0x55555555u};
    F64 c2{0x3fe00000u, 0x00000000u};
    F64 poly = f64_add(c2, f64_mul(r, f64_add(c3, f64_mul(r, f64_add(c4, f64_mul(r, c5))))));
    F64 p = f64_add(r, f64_mul(r2, poly));
    uint j = uint(k & 15);
    int q = k >> 4;
    F64 t = EXP2_J16[j];
    F64 val = f64_add(t, f64_mul(t, p));
    return f64_to_f32(f64_ldexp(val, q));
}

static inline F64 ln_wide_f64(float x) {
    uint bits = as_type<uint>(x);
    int e = int((bits >> 23u) & 0xffu) - 127;
    float m = as_type<float>((bits & 0x007fffffu) | (127u << 23u));
    if (m > as_type<float>(0x3fb504f3u)) {
        m = m * 0.5f;
        e += 1;
    }
    F64 md = f64_from_f32(m);
    F64 one{0x3ff00000u, 0x00000000u};
    F64 two{0x40000000u, 0x00000000u};
    F64 z = f64_div(f64_sub(md, one), f64_add(md, one));
    F64 z2 = f64_mul(z, z);
    F64 series{0u, 0u};
    for (int k = 8; k >= 0; --k) {
        F64 denom = f64_from_f32(float(2 * k + 1));
        series = f64_add(f64_mul(series, z2), f64_div(one, denom));
    }
    F64 ln2{0x3fe62e42u, 0xfefa39efu};
    F64 ef = f64_from_f32(float(e));
    F64 term = f64_mul(two, f64_mul(z, series));
    return f64_add(f64_mul(ef, ln2), term);
}

static inline float ln_exact_f32(float x) {
    if (f32_nonfinite(x) || !(x > 0.0f)) return f64_to_f32(F64{0x7ff80000u, 0u});
    return f64_to_f32(ln_wide_f64(x));
}

static inline float log_sum_exp_exact_f32(float mx, float sum) {
    if (f32_nonfinite(mx) || f32_nonfinite(sum) || !(sum > 0.0f)) {
        return f64_to_f32(F64{0x7ff80000u, 0u});
    }
    return f64_to_f32(f64_add(f64_from_f32(mx), ln_wide_f64(sum)));
}

static inline float log1p_exact_f32(float x) {
    if (f32_nonfinite(x) || x < 0.0f || x > 1.0f) return f64_to_f32(F64{0x7ff80000u, 0u});
    if (x == 0.0f) return 0.0f;
    F64 xd = f64_from_f32(x);
    F64 two{0x40000000u, 0x00000000u};
    F64 z = f64_div(xd, f64_add(two, xd));
    F64 z2 = f64_mul(z, z);
    F64 term = z;
    F64 sum{0u, 0u};
    for (uint k = 0u; k < 14u; ++k) {
        F64 contrib = f64_div(term, f64_from_f32(float(2u * k + 1u)));
        sum = f64_add(sum, contrib);
        term = f64_mul(term, z2);
    }
    return f64_to_f32(f64_mul(two, sum));
}

static inline float exact_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp_exact_f32(-x));
    }
    float e = exp_exact_f32(x);
    return e / (1.0f + e);
}

// --- RMSNorm ---

kernel void exact_rms_norm_fwd_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    device atomic_uint *status [[buffer(6)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows || dim == 0u) return;
    ulong base = (ulong)row * (ulong)dim;
    float sum_sq = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        float v = x[base + c];
        exact_report(status, v);
        float sq = v * v;
        sum_sq = sum_sq + sq;
    }
    float denom = sum_sq / float(dim) + eps;
    float rstd = 1.0f / sqrt(denom);
    exact_report(status, rstd);
    for (uint c = 0u; c < dim; ++c) {
        float wc = w[c];
        exact_report(status, wc);
        float tmp = x[base + c] * rstd;
        float out_v = tmp * wc;
        exact_report(status, out_v);
        y[base + c] = out_v;
    }
}

kernel void exact_rms_norm_bwd_dx_f32(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *gy [[buffer(2)]],
    device float *gx [[buffer(3)]],
    device float *rstd_out [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &dim [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    device atomic_uint *status [[buffer(8)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows || dim == 0u) return;
    ulong base = (ulong)row * (ulong)dim;
    float sum_sq = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        float v = x[base + c];
        exact_report(status, v);
        float sq = v * v;
        sum_sq = sum_sq + sq;
    }
    float denom = sum_sq / float(dim) + eps;
    float rstd = 1.0f / sqrt(denom);
    exact_report(status, rstd);
    rstd_out[row] = rstd;
    float dot = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        float g = gy[base + c];
        float wc = w[c];
        exact_report(status, g);
        exact_report(status, wc);
        float dxhat = g * wc;
        float xhat = x[base + c] * rstd;
        float prod = dxhat * xhat;
        dot = dot + prod;
    }
    float inv_dim = 1.0f / float(dim);
    float mean = dot * inv_dim;
    for (uint c = 0u; c < dim; ++c) {
        float dxhat = gy[base + c] * w[c];
        float xhat = x[base + c] * rstd;
        float term = xhat * mean;
        float sub = dxhat - term;
        float out_v = sub * rstd;
        exact_report(status, out_v);
        gx[base + c] = out_v;
    }
}

kernel void exact_rms_norm_bwd_dw_f32(
    device const float *x [[buffer(0)]],
    device const float *rstd [[buffer(1)]],
    device const float *gy [[buffer(2)]],
    device float *gw [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &dim [[buffer(5)]],
    device atomic_uint *status [[buffer(6)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= dim) return;
    float acc = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        ulong off = (ulong)r * (ulong)dim + (ulong)col;
        float xv = x[off];
        float rv = rstd[r];
        float gv = gy[off];
        exact_report(status, xv);
        exact_report(status, rv);
        exact_report(status, gv);
        float xhat = xv * rv;
        float prod = gv * xhat;
        acc = acc + prod;
    }
    exact_report(status, acc);
    gw[col] = acc;
}

// --- Softmax ---

kernel void exact_softmax_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant uint &dim [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows || dim == 0u) return;
    ulong base = (ulong)row * (ulong)dim;
    float mx = x[base];
    exact_report(status, mx);
    for (uint c = 1u; c < dim; ++c) {
        float v = x[base + c];
        exact_report(status, v);
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        sum = sum + exp_exact_f32(x[base + c] - mx);
    }
    exact_report(status, sum);
    for (uint c = 0u; c < dim; ++c) {
        float p = exp_exact_f32(x[base + c] - mx) / sum;
        exact_report(status, p);
        y[base + c] = p;
    }
}

kernel void exact_softmax_bwd_f32(
    device const float *y [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *gx [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    device atomic_uint *status [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= rows) return;
    ulong base = (ulong)row * (ulong)dim;
    F64 dot{0u, 0u};
    for (uint c = 0u; c < dim; ++c) {
        float yv_f = y[base + c];
        float gv_f = gy[base + c];
        exact_report(status, yv_f);
        exact_report(status, gv_f);
        F64 prod = f64_mul(f64_from_f32(yv_f), f64_from_f32(gv_f));
        dot = f64_add(dot, prod);
    }
    for (uint c = 0u; c < dim; ++c) {
        F64 yv = f64_from_f32(y[base + c]);
        F64 gv = f64_from_f32(gy[base + c]);
        float out_v = f64_to_f32(f64_mul(yv, f64_sub(gv, dot)));
        exact_report(status, out_v);
        gx[base + c] = out_v;
    }
}

// --- Causal SDPA forward ---

static inline float exact_sdpa_score(
    device const float *q,
    device const float *k,
    ulong q_off,
    ulong k_off,
    uint dim,
    float scale,
    device atomic_uint *status)
{
    float dot = 0.0f;
    for (uint d = 0u; d < dim; ++d) {
        float qv = q[q_off + d];
        float kv = k[k_off + d];
        exact_report(status, qv);
        exact_report(status, kv);
        float prod = qv * kv;
        dot = dot + prod;
    }
    float sc = dot * scale;
    exact_report(status, sc);
    return sc;
}

struct ExactSdpaParams {
    uint total_heads;
    uint time;
    uint dim;
    float scale;
    uint kv_heads;
    uint heads;
    uint window;
};

kernel void exact_causal_sdpa_fwd_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    device float *lse_out [[buffer(4)]],
    constant ExactSdpaParams &p [[buffer(5)]],
    device atomic_uint *status [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    if ((ulong)idx >= (ulong)p.total_heads * (ulong)p.time) return;
    uint bh = idx / p.time;
    uint t = idx - bh * p.time;
    uint b = bh / p.heads;
    uint h = bh - b * p.heads;
    uint rep = p.heads / p.kv_heads;
    uint kvh = b * p.kv_heads + h / rep;
    ulong q_off = (ulong)idx * (ulong)p.dim;
    ulong kv_head_off = (ulong)kvh * (ulong)p.time * (ulong)p.dim;
    uint k_start = 0u;
    if (p.window > 0u && t + 1u > p.window) {
        k_start = t + 1u - p.window;
    }
    float mx = exact_sdpa_score(q, k, q_off, kv_head_off + (ulong)k_start * (ulong)p.dim, p.dim, p.scale, status);
    for (uint j = k_start + 1u; j <= t; ++j) {
        float sc = exact_sdpa_score(q, k, q_off, kv_head_off + (ulong)j * (ulong)p.dim, p.dim, p.scale, status);
        if (sc > mx) mx = sc;
    }
    float sum = 0.0f;
    for (uint j = k_start; j <= t; ++j) {
        float sc = exact_sdpa_score(q, k, q_off, kv_head_off + (ulong)j * (ulong)p.dim, p.dim, p.scale, status);
        sum = sum + exp_exact_f32(sc - mx);
    }
    float lse = log_sum_exp_exact_f32(mx, sum);
    exact_report(status, lse);
    lse_out[idx] = lse;
    for (uint d = 0u; d < p.dim; ++d) {
        float acc = 0.0f;
        for (uint j = k_start; j <= t; ++j) {
            float sc = exact_sdpa_score(q, k, q_off, kv_head_off + (ulong)j * (ulong)p.dim, p.dim, p.scale, status);
            float prob = exp_exact_f32(sc - mx) / sum;
            float vv = v[kv_head_off + (ulong)j * (ulong)p.dim + (ulong)d];
            exact_report(status, vv);
            float prod = prob * vv;
            acc = acc + prod;
        }
        exact_report(status, acc);
        out[q_off + d] = acc;
    }
}

kernel void exact_causal_sdpa_bwd_delta_f32(
    device const float *gy [[buffer(0)]],
    device const float *out [[buffer(1)]],
    device float *delta [[buffer(2)]],
    constant uint &total_rows [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    device atomic_uint *status [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= total_rows) return;
    ulong base = (ulong)idx * (ulong)dim;
    float acc = 0.0f;
    for (uint d = 0u; d < dim; ++d) {
        float g = gy[base + (ulong)d];
        float o = out[base + (ulong)d];
        exact_report(status, g);
        exact_report(status, o);
        float prod = g * o;
        acc = acc + prod;
    }
    exact_report(status, acc);
    delta[idx] = acc;
}

kernel void exact_causal_sdpa_bwd_dq_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *gy [[buffer(3)]],
    device const float *lse [[buffer(4)]],
    device const float *delta [[buffer(5)]],
    device float *gq [[buffer(6)]],
    constant ExactSdpaParams &p [[buffer(7)]],
    device atomic_uint *status [[buffer(8)]],
    uint idx [[thread_position_in_grid]])
{
    if ((ulong)idx >= (ulong)p.total_heads * (ulong)p.time) return;
    uint bh = idx / p.time;
    uint t = idx - bh * p.time;
    uint b = bh / p.heads;
    uint h = bh - b * p.heads;
    uint rep = p.heads / p.kv_heads;
    uint kvh = b * p.kv_heads + h / rep;
    ulong q_off = (ulong)idx * (ulong)p.dim;
    ulong kv_head_off = (ulong)kvh * (ulong)p.time * (ulong)p.dim;
    uint k_start = 0u;
    if (p.window > 0u && t + 1u > p.window) {
        k_start = t + 1u - p.window;
    }
    float row_lse = lse[idx];
    float expected = delta[idx];
    exact_report(status, row_lse);
    exact_report(status, expected);
    for (uint d = 0u; d < p.dim; ++d) {
        float acc = 0.0f;
        for (uint j = k_start; j <= t; ++j) {
            ulong k_off = kv_head_off + (ulong)j * (ulong)p.dim;
            float sc = exact_sdpa_score(q, k, q_off, k_off, p.dim, p.scale, status);
            float prob = exp_exact_f32(sc - row_lse);
            exact_report(status, prob);
            float dp = 0.0f;
            for (uint c = 0u; c < p.dim; ++c) {
                float gv = gy[q_off + (ulong)c];
                float vv = v[k_off + (ulong)c];
                exact_report(status, gv);
                exact_report(status, vv);
                float pv = gv * vv;
                dp = dp + pv;
            }
            float diff = dp - expected;
            float p_diff = prob * diff;
            float coef = p.scale * p_diff;
            float prod = coef * k[k_off + (ulong)d];
            acc = acc + prod;
        }
        exact_report(status, acc);
        gq[q_off + (ulong)d] = acc;
    }
}

kernel void exact_causal_sdpa_bwd_dk_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *gy [[buffer(3)]],
    device const float *lse [[buffer(4)]],
    device const float *delta [[buffer(5)]],
    device float *gk [[buffer(6)]],
    constant ExactSdpaParams &p [[buffer(7)]],
    device atomic_uint *status [[buffer(8)]],
    uint idx [[thread_position_in_grid]])
{
    uint rep = p.heads / p.kv_heads;
    uint total_kv_heads = p.total_heads / rep;
    if ((ulong)idx >= (ulong)total_kv_heads * (ulong)p.time) return;
    uint kvh = idx / p.time;
    uint j = idx - kvh * p.time;
    uint b = kvh / p.kv_heads;
    uint kv_in_b = kvh - b * p.kv_heads;
    ulong k_off = (ulong)idx * (ulong)p.dim;
    uint t_end = p.time;
    if (p.window > 0u && j + p.window < p.time) {
        t_end = j + p.window;
    }
    for (uint d = 0u; d < p.dim; ++d) {
        float acc = 0.0f;
        for (uint r = 0u; r < rep; ++r) {
            uint bh = b * p.heads + kv_in_b * rep + r;
            ulong q_head_off = (ulong)bh * (ulong)p.time;
            for (uint t = j; t < t_end; ++t) {
                ulong row_idx = q_head_off + (ulong)t;
                ulong q_off = row_idx * (ulong)p.dim;
                float sc = exact_sdpa_score(q, k, q_off, k_off, p.dim, p.scale, status);
                float row_lse = lse[row_idx];
                exact_report(status, row_lse);
                float prob = exp_exact_f32(sc - row_lse);
                exact_report(status, prob);
                float dp = 0.0f;
                for (uint c = 0u; c < p.dim; ++c) {
                    float gv = gy[q_off + (ulong)c];
                    float vv = v[k_off + (ulong)c];
                    exact_report(status, gv);
                    exact_report(status, vv);
                    float pv = gv * vv;
                    dp = dp + pv;
                }
                float row_delta = delta[row_idx];
                exact_report(status, row_delta);
                float diff = dp - row_delta;
                float p_diff = prob * diff;
                float coef = p.scale * p_diff;
                float prod = coef * q[q_off + (ulong)d];
                acc = acc + prod;
            }
        }
        exact_report(status, acc);
        gk[k_off + (ulong)d] = acc;
    }
}

kernel void exact_causal_sdpa_bwd_dv_f32(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *gy [[buffer(2)]],
    device const float *lse [[buffer(3)]],
    device float *gv [[buffer(4)]],
    constant ExactSdpaParams &p [[buffer(5)]],
    device atomic_uint *status [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    uint rep = p.heads / p.kv_heads;
    uint total_kv_heads = p.total_heads / rep;
    if ((ulong)idx >= (ulong)total_kv_heads * (ulong)p.time) return;
    uint kvh = idx / p.time;
    uint j = idx - kvh * p.time;
    uint b = kvh / p.kv_heads;
    uint kv_in_b = kvh - b * p.kv_heads;
    ulong k_off = (ulong)idx * (ulong)p.dim;
    uint t_end = p.time;
    if (p.window > 0u && j + p.window < p.time) {
        t_end = j + p.window;
    }
    for (uint d = 0u; d < p.dim; ++d) {
        float acc = 0.0f;
        for (uint r = 0u; r < rep; ++r) {
            uint bh = b * p.heads + kv_in_b * rep + r;
            ulong q_head_off = (ulong)bh * (ulong)p.time;
            for (uint t = j; t < t_end; ++t) {
                ulong row_idx = q_head_off + (ulong)t;
                ulong q_off = row_idx * (ulong)p.dim;
                float sc = exact_sdpa_score(q, k, q_off, k_off, p.dim, p.scale, status);
                float row_lse = lse[row_idx];
                exact_report(status, row_lse);
                float prob = exp_exact_f32(sc - row_lse);
                exact_report(status, prob);
                float g = gy[q_off + (ulong)d];
                exact_report(status, g);
                float prod = prob * g;
                acc = acc + prod;
            }
        }
        exact_report(status, acc);
        gv[k_off + (ulong)d] = acc;
    }
}

// --- Cross-Entropy ---

struct ExactCeParams {
    uint rows;
    uint vocab;
    uint has_ignore;
    uint ignore_index;
    float denom;
};

kernel void exact_ce_fwd_rows_f32(
    device const float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *row_loss [[buffer(2)]],
    constant ExactCeParams &p [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.rows || p.vocab == 0u) return;
    uint tgt = targets[row];
    if (p.has_ignore != 0u && tgt == p.ignore_index) {
        row_loss[row] = 0.0f;
        return;
    }
    if (tgt >= p.vocab) {
        exact_raise(status);
        row_loss[row] = f64_to_f32(F64{0x7ff80000u, 0u});
        return;
    }
    ulong base = (ulong)row * (ulong)p.vocab;
    float mx = logits[base];
    exact_report(status, mx);
    for (uint c = 1u; c < p.vocab; ++c) {
        float v = logits[base + c];
        exact_report(status, v);
        if (v > mx) mx = v;
    }
    float picked = logits[base + tgt];
    float sum = 0.0f;
    for (uint c = 0u; c < p.vocab; ++c) {
        sum = sum + exp_exact_f32(logits[base + c] - mx);
    }
    float loss = 0.0f;
    if (picked == mx && sum == 1.0f) {
        float other = 0.0f;
        for (uint c = 0u; c < p.vocab; ++c) {
            if (c != tgt) {
                other = other + exp_exact_f32(logits[base + c] - mx);
            }
        }
        if (other > 0.0f) {
            loss = log1p_exact_f32(other);
        } else {
            loss = (mx + ln_exact_f32(sum)) - picked;
        }
    } else {
        loss = (mx + ln_exact_f32(sum)) - picked;
    }
    exact_report(status, loss);
    row_loss[row] = loss;
}

kernel void exact_ce_fwd_mean_f32(
    device const float *row_loss [[buffer(0)]],
    device float *out_mean [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    constant float &denom [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    float total = 0.0f;
    for (uint r = 0u; r < rows; ++r) {
        float rl = row_loss[r];
        exact_report(status, rl);
        total = total + rl;
    }
    float mean = total / denom;
    exact_report(status, mean);
    out_mean[0] = mean;
}

kernel void exact_ce_bwd_f32(
    device const float *logits [[buffer(0)]],
    device const uint *targets [[buffer(1)]],
    device float *grad [[buffer(2)]],
    constant ExactCeParams &p [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= p.rows || p.vocab == 0u) return;
    ulong base = (ulong)row * (ulong)p.vocab;
    uint tgt = targets[row];
    if (p.has_ignore != 0u && tgt == p.ignore_index) {
        for (uint c = 0u; c < p.vocab; ++c) {
            grad[base + c] = 0.0f;
        }
        return;
    }
    if (tgt >= p.vocab) {
        exact_raise(status);
        float qnan = f64_to_f32(F64{0x7ff80000u, 0u});
        for (uint c = 0u; c < p.vocab; ++c) {
            grad[base + c] = qnan;
        }
        return;
    }
    float mx = logits[base];
    exact_report(status, mx);
    for (uint c = 1u; c < p.vocab; ++c) {
        float v = logits[base + c];
        exact_report(status, v);
        if (v > mx) mx = v;
    }
    float picked = logits[base + tgt];
    float sum = 0.0f;
    for (uint c = 0u; c < p.vocab; ++c) {
        sum = sum + exp_exact_f32(logits[base + c] - mx);
    }
    float other = 0.0f;
    if (picked == mx && sum == 1.0f) {
        for (uint c = 0u; c < p.vocab; ++c) {
            if (c != tgt) {
                other = other + exp_exact_f32(logits[base + c] - mx);
            }
        }
    }
    if (other > 0.0f) {
        float d = 1.0f + other;
        for (uint c = 0u; c < p.vocab; ++c) {
            float g = 0.0f;
            if (c == tgt) {
                g = -(other / d) / p.denom;
            } else {
                g = (exp_exact_f32(logits[base + c] - mx) / d) / p.denom;
            }
            exact_report(status, g);
            grad[base + c] = g;
        }
    } else {
        for (uint c = 0u; c < p.vocab; ++c) {
            float prob = exp_exact_f32(logits[base + c] - mx) / sum;
            float g = prob / p.denom;
            if (c == tgt) {
                g = g - (1.0f / p.denom);
            }
            exact_report(status, g);
            grad[base + c] = g;
        }
    }
}

// --- Elementwise ---

kernel void exact_silu_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    device atomic_uint *status [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    exact_report(status, v);
    float out_v = v * exact_sigmoid(v);
    exact_report(status, out_v);
    y[i] = out_v;
}

kernel void exact_silu_bwd_f32(
    device const float *x [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *gx [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    float g = gy[i];
    exact_report(status, v);
    exact_report(status, g);
    float s = exact_sigmoid(v);
    float inner = 1.0f + v * (1.0f - s);
    float out_v = (g * s) * inner;
    exact_report(status, out_v);
    gx[i] = out_v;
}

kernel void exact_sigmoid_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    device atomic_uint *status [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    exact_report(status, v);
    float out_v = exact_sigmoid(v);
    exact_report(status, out_v);
    y[i] = out_v;
}

kernel void exact_sigmoid_bwd_f32(
    device const float *x [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *gx [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    float g = gy[i];
    exact_report(status, v);
    exact_report(status, g);
    float out_v = (g * exact_sigmoid(v)) * exact_sigmoid(-v);
    exact_report(status, out_v);
    gx[i] = out_v;
}

kernel void exact_mul_fwd_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float av = a[i];
    float bv = b[i];
    exact_report(status, av);
    exact_report(status, bv);
    float out_v = av * bv;
    exact_report(status, out_v);
    y[i] = out_v;
}

kernel void exact_residual_add_fwd_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float av = a[i];
    float bv = b[i];
    exact_report(status, av);
    exact_report(status, bv);
    float out_v = av + bv;
    exact_report(status, out_v);
    y[i] = out_v;
}

kernel void exact_relu_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    device atomic_uint *status [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    exact_report(status, v);
    float out_v = (v > 0.0f) ? v : 0.0f;
    exact_report(status, out_v);
    y[i] = out_v;
}

kernel void exact_relu_bwd_f32(
    device const float *x [[buffer(0)]],
    device const float *gy [[buffer(1)]],
    device float *gx [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    float g = gy[i];
    exact_report(status, v);
    exact_report(status, g);
    float out_v = (v > 0.0f) ? g : 0.0f;
    exact_report(status, out_v);
    gx[i] = out_v;
}

kernel void exact_scale_fwd_f32(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant float &scale [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float v = x[i];
    exact_report(status, v);
    exact_report(status, scale);
    float out_v = v * scale;
    exact_report(status, out_v);
    y[i] = out_v;
}

// --- Zero-copy strided F32/F16 exact pointwise kernels ---

static inline float exact_load_elem(
    device const uchar *raw,
    ulong byte_off,
    ulong elem_idx,
    uint is_f16)
{
    if (is_f16 != 0u) {
        device const ushort *p = reinterpret_cast<device const ushort *>(raw + byte_off);
        return float(as_type<half>(p[elem_idx]));
    }
    device const float *p = reinterpret_cast<device const float *>(raw + byte_off);
    return p[elem_idx];
}

// Zero-copy strided F32/F16 exact unary forward.
// mode: 0=relu, 1=silu, 2=sigmoid, 6=scale.
// geom: [shape[0..rank], strides[0..rank]].
kernel void exact_strided_unary(
    device const uchar *x_raw [[buffer(0)]],
    device const uint *geom [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &rank [[buffer(4)]],
    constant uint &mode [[buffer(5)]],
    constant uint &is_f16 [[buffer(6)]],
    constant ulong &x_off [[buffer(7)]],
    constant float &scalar [[buffer(8)]],
    device atomic_uint *status [[buffer(9)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    uint rem = i;
    ulong xi = 0ul;
    for (uint a = rank; a > 0u; --a) {
        uint ax = a - 1u;
        uint ext = geom[ax];
        uint coord = rem % ext;
        rem /= ext;
        xi += (ulong)coord * (ulong)geom[rank + ax];
    }
    float v = exact_load_elem(x_raw, x_off, xi, is_f16);
    exact_report(status, v);
    float out_v = 0.0f;
    switch (mode) {
        case 0u:
            out_v = (v > 0.0f) ? v : 0.0f;
            break;
        case 1u:
            out_v = v * exact_sigmoid(v);
            break;
        case 2u:
            out_v = exact_sigmoid(v);
            break;
        case 6u:
            exact_report(status, scalar);
            out_v = v * scalar;
            break;
        default:
            exact_raise(status);
            out_v = f64_to_f32(F64{0x7ff80000u, 0u});
            break;
    }
    exact_report(status, out_v);
    y[i] = out_v;
}

// Zero-copy strided + broadcasted F32/F16 exact binary forward.
// mode: 0=add, 1=mul.
// geom: [out_shape[0..rank], a_strides[0..rank], b_strides[0..rank]].
kernel void exact_strided_binary(
    device const uchar *a_raw [[buffer(0)]],
    device const uchar *b_raw [[buffer(1)]],
    device const uint *geom [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant uint &rank [[buffer(5)]],
    constant uint &mode [[buffer(6)]],
    constant uint &flags [[buffer(7)]],
    constant ulong &a_off [[buffer(8)]],
    constant ulong &b_off [[buffer(9)]],
    device atomic_uint *status [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    uint rem = i;
    ulong ai = 0ul;
    ulong bi = 0ul;
    for (uint a = rank; a > 0u; --a) {
        uint ax = a - 1u;
        uint ext = geom[ax];
        uint coord = rem % ext;
        rem /= ext;
        ai += (ulong)coord * (ulong)geom[rank + ax];
        bi += (ulong)coord * (ulong)geom[2u * rank + ax];
    }
    float va = exact_load_elem(a_raw, a_off, ai, flags & 1u);
    float vb = exact_load_elem(b_raw, b_off, bi, (flags >> 1u) & 1u);
    exact_report(status, va);
    exact_report(status, vb);
    float out_v = 0.0f;
    if (mode == 0u) {
        out_v = va + vb;
    } else if (mode == 1u) {
        out_v = va * vb;
    } else {
        exact_raise(status);
        out_v = f64_to_f32(F64{0x7ff80000u, 0u});
    }
    exact_report(status, out_v);
    y[i] = out_v;
}

// --- AdamW (transactional f64 check + apply) ---

struct ExactAdamParams {
    uint n;
    uint flags;
    uint coeffs[16];
};

struct ExactAdamOut {
    float p;
    float m;
    float v;
    bool bad;
};

static inline F64 adam_coeff(constant ExactAdamParams &cfg, uint idx) {
    return F64{cfg.coeffs[2u * idx], cfg.coeffs[2u * idx + 1u]};
}

static inline ExactAdamOut exact_adam_step_elem(
    float p0,
    float g0,
    float m0,
    float v0,
    constant ExactAdamParams &cfg)
{
    bool decays = (cfg.flags & 1u) != 0u;
    bool low = (cfg.flags & 2u) != 0u;
    F64 g = f64_from_f32(g0);
    F64 m_in = f64_from_f32(m0);
    F64 v_in = f64_from_f32(v0);
    F64 m = low
        ? f64_add(m_in, f64_mul(adam_coeff(cfg, 4u), f64_sub(g, m_in)))
        : f64_sub(g, f64_mul(f64_sub(g, m_in), adam_coeff(cfg, 3u)));
    F64 v = f64_add(f64_mul(adam_coeff(cfg, 5u), v_in), f64_mul(f64_mul(adam_coeff(cfg, 6u), g), g));
    F64 denom = f64_add(f64_div(f64_sqrt(v), adam_coeff(cfg, 1u)), adam_coeff(cfg, 2u));
    F64 delta = f64_div(f64_mul(f64_neg(adam_coeff(cfg, 0u)), m), denom);
    F64 q = f64_from_f32(p0);
    if (decays) {
        q = f64_mul(q, adam_coeff(cfg, 7u));
    }
    q = f64_add(q, delta);
    float new_p = (!decays && f64_is_zero(delta)) ? p0 : f64_to_f32(q);
    float m32 = f64_to_f32(m);
    float v32 = f64_to_f32(v);
    bool bad = f32_nonfinite(p0) || f32_nonfinite(g0) || f32_nonfinite(m0) || f32_nonfinite(v0)
        || !f64_is_finite(m) || !f64_is_finite(v) || !f64_is_finite(denom) || !f64_is_finite(delta)
        || f32_nonfinite(new_p) || f32_nonfinite(m32) || f32_nonfinite(v32);
    return ExactAdamOut{new_p, m32, v32, bad};
}

kernel void exact_adamw_check_f32(
    device const float *param [[buffer(0)]],
    device const float *grad [[buffer(1)]],
    device const float *m1 [[buffer(2)]],
    device const float *m2 [[buffer(3)]],
    device atomic_uint *bad_flag [[buffer(4)]],
    constant ExactAdamParams &cfg [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= cfg.n) return;
    if (exact_adam_step_elem(param[i], grad[i], m1[i], m2[i], cfg).bad) {
        atomic_fetch_or_explicit(bad_flag, 1u, memory_order_relaxed);
    }
}

kernel void exact_adamw_apply_f32(
    device float *param [[buffer(0)]],
    device const float *grad [[buffer(1)]],
    device float *m1 [[buffer(2)]],
    device float *m2 [[buffer(3)]],
    device const uint *bad_flag [[buffer(4)]],
    constant ExactAdamParams &cfg [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= cfg.n) return;
    if (bad_flag[0] != 0u) return;
    ExactAdamOut o = exact_adam_step_elem(param[i], grad[i], m1[i], m2[i], cfg);
    param[i] = o.p;
    m1[i] = o.m;
    m2[i] = o.v;
}
