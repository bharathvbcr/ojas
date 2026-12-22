// Fixed-order, non-FMA Numerics::Exact kernels for ojas-wgpu.
//
// Every reduction walks ascending from index 0 in a single lane (no parallel
// tree reductions, no split-K, no atomics on float accumulators), and every f32
// operation goes through `ex_add`, `ex_sub`, `ex_mul`, `ex_div` or `ex_sqrt`
// below. Separate statements are not enough: WGSL (15.7.5) lets an
// implementation fuse and reassociate however the source is laid out, and wgpu
// compiles Metal shaders with fast math, which does. Transcendentals (`exp_exact_f32`, `ln_exact_f32`,
// `log1p_exact_f32`, `log_sum_exp_exact_f32`) use 48-bit double-float
// (`vec2<f32>`) arithmetic so they match `ojas_core`'s pure-Rust f64 helpers
// bit-for-bit after the single final rounding to f32.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> y0: array<f32>;
@group(0) @binding(6) var<storage, read_write> y1: array<f32>;
@group(0) @binding(7) var<storage, read_write> y2: array<f32>;
@group(0) @binding(8) var<storage, read> u0: array<u32>;
@group(0) @binding(9) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read> status_in: array<u32>;
@group(0) @binding(11) var<storage, read> x3: array<f32>;
@group(0) @binding(12) var<storage, read> x4: array<f32>;
@group(0) @binding(13) var<storage, read> x5: array<f32>;
@group(0) @binding(14) var<storage, read> u1: array<u32>;
@group(0) @binding(15) var<storage, read> u2: array<u32>;

// --- Pure-u32 IEEE-754 binary64 (F64) arithmetic ---
//
// WGSL lacks native f64, and Mesa NIR / SPIR-V algebraic optimizers simplify
// Knuth two_sum double-float error terms to zero. Emulating IEEE-754 f64 in
// u32 is 100% immune to FMA contraction and float reassociation and matches
// Rust's f64 bit-for-bit across all drivers.

struct U64 { hi: u32, lo: u32, }
struct F64 { hi: u32, lo: u32, }

fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return U64(a.hi + b.hi + carry, lo);
}

fn u64_sub(a: U64, b: U64) -> U64 {
    let borrow = select(0u, 1u, a.lo < b.lo);
    return U64(a.hi - b.hi - borrow, a.lo - b.lo);
}

fn u64_ge(a: U64, b: U64) -> bool {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

fn u64_shl(a: U64, s: u32) -> U64 {
    if (s == 0u) { return a; }
    if (s >= 64u) { return U64(0u, 0u); }
    if (s >= 32u) { return U64(a.lo << (s - 32u), 0u); }
    return U64((a.hi << s) | (a.lo >> (32u - s)), a.lo << s);
}

fn u64_shr(a: U64, s: u32) -> U64 {
    if (s == 0u) { return a; }
    if (s >= 64u) { return U64(0u, 0u); }
    if (s >= 32u) { return U64(0u, a.hi >> (s - 32u)); }
    return U64(a.hi >> s, (a.lo >> s) | (a.hi << (32u - s)));
}

fn u64_shr_sticky(a: U64, s: u32) -> U64 {
    if (s == 0u) { return a; }
    if (s >= 64u) {
        return U64(0u, select(0u, 1u, (a.hi | a.lo) != 0u));
    }
    var r = u64_shr(a, s);
    var lost = false;
    if (s >= 32u) {
        let m = s - 32u;
        lost = a.lo != 0u || (m > 0u && (a.hi & ((1u << m) - 1u)) != 0u);
    } else {
        lost = (a.lo & ((1u << s) - 1u)) != 0u;
    }
    if (lost) { r.lo = r.lo | 1u; }
    return r;
}

fn u64_clz(a: U64) -> u32 {
    if (a.hi != 0u) { return countLeadingZeros(a.hi); }
    return 32u + countLeadingZeros(a.lo);
}

fn f64_is_nan(a: F64) -> bool {
    let e = (a.hi >> 20u) & 0x7ffu;
    return e == 0x7ffu && (((a.hi & 0x000fffffu) | a.lo) != 0u);
}

fn f64_is_inf(a: F64) -> bool {
    let e = (a.hi >> 20u) & 0x7ffu;
    return e == 0x7ffu && (((a.hi & 0x000fffffu) | a.lo) == 0u);
}

fn f64_is_finite(a: F64) -> bool {
    return ((a.hi >> 20u) & 0x7ffu) != 0x7ffu;
}

fn f64_is_zero(a: F64) -> bool {
    return ((a.hi & 0x7fffffffu) | a.lo) == 0u;
}

fn f64_neg(a: F64) -> F64 {
    return F64(a.hi ^ 0x80000000u, a.lo);
}

fn f64_from_f32(x: f32) -> F64 {
    let b = bitcast<u32>(x);
    let sign = b & 0x80000000u;
    let exp = (b >> 23u) & 0xffu;
    let frac = b & 0x007fffffu;
    if (exp == 0u) {
        if (frac == 0u) { return F64(sign, 0u); }
        let lz = countLeadingZeros(frac) - 8u;
        let norm = (frac << lz) & 0x007fffffu;
        return F64(sign | ((897u - lz) << 20u) | (norm >> 3u), norm << 29u);
    }
    if (exp == 0xffu) {
        if (frac == 0u) { return F64(sign | 0x7ff00000u, 0u); }
        return F64(sign | 0x7ff80000u | (frac >> 3u), frac << 29u);
    }
    return F64(sign | ((exp + 896u) << 20u) | (frac >> 3u), frac << 29u);
}

fn f64_to_f32(a: F64) -> f32 {
    let sign = a.hi & 0x80000000u;
    let exp = (a.hi >> 20u) & 0x7ffu;
    let frac_hi = a.hi & 0x000fffffu;
    if (exp == 0x7ffu) {
        if ((frac_hi | a.lo) == 0u) { return bitcast<f32>(sign | 0x7f800000u); }
        return bitcast<f32>(sign | 0x7fc00000u | (frac_hi << 3u) | (a.lo >> 29u));
    }
    if (exp == 0u) { return bitcast<f32>(sign); }
    let e32 = i32(exp) - 896;
    if (e32 >= 255) { return bitcast<f32>(sign | 0x7f800000u); }
    let sig24 = 0x00800000u | (frac_hi << 3u) | (a.lo >> 29u);
    let rem29 = a.lo & 0x1fffffffu;
    if (e32 > 0) {
        let half = 0x10000000u;
        let inc = select(0u, 1u, rem29 > half || (rem29 == half && (sig24 & 1u) != 0u));
        let m = (sig24 & 0x007fffffu) + inc;
        return bitcast<f32>(sign | ((u32(e32) << 23u) + m));
    }
    let shift = u32(1 - e32);
    if (shift >= 25u) { return bitcast<f32>(sign); }
    let q = sig24 >> shift;
    let lost = sig24 & ((1u << shift) - 1u);
    let half = 1u << (shift - 1u);
    let inc = select(0u, 1u, lost > half || (lost == half && (rem29 != 0u || (q & 1u) != 0u)));
    return bitcast<f32>(sign | (q + inc));
}

fn f64_pack_round(sign: u32, exp_in: i32, sig_in: U64, round_bit: bool, sticky: bool) -> F64 {
    var exp = exp_in;
    var sig = sig_in;
    if (round_bit && (sticky || (sig.lo & 1u) != 0u)) {
        sig = u64_add(sig, U64(0u, 1u));
        if ((sig.hi & 0x00200000u) != 0u) {
            sig = u64_shr(sig, 1u);
            exp = exp + 1;
        }
    }
    if (exp >= 2047) { return F64(sign | 0x7ff00000u, 0u); }
    if (exp <= 0) { return F64(sign, 0u); }
    return F64(sign | (u32(exp) << 20u) | (sig.hi & 0x000fffffu), sig.lo);
}

fn f64_add(a_in: F64, b_in: F64) -> F64 {
    if (f64_is_nan(a_in)) { return a_in; }
    if (f64_is_nan(b_in)) { return b_in; }
    let a_inf = f64_is_inf(a_in);
    let b_inf = f64_is_inf(b_in);
    if (a_inf || b_inf) {
        if (a_inf && b_inf && ((a_in.hi ^ b_in.hi) & 0x80000000u) != 0u) {
            return F64(0x7ff80000u, 0u);
        }
        if (a_inf) { return a_in; }
        return b_in;
    }
    if (f64_is_zero(a_in)) {
        if (f64_is_zero(b_in)) { return F64(a_in.hi & b_in.hi & 0x80000000u, 0u); }
        return b_in;
    }
    if (f64_is_zero(b_in)) { return a_in; }
    var a = a_in;
    var b = b_in;
    let mag_a = U64(a.hi & 0x7fffffffu, a.lo);
    let mag_b = U64(b.hi & 0x7fffffffu, b.lo);
    if (!u64_ge(mag_a, mag_b)) {
        let tmp = a; a = b; b = tmp;
    }
    let sa = a.hi & 0x80000000u;
    let sb = b.hi & 0x80000000u;
    var exp = i32((a.hi >> 20u) & 0x7ffu);
    let eb = i32((b.hi >> 20u) & 0x7ffu);
    // Shift 53-bit significands left by 3 bits for G, R, S bits (MSB at bit 55 -> hi bit 23).
    let ma = u64_shl(U64(0x00100000u | (a.hi & 0x000fffffu), a.lo), 3u);
    let mb0 = u64_shl(U64(0x00100000u | (b.hi & 0x000fffffu), b.lo), 3u);
    let mb = u64_shr_sticky(mb0, u32(exp - eb));
    var sum = U64(0u, 0u);
    if (sa == sb) {
        sum = u64_add(ma, mb);
        if ((sum.hi & 0x01000000u) != 0u) {
            sum = u64_shr_sticky(sum, 1u);
            exp = exp + 1;
        }
    } else {
        sum = u64_sub(ma, mb);
        if ((sum.hi | sum.lo) == 0u) { return F64(0u, 0u); }
        let lz = u64_clz(sum);
        if (lz > 8u) {
            let sh = lz - 8u;
            sum = u64_shl(sum, sh);
            exp = exp - i32(sh);
        }
    }
    let round_bit = (sum.lo & 4u) != 0u;
    let sticky = (sum.lo & 3u) != 0u;
    let sig = u64_shr(sum, 3u);
    return f64_pack_round(sa, exp, sig, round_bit, sticky);
}

fn f64_sub(a: F64, b: F64) -> F64 {
    return f64_add(a, f64_neg(b));
}

fn f64_mul(a: F64, b: F64) -> F64 {
    let sign = (a.hi ^ b.hi) & 0x80000000u;
    if (f64_is_nan(a)) { return a; }
    if (f64_is_nan(b)) { return b; }
    let a_inf = f64_is_inf(a);
    let b_inf = f64_is_inf(b);
    let a_zero = f64_is_zero(a);
    let b_zero = f64_is_zero(b);
    if ((a_inf && b_zero) || (b_inf && a_zero)) { return F64(0x7ff80000u, 0u); }
    if (a_inf || b_inf) { return F64(sign | 0x7ff00000u, 0u); }
    if (a_zero || b_zero) { return F64(sign, 0u); }
    let ea = i32((a.hi >> 20u) & 0x7ffu);
    let eb = i32((b.hi >> 20u) & 0x7ffu);
    let ma = U64(0x00100000u | (a.hi & 0x000fffffu), a.lo);
    let mb = U64(0x00100000u | (b.hi & 0x000fffffu), b.lo);
    // 53x53 -> 106-bit product via 16-bit limbs.
    let a0 = ma.lo & 0xffffu;
    let a1 = ma.lo >> 16u;
    let a2 = ma.hi & 0xffffu;
    let a3 = ma.hi >> 16u;
    let b0 = mb.lo & 0xffffu;
    let b1 = mb.lo >> 16u;
    let b2 = mb.hi & 0xffffu;
    let b3 = mb.hi >> 16u;
    var c = a0 * b0;
    let w0 = c & 0xffffu; c = c >> 16u;
    let t1 = a0 * b1 + a1 * b0;
    c = c + (t1 & 0xffffu); let w1 = c & 0xffffu; c = (c >> 16u) + (t1 >> 16u);
    let t2a = a0 * b2 + a1 * b1;
    let t2b = a2 * b0;
    let t2 = t2a + t2b;
    let c2 = select(0u, 0x10000u, t2 < t2a);
    c = c + (t2 & 0xffffu); let w2 = c & 0xffffu; c = (c >> 16u) + (t2 >> 16u) + c2;
    let t3a = a0 * b3 + a1 * b2;
    let t3b = a2 * b1 + a3 * b0;
    let t3 = t3a + t3b;
    let c3 = select(0u, 0x10000u, t3 < t3a);
    c = c + (t3 & 0xffffu); let w3 = c & 0xffffu; c = (c >> 16u) + (t3 >> 16u) + c3;
    let t4a = a1 * b3 + a2 * b2;
    let t4b = a3 * b1;
    let t4 = t4a + t4b;
    let c4 = select(0u, 0x10000u, t4 < t4a);
    c = c + (t4 & 0xffffu); let w4 = c & 0xffffu; c = (c >> 16u) + (t4 >> 16u) + c4;
    let t5 = a2 * b3 + a3 * b2;
    c = c + (t5 & 0xffffu); let w5 = c & 0xffffu; c = (c >> 16u) + (t5 >> 16u);
    c = c + a3 * b3;
    let w6 = c & 0xffffu;
    let w7 = c >> 16u;
    let p_lo = U64((w3 << 16u) | w2, (w1 << 16u) | w0);
    let p_hi = U64((w7 << 16u) | w6, (w5 << 16u) | w4);
    // Product sits in bits 104..0 or 105..0 (p_hi.hi bits 8..0 -> bit 40..41 of p_hi).
    // Bit 105 is bit 9 of p_hi.hi (0x0200u); bit 104 is bit 8 of p_hi.hi (0x0100u).
    var exp = ea + eb - 1023;
    var sig = U64(0u, 0u);
    var round_bit = false;
    var sticky = false;
    if ((p_hi.hi & 0x0200u) != 0u) {
        exp = exp + 1;
        // Extract bits 105..53 -> shift p_hi left 11 and pull top 11 bits of p_lo.hi
        sig = U64((p_hi.hi << 11u) | (p_hi.lo >> 21u), (p_hi.lo << 11u) | (p_lo.hi >> 21u));
        round_bit = (p_lo.hi & 0x00100000u) != 0u;
        sticky = ((p_lo.hi & 0x000fffffu) | p_lo.lo) != 0u;
    } else {
        // Extract bits 104..52 -> shift p_hi left 12 and pull top 12 bits of p_lo.hi
        sig = U64((p_hi.hi << 12u) | (p_hi.lo >> 20u), (p_hi.lo << 12u) | (p_lo.hi >> 20u));
        round_bit = (p_lo.hi & 0x00080000u) != 0u;
        sticky = ((p_lo.hi & 0x0007ffffu) | p_lo.lo) != 0u;
    }
    return f64_pack_round(sign, exp, sig, round_bit, sticky);
}

fn f64_div(a: F64, b: F64) -> F64 {
    let sign = (a.hi ^ b.hi) & 0x80000000u;
    if (f64_is_nan(a)) { return a; }
    if (f64_is_nan(b)) { return b; }
    let a_inf = f64_is_inf(a);
    let b_inf = f64_is_inf(b);
    let a_zero = f64_is_zero(a);
    let b_zero = f64_is_zero(b);
    if ((a_inf && b_inf) || (a_zero && b_zero)) { return F64(0x7ff80000u, 0u); }
    if (a_inf || b_zero) { return F64(sign | 0x7ff00000u, 0u); }
    if (a_zero || b_inf) { return F64(sign, 0u); }
    let ea = i32((a.hi >> 20u) & 0x7ffu);
    let eb = i32((b.hi >> 20u) & 0x7ffu);
    var r = U64(0x00100000u | (a.hi & 0x000fffffu), a.lo);
    let d = U64(0x00100000u | (b.hi & 0x000fffffu), b.lo);
    var exp = ea - eb + 1023;
    if (!u64_ge(r, d)) {
        r = u64_shl(r, 1u);
        exp = exp - 1;
    }
    var q = U64(0u, 0u);
    for (var i = 0u; i < 54u; i = i + 1u) {
        q = u64_shl(q, 1u);
        if (u64_ge(r, d)) {
            r = u64_sub(r, d);
            q.lo = q.lo | 1u;
        }
        r = u64_shl(r, 1u);
    }
    let round_bit = (q.lo & 1u) != 0u;
    let sticky = (r.hi | r.lo) != 0u;
    let sig = u64_shr(q, 1u);
    return f64_pack_round(sign, exp, sig, round_bit, sticky);
}

fn f64_sqrt(a: F64) -> F64 {
    if (f64_is_nan(a)) { return a; }
    if (f64_is_zero(a)) { return a; }
    if ((a.hi & 0x80000000u) != 0u) { return F64(0x7ff80000u, 0u); }
    if (f64_is_inf(a)) { return a; }
    var e = i32((a.hi >> 20u) & 0x7ffu) - 1023;
    var m = U64(0x00100000u | (a.hi & 0x000fffffu), a.lo);
    if ((e & 1) != 0) {
        m = u64_shl(m, 1u);
        e = e - 1;
    }
    let exp = (e >> 1u) + 1023;
    var rem = U64(0u, 0u);
    var root = U64(0u, 0u);
    for (var i = 0u; i < 54u; i = i + 1u) {
        var pair = 0u;
        if (i < 27u) {
            let bit_pos = 52u - 2u * i;
            pair = u64_shr(m, bit_pos).lo & 3u;
        }
        rem = u64_shl(rem, 2u);
        rem.lo = rem.lo | pair;
        let trial = U64((root.hi << 2u) | (root.lo >> 30u), (root.lo << 2u) | 1u);
        root = u64_shl(root, 1u);
        if (u64_ge(rem, trial)) {
            rem = u64_sub(rem, trial);
            root.lo = root.lo | 1u;
        }
    }
    let round_bit = (root.lo & 1u) != 0u;
    let sticky = (rem.hi | rem.lo) != 0u;
    let sig = u64_shr(root, 1u);
    return f64_pack_round(0u, exp, sig, round_bit, sticky);
}

// --- f32 operations no compiler may merge ---
//
// `ex_opaque` returns `x` unchanged: it XORs the bits with parameter word 14,
// which the host always leaves 0 for this module and the compiler cannot know.
// Its input must therefore be materialised as one rounded f32, so an operation
// on either side cannot be fused or reassociated across it.
//
// `+`, `-` and `*` are correctly rounded in WGSL (15.7.4.1). The direction is
// not specified, so the parity tests are what hold an adapter to nearest-even.
// `/` is only good to 2.5 ULP and `sqrt` is derived from it, so those two run
// in the binary64 arithmetic above: 53 bits is enough for the second rounding
// to f32 to give the correctly rounded f32 result.
fn ex_opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ pw(14u)); }
fn ex_add(a: f32, b: f32) -> f32 { return ex_opaque(a + b); }
fn ex_sub(a: f32, b: f32) -> f32 { return ex_opaque(a - b); }
fn ex_mul(a: f32, b: f32) -> f32 { return ex_opaque(a * b); }
fn ex_div(a: f32, b: f32) -> f32 { return f64_to_f32(f64_div(f64_from_f32(a), f64_from_f32(b))); }
fn ex_sqrt(a: f32) -> f32 { return f64_to_f32(f64_sqrt(f64_from_f32(a))); }

fn exp2_j16(j: u32) -> F64 {
    switch (j) {
        case 0u: { return F64(0x3ff00000u, 0x00000000u); }
        case 1u: { return F64(0x3ff0b558u, 0x6cf9890fu); }
        case 2u: { return F64(0x3ff172b8u, 0x3c7d517bu); }
        case 3u: { return F64(0x3ff2387au, 0x6e756238u); }
        case 4u: { return F64(0x3ff306feu, 0x0a31b715u); }
        case 5u: { return F64(0x3ff3dea6u, 0x4c123422u); }
        case 6u: { return F64(0x3ff4bfdau, 0xd5362a27u); }
        case 7u: { return F64(0x3ff5ab07u, 0xdd485429u); }
        case 8u: { return F64(0x3ff6a09eu, 0x667f3bcdu); }
        case 9u: { return F64(0x3ff7a114u, 0x73eb0187u); }
        case 10u: { return F64(0x3ff8ace5u, 0x422aa0dbu); }
        case 11u: { return F64(0x3ff9c491u, 0x82a3f090u); }
        case 12u: { return F64(0x3ffae89fu, 0x995ad3adu); }
        case 13u: { return F64(0x3ffc199bu, 0xdd85529cu); }
        case 14u: { return F64(0x3ffd5818u, 0xdcfba487u); }
        default: { return F64(0x3ffea4afu, 0xa2a490dau); }
    }
}

fn f64_ldexp(a: F64, q: i32) -> F64 {
    if (f64_is_zero(a) || !f64_is_finite(a)) { return a; }
    let e = i32((a.hi >> 20u) & 0x7ffu) + q;
    if (e >= 2047) { return F64((a.hi & 0x80000000u) | 0x7ff00000u, 0u); }
    if (e <= 0) { return F64(a.hi & 0x80000000u, 0u); }
    return F64((a.hi & 0x800fffffu) | (u32(e) << 20u), a.lo);
}

fn exp_exact_f32(x: f32) -> f32 {
    if (nonfinite(x)) {
        if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) {
            return x;
        }
        return select(0.0, bitcast<f32>(0x7f800000u), x > 0.0);
    }
    if (x > 89.0) { return bitcast<f32>(0x7f800000u); }
    if (x < -104.0) { return 0.0; }
    let xd = f64_from_f32(x);
    let inv_ln2_16 = F64(0x40371547u, 0x652b82feu);
    let kf_f32 = f64_to_f32(f64_mul(xd, inv_ln2_16));
    let k = i32(round(kf_f32));
    let kf = f64_from_f32(f32(k));
    let ln2_16 = F64(0x3fa62e42u, 0xfefa39efu);
    let r = f64_sub(xd, f64_mul(kf, ln2_16));
    let r2 = f64_mul(r, r);
    let c5 = F64(0x3f811111u, 0x11111111u);
    let c4 = F64(0x3fa55555u, 0x55555555u);
    let c3 = F64(0x3fc55555u, 0x55555555u);
    let c2 = F64(0x3fe00000u, 0x00000000u);
    let poly = f64_add(c2, f64_mul(r, f64_add(c3, f64_mul(r, f64_add(c4, f64_mul(r, c5))))));
    let p = f64_add(r, f64_mul(r2, poly));
    let j = u32(k & 15);
    let q = k >> 4u;
    let t = exp2_j16(j);
    let val = f64_add(t, f64_mul(t, p));
    return f64_to_f32(f64_ldexp(val, q));
}

fn ln_wide_f64(x: f32) -> F64 {
    let bits = bitcast<u32>(x);
    var e = i32((bits >> 23u) & 0xffu) - 127;
    var m = bitcast<f32>((bits & 0x007fffffu) | (127u << 23u));
    if (m > bitcast<f32>(0x3fb504f3u)) {
        m = ex_mul(m, 0.5);
        e = e + 1;
    }
    let md = f64_from_f32(m);
    let one = F64(0x3ff00000u, 0x00000000u);
    let two = F64(0x40000000u, 0x00000000u);
    let z = f64_div(f64_sub(md, one), f64_add(md, one));
    let z2 = f64_mul(z, z);
    var series = F64(0u, 0u);
    for (var k: i32 = 8; k >= 0; k = k - 1) {
        let denom = f64_from_f32(f32(2 * k + 1));
        series = f64_add(f64_mul(series, z2), f64_div(one, denom));
    }
    let ln2 = F64(0x3fe62e42u, 0xfefa39efu);
    let ef = f64_from_f32(f32(e));
    let term = f64_mul(two, f64_mul(z, series));
    return f64_add(f64_mul(ef, ln2), term);
}

fn ln_exact_f32(x: f32) -> f32 {
    if (nonfinite(x) || !(x > 0.0)) {
        return bitcast<f32>(0x7fc00000u);
    }
    return f64_to_f32(ln_wide_f64(x));
}

fn log_sum_exp_exact_f32(mx: f32, sum: f32) -> f32 {
    if (nonfinite(mx) || nonfinite(sum) || !(sum > 0.0)) {
        return bitcast<f32>(0x7fc00000u);
    }
    return f64_to_f32(f64_add(f64_from_f32(mx), ln_wide_f64(sum)));
}

fn log1p_exact_f32(x: f32) -> f32 {
    if (nonfinite(x) || x < 0.0 || x > 1.0) {
        return bitcast<f32>(0x7fc00000u);
    }
    if (x == 0.0) { return 0.0; }
    let xd = f64_from_f32(x);
    let two = F64(0x40000000u, 0x00000000u);
    let z = f64_div(xd, f64_add(two, xd));
    let z2 = f64_mul(z, z);
    var term = z;
    var sum = F64(0u, 0u);
    for (var k: u32 = 0u; k < 14u; k = k + 1u) {
        let contrib = f64_div(term, f64_from_f32(f32(2u * k + 1u)));
        sum = f64_add(sum, contrib);
        term = f64_mul(term, z2);
    }
    return f64_to_f32(f64_mul(two, sum));
}

fn exact_sigmoid(x: f32) -> f32 {
    if (x >= 0.0) {
        return ex_div(1.0, ex_add(1.0, exp_exact_f32(-x)));
    }
    let e = exp_exact_f32(x);
    return ex_div(e, ex_add(1.0, e));
}

fn exact_lane(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

// --- Fixed-order non-FMA GEMM: one lane per output element ---
// Words: 0 M, 1 N, 2 K, 3 a_rs, 4 a_cs, 5 b_rs, 6 b_cs, 7 a_off, 8 b_off, 9 c_off, 10 acc
// x0 = A, x1 = B, y0 = C.
@compute @workgroup_size(256, 1, 1)
fn exact_gemm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let m_len = pw(0u);
    let n_len = pw(1u);
    if (idx >= m_len * n_len) { return; }
    let row = idx / n_len;
    let col = idx - row * n_len;
    let k_len = pw(2u);
    let a_rs = pw(3u);
    let a_cs = pw(4u);
    let b_rs = pw(5u);
    let b_cs = pw(6u);
    let a_base = pw(7u) + row * a_rs;
    let b_base = pw(8u) + col * b_cs;
    let c_idx = pw(9u) + idx;
    var acc = 0.0;
    if (pw(10u) == 1u) {
        acc = y0[c_idx];
    }
    for (var k = 0u; k < k_len; k = k + 1u) {
        let a = x0[a_base + k * a_cs];
        let b = x1[b_base + k * b_rs];
        acc = ex_add(acc, ex_mul(a, b));
    }
    report(acc);
    y0[c_idx] = acc;
}

// --- Fixed-order RMSNorm forward: one lane per row ---
// Words: 0 rows, 1 dim, 2 eps bits. x0 = x, x1 = weight, y0 = y.
@compute @workgroup_size(256, 1, 1)
fn exact_rms_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let eps = pf(2u);
    let base = row * dim;
    var sum_sq = 0.0;
    for (var c = 0u; c < dim; c = c + 1u) {
        let v = x0[base + c];
        sum_sq = ex_add(sum_sq, ex_mul(v, v));
    }
    let denom = ex_add(ex_div(sum_sq, f32(dim)), eps);
    if (nonfinite(denom) || !(denom > 0.0)) {
        raise();
    }
    let rstd = ex_div(1.0, ex_sqrt(denom));
    for (var c = 0u; c < dim; c = c + 1u) {
        let out_v = ex_mul(ex_mul(x0[base + c], rstd), x1[c]);
        report(out_v);
        y0[base + c] = out_v;
    }
}

// --- Fixed-order RMSNorm backward dx + rstd: one lane per row ---
// Words: 0 rows, 1 dim, 2 eps bits. x0 = x, x1 = weight, x2 = grad_y, y0 = grad_x, y1 = rstd.
@compute @workgroup_size(256, 1, 1)
fn exact_rms_bwd_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let eps = pf(2u);
    let base = row * dim;
    var sum_sq = 0.0;
    for (var c = 0u; c < dim; c = c + 1u) {
        let v = x0[base + c];
        sum_sq = ex_add(sum_sq, ex_mul(v, v));
    }
    let denom = ex_add(ex_div(sum_sq, f32(dim)), eps);
    if (nonfinite(denom) || !(denom > 0.0)) {
        raise();
    }
    let rstd = ex_div(1.0, ex_sqrt(denom));
    y1[row] = rstd;
    var dot = 0.0;
    for (var c = 0u; c < dim; c = c + 1u) {
        let dxhat = ex_mul(x2[base + c], x1[c]);
        let xhat = ex_mul(x0[base + c], rstd);
        dot = ex_add(dot, ex_mul(dxhat, xhat));
    }
    let mean = ex_mul(dot, ex_div(1.0, f32(dim)));
    for (var c = 0u; c < dim; c = c + 1u) {
        let dxhat = ex_mul(x2[base + c], x1[c]);
        let xhat = ex_mul(x0[base + c], rstd);
        let out_v = ex_mul(ex_sub(dxhat, ex_mul(xhat, mean)), rstd);
        report(out_v);
        y0[base + c] = out_v;
    }
}

// --- Fixed-order RMSNorm backward dw: one lane per column ---
// Words: 0 rows, 1 dim. x0 = x, x1 = rstd, x2 = grad_y, y0 = grad_w.
@compute @workgroup_size(256, 1, 1)
fn exact_rms_bwd_dw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let col = exact_lane(wg, nwg, lid);
    let dim = pw(1u);
    if (col >= dim) { return; }
    let rows = pw(0u);
    var acc = 0.0;
    for (var r = 0u; r < rows; r = r + 1u) {
        let xhat = ex_mul(x0[r * dim + col], x1[r]);
        acc = ex_add(acc, ex_mul(x2[r * dim + col], xhat));
    }
    report(acc);
    y0[col] = acc;
}

// --- Fixed-order Softmax forward: one lane per row ---
// Words: 0 rows, 1 dim. x0 = x, y0 = y.
@compute @workgroup_size(256, 1, 1)
fn exact_softmax_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let base = row * dim;
    var mx = x0[base];
    report(mx);
    for (var c = 1u; c < dim; c = c + 1u) {
        let v = x0[base + c];
        report(v);
        if (v > mx) { mx = v; }
    }
    var sum = 0.0;
    for (var c = 0u; c < dim; c = c + 1u) {
        sum = ex_add(sum, exp_exact_f32(ex_sub(x0[base + c], mx)));
    }
    report(sum);
    for (var c = 0u; c < dim; c = c + 1u) {
        let p = ex_div(exp_exact_f32(ex_sub(x0[base + c], mx)), sum);
        report(p);
        y0[base + c] = p;
    }
}

// --- Fixed-order Softmax backward: one lane per row (f64 dot matching CPU Exact) ---
// Words: 0 rows, 1 dim. x0 = y, x1 = grad_y, y0 = grad_x.
@compute @workgroup_size(256, 1, 1)
fn exact_softmax_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let dim = pw(1u);
    let base = row * dim;
    var dot = F64(0u, 0u);
    for (var c = 0u; c < dim; c = c + 1u) {
        let yv = x0[base + c];
        let gv = x1[base + c];
        report(yv);
        report(gv);
        let prod = f64_mul(f64_from_f32(yv), f64_from_f32(gv));
        dot = f64_add(dot, prod);
    }
    for (var c = 0u; c < dim; c = c + 1u) {
        let yv = f64_from_f32(x0[base + c]);
        let gv = f64_from_f32(x1[base + c]);
        let out_v = f64_to_f32(f64_mul(yv, f64_sub(gv, dot)));
        report(out_v);
        y0[base + c] = out_v;
    }
}

// --- Fixed-order Causal SDPA forward: one lane per (bh, t) query row ---
// Words: 0 batch*heads, 1 time, 2 dim, 3 scale bits, 4 kv_heads, 5 heads, 6 window (0 = full).
// x0 = Q [B*H, T, D], x1 = K [B*KVH, T, D], x2 = V [B*KVH, T, D].
// y0 = out [B*H, T, D], y1 = lse [B*H, T].
fn sdpa_score(q_off: u32, k_off: u32, dim: u32, scale: f32) -> f32 {
    var dot = 0.0;
    for (var d = 0u; d < dim; d = d + 1u) {
        dot = ex_add(dot, ex_mul(x0[q_off + d], x1[k_off + d]));
    }
    let sc = ex_mul(dot, scale);
    report(sc);
    return sc;
}

@compute @workgroup_size(256, 1, 1)
fn exact_sdpa_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let total_heads = pw(0u);
    let time = pw(1u);
    if (idx >= total_heads * time) { return; }
    let bh = idx / time;
    let t = idx - bh * time;
    let dim = pw(2u);
    let scale = pf(3u);
    let kv_heads = pw(4u);
    let heads = pw(5u);
    let window = pw(6u);
    let b = bh / heads;
    let h = bh - b * heads;
    let rep = heads / kv_heads;
    let kvh = b * kv_heads + h / rep;
    let q_off = idx * dim;
    let kv_head_off = kvh * time * dim;
    var k_start = 0u;
    if (window > 0u && t + 1u > window) {
        k_start = t + 1u - window;
    }
    // Pass 1: max score
    var mx = sdpa_score(q_off, kv_head_off + k_start * dim, dim, scale);
    for (var j = k_start + 1u; j <= t; j = j + 1u) {
        let sc = sdpa_score(q_off, kv_head_off + j * dim, dim, scale);
        if (sc > mx) { mx = sc; }
    }
    // Pass 2: exp sum
    var sum = 0.0;
    for (var j = k_start; j <= t; j = j + 1u) {
        let sc = sdpa_score(q_off, kv_head_off + j * dim, dim, scale);
        sum = ex_add(sum, exp_exact_f32(ex_sub(sc, mx)));
    }
    let lse = log_sum_exp_exact_f32(mx, sum);
    report(lse);
    y1[idx] = lse;
    // Pass 3: weighted value sum in ascending key order per d
    for (var d = 0u; d < dim; d = d + 1u) {
        var acc = 0.0;
        for (var j = k_start; j <= t; j = j + 1u) {
            let sc = sdpa_score(q_off, kv_head_off + j * dim, dim, scale);
            let p = ex_div(exp_exact_f32(ex_sub(sc, mx)), sum);
            acc = ex_add(acc, ex_mul(p, x2[kv_head_off + j * dim + d]));
        }
        report(acc);
        y0[q_off + d] = acc;
    }
}

// --- Fixed-order Causal SDPA backward ---
// Pass 0 (delta): x0 = grad_y, x1 = out, y0 = delta [total_heads * time].
// Words: 0 total_rows (total_heads * time), 1 dim.
@compute @workgroup_size(256, 1, 1)
fn exact_sdpa_bwd_delta(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let total_rows = pw(0u);
    if (idx >= total_rows) { return; }
    let dim = pw(1u);
    let base = idx * dim;
    var acc = 0.0;
    for (var d = 0u; d < dim; d = d + 1u) {
        acc = ex_add(acc, ex_mul(x0[base + d], x1[base + d]));
    }
    report(acc);
    y0[idx] = acc;
}

// Pass 1 (grad_q): x0 = q, x1 = k, x2 = v, x3 = grad_y, x4 = lse, x5 = delta, y0 = grad_q.
// Words: 0 total_heads, 1 time, 2 dim, 3 scale_bits, 4 kv_heads, 5 heads, 6 window.
@compute @workgroup_size(256, 1, 1)
fn exact_sdpa_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let total_heads = pw(0u);
    let time = pw(1u);
    if (idx >= total_heads * time) { return; }
    let bh = idx / time;
    let t = idx - bh * time;
    let dim = pw(2u);
    let scale = pf(3u);
    let kv_heads = pw(4u);
    let heads = pw(5u);
    let window = pw(6u);
    let b = bh / heads;
    let h = bh - b * heads;
    let rep = heads / kv_heads;
    let kvh = b * kv_heads + h / rep;
    let q_off = idx * dim;
    let kv_head_off = kvh * time * dim;
    var k_start = 0u;
    if (window > 0u && t + 1u > window) {
        k_start = t + 1u - window;
    }
    let row_lse = x4[idx];
    let expected = x5[idx];
    report(row_lse);
    report(expected);
    for (var d = 0u; d < dim; d = d + 1u) {
        var acc = 0.0;
        for (var j = k_start; j <= t; j = j + 1u) {
            let k_off = kv_head_off + j * dim;
            let sc = sdpa_score(q_off, k_off, dim, scale);
            let p = exp_exact_f32(ex_sub(sc, row_lse));
            report(p);
            var dp = 0.0;
            for (var c = 0u; c < dim; c = c + 1u) {
                dp = ex_add(dp, ex_mul(x3[q_off + c], x2[k_off + c]));
            }
            let coef = ex_mul(scale, ex_mul(p, ex_sub(dp, expected)));
            acc = ex_add(acc, ex_mul(coef, x1[k_off + d]));
        }
        report(acc);
        y0[q_off + d] = acc;
    }
}

// Pass 2 (grad_k): x0 = q, x1 = k, x2 = v, x3 = grad_y, x4 = lse, x5 = delta, y0 = grad_k.
// Words: 0 total_kv_heads, 1 time, 2 dim, 3 scale_bits, 4 kv_heads, 5 heads, 6 window.
@compute @workgroup_size(256, 1, 1)
fn exact_sdpa_bwd_dk(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let total_kv_heads = pw(0u);
    let time = pw(1u);
    if (idx >= total_kv_heads * time) { return; }
    let kvh = idx / time;
    let j = idx - kvh * time;
    let dim = pw(2u);
    let scale = pf(3u);
    let kv_heads = pw(4u);
    let heads = pw(5u);
    let window = pw(6u);
    let b = kvh / kv_heads;
    let kv_in_b = kvh - b * kv_heads;
    let rep = heads / kv_heads;
    let k_off = idx * dim;
    var t_end = time;
    if (window > 0u && j + window < time) {
        t_end = j + window;
    }
    for (var d = 0u; d < dim; d = d + 1u) {
        var acc = 0.0;
        for (var r = 0u; r < rep; r = r + 1u) {
            let bh = b * heads + kv_in_b * rep + r;
            let q_head_off = bh * time;
            for (var t = j; t < t_end; t = t + 1u) {
                let row_idx = q_head_off + t;
                let q_off = row_idx * dim;
                let sc = sdpa_score(q_off, k_off, dim, scale);
                let p = exp_exact_f32(ex_sub(sc, x4[row_idx]));
                report(p);
                var dp = 0.0;
                for (var c = 0u; c < dim; c = c + 1u) {
                    dp = ex_add(dp, ex_mul(x3[q_off + c], x2[k_off + c]));
                }
                let coef = ex_mul(scale, ex_mul(p, ex_sub(dp, x5[row_idx])));
                acc = ex_add(acc, ex_mul(coef, x0[q_off + d]));
            }
        }
        report(acc);
        y0[k_off + d] = acc;
    }
}

// Pass 3 (grad_v): x0 = q, x1 = k, x3 = grad_y, x4 = lse, y0 = grad_v.
// Words: 0 total_kv_heads, 1 time, 2 dim, 3 scale_bits, 4 kv_heads, 5 heads, 6 window.
@compute @workgroup_size(256, 1, 1)
fn exact_sdpa_bwd_dv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = exact_lane(wg, nwg, lid);
    let total_kv_heads = pw(0u);
    let time = pw(1u);
    if (idx >= total_kv_heads * time) { return; }
    let kvh = idx / time;
    let j = idx - kvh * time;
    let dim = pw(2u);
    let scale = pf(3u);
    let kv_heads = pw(4u);
    let heads = pw(5u);
    let window = pw(6u);
    let b = kvh / kv_heads;
    let kv_in_b = kvh - b * kv_heads;
    let rep = heads / kv_heads;
    let k_off = idx * dim;
    var t_end = time;
    if (window > 0u && j + window < time) {
        t_end = j + window;
    }
    for (var d = 0u; d < dim; d = d + 1u) {
        var acc = 0.0;
        for (var r = 0u; r < rep; r = r + 1u) {
            let bh = b * heads + kv_in_b * rep + r;
            let q_head_off = bh * time;
            for (var t = j; t < t_end; t = t + 1u) {
                let row_idx = q_head_off + t;
                let q_off = row_idx * dim;
                let sc = sdpa_score(q_off, k_off, dim, scale);
                let p = exp_exact_f32(ex_sub(sc, x4[row_idx]));
                report(p);
                acc = ex_add(acc, ex_mul(p, x3[q_off + d]));
            }
        }
        report(acc);
        y0[k_off + d] = acc;
    }
}

// --- Fixed-order Cross-Entropy forward (per-row loss) + ascending mean ---
// Words: 0 rows, 1 vocab, 2 has_ignore, 3 ignore_index.
// x0 = logits [rows, vocab], u0 = targets [rows], y0 = row_loss [rows].
@compute @workgroup_size(256, 1, 1)
fn exact_ce_fwd_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let vocab = pw(1u);
    let has_ignore = pw(2u) != 0u;
    let ignore = pw(3u);
    let tgt = u0[row];
    if (has_ignore && tgt == ignore) {
        y0[row] = 0.0;
        return;
    }
    let base = row * vocab;
    var mx = x0[base];
    report(mx);
    for (var c = 1u; c < vocab; c = c + 1u) {
        let v = x0[base + c];
        report(v);
        if (v > mx) { mx = v; }
    }
    let picked = x0[base + tgt];
    var sum = 0.0;
    for (var c = 0u; c < vocab; c = c + 1u) {
        sum = ex_add(sum, exp_exact_f32(ex_sub(x0[base + c], mx)));
    }
    var loss = 0.0;
    if (picked == mx && sum == 1.0) {
        var other = 0.0;
        for (var c = 0u; c < vocab; c = c + 1u) {
            if (c != tgt) {
                other = ex_add(other, exp_exact_f32(ex_sub(x0[base + c], mx)));
            }
        }
        if (other > 0.0) {
            loss = log1p_exact_f32(other);
        } else {
            loss = ex_sub(ex_add(mx, ln_exact_f32(sum)), picked);
        }
    } else {
        loss = ex_sub(ex_add(mx, ln_exact_f32(sum)), picked);
    }
    report(loss);
    y0[row] = loss;
}

// Words: 0 rows, 1 denom bits. x0 = row_loss [rows], y0 = mean [1].
@compute @workgroup_size(1, 1, 1)
fn exact_ce_fwd_mean(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if (flat_group(wg, nwg) >= 1u) { return; }
    let rows = pw(0u);
    let denom = pf(1u);
    var total = 0.0;
    for (var r = 0u; r < rows; r = r + 1u) {
        total = ex_add(total, x0[r]);
    }
    let mean = ex_div(total, denom);
    report(mean);
    y0[0] = mean;
}

// --- Fixed-order Cross-Entropy backward: one lane per row ---
// Words: 0 rows, 1 vocab, 2 has_ignore, 3 ignore_index, 4 denom bits.
// x0 = logits [rows, vocab], u0 = targets [rows], y0 = grad_logits [rows, vocab].
@compute @workgroup_size(256, 1, 1)
fn exact_ce_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = exact_lane(wg, nwg, lid);
    if (row >= pw(0u)) { return; }
    let vocab = pw(1u);
    let has_ignore = pw(2u) != 0u;
    let ignore = pw(3u);
    let denom = pf(4u);
    let base = row * vocab;
    let tgt = u0[row];
    if (has_ignore && tgt == ignore) {
        for (var c = 0u; c < vocab; c = c + 1u) {
            y0[base + c] = 0.0;
        }
        return;
    }
    var mx = x0[base];
    report(mx);
    for (var c = 1u; c < vocab; c = c + 1u) {
        let v = x0[base + c];
        report(v);
        if (v > mx) { mx = v; }
    }
    let picked = x0[base + tgt];
    var sum = 0.0;
    for (var c = 0u; c < vocab; c = c + 1u) {
        sum = ex_add(sum, exp_exact_f32(ex_sub(x0[base + c], mx)));
    }
    var other = 0.0;
    if (picked == mx && sum == 1.0) {
        for (var c = 0u; c < vocab; c = c + 1u) {
            if (c != tgt) {
                other = ex_add(other, exp_exact_f32(ex_sub(x0[base + c], mx)));
            }
        }
    }
    if (other > 0.0) {
        let d = ex_add(1.0, other);
        for (var c = 0u; c < vocab; c = c + 1u) {
            var g = 0.0;
            if (c == tgt) {
                g = ex_div(-ex_div(other, d), denom);
            } else {
                g = ex_div(ex_div(exp_exact_f32(ex_sub(x0[base + c], mx)), d), denom);
            }
            report(g);
            y0[base + c] = g;
        }
    } else {
        for (var c = 0u; c < vocab; c = c + 1u) {
            let p = ex_div(exp_exact_f32(ex_sub(x0[base + c], mx)), sum);
            var g = ex_div(p, denom);
            if (c == tgt) {
                g = ex_sub(g, ex_div(1.0, denom));
            }
            report(g);
            y0[base + c] = g;
        }
    }
}

// --- Fixed-order elementwise activations using exp_exact_f32 ---
@compute @workgroup_size(256, 1, 1)
fn exact_silu_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    let out_v = ex_mul(v, exact_sigmoid(v));
    report(out_v);
    y0[i] = out_v;
}

@compute @workgroup_size(256, 1, 1)
fn exact_silu_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let gy = x1[i];
    report(v);
    report(gy);
    let s = exact_sigmoid(v);
    let inner = ex_add(1.0, ex_mul(v, ex_sub(1.0, s)));
    let out_v = ex_mul(ex_mul(gy, s), inner);
    report(out_v);
    y0[i] = out_v;
}

@compute @workgroup_size(256, 1, 1)
fn exact_sigmoid_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    report(v);
    let out_v = exact_sigmoid(v);
    report(out_v);
    y0[i] = out_v;
}

@compute @workgroup_size(256, 1, 1)
fn exact_sigmoid_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let v = x0[i];
    let gy = x1[i];
    report(v);
    report(gy);
    let out_v = ex_mul(ex_mul(gy, exact_sigmoid(v)), exact_sigmoid(-v));
    report(out_v);
    y0[i] = out_v;
}

// --- Zero-copy strided F32/F16 exact pointwise kernels ---

fn exact_f16_to_f32(h: u32) -> f32 {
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

fn exact_load_u0(elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let h = (u0[elem_idx >> 1u] >> ((elem_idx & 1u) * 16u)) & 0xffffu;
        return exact_f16_to_f32(h);
    }
    return bitcast<f32>(u0[elem_idx]);
}

fn exact_load_u1(elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let h = (u1[elem_idx >> 1u] >> ((elem_idx & 1u) * 16u)) & 0xffffu;
        return exact_f16_to_f32(h);
    }
    return bitcast<f32>(u1[elem_idx]);
}

// Words: 0 elems, 1 rank, 2 op (0=relu, 1=silu, 2=sigmoid, 6=scale),
//        3 a_elem_offset, 4 is_f16, 5 scalar_bits (for scale).
// u0 = raw_a, u1 = geom ([shape[0..rank], strides[0..rank]]), y0 = output.
@compute @workgroup_size(256, 1, 1)
fn exact_strided_unary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var ai = pw(3u);
    for (var a = rank; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = u1[ax];
        let coord = rem % ext;
        rem = rem / ext;
        ai = ai + coord * u1[rank + ax];
    }
    let v = exact_load_u0(ai, pw(4u));
    report(v);
    let mode = pw(2u);
    var out_v = 0.0;
    if (mode == 0u) {
        out_v = select(0.0, v, v > 0.0);
    } else if (mode == 1u) {
        out_v = ex_mul(v, exact_sigmoid(v));
    } else if (mode == 2u) {
        out_v = exact_sigmoid(v);
    } else if (mode == 6u) {
        let sc = pf(5u);
        report(sc);
        out_v = ex_mul(v, sc);
    } else {
        raise();
        out_v = bitcast<f32>(0x7fc00000u);
    }
    report(out_v);
    y0[i] = out_v;
}

// Words: 0 elems, 1 rank, 2 op (0=add, 1=mul),
//        3 a_elem_offset, 4 b_elem_offset, 5 dtype_flags (bit0=a_f16, bit1=b_f16).
// u0 = raw_a, u1 = raw_b, u2 = geom ([out_shape[0..rank], a_strides[0..rank], b_strides[0..rank]]), y0 = output.
@compute @workgroup_size(256, 1, 1)
fn exact_strided_binary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var ai = pw(3u);
    var bi = pw(4u);
    for (var a = rank; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = u2[ax];
        let coord = rem % ext;
        rem = rem / ext;
        ai = ai + coord * u2[rank + ax];
        bi = bi + coord * u2[2u * rank + ax];
    }
    let flags = pw(5u);
    let va = exact_load_u0(ai, flags & 1u);
    let vb = exact_load_u1(bi, (flags >> 1u) & 1u);
    report(va);
    report(vb);
    let mode = pw(2u);
    var out_v = 0.0;
    if (mode == 0u) {
        out_v = ex_add(va, vb);
    } else if (mode == 1u) {
        out_v = ex_mul(va, vb);
    } else {
        raise();
        out_v = bitcast<f32>(0x7fc00000u);
    }
    report(out_v);
    y0[i] = out_v;
}

// --- Fixed-order non-FMA AdamW step (f64 matching CPU Exact AdamCoeffs) ---
// Words: 0 len, 1 flags (bit 0 = decays, bit 1 = low weight).
// u0 holds 8 F64 scalars as (hi, lo) u32 pairs:
//   0: step_size, 1: bc2_sqrt, 2: eps, 3: lerp_high,
//   4: one_minus_b1, 5: beta2, 6: one_minus_b2, 7: decay.
struct ExactAdamOut { p: f32, m: f32, v: f32, bad: bool, }

fn adam_f64(idx: u32) -> F64 {
    return F64(u0[2u * idx], u0[2u * idx + 1u]);
}

fn exact_adam_elem(i: u32) -> ExactAdamOut {
    let flags = pw(1u);
    let decays = (flags & 1u) == 1u;
    let low = (flags & 2u) == 2u;
    let p0 = y0[i];
    let g0 = x0[i];
    let m0 = y1[i];
    let v0 = y2[i];
    let g = f64_from_f32(g0);
    let m_in = f64_from_f32(m0);
    let v_in = f64_from_f32(v0);
    var m = F64(0u, 0u);
    if (low) {
        m = f64_add(m_in, f64_mul(adam_f64(4u), f64_sub(g, m_in)));
    } else {
        m = f64_sub(g, f64_mul(f64_sub(g, m_in), adam_f64(3u)));
    }
    let v = f64_add(f64_mul(adam_f64(5u), v_in), f64_mul(f64_mul(adam_f64(6u), g), g));
    let denom = f64_add(f64_div(f64_sqrt(v), adam_f64(1u)), adam_f64(2u));
    let delta = f64_div(f64_mul(f64_neg(adam_f64(0u)), m), denom);
    var q = f64_from_f32(p0);
    if (decays) {
        q = f64_mul(q, adam_f64(7u));
    }
    q = f64_add(q, delta);
    let new_p = select(f64_to_f32(q), p0, !decays && f64_is_zero(delta));
    let m32 = f64_to_f32(m);
    let v32 = f64_to_f32(v);
    let bad = nonfinite(p0) || nonfinite(g0) || nonfinite(m0) || nonfinite(v0)
        || !f64_is_finite(m) || !f64_is_finite(v) || !f64_is_finite(denom) || !f64_is_finite(delta)
        || nonfinite(new_p) || nonfinite(m32) || nonfinite(v32);
    return ExactAdamOut(new_p, m32, v32, bad);
}

@compute @workgroup_size(256, 1, 1)
fn exact_adamw_check(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    if (exact_adam_elem(i).bad) {
        atomicOr(&status[0], 1u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn exact_adamw_apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = exact_lane(wg, nwg, lid);
    if (i >= pw(0u)) { return; }
    if (status_in[0] != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let o = exact_adam_elem(i);
    y0[i] = o.p;
    y1[i] = o.m;
    y2[i] = o.v;
}
