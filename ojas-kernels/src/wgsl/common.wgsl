// Shared by every ojas-wgpu module.
//
// Binding 0 is sixteen u32 parameter words. Word 15 is the fault id of the
// op that launched the kernel: its op index + 1, or 0 for a launch that
// reports nothing. Binding 1 is the backend's fault words. Words 0..3 are a
// 128-bit op mask (ops 0..31 in word 0, 32..63 in word 1, 64..95 in word 2,
// 96..127 in word 3): a kernel that produces a non-finite value ORs its op's
// bit in and keeps going, and the host reports it at the next synchronization.
// Word 4 holds the first faulting op (index + 1, 0 = none): only the lane
// whose OR newly set the bit tries to claim it, so the clean path costs
// nothing and a fault costs one compare-exchange per op. Dispatches all write
// binding 1, so wgpu orders them, and "first" is first in recording order.
// Words 5..7 are unused.
//
// Non-finite tests use the exponent bits, not `x != x`, so a compiler that
// assumes finite math cannot fold them away.

struct Params { w: array<vec4<u32>, 4>, }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> fault: array<atomic<u32>>;

fn pw(i: u32) -> u32 { return P.w[i >> 2u][i & 3u]; }
fn pf(i: u32) -> f32 { return bitcast<f32>(pw(i)); }
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn claim_first(id: u32) {
    // The weak form may fail spuriously; retry until claimed or taken.
    loop {
        let r = atomicCompareExchangeWeak(&fault[4], 0u, id);
        if (r.exchanged || r.old_value != 0u) { break; }
    }
}
fn raise() {
    let id = pw(15u);
    // The host refuses an id above 128, so this never drops a real fault; it
    // keeps a bad id from writing into the first-op word.
    if (id == 0u || id > 128u) { return; }
    let index = id - 1u;
    let bit = 1u << (index & 31u);
    let old = atomicOr(&fault[index >> 5u], bit);
    if ((old & bit) == 0u) { claim_first(id); }
}
fn report(x: f32) { if (nonfinite(x)) { raise(); } }
fn flat_group(wg: vec3<u32>, nwg: vec3<u32>) -> u32 { return wg.y * nwg.x + wg.x; }
// ceil(n / chunk) without the overflow of n + chunk - 1.
fn chunks_of(n: u32, chunk: u32) -> u32 { return n / chunk + select(0u, 1u, n % chunk != 0u); }

// f32 bits to bf16 bits, round to nearest even (ojas_core::f32_to_bf16): a
// NaN keeps its sign and top payload bits and gets the quiet bit 0x0040, so
// a payload only in the dropped bits stays NaN. The largest non-NaN
// magnitude with the sign bit set plus the round increment does not wrap.
fn bf16_bits(w: u32) -> u32 {
    if ((w & 0x7fffffffu) > 0x7f800000u) {
        return (w >> 16u) | 0x0040u;
    }
    return (w + 0x7fffu + ((w >> 16u) & 1u)) >> 16u;
}
// Round an f32 to bf16 and widen it back.
fn bf16_round(v: f32) -> f32 { return bitcast<f32>(bf16_bits(bitcast<u32>(v)) << 16u); }

// f32 bits to IEEE-754 binary16 bits, round to nearest even (ojas_core::f32_to_f16).
fn f16_bits(w: u32) -> u32 {
    let sign = (w >> 16u) & 0x8000u;
    let abs_w = w & 0x7fffffffu;
    if (abs_w > 0x7f800000u) {
        return sign | 0x7e00u | ((abs_w >> 13u) & 0x03ffu);
    }
    let e = i32(abs_w >> 23u) - 112;
    if (e >= 31) {
        return sign | 0x7c00u;
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        let m = (abs_w & 0x007fffffu) | 0x00800000u;
        let shift = u32(14 - e);
        let r = m >> shift;
        let half = 1u << (shift - 1u);
        let mask = (half << 1u) - 1u;
        let rem = m & mask;
        var rounded = r;
        if (rem > half || (rem == half && (r & 1u) == 1u)) {
            rounded = r + 1u;
        }
        return sign | rounded;
    }
    var h = (u32(e) << 10u) | ((abs_w >> 13u) & 0x03ffu);
    let rem = abs_w & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) == 1u)) {
        h = h + 1u;
    }
    return sign | h;
}

// Exact IEEE-754 binary16 bits to f32 bits (ojas_core::f16_to_f32).
fn f16_to_f32_bits(h: u32) -> u32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let man = h & 0x03ffu;
    if (exp == 0u) {
        if (man == 0u) {
            return sign;
        }
        return sign | bitcast<u32>(f32(man) * bitcast<f32>(0x33800000u));
    }
    if (exp == 31u) {
        if (man == 0u) {
            return sign | 0x7f800000u;
        }
        return sign | 0x7f800000u | (man << 13u);
    }
    return sign | ((exp + 112u) << 23u) | (man << 13u);
}

// Round an f32 to f16 and widen it back.
fn f16_round(v: f32) -> f32 { return bitcast<f32>(f16_to_f32_bits(f16_bits(bitcast<u32>(v)))); }

// Same branch split as the CPU reference, so neither side overflows exp().
fn sigmoid(x: f32) -> f32 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    let z = exp(x);
    return z / (1.0 + z);
}
