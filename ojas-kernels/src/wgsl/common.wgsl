// Shared by every ojas-wgpu module.
//
// Binding 0 is sixteen u32 parameter words. Word 15 is the fault id of the
// op that launched the kernel: its op index + 1, or 0 for a launch that
// reports nothing. Binding 1 is the backend's fault words. Words 0..6 are a
// 224-bit op mask (ops 0..31 in word 0, ..., 192..223 in word 6): a kernel
// that produces a non-finite value ORs its op's bit in and keeps going, and
// the host reports it at the next synchronization.
// Word 7 holds the first faulting op (index + 1, 0 = none): only the lane
// whose OR newly set the bit tries to claim it, so the clean path costs
// nothing and a fault costs one compare-exchange per op. Dispatches all write
// binding 1, so wgpu orders them, and "first" is first in recording order.
//
// Non-finite tests use the exponent bits, not `x != x`, so a compiler that
// assumes finite math cannot fold them away.

struct Params { w: array<vec4<u32>, 4>, }

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> fault: array<atomic<u32>>;

fn pw(i: u32) -> u32 { return P.w[i >> 2u][i & 3u]; }
fn pf(i: u32) -> f32 { return bitcast<f32>(pw(i)); }
fn nonfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
// (p, 1 / p) for a positive normal m, with p = 2^min(floor(log2 m), 126): a
// power of two at most m whose reciprocal is a normal f32. A sum of squares
// of values scaled by it cannot overflow (|x| <= m gives |x / p| < 4), and
// x * (1 / p) is exact wherever the product stays normal, so no divide (which
// fast math may turn into a reciprocal that flushes past 2^126) is needed.
fn pow2_scale(m: f32) -> vec2<f32> {
    let e = min(bitcast<u32>(m) & 0x7f800000u, 0x7e800000u);
    return vec2<f32>(bitcast<f32>(e), bitcast<f32>(0x7f000000u - e));
}
// x / p for p a power of two (a positive normal f32 with a zero mantissa,
// such as pow2_scale's), exactly: a quotient below the normal range is the
// zero of x's sign, one past FLT_MAX the infinity of its sign. It works on
// the exponent bits, so fast math can neither turn it into a reciprocal that
// flushes nor reassociate it. A zero or non-finite x comes back unchanged.
fn div_pow2(x: f32, p: f32) -> f32 {
    let b = bitcast<u32>(x);
    let ex = i32((b >> 23u) & 0xffu);
    if (ex == 0 || ex == 255) {
        return x;
    }
    let e = ex - (i32((bitcast<u32>(p) >> 23u) & 0xffu) - 127);
    let sign = b & 0x80000000u;
    if (e <= 0) {
        return bitcast<f32>(sign);
    }
    if (e >= 255) {
        return bitcast<f32>(sign | 0x7f800000u);
    }
    return bitcast<f32>(sign | (u32(e) << 23u) | (b & 0x007fffffu));
}
const FAULT_RANGE_BIT: u32 = 0x80000000u;

fn claim_first(word: u32) {
    let op_id = word & 0x7fffffffu;
    let is_nf = (word & FAULT_RANGE_BIT) == 0u;
    // The weak form may fail spuriously; retry until claimed, upgraded, or taken.
    loop {
        let cur = atomicLoad(&fault[7]);
        if (cur == 0u) {
            let r = atomicCompareExchangeWeak(&fault[7], 0u, word);
            if (r.exchanged) { break; }
            continue;
        }
        // Within the same op, NonFinite takes precedence over OutOfRange.
        if (is_nf && cur == (op_id | FAULT_RANGE_BIT)) {
            let r = atomicCompareExchangeWeak(&fault[7], cur, op_id);
            if (r.exchanged) { break; }
            continue;
        }
        break;
    }
}
fn raise() {
    let id = pw(15u);
    // The host refuses an id above 224, so this never drops a real fault; it
    // keeps a bad id from writing into the first-op word.
    if (id == 0u || id > 224u) { return; }
    let index = id - 1u;
    let bit = 1u << (index & 31u);
    let _old = atomicOr(&fault[index >> 5u], bit);
    claim_first(id);
}
fn raise_range() {
    let id = pw(15u);
    if (id == 0u || id > 224u) { return; }
    let index = id - 1u;
    let bit = 1u << (index & 31u);
    let old = atomicOr(&fault[index >> 5u], bit);
    if ((old & bit) == 0u) { claim_first(id | FAULT_RANGE_BIT); }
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

// Same branch split as the CPU reference, so neither side overflows exp().
fn sigmoid(x: f32) -> f32 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    let z = exp(x);
    return z / (1.0 + z);
}
