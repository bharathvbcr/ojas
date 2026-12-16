//! bf16 and f16 bit conversions, without a `half` dependency.
//!
//! Decoding (`*_to_f32`) is exact: every bf16 and f16 value is an f32.
//! Encoding (`f32_to_*`) rounds to nearest, ties to even, and overflows to
//! a signed infinity. NaN keeps its sign and the payload bits that fit (bf16:
//! the top 7 mantissa bits; f16: mantissa `>> 13`) and gets the quiet bit
//! (bf16 `0x0040`, f16 `0x0200`) set, so a NaN whose payload sits only in
//! the dropped low bits stays NaN instead of turning into infinity. A quiet
//! NaN therefore round-trips bit for bit; a signalling NaN comes back quiet.
//! The f16 rule is torch's on arm64 (2.13, measured 2026-10-10); the bf16
//! rule is not, where torch writes `0x7FC0` for every NaN
//! ([`ojas_core::f32_to_bf16`] says why ojas keeps it).

/// `bits << 16`. The rounding lives in `ojas_core` so training and checkpoints share one implementation.
pub fn bf16_to_f32(bits: u16) -> f32 {
    ojas_core::bf16_to_f32(bits)
}

/// Round to nearest even on the dropped 16 bits.
pub fn f32_to_bf16(value: f32) -> u16 {
    ojas_core::f32_to_bf16(value)
}

/// Exact, including subnormals, signed zeros, infinities and NaN payloads.
/// The conversion lives in `ojas_core` so autocast and checkpoints share one implementation.
pub fn f16_to_f32(bits: u16) -> f32 {
    ojas_core::f16_to_f32(bits)
}

/// Round to nearest even; `|value| >= 65520` becomes infinity, values at or
/// below `2^-25` in magnitude become a signed zero.
pub fn f32_to_f16(value: f32) -> u16 {
    ojas_core::f32_to_f16(value)
}

/// Exact OCP FP8 E4M3FN to `f32`.
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    ojas_core::fp8_e4m3_to_f32(bits)
}

/// Round `f32` to OCP FP8 E4M3FN (round-to-nearest-even, saturating finite overflow).
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    ojas_core::f32_to_fp8_e4m3(value)
}

/// Exact OCP FP8 E5M2 to `f32`.
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    ojas_core::fp8_e5m2_to_f32(bits)
}

/// Round `f32` to OCP FP8 E5M2 (round-to-nearest-even).
pub fn f32_to_fp8_e5m2(value: f32) -> u8 {
    ojas_core::f32_to_fp8_e5m2(value)
}

/// Whole blocks of `B` elements go first, over slices the borrow checker can
/// see are disjoint, which lets the loop run without per-element bounds
/// checks: block `i..i + B` writes `[4i, 4i + 4B)` and reads from `2n + 2i`
/// on, and `4i + 4B <= 2n + 2i` exactly when `i + 2B <= n`. The remaining
/// fewer than `2B` elements take the element-at-a-time loop.
pub fn widen_in_place(bytes: &mut [u8], n: usize, widen: impl Fn(u16) -> f32) {
    const B: usize = 1024;
    let mut i = 0;
    while i + 2 * B <= n {
        let (lo, hi) = bytes.split_at_mut(2 * n + 2 * i);
        let dst = &mut lo[4 * i..4 * (i + B)];
        let src = &hi[..2 * B];
        for (d, s) in dst
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<2>().0)
        {
            *d = widen(u16::from_le_bytes(*s)).to_ne_bytes();
        }
        i += B;
    }
    for i in i..n {
        let bits = u16::from_le_bytes([bytes[2 * n + 2 * i], bytes[2 * n + 2 * i + 1]]);
        bytes[4 * i..4 * i + 4].copy_from_slice(&widen(bits).to_ne_bytes());
    }
}
