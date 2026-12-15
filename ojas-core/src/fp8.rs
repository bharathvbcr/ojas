//! Exact host reference bit conversions for OCP FP8
//! (`Fp8E4M3` / E4M3FN and `Fp8E5M2`).
//!
//! All encodings round to nearest, ties to even (RNE), matching the exact
//! CPU determinism contract. Decoding (`*_to_f32`) is exact for every finite
//! value, subnormal, signed zero, infinity, and NaN.

/// `m >> shift` rounded to nearest even. `1 <= shift <= 24`.
#[inline]
fn round_shift(m: u32, shift: u32) -> u32 {
    let r = m >> shift;
    let rem = m & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (r & 1) == 1) {
        r + 1
    } else {
        r
    }
}

/// Maximum finite magnitude representable in OCP FP8 E4M3FN (`(1 + 6/8) * 2^8 = 448.0`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Bit pattern of `1.0` in OCP FP8 E4M3FN (`0x38`: sign=0, exp=7, mant=0).
pub const FP8_E4M3_ONE: u8 = 0x38;

/// Maximum finite magnitude representable in OCP FP8 E5M2 (`(1 + 3/4) * 2^15 = 57344.0`).
pub const FP8_E5M2_MAX: f32 = 57344.0;

/// Whether an FP8 E4M3FN byte is finite (everything except `0x7F` and `0xFF`).
#[inline]
pub fn fp8_e4m3_is_finite(bits: u8) -> bool {
    (bits & 0x7F) != 0x7F
}

/// Exact OCP FP8 E4M3FN (`1` sign, `4` exponent with bias `7`, `3` mantissa,
/// no infinities, `0x7F`/`0xFF` = NaN) to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let exp = u32::from((bits >> 3) & 0x0F);
    let man = u32::from(bits & 0x07);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        // Subnormal: man * 2^-9, exact in f32.
        (0, _) => f32::from_bits(sign | (man as f32 * f32::from_bits(0x3B00_0000)).to_bits()),
        // OCP E4M3FN: only exp == 15 && man == 7 is NaN; exp == 15, man < 7 are finite normals (up to 448.0).
        (15, 7) => f32::from_bits(sign | 0x7FC0_0000),
        _ => f32::from_bits(sign | ((exp + 120) << 23) | (man << 20)),
    }
}

/// Round `f32` to OCP FP8 E4M3FN using round-to-nearest-even.
///
/// NaN and infinity map to signed NaN (`sign | 0x7F`); finite magnitudes
/// exceeding `448.0` clamp (saturate) to `±448.0` (`sign | 0x7E`), matching
/// OCP E4M3FN satfinite conversion semantics.
#[inline]
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;
    if abs >= 0x7F80_0000 {
        // NaN or Inf -> E4M3FN has no Inf, encode as signed NaN (0x7F / 0xFF).
        return sign | 0x7F;
    }
    // Biased E4M3 exponent: f32_exp - 127 + 7 = f32_exp - 120.
    let e = (abs >> 23) as i32 - 120;
    if e >= 16 {
        // Saturate finite overflow to max finite 448.0 (0x7E).
        return sign | 0x7E;
    }
    if e <= 0 {
        if e < -3 {
            return sign;
        }
        // Subnormal: (1.m) * 2^(e - 7) in units of 2^-9 => shift = 21 - e (in 21..=24).
        let m = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (21 - e) as u32;
        let r = round_shift(m, shift);
        return sign | (r as u8);
    }
    let h = ((e as u32) << 3) | ((abs >> 20) & 0x07);
    let rem = abs & 0x000F_FFFF;
    let h = if rem > 0x0008_0000 || (rem == 0x0008_0000 && (h & 1) == 1) {
        h + 1
    } else {
        h
    };
    // Saturate if rounding carried into NaN codepoint 0x7F.
    let clamped = h.min(0x7E) as u8;
    sign | clamped
}

/// Round `value` to OCP FP8 E4M3FN and widen back to `f32`.
pub fn round_f32_to_fp8_e4m3(value: f32) -> f32 {
    fp8_e4m3_to_f32(f32_to_fp8_e4m3(value))
}

/// Exact OCP FP8 E5M2 (`1` sign, `5` exponent with bias `15`, `2` mantissa,
/// IEEE infinities and NaNs) to `f32`.
#[inline]
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let exp = u32::from((bits >> 2) & 0x1F);
    let man = u32::from(bits & 0x03);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        // Subnormal: man * 2^-16, exact in f32.
        (0, _) => f32::from_bits(sign | (man as f32 * f32::from_bits(0x3780_0000)).to_bits()),
        (31, 0) => f32::from_bits(sign | 0x7F80_0000),
        (31, _) => f32::from_bits(sign | 0x7F80_0000 | (man << 21)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 21)),
    }
}

/// Round `f32` to OCP FP8 E5M2 using round-to-nearest-even.
///
/// Finite magnitudes that overflow round to signed infinity (`sign | 0x7C`),
/// matching IEEE binary8 E5M2 semantics.
#[inline]
pub fn f32_to_fp8_e5m2(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        // NaN: keep top payload bit and ensure quiet bit (0x02) is set.
        return sign | 0x7C | 0x02 | (((abs >> 21) & 0x03) as u8);
    }
    let e = (abs >> 23) as i32 - 112;
    if e >= 31 {
        return sign | 0x7C;
    }
    if e <= 0 {
        if e < -2 {
            return sign;
        }
        // Subnormal: (1.m) * 2^(e - 15) in units of 2^-16 => shift = 22 - e (in 22..=24).
        let m = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (22 - e) as u32;
        let r = round_shift(m, shift);
        return sign | (r as u8);
    }
    let h = ((e as u32) << 2) | ((abs >> 21) & 0x03);
    let rem = abs & 0x001F_FFFF;
    let h = if rem > 0x0010_0000 || (rem == 0x0010_0000 && (h & 1) == 1) {
        h + 1
    } else {
        h
    };
    sign | (h as u8)
}

/// Round `value` to OCP FP8 E5M2 and widen back to `f32`.
pub fn round_f32_to_fp8_e5m2(value: f32) -> f32 {
    fp8_e5m2_to_f32(f32_to_fp8_e5m2(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_all_256_bit_patterns_round_trip() {
        for bits in 0u8..=255 {
            let v = fp8_e4m3_to_f32(bits);
            let back = f32_to_fp8_e4m3(v);
            if !fp8_e4m3_is_finite(bits) {
                assert!(v.is_nan(), "bits={bits:#x} should be NaN");
                assert_eq!(back, bits, "NaN sign should round-trip");
            } else {
                assert!(v.is_finite(), "E4M3FN has no Inf: bits={bits:#x}");
                assert_eq!(
                    back, bits,
                    "bits={bits:#x} -> {v} -> {back:#x} failed round-trip"
                );
            }
        }
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3_to_f32(FP8_E4M3_ONE), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), FP8_E4M3_MAX);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -FP8_E4M3_MAX);
        // Saturation on large finite values
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        // Inf -> NaN
        assert_eq!(f32_to_fp8_e4m3(f32::INFINITY), 0x7F);
        assert_eq!(f32_to_fp8_e4m3(f32::NEG_INFINITY), 0xFF);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN) & 0x7F, 0x7F);
        // Subnormal boundaries (round-to-nearest-even)
        assert_eq!(f32_to_fp8_e4m3(7.5 / 512.0), 0x08);
        assert_eq!(f32_to_fp8_e4m3(0.5 / 512.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3(1.5 / 512.0), 0x02);
    }

    #[test]
    fn fp8_e5m2_all_256_bit_patterns_round_trip() {
        for bits in 0u8..=255 {
            let v = fp8_e5m2_to_f32(bits);
            let back = f32_to_fp8_e5m2(v);
            let exp = (bits >> 2) & 0x1F;
            let man = bits & 0x03;
            if exp == 31 && man != 0 {
                assert!(v.is_nan(), "bits={bits:#x} should be NaN");
                assert!((back & 0x7C) == 0x7C && (back & 0x03) != 0);
            } else if exp == 31 && man == 0 {
                assert!(v.is_infinite(), "bits={bits:#x} should be Inf");
                assert_eq!(back, bits);
            } else {
                assert!(v.is_finite());
                assert_eq!(
                    back, bits,
                    "bits={bits:#x} -> {v} -> {back:#x} failed round-trip"
                );
            }
        }
        assert_eq!(fp8_e5m2_to_f32(0x7B), FP8_E5M2_MAX);
        assert_eq!(fp8_e5m2_to_f32(0xFB), -FP8_E5M2_MAX);
        // Overflow -> Inf
        assert_eq!(f32_to_fp8_e5m2(100_000.0), 0x7C);
        assert_eq!(f32_to_fp8_e5m2(-100_000.0), 0xFC);
    }

    #[test]
    fn f16_key_values_round_trip() {
        use crate::autocast::{f16_to_f32, f32_to_f16};
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(-0.5)), -0.5);
        assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
        assert!(f16_to_f32(f32_to_f16(65520.0)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn all_256_fp8_bit_patterns_round_trip() {
        for b in 0u8..=255 {
            let f = fp8_e4m3_to_f32(b);
            if !fp8_e4m3_is_finite(b) {
                assert!(f.is_nan(), "byte {b:#04x} must decode to NaN");
                assert!(!fp8_e4m3_is_finite(f32_to_fp8_e4m3(f)));
            } else {
                assert!(f.is_finite(), "byte {b:#04x} must decode to finite");
                assert_eq!(
                    f32_to_fp8_e4m3(f),
                    b,
                    "round-trip failed for {b:#04x} ({f})"
                );
            }
        }
    }

    #[test]
    fn special_values_and_saturation() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3_to_f32(FP8_E4M3_ONE), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(f32::INFINITY), 0x7F);
        assert_eq!(f32_to_fp8_e4m3(f32::NEG_INFINITY), 0xFF);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN) & 0x7F, 0x7F);
        // Subnormal boundary: 7.5 * 2^-9 rounds to even (8 * 2^-9 = 2^-6 = 0x08).
        assert_eq!(f32_to_fp8_e4m3(7.5 / 512.0), 0x08);
        // 0.5 * 2^-9 rounds to even (0).
        assert_eq!(f32_to_fp8_e4m3(0.5 / 512.0), 0x00);
        // 1.5 * 2^-9 rounds to even (2 = 0x02).
        assert_eq!(f32_to_fp8_e4m3(1.5 / 512.0), 0x02);
    }
}
