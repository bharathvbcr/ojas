//! OCP FP8 E4M3FN scalar conversions (1 sign, 4 exponent bias 7, 3 mantissa).
//!
//! E4M3FN has no infinities: `0x7F` (+NaN) and `0xFF` (-NaN) are the only non-finite bit
//! patterns, and the largest finite magnitude is `0x7E` = `448.0` (`2^8 * 1.75`).
//!
//! [`fp8_e4m3_to_f32`] widens every bit pattern exactly. [`f32_to_fp8_e4m3`] rounds finite
//! values to nearest-even and saturates magnitudes above `448.0` to `±448.0` (`0x7E` / `0xFE`);
//! NaN and infinity map to `0x7F` / `0xFF` (preserving sign on NaN/Inf).

/// Largest finite magnitude representable in OCP FP8 E4M3FN (`0x7E` = `448.0`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Bit pattern of `1.0` in OCP FP8 E4M3FN (`0x38`: sign=0, exp=7, mant=0).
pub const FP8_E4M3_ONE: u8 = 0x38;

/// Whether an FP8 E4M3FN byte is finite (everything except `0x7F` and `0xFF`).
#[inline]
pub fn fp8_e4m3_is_finite(bits: u8) -> bool {
    (bits & 0x7F) != 0x7F
}

/// Widen an OCP FP8 E4M3FN byte to `f32` exactly.
#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = ((bits & 0x80) as u32) << 24;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8) = (-1)^s * mant * 2^(-9)
        let v = (mant as f32) * (1.0f32 / 512.0f32);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x0F && mant == 0x07 {
        // NaN
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    // Normal (including exp == 15, mant 0..=6: max is 2^8 * 1.75 = 448.0).
    let f32_exp = ((exp as u32) + (127 - 7)) << 23;
    let f32_mant = (mant as u32) << 20;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Convert an `f32` to OCP FP8 E4M3FN using round-to-nearest-even, saturating finite
/// magnitudes above [`FP8_E4M3_MAX`] (`448.0`) to `±448.0` (`0x7E` / `0xFE`).
/// NaN and infinity encode as NaN (`0x7F` / `0xFF`).
#[inline]
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;

    // NaN or Inf -> E4M3FN NaN (0x7F / 0xFF).
    if abs_bits >= 0x7F80_0000 {
        return sign | 0x7F;
    }
    let abs_x = f32::from_bits(abs_bits);
    if abs_x == 0.0 {
        return sign;
    }
    if abs_x >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }

    // Extract unbiased f32 exponent and 24-bit significand (with implicit 1).
    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = abs_bits & 0x007F_FFFF;

    // Normal E4M3 range: unbiased exponent >= -6 (biased exp >= 1).
    if f32_exp >= -6 {
        let mut e4 = (f32_exp + 7) as u32;
        // Round 23-bit mantissa to 3 bits (drop bottom 20 bits) with RNE.
        let low = f32_mant & 0x000F_FFFF;
        let half = 0x0008_0000u32;
        let mut m3 = f32_mant >> 20;
        if low > half || (low == half && (m3 & 1) != 0) {
            m3 += 1;
            if m3 == 8 {
                m3 = 0;
                e4 += 1;
            }
        }
        // Saturate if rounding carried into 0x7F (NaN slot).
        if e4 > 15 || (e4 == 15 && m3 >= 7) {
            return sign | 0x7E;
        }
        return sign | ((e4 as u8) << 3) | (m3 as u8);
    }

    // Subnormal E4M3 range: values are m * 2^-9 for m in 0..=7.
    // Smallest half-way point is 0.5 * 2^-9 = 2^-10.
    if f32_exp < -10 {
        return sign;
    }
    // Shift 24-bit significand so bit 0 corresponds to 2^-9.
    // Value is (1 << 23 | f32_mant) * 2^(f32_exp - 23).
    // We want units of 2^-9, so shift right by (-9) - (f32_exp - 23) = 14 - f32_exp.
    let sig = (1u32 << 23) | f32_mant;
    let shift = (14 - f32_exp) as u32; // in 21..=24
    let mask = (1u32 << shift) - 1;
    let half = 1u32 << (shift - 1);
    let low = sig & mask;
    let mut m = sig >> shift;
    if low > half || (low == half && (m & 1) != 0) {
        m += 1;
    }
    // If m rounded up to 8, it becomes the smallest normal (exp=1, mant=0 -> 0x08).
    sign | (m as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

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
