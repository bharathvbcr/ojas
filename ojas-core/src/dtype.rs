/// Element type stored in a [`crate::Tensor`].
///
/// v1 parameter storage is `F32`. Existing checkpoint v1 tags `0..=3`
/// (`F32`, `Bf16`, `F16`, `U32`) are frozen and unchanged; extended dtypes
/// use tags `4..=12`. See `docs/dtype-policy.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// `F32` variant (f32).
    F32,
    /// `Bf16` variant (bf16).
    Bf16,
    /// `F16` variant (f16).
    F16,
    /// `U32` variant (u32).
    U32,
    /// `F64` variant (IEEE-754 64-bit float).
    F64,
    /// `I8` variant (signed 8-bit integer).
    I8,
    /// `I16` variant (signed 16-bit integer).
    I16,
    /// `I32` variant (signed 32-bit integer).
    I32,
    /// `I64` variant (signed 64-bit integer).
    I64,
    /// `U8` variant (unsigned 8-bit integer).
    U8,
    /// `Bool` variant (boolean stored as `0` or non-zero byte).
    Bool,
    /// `Fp8E4M3` variant (OCP FP8 E4M3FN).
    Fp8E4M3,
    /// `Fp8E5M2` variant (IEEE-like FP8 E5M2).
    Fp8E5M2,
}

impl DType {
    /// Width of one element, in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::I8 | DType::U8 | DType::Bool | DType::Fp8E4M3 | DType::Fp8E5M2 => 1,
        }
    }

    /// Whether this dtype represents a floating-point number.
    pub fn is_floating(self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F64 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
        )
    }

    /// Whether this dtype represents a signed or unsigned integer.
    pub fn is_integer(self) -> bool {
        matches!(
            self,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U32
        )
    }

    /// Whether this dtype is an 8-bit floating-point format (`Fp8E4M3` or `Fp8E5M2`).
    pub fn is_fp8(self) -> bool {
        matches!(self, DType::Fp8E4M3 | DType::Fp8E5M2)
    }

    /// On-disk tag used by checkpoint v1 (tags `0..=3`) and extended dtype tags (`4..=12`).
    pub fn tag(self) -> u32 {
        match self {
            DType::F32 => 0,
            DType::Bf16 => 1,
            DType::F16 => 2,
            DType::U32 => 3,
            DType::F64 => 4,
            DType::I8 => 5,
            DType::I16 => 6,
            DType::I32 => 7,
            DType::I64 => 8,
            DType::U8 => 9,
            DType::Bool => 10,
            DType::Fp8E4M3 => 11,
            DType::Fp8E5M2 => 12,
        }
    }

    /// Inverse of [`DType::tag`]. An unknown tag is [`crate::OjasError::OutOfRange`].
    pub fn from_tag(tag: u32) -> Result<Self, crate::OjasError> {
        match tag {
            0 => Ok(DType::F32),
            1 => Ok(DType::Bf16),
            2 => Ok(DType::F16),
            3 => Ok(DType::U32),
            4 => Ok(DType::F64),
            5 => Ok(DType::I8),
            6 => Ok(DType::I16),
            7 => Ok(DType::I32),
            8 => Ok(DType::I64),
            9 => Ok(DType::U8),
            10 => Ok(DType::Bool),
            11 => Ok(DType::Fp8E4M3),
            12 => Ok(DType::Fp8E5M2),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag",
                detail: format!("unknown dtype tag {tag}"),
            }),
        }
    }
}

/// Convert IEEE-754 binary16 (`F16`) bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal binary16: (-1)^s * 2^-14 * (frac / 1024)
            let val = (frac as f32) * (2.0f32).powi(-24);
            if sign != 0 {
                -val
            } else {
                val
            }
        }
    } else if exp == 0x1f {
        if frac == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000 | (frac << 13))
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        f32::from_bits(sign | f32_exp | (frac << 13))
    }
}

/// Convert `f32` to IEEE-754 binary16 (`F16`) bits with round-to-nearest-even.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        let nan_frac = ((frac >> 13) as u16) | 0x0200;
        return sign | 0x7c00 | nan_frac;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal binary16
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = mant & mask;
        let mut rounded = mant >> shift;
        if rem > half || (rem == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | (rounded as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let half = 1u32 << 12;
    let rem = frac & 0x1fff;
    let mut h_frac = (frac >> 13) as u16;
    if rem > half || (rem == half && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            let new_exp = h_exp + 0x0400;
            if new_exp >= 0x7c00 {
                return sign | 0x7c00;
            }
            return sign | new_exp;
        }
    }
    sign | h_exp | h_frac
}

/// Returns `true` if the IEEE-754 `F16` bit pattern is finite (neither NaN nor infinity).
#[inline]
pub fn f16_is_finite(bits: u16) -> bool {
    (bits & 0x7c00) != 0x7c00
}

/// Returns `true` if the `Bf16` bit pattern is finite (neither NaN nor infinity).
#[inline]
pub fn bf16_is_finite(bits: u16) -> bool {
    (bits & 0x7f80) != 0x7f80
}

/// Convert OCP FP8 E4M3FN (`Fp8E4M3`) bits to `f32`.
///
/// E4M3FN has 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities,
/// and `0x7f` / `0xff` as NaN.
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal or zero: (-1)^s * 2^-6 * (mant / 8)
        let mag = (mant as f32) * (2.0f32).powi(-9);
        if sign < 0.0 {
            -mag
        } else {
            mag
        }
    } else {
        let mag = (1.0 + (mant as f32) / 8.0) * (2.0f32).powi(i32::from(exp) - 7);
        sign * mag
    }
}

/// Convert `f32` to OCP FP8 E4M3FN (`Fp8E4M3`) bits (round-to-nearest-even, saturating finite
/// overflows to max finite `448.0`, mapping NaN/Inf to NaN `0x7f`/`0xff`).
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    let sign = if value.is_sign_negative() {
        0x80u8
    } else {
        0u8
    };
    if !value.is_finite() {
        return sign | 0x7f;
    }
    let abs = value.abs();
    if abs == 0.0 {
        return sign;
    }
    // Search nearest representable value in the 127 finite non-negative E4M3 codes (0..=126).
    let mut best_code = 0u8;
    let mut best_dist = f32::INFINITY;
    for code in 0u8..=0x7eu8 {
        let repr = fp8_e4m3_to_f32(code);
        let dist = (abs - repr).abs();
        if dist < best_dist || (dist == best_dist && (code & 1) == 0) {
            best_dist = dist;
            best_code = code;
        }
    }
    sign | best_code
}

/// Returns `true` if the OCP FP8 E4M3FN bit pattern is finite (not `0x7f` or `0xff`).
#[inline]
pub fn fp8_e4m3_is_finite(bits: u8) -> bool {
    (bits & 0x7f) != 0x7f
}

/// Convert IEEE-like FP8 E5M2 (`Fp8E5M2`) bits to `f32`.
///
/// E5M2 has 1 sign bit, 5 exponent bits (bias 15), 2 mantissa bits; `exp == 31`
/// encodes infinity (`mant == 0`) or NaN (`mant != 0`).
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 2) & 0x1f;
    let mant = bits & 0x03;
    if exp == 0x1f {
        if mant == 0 {
            return sign * f32::INFINITY;
        }
        return f32::NAN;
    }
    if exp == 0 {
        let mag = (mant as f32) * (2.0f32).powi(-16);
        if sign < 0.0 {
            -mag
        } else {
            mag
        }
    } else {
        let mag = (1.0 + (mant as f32) / 4.0) * (2.0f32).powi(i32::from(exp) - 15);
        sign * mag
    }
}

/// Convert `f32` to FP8 E5M2 (`Fp8E5M2`) bits with round-to-nearest-even.
pub fn f32_to_fp8_e5m2(value: f32) -> u8 {
    let sign = if value.is_sign_negative() {
        0x80u8
    } else {
        0u8
    };
    if value.is_nan() {
        return sign | 0x7f;
    }
    if value.is_infinite() {
        return sign | 0x7c;
    }
    let abs = value.abs();
    if abs == 0.0 {
        return sign;
    }
    // Max finite E5M2 is 57344.0 (0x7b); values >= 61440.0 overflow to infinity.
    if abs >= 61_440.0 {
        return sign | 0x7c;
    }
    let mut best_code = 0u8;
    let mut best_dist = f32::INFINITY;
    for code in 0u8..=0x7bu8 {
        let repr = fp8_e5m2_to_f32(code);
        let dist = (abs - repr).abs();
        if dist < best_dist || (dist == best_dist && (code & 1) == 0) {
            best_dist = dist;
            best_code = code;
        }
    }
    sign | best_code
}

/// Returns `true` if the FP8 E5M2 bit pattern is finite (exponent != 0x1f).
#[inline]
pub fn fp8_e5m2_is_finite(bits: u8) -> bool {
    (bits & 0x7c) != 0x7c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip_and_unknown_tags_are_refused() {
        let all = [
            DType::F32,
            DType::Bf16,
            DType::F16,
            DType::U32,
            DType::F64,
            DType::I8,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::Bool,
            DType::Fp8E4M3,
            DType::Fp8E5M2,
        ];
        // Existing v1 checkpoint tags 0..=3 remain unchanged.
        assert_eq!(DType::F32.tag(), 0);
        assert_eq!(DType::Bf16.tag(), 1);
        assert_eq!(DType::F16.tag(), 2);
        assert_eq!(DType::U32.tag(), 3);
        for dtype in all {
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        for tag in [13u32, 14, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag(tag).is_err(), "{tag}");
        }
    }

    #[test]
    fn f16_and_fp8_conversions_round_trip_exact_values() {
        for v in [0.0f32, -0.0, 1.0, -1.0, 0.5, 1.5, 2.0, -3.5, 65504.0] {
            let bits = f32_to_f16(v);
            assert!(f16_is_finite(bits));
            assert_eq!(f16_to_f32(bits).to_bits(), v.to_bits(), "f16 {v}");
        }
        assert!(!f16_is_finite(0x7c00));
        assert!(!f16_is_finite(0x7e00));
        assert!(!bf16_is_finite(0x7f80));

        for v in [0.0f32, 1.0, -1.0, 0.5, 1.5, 448.0, -448.0] {
            let bits = f32_to_fp8_e4m3(v);
            assert!(fp8_e4m3_is_finite(bits));
            assert_eq!(fp8_e4m3_to_f32(bits), v, "e4m3 {v}");
        }
        assert!(!fp8_e4m3_is_finite(0x7f));
        assert!(!fp8_e4m3_is_finite(0xff));

        for v in [0.0f32, 1.0, -1.0, 0.5, 1.5, 57344.0, -57344.0] {
            let bits = f32_to_fp8_e5m2(v);
            assert!(fp8_e5m2_is_finite(bits));
            assert_eq!(fp8_e5m2_to_f32(bits), v, "e5m2 {v}");
        }
        assert!(!fp8_e5m2_is_finite(0x7c));
        assert!(!fp8_e5m2_is_finite(0x7f));
    }
}
