/// Element type stored in a [`crate::Tensor`].
///
/// v1 parameter storage is `F32`. See `docs/dtype-policy.md`.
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
    /// `F64` variant (f64).
    F64,
    /// `Fp8E4M3` variant (8-bit float, 4 exponent bits, 3 mantissa bits).
    Fp8E4M3,
    /// `Fp8E5M2` variant (8-bit float, 5 exponent bits, 2 mantissa bits).
    Fp8E5M2,
    /// `I8` variant (i8).
    I8,
    /// `I16` variant (i16).
    I16,
    /// `I32` variant (i32).
    I32,
    /// `I64` variant (i64).
    I64,
    /// `U8` variant (u8).
    U8,
    /// `Bool` variant (boolean stored as `0`/`1` byte).
    Bool,
}

impl DType {
    /// Every standard [`DType`] variant in tag order.
    pub const ALL: [DType; 13] = [
        DType::F32,
        DType::Bf16,
        DType::F16,
        DType::U32,
        DType::F64,
        DType::Fp8E4M3,
        DType::Fp8E5M2,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::Bool,
    ];

    /// Width of one element, in bytes.
    pub const fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::Fp8E4M3 | DType::Fp8E5M2 | DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }

    /// `true` for floating-point dtypes (`F64`, `F32`, `Bf16`, `F16`, `Fp8E4M3`, `Fp8E5M2`).
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F64 | DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
        )
    }

    /// `true` for signed integer dtypes (`I8`, `I16`, `I32`, `I64`).
    pub const fn is_signed_int(self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    /// `true` for unsigned integer dtypes (`U8`, `U32`).
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, DType::U8 | DType::U32)
    }

    /// `true` for integer dtypes (signed or unsigned, excluding `Bool`).
    pub const fn is_int(self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    /// `true` for [`DType::Bool`].
    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    /// On-disk tag used by checkpoint v1. The values are part of that schema.
    pub const fn tag(self) -> u32 {
        match self {
            DType::F32 => 0,
            DType::Bf16 => 1,
            DType::F16 => 2,
            DType::U32 => 3,
            DType::F64 => 4,
            DType::Fp8E4M3 => 5,
            DType::Fp8E5M2 => 6,
            DType::I8 => 7,
            DType::I16 => 8,
            DType::I32 => 9,
            DType::I64 => 10,
            DType::U8 => 11,
            DType::Bool => 12,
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
            5 => Ok(DType::Fp8E4M3),
            6 => Ok(DType::Fp8E5M2),
            7 => Ok(DType::I8),
            8 => Ok(DType::I16),
            9 => Ok(DType::I32),
            10 => Ok(DType::I64),
            11 => Ok(DType::U8),
            12 => Ok(DType::Bool),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag",
                detail: format!("unknown dtype tag {tag}"),
            }),
        }
    }
}

/// Convert an `f32` to IEEE-754 binary16 (`DType::F16`) bits using round-to-nearest-even.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN.
        if mant == 0 {
            return sign | 0x7c00;
        }
        let payload = (mant >> 13) as u16;
        return sign | 0x7c00 | payload.max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to infinity.
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        // Underflow to signed zero.
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16.
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal f16.
    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        (half_exp | half_mant) + 1
    } else {
        half_exp | half_mant
    };
    sign | rounded
}

/// Convert IEEE-754 binary16 (`DType::F16`) bits to `f32` exactly.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal.
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 0x1f {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13));
    }

    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Round an `f32` to the nearest IEEE-754 binary16 (`DType::F16`) value and widen back to `f32`.
pub fn round_f32_to_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// Convert an `f32` to OCP FP8 E4M3FN (`DType::Fp8E4M3`) bits (round-to-nearest-even, saturating at ±448).
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if x.is_nan() {
        return sign | 0x7f;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    // Max finite E4M3FN is 448.0 (0x7e); no infinities in E4M3FN.
    if ax >= 448.0 {
        return sign | 0x7e;
    }
    // Brute-force nearest in the 126 positive finite codes (deterministic, exact RNE).
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7eu8 {
        let val = fp8_e4m3_to_f32(code);
        let err = (ax - val).abs();
        if err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) != 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Convert OCP FP8 E4M3FN (`DType::Fp8E4M3`) bits to `f32` exactly.
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (bits & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal: 2^-6 * (mant / 8) = mant * 2^-9.
        return sign * (mant as f32) * (1.0 / 512.0);
    }
    let val = (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7);
    sign * val
}

/// Convert an `f32` to IEEE-like FP8 E5M2 (`DType::Fp8E5M2`) bits (round-to-nearest-even).
pub fn f32_to_fp8_e5m2(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if x.is_nan() {
        return sign | 0x7f;
    }
    if x.is_infinite() {
        return sign | 0x7c;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= 61440.0 {
        return sign | 0x7c;
    }
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7bu8 {
        let val = fp8_e5m2_to_f32(code);
        let err = (ax - val).abs();
        if err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) != 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Convert FP8 E5M2 (`DType::Fp8E5M2`) bits to `f32` exactly.
pub fn fp8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 2) & 0x1f;
    let mant = bits & 0x03;
    if exp == 0x1f {
        if mant == 0 {
            return if (bits & 0x80) != 0 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (bits & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal: 2^-14 * (mant / 4) = mant * 2^-16.
        return sign * (mant as f32) * (1.0 / 65536.0);
    }
    let val = (1.0 + (mant as f32) / 4.0) * 2.0f32.powi((exp as i32) - 15);
    sign * val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip_and_unknown_tags_are_refused() {
        for (idx, dtype) in DType::ALL.iter().copied().enumerate() {
            assert_eq!(dtype.tag(), idx as u32);
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        for tag in [13u32, 14, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag(tag).is_err(), "{tag}");
        }
    }

    #[test]
    fn f16_and_fp8_conversions_round_trip() {
        for v in [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.5,
            65504.0,
            -65504.0,
            6.1035156e-5,
        ] {
            let bits = f32_to_f16(v);
            assert_eq!(f16_to_f32(bits).to_bits(), v.to_bits(), "f16 {v}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        for v in [0.0f32, 1.0, -1.0, 1.5, 448.0, -448.0] {
            assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)), v, "e4m3 {v}");
        }
        for v in [0.0f32, 1.0, -1.0, 1.5, 57344.0, -57344.0] {
            assert_eq!(fp8_e5m2_to_f32(f32_to_fp8_e5m2(v)), v, "e5m2 {v}");
        }
    }
}
