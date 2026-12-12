/// Element type stored in a [`crate::Tensor`].
///
/// v1 parameter storage is `F32`. See `docs/dtype-policy.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    Bf16,
    F16,
    U32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    Bool,
    Fp8E4M3,
    Fp8E5M2,
}

impl DType {
    /// Every [`DType`] variant, in tag order.
    pub const ALL: [DType; 13] = [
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

    /// Width of one element, in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::I8 | DType::U8 | DType::Bool | DType::Fp8E4M3 | DType::Fp8E5M2 => 1,
        }
    }

    /// True for floating-point dtypes (`F32`, `F64`, `Bf16`, `F16`, `Fp8E4M3`, `Fp8E5M2`).
    pub fn is_float(self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F64 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
        )
    }

    /// True for integer dtypes (`I8`, `I16`, `I32`, `I64`, `U8`, `U32`).
    pub fn is_int(self) -> bool {
        matches!(
            self,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U32
        )
    }

    /// On-disk tag used by checkpoint v1 (0..=3) and extended dtypes (4..=12).
    /// Tags `0..=3` are fixed by the v1 schema and must never change.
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

/// Convert an `f32` to IEEE 754 binary16 (`f16`) bits using round-to-nearest-even.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        // NaN or Inf
        if frac != 0 {
            return sign | 0x7e00 | ((frac >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to infinity
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        // Underflow to signed zero
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let sig = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut mant = sig >> shift;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return sign | (mant as u16);
    }

    // Normal f16
    let h_exp = (unbiased + 15) as u32;
    let rem = frac & 0x1fff;
    let mut mant = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            let next_exp = h_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7c00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (mant as u16)
}

/// Convert IEEE 754 binary16 (`f16`) bits to `f32` (exact).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal
        let mut m = frac;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
}

/// True when `bits` encodes a finite `f16` value (not NaN or infinity).
pub fn f16_bits_is_finite(bits: u16) -> bool {
    (bits & 0x7c00) != 0x7c00
}

/// Convert an `f32` to FP8 E4M3FN bits (1 sign, 4 exponent with bias 7, 3 mantissa;
/// no infinities, `0x7f` / `0xff` are NaN, max finite is 448.0).
pub fn f32_to_fp8_e4m3_bits(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7f; // NaN (or Inf -> NaN in E4M3FN)
    }
    let abs_x = x.abs();
    if abs_x >= 448.0 {
        // Saturate to max finite 448.0 (0x7e)
        return sign | 0x7e;
    }
    let unbiased = exp - 127;
    if unbiased < -9 {
        return sign;
    }
    if unbiased < -6 {
        // Subnormal
        let sig = frac | 0x0080_0000;
        let shift = (-6 - unbiased) as u32 + 20;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut mant = sig >> shift;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return sign | (mant as u8);
    }
    let e = (unbiased + 7) as u32;
    let rem = frac & 0x000f_ffff;
    let mut mant = frac >> 20;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            let next_e = e + 1;
            if next_e >= 15 {
                return sign | 0x7e;
            }
            return sign | ((next_e as u8) << 3);
        }
    }
    let encoded = ((e as u8) << 3) | (mant as u8);
    if encoded >= 0x7f {
        sign | 0x7e
    } else {
        sign | encoded
    }
}

/// Convert FP8 E4M3FN bits to `f32`.
pub fn fp8_e4m3_bits_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let exp = u32::from((bits >> 3) & 0x0f);
    let frac = u32::from(bits & 0x07);
    if exp == 15 && frac == 7 {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = 127 - 6;
        while (m & 0x08) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x07;
        return f32::from_bits(sign | (e << 23) | (m << 20));
    }
    f32::from_bits(sign | ((exp + (127 - 7)) << 23) | (frac << 20))
}

/// Convert an `f32` to FP8 E5M2 bits (1 sign, 5 exponent with bias 15, 2 mantissa).
pub fn f32_to_fp8_e5m2_bits(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7e;
        }
        return sign | 0x7c;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c;
    }
    if unbiased < -16 {
        return sign;
    }
    if unbiased < -14 {
        let sig = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 21;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut mant = sig >> shift;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return sign | (mant as u8);
    }
    let e = (unbiased + 15) as u32;
    let rem = frac & 0x001f_ffff;
    let mut mant = frac >> 21;
    if rem > 0x0010_0000 || (rem == 0x0010_0000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 4 {
            let next_e = e + 1;
            if next_e >= 31 {
                return sign | 0x7c;
            }
            return sign | ((next_e as u8) << 2);
        }
    }
    sign | ((e as u8) << 2) | (mant as u8)
}

/// Convert FP8 E5M2 bits to `f32`.
pub fn fp8_e5m2_bits_to_f32(bits: u8) -> f32 {
    let sign = u32::from(bits & 0x80) << 24;
    let exp = u32::from((bits >> 2) & 0x1f);
    let frac = u32::from(bits & 0x03);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = 127 - 14;
        while (m & 0x04) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03;
        return f32::from_bits(sign | (e << 23) | (m << 21));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (frac << 21));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 21))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip_and_unknown_tags_are_refused() {
        assert_eq!(DType::F32.tag(), 0);
        assert_eq!(DType::Bf16.tag(), 1);
        assert_eq!(DType::F16.tag(), 2);
        assert_eq!(DType::U32.tag(), 3);
        for dtype in DType::ALL {
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        for tag in [13u32, 14, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag(tag).is_err(), "{tag}");
        }
    }

    #[test]
    fn f16_and_fp8_conversions_round_trip() {
        for x in [0.0f32, -0.0, 1.0, -2.5, 65504.0, 2.0_f32.powi(-14)] {
            let bits = f32_to_f16_bits(x);
            assert!(f16_bits_is_finite(bits));
            assert_eq!(f16_bits_to_f32(bits).to_bits(), x.to_bits());
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

        for x in [0.0f32, 1.0, -1.5, 8.0, 448.0] {
            assert_eq!(fp8_e4m3_bits_to_f32(f32_to_fp8_e4m3_bits(x)), x);
        }
        for x in [0.0f32, 1.0, -1.5, 8.0, 57344.0] {
            assert_eq!(fp8_e5m2_bits_to_f32(f32_to_fp8_e5m2_bits(x)), x);
        }
    }
}
