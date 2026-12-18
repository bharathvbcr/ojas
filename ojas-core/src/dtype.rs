/// Element type stored in a [`crate::Tensor`].
///
/// v1 parameter storage is `F32`. Existing checkpoint v1 tags `0..=3`
/// (`F32`, `Bf16`, `F16`, `U32`) are frozen and unchanged; extended dtypes
/// use tags `4..=12`. See `docs/dtype-policy.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
    /// Every standard [`DType`] variant in tag order.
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
    pub const fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::I8 | DType::U8 | DType::Bool | DType::Fp8E4M3 | DType::Fp8E5M2 => 1,
        }
    }

    /// `true` for floating-point dtypes (`F64`, `F32`, `Bf16`, `F16`, `Fp8E4M3`, `Fp8E5M2`).
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F64 | DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
        )
    }

    /// Whether this dtype represents a floating-point number.
    pub const fn is_floating(self) -> bool {
        self.is_float()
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

    /// Whether this dtype represents a signed or unsigned integer.
    pub const fn is_integer(self) -> bool {
        self.is_int()
    }

    /// `true` for [`DType::Bool`].
    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    /// Whether this dtype is an 8-bit floating-point format (`Fp8E4M3` or `Fp8E5M2`).
    pub const fn is_fp8(self) -> bool {
        matches!(self, DType::Fp8E4M3 | DType::Fp8E5M2)
    }

    /// On-disk tag used by checkpoint v1 (tags `0..=3`) and extended dtype tags (`4..=12`).
    pub const fn tag(self) -> u32 {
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

    /// Whether this dtype requires checkpoint v2 (any extended dtype with tag `> 3`).
    pub fn requires_checkpoint_v2(self) -> bool {
        self.tag() > 3
    }

    /// Inverse of [`DType::tag`] for all dtypes (`0..=12`). An unknown tag is
    /// [`crate::OjasError::OutOfRange`].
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

    /// Inverse of [`DType::tag`] for checkpoint v2 (`0..=12`, including extended and FP8 dtypes).
    pub fn from_tag_v2(tag: u32) -> Result<Self, crate::OjasError> {
        Self::from_tag(tag).map_err(|_| crate::OjasError::OutOfRange {
            op: "DType::from_tag_v2",
            detail: format!("unknown v2 dtype tag {tag}"),
        })
    }

    /// Version-gated inverse of [`DType::tag`]: v1 accepts `0..=3`, v2 accepts `0..=12`.
    pub fn from_tag_for_version(tag: u32, version: u32) -> Result<Self, crate::OjasError> {
        match version {
            1 if tag <= 3 => Self::from_tag(tag),
            1 => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag_for_version",
                detail: format!("dtype tag {tag} requires checkpoint v2"),
            }),
            2 => Self::from_tag_v2(tag),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag_for_version",
                detail: format!("unsupported checkpoint version {version}"),
            }),
        }
    }
}

// IEEE-754 binary16 conversions have one owner, `crate::autocast`; they are
// re-exported here so `dtype::f16_to_f32` / `dtype::f32_to_f16` / `dtype::round_f32_to_f16` keep resolving.
pub use crate::autocast::{f16_to_f32, f32_to_f16, round_f32_to_f16};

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
        // Existing v1 checkpoint tags 0..=3 remain unchanged.
        assert_eq!(DType::F32.tag(), 0);
        assert_eq!(DType::Bf16.tag(), 1);
        assert_eq!(DType::F16.tag(), 2);
        assert_eq!(DType::U32.tag(), 3);
        for (idx, dtype) in DType::ALL.iter().copied().enumerate() {
            assert_eq!(dtype.tag(), idx as u32);
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        for tag in [13u32, 14, 255, 1 << 16, u32::MAX] {
            assert!(
                matches!(
                    DType::from_tag(tag),
                    Err(crate::OjasError::OutOfRange { .. })
                ),
                "{tag}"
            );
        }
        for dtype in DType::ALL {
            assert_eq!(DType::from_tag_v2(dtype.tag()).unwrap(), dtype);
            assert_eq!(DType::from_tag_for_version(dtype.tag(), 2).unwrap(), dtype);
        }
        for tag in [13u32, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag_v2(tag).is_err(), "{tag}");
        }
        assert_eq!(DType::Fp8E4M3.size(), 1);
        assert_eq!(DType::Fp8E5M2.size(), 1);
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
