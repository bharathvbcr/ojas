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
    /// `F64` variant (64-bit IEEE-754 float).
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
    /// `Bool` variant (1-byte boolean).
    Bool,
    /// `Fp8E4M3` variant (8-bit float, 4-bit exponent, 3-bit mantissa).
    Fp8E4M3,
    /// `Fp8E5M2` variant (8-bit float, 5-bit exponent, 2-bit mantissa).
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

    /// On-disk tag used by checkpoint v1. The values are part of that schema.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip_and_unknown_tags_are_refused() {
        for dtype in [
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
        ] {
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
    }
}
