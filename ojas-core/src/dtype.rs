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
    /// OCP 8-bit floating point (E4M3FN: 1 sign, 4 exponent, 3 mantissa).
    Fp8E4M3,
    /// OCP 8-bit floating point (E5M2: 1 sign, 5 exponent, 2 mantissa).
    Fp8E5M2,
}

impl DType {
    /// Width of one element, in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::U32 => 4,
            DType::Bf16 | DType::F16 => 2,
            DType::Fp8E4M3 | DType::Fp8E5M2 => 1,
        }
    }

    /// On-disk tag used by checkpoint v1 (`0..=3`) and v2 (`0..=5`).
    pub fn tag(self) -> u32 {
        match self {
            DType::F32 => 0,
            DType::Bf16 => 1,
            DType::F16 => 2,
            DType::U32 => 3,
            DType::Fp8E4M3 => 4,
            DType::Fp8E5M2 => 5,
        }
    }

    /// Whether this dtype requires checkpoint v2 (`Fp8E4M3` or `Fp8E5M2`).
    pub fn requires_checkpoint_v2(self) -> bool {
        matches!(self, DType::Fp8E4M3 | DType::Fp8E5M2)
    }

    /// Inverse of [`DType::tag`] for checkpoint v1 (`0..=3`). An unknown tag is
    /// [`crate::OjasError::OutOfRange`].
    pub fn from_tag(tag: u32) -> Result<Self, crate::OjasError> {
        match tag {
            0 => Ok(DType::F32),
            1 => Ok(DType::Bf16),
            2 => Ok(DType::F16),
            3 => Ok(DType::U32),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag",
                detail: format!("unknown dtype tag {tag}"),
            }),
        }
    }

    /// Inverse of [`DType::tag`] for checkpoint v2 (`0..=5`, including FP8).
    pub fn from_tag_v2(tag: u32) -> Result<Self, crate::OjasError> {
        match tag {
            0 => Ok(DType::F32),
            1 => Ok(DType::Bf16),
            2 => Ok(DType::F16),
            3 => Ok(DType::U32),
            4 => Ok(DType::Fp8E4M3),
            5 => Ok(DType::Fp8E5M2),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag_v2",
                detail: format!("unknown v2 dtype tag {tag}"),
            }),
        }
    }

    /// Version-gated inverse of [`DType::tag`]: v1 accepts `0..=3`, v2 accepts `0..=5`.
    pub fn from_tag_for_version(tag: u32, version: u32) -> Result<Self, crate::OjasError> {
        match version {
            1 => Self::from_tag(tag),
            2 => Self::from_tag_v2(tag),
            _ => Err(crate::OjasError::OutOfRange {
                op: "DType::from_tag_for_version",
                detail: format!("unsupported checkpoint version {version}"),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip_and_unknown_tags_are_refused() {
        for dtype in [DType::F32, DType::Bf16, DType::F16, DType::U32] {
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        for tag in [4u32, 5, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag(tag).is_err(), "{tag}");
        }
        for dtype in [
            DType::F32,
            DType::Bf16,
            DType::F16,
            DType::U32,
            DType::Fp8E4M3,
            DType::Fp8E5M2,
        ] {
            assert_eq!(DType::from_tag_v2(dtype.tag()).unwrap(), dtype);
            assert_eq!(DType::from_tag_for_version(dtype.tag(), 2).unwrap(), dtype);
        }
        for tag in [6u32, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag_v2(tag).is_err(), "{tag}");
        }
        assert_eq!(DType::Fp8E4M3.size(), 1);
        assert_eq!(DType::Fp8E5M2.size(), 1);
    }
}
