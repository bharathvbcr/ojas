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
    I32,
    I64,
    U8,
    Bool,
}

impl DType {
    /// Width of one element, in bytes.
    pub fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 => 2,
            DType::U8 | DType::Bool => 1,
        }
    }

    /// On-disk tag used by checkpoint v1. Tags `0..=3` are part of the v1 schema.
    pub fn tag(self) -> u32 {
        match self {
            DType::F32 => 0,
            DType::Bf16 => 1,
            DType::F16 => 2,
            DType::U32 => 3,
            DType::F64 => 4,
            DType::I32 => 5,
            DType::I64 => 6,
            DType::U8 => 7,
            DType::Bool => 8,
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
            5 => Ok(DType::I32),
            6 => Ok(DType::I64),
            7 => Ok(DType::U8),
            8 => Ok(DType::Bool),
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
            DType::I32,
            DType::I64,
            DType::U8,
            DType::Bool,
        ] {
            assert_eq!(DType::from_tag(dtype.tag()).unwrap(), dtype);
        }
        assert_eq!(DType::F32.tag(), 0);
        assert_eq!(DType::Bf16.tag(), 1);
        assert_eq!(DType::F16.tag(), 2);
        assert_eq!(DType::U32.tag(), 3);
        for tag in [9u32, 10, 255, 1 << 16, u32::MAX] {
            assert!(DType::from_tag(tag).is_err(), "{tag}");
        }
    }
}
