//! PJRT C API error code classification and mapping to [`OjasError`] / [`DeviceError`].

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

/// OpenXLA `PJRT_Error_Code` values from `pjrt_c_api.h`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PjrtErrorCode {
    Ok = 0,
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

impl PjrtErrorCode {
    /// Convert a raw `PJRT_Error_Code` integer into [`PjrtErrorCode`].
    pub fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::Cancelled,
            3 => Self::InvalidArgument,
            4 => Self::DeadlineExceeded,
            5 => Self::NotFound,
            6 => Self::AlreadyExists,
            7 => Self::PermissionDenied,
            8 => Self::ResourceExhausted,
            9 => Self::FailedPrecondition,
            10 => Self::Aborted,
            11 => Self::OutOfRange,
            12 => Self::Unimplemented,
            13 => Self::Internal,
            14 => Self::Unavailable,
            15 => Self::DataLoss,
            16 => Self::Unauthenticated,
            _ => Self::Unknown,
        }
    }
}

/// Map a PJRT error code and message to a typed [`OjasError`].
///
/// - `RESOURCE_EXHAUSTED` (8) -> [`OjasError::CapacityExceeded`]
/// - `DEADLINE_EXCEEDED` (4) -> [`OjasError::WaitTimeout`]
/// - `UNAVAILABLE` (14) | `INTERNAL` (13) | `DATA_LOSS` (15) | `ABORTED` (10) -> [`OjasError::DeviceLost`]
/// - `FAILED_PRECONDITION` (9) containing `"nonfinite"` / `"nan"` -> [`OjasError::NonFinite`]
/// - `FAILED_PRECONDITION` (9) containing `"poison"` -> [`OjasError::Poisoned`]
/// - `UNIMPLEMENTED` (12) -> [`OjasError::Unsupported`]
/// - Anything else -> [`OjasError::Backend`]
pub fn pjrt_error_to_ojas(
    backend: BackendId,
    op: &'static str,
    code: PjrtErrorCode,
    detail: &str,
    requested: u64,
) -> Result<(), OjasError> {
    match code {
        PjrtErrorCode::Ok => Ok(()),
        PjrtErrorCode::ResourceExhausted => Err(OjasError::CapacityExceeded {
            requested,
            cap: 0,
            live: 0,
        }),
        PjrtErrorCode::DeadlineExceeded => Err(OjasError::wait_timeout(
            backend,
            30_000,
            format!("{op}: {detail}"),
        )),
        PjrtErrorCode::Unavailable
        | PjrtErrorCode::Internal
        | PjrtErrorCode::DataLoss
        | PjrtErrorCode::Aborted => Err(OjasError::DeviceLost {
            backend,
            detail: format!("{op}: {detail}"),
        }),
        PjrtErrorCode::FailedPrecondition => {
            let lower = detail.to_ascii_lowercase();
            if lower.contains("nonfinite") || lower.contains("non-finite") || lower.contains("nan")
            {
                Err(OjasError::NonFinite { op })
            } else if lower.contains("poison") {
                Err(OjasError::Poisoned)
            } else {
                Err(OjasError::Backend {
                    id: backend,
                    detail: format!("{op}: {detail}"),
                })
            }
        }
        PjrtErrorCode::Unimplemented => Err(OjasError::Unsupported {
            op,
            detail: detail.to_string(),
        }),
        _ => Err(OjasError::Backend {
            id: backend,
            detail: format!("{op} ({code:?}): {detail}"),
        }),
    }
}

/// Map a PJRT error during device opening/probing to [`DeviceError`].
pub(crate) fn pjrt_error_to_device(
    device: Device,
    op: &str,
    code: PjrtErrorCode,
    detail: &str,
) -> DeviceError {
    match code {
        PjrtErrorCode::ResourceExhausted => DeviceError::Capacity {
            kind: device,
            detail: format!("{op}: {detail}"),
        },
        PjrtErrorCode::NotFound | PjrtErrorCode::Unavailable => DeviceError::NoDevice {
            kind: device,
            detail: format!("{op}: {detail}"),
        },
        _ => DeviceError::Launch {
            kind: device,
            detail: format!("{op} ({code:?}): {detail}"),
        },
    }
}
