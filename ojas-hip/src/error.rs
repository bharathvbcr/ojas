//! Mapping of AMD HIP, HIPRTC, and rocBLAS status codes to typed
//! [`ojas_device::DeviceError`] and [`ojas_core::OjasError`] variants.

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

/// `hipErrorNotReady` in ROCm's `hipError_t`.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) const HIP_ERROR_NOT_READY: i32 = 600;

/// Status codes from ROCm `hipError_t`.
///
/// Only a missing runtime or device is [`DeviceError::NoDevice`]:
/// `hipErrorNotInitialized` (3), `hipErrorDeinitialized` (4),
/// `hipErrorInsufficientDriver` (35), `hipErrorNoDevice` (100), and
/// `hipErrorInvalidDevice` (101).
/// `hipErrorOutOfMemory` (2) is [`DeviceError::Capacity`].
/// Every other non-zero code came from a device that answered and is
/// [`DeviceError::Launch`].
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn hip_status(op: &str, code: i32) -> Result<(), DeviceError> {
    match code {
        0 => Ok(()),
        2 => Err(DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("{op} ran out of memory"),
        }),
        3 | 4 | 35 | 100 | 101 => Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!("{op} returned status {code}"),
        }),
        _ => Err(DeviceError::Launch {
            kind: Device::Hip,
            detail: format!("{op} returned status {code}"),
        }),
    }
}

/// Map a HIP runtime status code to a typed [`OjasError`].
///
/// - `2` (`hipErrorOutOfMemory`) -> [`OjasError::CapacityExceeded`]
/// - `4` (`hipErrorDeinitialized`), `700` (`hipErrorIllegalAddress`),
///   `719` (`hipErrorLaunchFailure`), `100` (`hipErrorNoDevice`) -> [`OjasError::DeviceLost`]
/// - `600` (`hipErrorNotReady` when treated as timeout) -> [`OjasError::WaitTimeout`]
/// - All other non-zero codes -> [`OjasError::Backend`]
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn hip_status_to_ojas(
    op: &str,
    code: i32,
    requested: u64,
    cap: u64,
    live: u64,
) -> Result<(), OjasError> {
    match code {
        0 => Ok(()),
        2 => Err(OjasError::CapacityExceeded {
            requested,
            cap,
            live,
        }),
        4 | 100 | 700 | 719 => Err(OjasError::DeviceLost {
            backend: BackendId::Hip,
            detail: format!("{op} failed with HIP status {code}"),
        }),
        600 => Err(OjasError::wait_timeout(
            BackendId::Hip,
            crate::COPY_TIMEOUT.as_millis() as u64,
            format!("{op} returned hipErrorNotReady (600)"),
        )),
        _ => Err(OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op} returned HIP status {code}"),
        }),
    }
}

/// Map a `rocblas_status` code to a typed [`OjasError`].
///
/// `rocblas_status_success = 0`, `rocblas_status_invalid_handle = 1`,
/// `rocblas_status_not_implemented = 2`, `rocblas_status_invalid_pointer = 3`,
/// `rocblas_status_invalid_size = 4`, `rocblas_status_memory_error = 5`,
/// `rocblas_status_internal_error = 6`, `rocblas_status_perf_degraded = 7`,
/// `rocblas_status_size_query_mismatch = 8`, `rocblas_status_size_increased = 9`,
/// `rocblas_status_size_unchanged = 10`, `rocblas_status_invalid_value = 11`,
/// `rocblas_status_continue = 12`, `rocblas_status_check_numerics_fail = 13`.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn rocblas_status_to_ojas(
    op: &'static str,
    code: i32,
    cap: u64,
    live: u64,
) -> Result<(), OjasError> {
    match code {
        0 => Ok(()),
        2 => Err(OjasError::Unsupported {
            op,
            detail: format!("rocBLAS returned rocblas_status_not_implemented ({code})"),
        }),
        5 => Err(OjasError::CapacityExceeded {
            requested: 0,
            cap,
            live,
        }),
        13 => Err(OjasError::NonFinite { op }),
        1 | 6 => Err(OjasError::DeviceLost {
            backend: BackendId::Hip,
            detail: format!("{op}: rocBLAS fatal status {code}"),
        }),
        _ => Err(OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op}: rocBLAS returned status {code}"),
        }),
    }
}

/// Map a `hiprtcResult` status code to [`DeviceError::Compile`].
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn hiprtc_status(op: &str, code: i32) -> Result<(), DeviceError> {
    match code {
        0 => Ok(()),
        1 => Err(DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("{op}: HIPRTC_ERROR_OUT_OF_MEMORY (1)"),
        }),
        _ => Err(DeviceError::Compile {
            kind: Device::Hip,
            detail: format!("{op} returned hiprtcResult {code}"),
        }),
    }
}

/// Convert a [`DeviceError`] from HIP runtime operations into a typed [`OjasError`].
#[allow(dead_code)]
pub(crate) fn device_error_to_ojas(
    op: &'static str,
    err: DeviceError,
    cap: u64,
    live: u64,
) -> OjasError {
    match err {
        DeviceError::Capacity { .. } => OjasError::CapacityExceeded {
            requested: 0,
            cap,
            live,
        },
        DeviceError::NoDevice { detail, .. } => OjasError::DeviceLost {
            backend: BackendId::Hip,
            detail,
        },
        DeviceError::NotCompiled { .. } => OjasError::Unsupported {
            op,
            detail: err.to_string(),
        },
        other => OjasError::Backend {
            id: BackendId::Hip,
            detail: format!("{op}: {other}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_status_maps_to_typed_ojas_errors() {
        assert!(hip_status_to_ojas("hipMalloc", 0, 0, 100, 0).is_ok());
        assert!(matches!(
            hip_status_to_ojas("hipMalloc", 2, 64, 100, 50),
            Err(OjasError::CapacityExceeded {
                requested: 64,
                cap: 100,
                live: 50
            })
        ));
        for code in [4, 100, 700, 719] {
            assert!(matches!(
                hip_status_to_ojas("hipLaunch", code, 0, 100, 0),
                Err(OjasError::DeviceLost {
                    backend: BackendId::Hip,
                    ..
                })
            ));
        }
        assert!(matches!(
            hip_status_to_ojas("hipEventQuery", 600, 0, 100, 0),
            Err(OjasError::WaitTimeout {
                backend: BackendId::Hip,
                ..
            })
        ));
        assert!(matches!(
            hip_status_to_ojas("hipMemcpy", 1, 0, 100, 0),
            Err(OjasError::Backend {
                id: BackendId::Hip,
                ..
            })
        ));
    }

    #[test]
    fn rocblas_status_maps_to_typed_ojas_errors() {
        assert!(rocblas_status_to_ojas("linear_forward", 0, 100, 0).is_ok());
        assert!(matches!(
            rocblas_status_to_ojas("linear_forward", 2, 100, 0),
            Err(OjasError::Unsupported {
                op: "linear_forward",
                ..
            })
        ));
        assert!(matches!(
            rocblas_status_to_ojas("linear_forward", 5, 100, 40),
            Err(OjasError::CapacityExceeded {
                cap: 100,
                live: 40,
                ..
            })
        ));
        assert!(matches!(
            rocblas_status_to_ojas("linear_forward", 13, 100, 0),
            Err(OjasError::NonFinite {
                op: "linear_forward"
            })
        ));
        assert!(matches!(
            rocblas_status_to_ojas("linear_forward", 1, 100, 0),
            Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                ..
            })
        ));
    }

    #[test]
    fn hiprtc_status_maps_to_compile_or_capacity() {
        assert!(hiprtc_status("hiprtcCompileProgram", 0).is_ok());
        assert!(matches!(
            hiprtc_status("hiprtcCompileProgram", 1),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        assert!(matches!(
            hiprtc_status("hiprtcCompileProgram", 6),
            Err(DeviceError::Compile {
                kind: Device::Hip,
                ..
            })
        ));
    }
}
