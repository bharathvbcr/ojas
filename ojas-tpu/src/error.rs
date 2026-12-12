//! PJRT (`libtpu.so`) error code translation into [`DeviceError`] and [`OjasError`].
//!
//! Error codes match OpenXLA `PJRT_Error_Code` (`pjrt_c_api.h`).

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

/// `PJRT_Error_Code` constants from OpenXLA `pjrt_c_api.h`.
pub(crate) const PJRT_ERROR_OK: i32 = 0;
pub(crate) const PJRT_ERROR_CANCELLED: i32 = 1;
#[allow(dead_code)]
pub(crate) const PJRT_ERROR_UNKNOWN: i32 = 2;
#[allow(dead_code)]
pub(crate) const PJRT_ERROR_INVALID_ARGUMENT: i32 = 3;
pub(crate) const PJRT_ERROR_DEADLINE_EXCEEDED: i32 = 4;
pub(crate) const PJRT_ERROR_NOT_FOUND: i32 = 5;
#[allow(dead_code)]
pub(crate) const PJRT_ERROR_ALREADY_EXISTS: i32 = 6;
#[allow(dead_code)]
pub(crate) const PJRT_ERROR_PERMISSION_DENIED: i32 = 7;
pub(crate) const PJRT_ERROR_RESOURCE_EXHAUSTED: i32 = 8;
pub(crate) const PJRT_ERROR_FAILED_PRECONDITION: i32 = 9;
pub(crate) const PJRT_ERROR_ABORTED: i32 = 10;
pub(crate) const PJRT_ERROR_OUT_OF_RANGE: i32 = 11;
pub(crate) const PJRT_ERROR_UNIMPLEMENTED: i32 = 12;
pub(crate) const PJRT_ERROR_INTERNAL: i32 = 13;
pub(crate) const PJRT_ERROR_UNAVAILABLE: i32 = 14;
pub(crate) const PJRT_ERROR_DATA_LOSS: i32 = 15;
#[allow(dead_code)]
pub(crate) const PJRT_ERROR_UNAUTHENTICATED: i32 = 16;

/// Map a PJRT status code from device open / probe operations to [`DeviceError`].
#[cfg_attr(not(feature = "tpu"), allow(dead_code))]
pub(crate) fn pjrt_device_status(op: &str, code: i32, message: &str) -> Result<(), DeviceError> {
    if code == PJRT_ERROR_OK {
        return Ok(());
    }
    let detail = if message.is_empty() {
        format!("{op} failed with PJRT status {code}")
    } else {
        format!("{op} failed with PJRT status {code}: {message}")
    };
    match code {
        PJRT_ERROR_RESOURCE_EXHAUSTED => Err(DeviceError::Capacity {
            kind: Device::Tpu,
            detail,
        }),
        PJRT_ERROR_NOT_FOUND | PJRT_ERROR_FAILED_PRECONDITION | PJRT_ERROR_UNAVAILABLE => {
            Err(DeviceError::NoDevice {
                kind: Device::Tpu,
                detail,
            })
        }
        _ => Err(DeviceError::Launch {
            kind: Device::Tpu,
            detail,
        }),
    }
}

/// Map a PJRT status code from runtime / execution operations to a typed [`OjasError`].
#[allow(dead_code)]
pub(crate) fn pjrt_to_ojas(
    op: &'static str,
    code: i32,
    message: &str,
    cap: u64,
    live: u64,
    requested: u64,
) -> Result<(), OjasError> {
    if code == PJRT_ERROR_OK {
        return Ok(());
    }
    let detail = if message.is_empty() {
        format!("PJRT {op} failed with status {code}")
    } else {
        format!("PJRT {op} failed with status {code}: {message}")
    };
    match code {
        PJRT_ERROR_RESOURCE_EXHAUSTED => Err(OjasError::CapacityExceeded {
            requested,
            cap,
            live,
        }),
        PJRT_ERROR_DEADLINE_EXCEEDED => Err(OjasError::WaitTimeout {
            backend: BackendId::Tpu,
            waited_ms: 0,
            detail,
        }),
        PJRT_ERROR_UNIMPLEMENTED => Err(OjasError::Unsupported { op, detail }),
        PJRT_ERROR_OUT_OF_RANGE => Err(OjasError::OutOfRange { op, detail }),
        PJRT_ERROR_ABORTED
        | PJRT_ERROR_INTERNAL
        | PJRT_ERROR_UNAVAILABLE
        | PJRT_ERROR_DATA_LOSS
        | PJRT_ERROR_CANCELLED => Err(OjasError::DeviceLost {
            backend: BackendId::Tpu,
            detail,
        }),
        _ => Err(OjasError::Backend {
            id: BackendId::Tpu,
            detail,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pjrt_device_status_maps_capacity_no_device_and_launch() {
        assert!(pjrt_device_status("PJRT_Client_Create", PJRT_ERROR_OK, "").is_ok());

        let oom = pjrt_device_status(
            "PJRT_Client_BufferFromHostBuffer",
            PJRT_ERROR_RESOURCE_EXHAUSTED,
            "HBM full",
        )
        .unwrap_err();
        assert!(
            matches!(
                oom,
                DeviceError::Capacity {
                    kind: Device::Tpu,
                    ..
                }
            ),
            "{oom}"
        );

        for code in [
            PJRT_ERROR_NOT_FOUND,
            PJRT_ERROR_FAILED_PRECONDITION,
            PJRT_ERROR_UNAVAILABLE,
        ] {
            let err = pjrt_device_status("PJRT_Client_Create", code, "no TPU").unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::NoDevice {
                        kind: Device::Tpu,
                        ..
                    }
                ),
                "{code}: {err}"
            );
        }

        for code in [
            PJRT_ERROR_CANCELLED,
            PJRT_ERROR_UNKNOWN,
            PJRT_ERROR_INVALID_ARGUMENT,
            PJRT_ERROR_DEADLINE_EXCEEDED,
            PJRT_ERROR_INTERNAL,
            999,
        ] {
            let err = pjrt_device_status("PJRT_LoadedExecutable_Execute", code, "").unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::Launch {
                        kind: Device::Tpu,
                        ..
                    }
                ),
                "{code}: {err}"
            );
        }
    }

    #[test]
    fn pjrt_to_ojas_maps_all_typed_error_variants() {
        assert!(pjrt_to_ojas("tpu_op", PJRT_ERROR_OK, "", 1024, 0, 0).is_ok());

        assert!(matches!(
            pjrt_to_ojas(
                "tpu_alloc",
                PJRT_ERROR_RESOURCE_EXHAUSTED,
                "oom",
                100,
                80,
                64
            ),
            Err(OjasError::CapacityExceeded {
                requested: 64,
                cap: 100,
                live: 80
            })
        ));
        assert!(matches!(
            pjrt_to_ojas("tpu_wait", PJRT_ERROR_DEADLINE_EXCEEDED, "timeout", 0, 0, 0),
            Err(OjasError::WaitTimeout {
                backend: BackendId::Tpu,
                ..
            })
        ));
        assert!(matches!(
            pjrt_to_ojas("tpu_op", PJRT_ERROR_UNIMPLEMENTED, "nope", 0, 0, 0),
            Err(OjasError::Unsupported { op: "tpu_op", .. })
        ));
        assert!(matches!(
            pjrt_to_ojas("tpu_op", PJRT_ERROR_OUT_OF_RANGE, "oob", 0, 0, 0),
            Err(OjasError::OutOfRange { op: "tpu_op", .. })
        ));
        for code in [
            PJRT_ERROR_ABORTED,
            PJRT_ERROR_INTERNAL,
            PJRT_ERROR_UNAVAILABLE,
            PJRT_ERROR_DATA_LOSS,
            PJRT_ERROR_CANCELLED,
        ] {
            assert!(matches!(
                pjrt_to_ojas("tpu_exec", code, "lost", 0, 0, 0),
                Err(OjasError::DeviceLost {
                    backend: BackendId::Tpu,
                    ..
                })
            ));
        }
        assert!(matches!(
            pjrt_to_ojas(
                "tpu_compile",
                PJRT_ERROR_INVALID_ARGUMENT,
                "bad hlo",
                0,
                0,
                0
            ),
            Err(OjasError::Backend {
                id: BackendId::Tpu,
                ..
            })
        ));
    }
}
