//! AWS Neuron Runtime (`libnrt.so`) status code translation into
//! [`DeviceError`] and [`OjasError`].
//!
//! Error codes match AWS Neuron Runtime `NRT_STATUS` (`nrt/nrt_status.h`).

use ojas_core::{BackendId, OjasError};
use ojas_device::{Device, DeviceError};

/// `NRT_STATUS` constants from AWS Neuron Runtime `nrt/nrt_status.h`.
pub(crate) const NRT_SUCCESS: i32 = 0;
#[allow(dead_code)]
pub(crate) const NRT_FAILURE: i32 = 1;
#[allow(dead_code)]
pub(crate) const NRT_INVALID: i32 = 2;
#[allow(dead_code)]
pub(crate) const NRT_INVALID_HANDLE: i32 = 3;
pub(crate) const NRT_RESOURCE: i32 = 4;
pub(crate) const NRT_TIMEOUT: i32 = 5;
pub(crate) const NRT_HW_ERROR: i32 = 6;
pub(crate) const NRT_QUEUE_FULL: i32 = 7;
pub(crate) const NRT_LOAD_NOT_ENOUGH_NC: i32 = 9;
pub(crate) const NRT_UNSUPPORTED_NEFF_VERSION: i32 = 10;
pub(crate) const NRT_FAIL_HOST_MEM_ALLOC: i32 = 11;
#[allow(dead_code)]
pub(crate) const NRT_EXEC_BAD_INPUT: i32 = 12;
pub(crate) const NRT_EXEC_COMPLETED_WITH_NUM_ERR: i32 = 13;
#[allow(dead_code)]
pub(crate) const NRT_EXEC_COMPLETED_WITH_ERR: i32 = 14;
pub(crate) const NRT_EXEC_NC_BUSY: i32 = 15;
pub(crate) const NRT_EXEC_OOB: i32 = 16;
pub(crate) const NRT_EXEC_HW_ERR_COLLECTIVES: i32 = 17;
pub(crate) const NRT_EXEC_HW_ERR_HBM_UE: i32 = 18;
pub(crate) const NRT_EXEC_HW_ERR_NC_UE: i32 = 19;
pub(crate) const NRT_EXEC_HW_ERR_DMA_ABORT: i32 = 20;
pub(crate) const NRT_EXEC_HW_ERR_SW_NQ_OVERFLOW: i32 = 21;
pub(crate) const NRT_OOM: i32 = 1003;

/// Map an `NRT_STATUS` code from device open / probe operations to [`DeviceError`].
#[cfg_attr(not(feature = "trainium"), allow(dead_code))]
pub(crate) fn nrt_device_status(op: &str, code: i32) -> Result<(), DeviceError> {
    if code == NRT_SUCCESS {
        return Ok(());
    }
    let detail = format!("{op} failed with NRT_STATUS {code}");
    match code {
        NRT_RESOURCE | NRT_FAIL_HOST_MEM_ALLOC | NRT_OOM => Err(DeviceError::Capacity {
            kind: Device::Trainium,
            detail,
        }),
        NRT_LOAD_NOT_ENOUGH_NC => Err(DeviceError::NoDevice {
            kind: Device::Trainium,
            detail,
        }),
        _ => Err(DeviceError::Launch {
            kind: Device::Trainium,
            detail,
        }),
    }
}

/// Map an `NRT_STATUS` code from runtime / execution operations to a typed [`OjasError`].
#[allow(dead_code)]
pub(crate) fn nrt_to_ojas(
    op: &'static str,
    code: i32,
    cap: u64,
    live: u64,
    requested: u64,
) -> Result<(), OjasError> {
    if code == NRT_SUCCESS {
        return Ok(());
    }
    let detail = format!("NRT {op} failed with status {code}");
    match code {
        NRT_RESOURCE | NRT_QUEUE_FULL | NRT_FAIL_HOST_MEM_ALLOC | NRT_OOM => {
            Err(OjasError::CapacityExceeded {
                requested,
                cap,
                live,
            })
        }
        NRT_TIMEOUT | NRT_EXEC_NC_BUSY => Err(OjasError::WaitTimeout {
            backend: BackendId::Trainium,
            waited_ms: 0,
            detail,
        }),
        NRT_EXEC_COMPLETED_WITH_NUM_ERR => Err(OjasError::NonFinite { op }),
        NRT_UNSUPPORTED_NEFF_VERSION => Err(OjasError::Unsupported { op, detail }),
        NRT_EXEC_OOB => Err(OjasError::OutOfRange { op, detail }),
        NRT_HW_ERROR
        | NRT_EXEC_HW_ERR_COLLECTIVES
        | NRT_EXEC_HW_ERR_HBM_UE
        | NRT_EXEC_HW_ERR_NC_UE
        | NRT_EXEC_HW_ERR_DMA_ABORT
        | NRT_EXEC_HW_ERR_SW_NQ_OVERFLOW => Err(OjasError::DeviceLost {
            backend: BackendId::Trainium,
            detail,
        }),
        _ => Err(OjasError::Backend {
            id: BackendId::Trainium,
            detail,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nrt_device_status_maps_capacity_no_device_and_launch() {
        assert!(nrt_device_status("nrt_init", NRT_SUCCESS).is_ok());

        for code in [NRT_RESOURCE, NRT_FAIL_HOST_MEM_ALLOC, NRT_OOM] {
            let err = nrt_device_status("nrt_tensor_allocate", code).unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::Capacity {
                        kind: Device::Trainium,
                        ..
                    }
                ),
                "{code}: {err}"
            );
        }

        let no_nc = nrt_device_status("nrt_init", NRT_LOAD_NOT_ENOUGH_NC).unwrap_err();
        assert!(
            matches!(
                no_nc,
                DeviceError::NoDevice {
                    kind: Device::Trainium,
                    ..
                }
            ),
            "{no_nc}"
        );

        for code in [NRT_FAILURE, NRT_INVALID, NRT_TIMEOUT, NRT_HW_ERROR, 999] {
            let err = nrt_device_status("nrt_execute", code).unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::Launch {
                        kind: Device::Trainium,
                        ..
                    }
                ),
                "{code}: {err}"
            );
        }
    }

    #[test]
    fn nrt_to_ojas_maps_all_typed_error_variants() {
        assert!(nrt_to_ojas("nrt_op", NRT_SUCCESS, 1024, 0, 0).is_ok());

        for code in [
            NRT_RESOURCE,
            NRT_QUEUE_FULL,
            NRT_FAIL_HOST_MEM_ALLOC,
            NRT_OOM,
        ] {
            assert!(matches!(
                nrt_to_ojas("nrt_alloc", code, 100, 60, 50),
                Err(OjasError::CapacityExceeded {
                    requested: 50,
                    cap: 100,
                    live: 60
                })
            ));
        }

        for code in [NRT_TIMEOUT, NRT_EXEC_NC_BUSY] {
            assert!(matches!(
                nrt_to_ojas("nrt_wait", code, 0, 0, 0),
                Err(OjasError::WaitTimeout {
                    backend: BackendId::Trainium,
                    ..
                })
            ));
        }

        assert!(matches!(
            nrt_to_ojas("nrt_exec", NRT_EXEC_COMPLETED_WITH_NUM_ERR, 0, 0, 0),
            Err(OjasError::NonFinite { op: "nrt_exec" })
        ));
        assert!(matches!(
            nrt_to_ojas("nrt_load", NRT_UNSUPPORTED_NEFF_VERSION, 0, 0, 0),
            Err(OjasError::Unsupported { op: "nrt_load", .. })
        ));
        assert!(matches!(
            nrt_to_ojas("nrt_exec", NRT_EXEC_OOB, 0, 0, 0),
            Err(OjasError::OutOfRange { op: "nrt_exec", .. })
        ));

        for code in [
            NRT_HW_ERROR,
            NRT_EXEC_HW_ERR_COLLECTIVES,
            NRT_EXEC_HW_ERR_HBM_UE,
            NRT_EXEC_HW_ERR_NC_UE,
            NRT_EXEC_HW_ERR_DMA_ABORT,
            NRT_EXEC_HW_ERR_SW_NQ_OVERFLOW,
        ] {
            assert!(matches!(
                nrt_to_ojas("nrt_exec", code, 0, 0, 0),
                Err(OjasError::DeviceLost {
                    backend: BackendId::Trainium,
                    ..
                })
            ));
        }

        assert!(matches!(
            nrt_to_ojas("nrt_exec", NRT_EXEC_BAD_INPUT, 0, 0, 0),
            Err(OjasError::Backend {
                id: BackendId::Trainium,
                ..
            })
        ));
    }
}
