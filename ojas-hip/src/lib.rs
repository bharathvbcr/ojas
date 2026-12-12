//! AMD ROCm HIP backend and memory probe.
//!
//! With the `hip` feature off, [`HipDevice::open`] and [`HipBackend::open`]
//! return [`DeviceError::NotCompiled`]. They never fall back to the CPU.
//! With the `hip` feature on, this crate dynamically loads `libamdhip64.so`,
//! `libhiprtc.so`, and `librocblas.so` at runtime (`runtime.rs`). A missing
//! ROCm library or AMD GPU is [`DeviceError::NoDevice`]; out of memory is
//! [`DeviceError::Capacity`]; any other failure of a present device is
//! [`DeviceError::Launch`].

#![cfg_attr(not(feature = "hip"), forbid(unsafe_code))]

mod backend;
mod buffer;
pub mod kernels;
mod memory;
#[cfg(feature = "hip")]
mod runtime;

pub use backend::{HipBackend, HIP_SUPPORTED_OPS};
pub use buffer::HipBuffer;
pub use memory::HipMemory;

use ojas_device::{require_kind, Device, DeviceError};

/// Proof that HIP opened. The allocation from the startup copy is freed
/// before this value is returned.
#[derive(Debug)]
pub struct HipDevice {
    devices: i32,
    ordinal: i32,
}

/// Copy larger than this is refused before `hipMalloc`. 1 GiB.
pub const MAX_COPY_BYTES: usize = 1 << 30;

/// Longest a copy's event wait may take before it is [`DeviceError::Launch`].
pub const COPY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Byte length of an f32 copy, or [`DeviceError::Capacity`] when it does not fit.
pub fn copy_bytes(elems: usize) -> Result<usize, DeviceError> {
    let bytes = elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("{elems} f32 values overflow the byte length"),
        })?;
    if bytes > MAX_COPY_BYTES {
        return Err(DeviceError::Capacity {
            kind: Device::Hip,
            detail: format!("{bytes} bytes exceeds the {MAX_COPY_BYTES} byte ceiling"),
        });
    }
    Ok(bytes)
}

impl HipDevice {
    /// Open HIP device 0. See [`HipDevice::open_ordinal`].
    pub fn open() -> Result<Self, DeviceError> {
        Self::open_ordinal(0)
    }

    /// Open HIP device `ordinal`.
    ///
    /// When `hip` is off this is [`DeviceError::NotCompiled`]. An ordinal
    /// outside `0..hipGetDeviceCount` is [`DeviceError::NoDevice`].
    pub fn open_ordinal(ordinal: i32) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = ordinal;
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            let (devices, ordinal) = runtime::open_probe(ordinal)?;
            Ok(Self { devices, ordinal })
        }
    }

    /// Number of HIP devices seen at open. Zero is never stored: that open fails.
    pub fn device_count(&self) -> i32 {
        self.devices
    }

    /// The device this value opened and copies through.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// Copy `input` through HIP. `kind` must be [`Device::Hip`].
    pub fn copy_roundtrip(&self, kind: Device, input: &[f32]) -> Result<Vec<f32>, DeviceError> {
        require_kind(Device::Hip, kind)?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (self, input);
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            runtime::copy_through_hip(self.ordinal, input)
        }
    }
}

/// Status codes from ROCm `hipError_t`. Only a runtime or device that is not
/// there is [`DeviceError::NoDevice`]: `hipErrorNotInitialized` (3),
/// `hipErrorDeinitialized` (4), `hipErrorInsufficientDriver` (35),
/// `hipErrorNoDevice` (100) and `hipErrorInvalidDevice` (101).
/// `hipErrorOutOfMemory` (2) is [`DeviceError::Capacity`]. Every other code,
/// a failed copy, stream or event included, came from a device that answered
/// and is [`DeviceError::Launch`].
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

/// `ordinal` must name one of the `count` devices `hipGetDeviceCount` reported.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn check_ordinal(ordinal: i32, count: i32) -> Result<(), DeviceError> {
    if (0..count).contains(&ordinal) {
        Ok(())
    } else {
        Err(DeviceError::NoDevice {
            kind: Device::Hip,
            detail: format!(
                "ordinal {ordinal} is outside the {count} devices hipGetDeviceCount reported"
            ),
        })
    }
}

/// The copy's free-memory check: [`ojas_device::free_bytes_fit`].
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn hip_free_covers(free: usize, need: usize) -> Result<(), DeviceError> {
    let bytes = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    ojas_device::free_bytes_fit(bytes(free), bytes(need))
        .map_err(|short| short.capacity(Device::Hip, "hipMemGetInfo"))
}

/// The copy's event wait: [`ojas_device::poll_until`] with a 1 ms poll. A
/// copy still running at `timeout` is [`DeviceError::Launch`], naming that
/// bound.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn copy_wait(
    timeout: std::time::Duration,
    ready: impl FnMut() -> Result<bool, DeviceError>,
) -> Result<(), DeviceError> {
    ojas_device::poll_until(
        timeout,
        std::time::Duration::from_millis(1),
        ready,
        |waited| DeviceError::Launch {
            kind: Device::Hip,
            detail: format!("HIP copy did not finish within {timeout:?} (waited {waited:?})"),
        },
    )
}

/// A HIP query's status as readiness: `hipErrorNotReady` (600) is still
/// running, success is done, anything else is [`hip_status`]'s error.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) fn not_ready(op: &str, status: i32) -> Result<bool, DeviceError> {
    if status == HIP_ERROR_NOT_READY {
        Ok(false)
    } else {
        hip_status(op, status).map(|()| true)
    }
}

/// `hipErrorNotReady` in ROCm's `hipError_t`.
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub(crate) const HIP_ERROR_NOT_READY: i32 = 600;

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<HipDevice> {
        #[cfg(not(feature = "hip"))]
        {
            Some(HipDevice {
                devices: 1,
                ordinal: 0,
            })
        }
        #[cfg(feature = "hip")]
        {
            match HipDevice::open() {
                Ok(dev) => Some(dev),
                Err(DeviceError::NoDevice {
                    kind: Device::Hip, ..
                }) => None,
                Err(other) => panic!("unexpected HipDevice::open error: {other}"),
            }
        }
    }

    #[test]
    fn out_of_memory_is_capacity_not_no_device() {
        let oom = hip_status("hipMalloc", 2).unwrap_err();
        assert!(
            matches!(
                oom,
                DeviceError::Capacity {
                    kind: Device::Hip,
                    ..
                }
            ),
            "{oom}"
        );
        let other = hip_status("hipInit", 3).unwrap_err();
        assert!(matches!(other, DeviceError::NoDevice { .. }), "{other}");
        assert!(hip_status("hipInit", 0).is_ok());
    }

    #[test]
    fn only_a_missing_device_is_no_device() {
        for code in [3, 4, 35, 100, 101] {
            let err = hip_status("hipInit", code).unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::NoDevice {
                        kind: Device::Hip,
                        ..
                    }
                ),
                "{code}: {err}"
            );
        }
        for code in [1, 21, 400, 700, 719, 801, 999, 12345, -1, i32::MIN] {
            let err = hip_status("hipMemcpyAsync host to device", code).unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::Launch {
                        kind: Device::Hip,
                        ..
                    }
                ),
                "{code}: {err}"
            );
            assert!(err.to_string().contains(&format!("status {code}")), "{err}");
        }
    }

    #[test]
    fn an_ordinal_past_the_device_count_is_no_device() {
        assert!(check_ordinal(0, 1).is_ok());
        assert!(check_ordinal(3, 4).is_ok());
        for (ordinal, count) in [(1, 1), (4, 4), (-1, 4), (0, 0)] {
            let err = check_ordinal(ordinal, count).unwrap_err();
            assert!(
                matches!(
                    err,
                    DeviceError::NoDevice {
                        kind: Device::Hip,
                        ..
                    }
                ),
                "{ordinal}/{count}: {err}"
            );
        }
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn default_build_refuses_every_ordinal_as_not_compiled() {
        for ordinal in [0, 1, -1] {
            match HipDevice::open_ordinal(ordinal) {
                Err(DeviceError::NotCompiled { kind: Device::Hip }) => {}
                Err(other) => panic!("open_ordinal({ordinal}) returned {other}"),
                Ok(_) => panic!("open_ordinal({ordinal}) succeeded without the hip feature"),
            }
        }
    }

    #[test]
    fn memory_probe_refuses_a_copy_past_free_bytes() {
        let err = hip_free_covers(8, 16).unwrap_err();
        assert!(
            matches!(
                err,
                DeviceError::Capacity {
                    kind: Device::Hip,
                    ..
                }
            ),
            "{err}"
        );
        assert!(hip_free_covers(16, 16).is_ok());
    }

    #[test]
    fn copy_wait_returns_when_the_deadline_has_passed() {
        let err = copy_wait(std::time::Duration::ZERO, || Ok(false)).unwrap_err();
        assert!(
            matches!(
                err,
                DeviceError::Launch {
                    kind: Device::Hip,
                    ..
                }
            ),
            "{err}"
        );
        assert!(copy_wait(std::time::Duration::ZERO, || Ok(true)).is_ok());
    }

    #[test]
    fn not_ready_is_still_running_success_is_done_and_the_rest_keep_their_kind() {
        assert!(!not_ready("q", HIP_ERROR_NOT_READY).unwrap());
        assert!(not_ready("q", 0).unwrap());
        assert!(matches!(
            not_ready("q", 2),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        assert!(matches!(
            not_ready("q", 101),
            Err(DeviceError::NoDevice {
                kind: Device::Hip,
                ..
            })
        ));
        match not_ready("hipStreamQuery", 400) {
            Err(DeviceError::Launch {
                kind: Device::Hip,
                detail,
            }) => {
                assert!(detail.contains("hipStreamQuery"), "{detail}");
                assert!(detail.contains("400"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn copy_wait_timeout_names_the_bound_it_was_given() {
        let bound = std::time::Duration::from_millis(3);
        let err = copy_wait(bound, || Ok(false)).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("within 3ms"), "{text}");
        assert!(!text.contains("30s"), "{text}");
    }

    #[test]
    fn copy_ceiling_refuses_without_calling_hip() {
        assert_eq!(copy_bytes(0).unwrap(), 0);
        assert!(matches!(
            copy_bytes(usize::MAX),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        let too_big = (MAX_COPY_BYTES / 4) + 1;
        let err = copy_bytes(too_big).unwrap_err();
        assert!(
            matches!(
                err,
                DeviceError::Capacity {
                    kind: Device::Hip,
                    ..
                }
            ),
            "{err}"
        );
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn default_build_reports_not_compiled() {
        match HipDevice::open() {
            Err(DeviceError::NotCompiled { kind: Device::Hip }) => {}
            Err(other) => panic!("open returned {other}"),
            Ok(_) => panic!("open succeeded without the hip feature"),
        }
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn default_build_does_not_copy_on_the_cpu() {
        let err = device()
            .unwrap()
            .copy_roundtrip(Device::Hip, &[1.0, 2.0])
            .unwrap_err();
        assert!(
            matches!(err, DeviceError::NotCompiled { kind: Device::Hip }),
            "{err}"
        );
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn default_build_refuses_hip_without_running_a_copy() {
        let caught = std::panic::catch_unwind(HipDevice::open);
        let opened = caught.expect("HipDevice::open panicked on the default build");
        match opened {
            Err(DeviceError::NotCompiled { kind: Device::Hip }) => {}
            Err(other) => panic!("open returned {other}, not NotCompiled"),
            Ok(_) => panic!("open succeeded without the hip feature"),
        }
        let err = device()
            .unwrap()
            .copy_roundtrip(Device::Cuda, &[1.0, 2.0, 3.0])
            .unwrap_err();
        assert!(
            matches!(
                err,
                DeviceError::DeviceMismatch {
                    expected: Device::Hip,
                    actual: Device::Cuda,
                }
            ),
            "{err}"
        );
        let same = device()
            .unwrap()
            .copy_roundtrip(Device::Hip, &[4.0, 5.0])
            .unwrap_err();
        assert!(
            matches!(same, DeviceError::NotCompiled { kind: Device::Hip }),
            "{same}"
        );
    }

    #[test]
    fn hip_is_not_accepted_as_cpu() {
        let Some(dev) = device() else {
            return;
        };
        let err = dev.copy_roundtrip(Device::Cpu, &[1.0]).unwrap_err();
        assert!(matches!(err, DeviceError::DeviceMismatch { .. }));
    }

    #[cfg(feature = "hip")]
    #[test]
    fn roundtrip_is_exact_at_odd_lengths() {
        let Some(dev) = device() else {
            return;
        };
        assert!(dev.copy_roundtrip(Device::Hip, &[]).unwrap().is_empty());
        for n in [1usize, 63, 65, 1023, 1025, 100_003] {
            let input: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 7.0).collect();
            assert_eq!(
                dev.copy_roundtrip(Device::Hip, &input).unwrap(),
                input,
                "len {n}"
            );
        }
    }
}
