//! AMD ROCm HIP backend and device probe.
//!
//! With the `hip` feature off, [`HipDevice::open`] and [`HipBackend::open`]
//! return [`DeviceError::NotCompiled`]. They never fall back to CPU.
//! With the `hip` feature on, the crate dynamically loads `libamdhip64.so`,
//! `libhiprtc.so`, and `librocblas.so` via `libloading` with no build-time
//! ROCm header dependency. A missing library or device returns
//! [`DeviceError::NoDevice`]; out of memory is [`DeviceError::Capacity`];
//! any other failure of a present device is [`DeviceError::Launch`].

#![cfg_attr(not(feature = "hip"), forbid(unsafe_code))]

mod backend;
mod buffer;
mod driver;
mod kernels;
mod memory;

pub use backend::{HipBackend, HIP_POOL_CACHE_BYTES, HIP_SUPPORTED_OPS};
pub use buffer::HipBuffer;
pub use driver::hip_status_to_ojas;
pub use kernels::{HIP_KERNEL_SOURCE, HIP_TOPK_MAX_K, KERNEL_NAMES};
pub use memory::HipMemory;

use ojas_device::{require_kind, Device, DeviceError};

use crate::driver::{hip_status, HIP_ERROR_NOT_READY};

/// Proof that HIP opened.
#[derive(Debug)]
pub struct HipDevice {
    devices: i32,
    ordinal: i32,
    #[cfg(feature = "hip")]
    driver: std::sync::Arc<crate::driver::dyn_hip::DynHipDriver>,
}

/// Copy larger than this is refused before allocation. 1 GiB.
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
    /// When `hip` is off this is [`DeviceError::NotCompiled`]. When `hip` is on
    /// and ROCm libraries or devices are absent, this is [`DeviceError::NoDevice`].
    pub fn open_ordinal(ordinal: i32) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "hip"))]
        {
            let _ = ordinal;
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            use crate::driver::HipDriver;
            let driver = std::sync::Arc::new(crate::driver::dyn_hip::DynHipDriver::open(ordinal)?);
            let devices = driver.device_count();
            Ok(Self {
                devices,
                ordinal,
                driver,
            })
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
        let bytes = copy_bytes(input.len())?;
        #[cfg(not(feature = "hip"))]
        {
            let _ = (self, bytes);
            Err(DeviceError::NotCompiled { kind: Device::Hip })
        }
        #[cfg(feature = "hip")]
        {
            use crate::driver::HipDriver;
            if input.is_empty() {
                return Ok(Vec::new());
            }
            let ptr = self.driver.alloc(bytes).map_err(|e| DeviceError::Launch {
                kind: Device::Hip,
                detail: e.to_string(),
            })?;
            let mut raw_in = Vec::with_capacity(bytes);
            for &v in input {
                raw_in.extend_from_slice(&v.to_le_bytes());
            }
            let mut raw_out = vec![0u8; bytes];
            let res = self
                .driver
                .copy_h2d(ptr, 0, &raw_in)
                .and_then(|()| self.driver.copy_d2h(ptr, 0, &mut raw_out));
            self.driver.free(ptr, bytes);
            res.map_err(|e| DeviceError::Launch {
                kind: Device::Hip,
                detail: e.to_string(),
            })?;
            Ok(raw_out
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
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
#[allow(dead_code)]
fn hip_free_covers(free: usize, need: usize) -> Result<(), DeviceError> {
    let bytes = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    ojas_device::free_bytes_fit(bytes(free), bytes(need))
        .map_err(|short| short.capacity(Device::Hip, "hipMemGetInfo"))
}

/// The copy's event wait: [`ojas_device::poll_until`] with a 1 ms poll.
#[allow(dead_code)]
fn copy_wait(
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
#[allow(dead_code)]
fn not_ready(op: &str, status: i32) -> Result<bool, DeviceError> {
    if status == HIP_ERROR_NOT_READY {
        Ok(false)
    } else {
        hip_status(op, status).map(|()| true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{BackendId, OjasError};

    #[test]
    fn hip_status_classifies_no_device_capacity_and_launch() {
        assert!(hip_status("ok", 0).is_ok());
        assert!(matches!(
            hip_status("oom", 2),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        for code in [3, 4, 35, 100, 101] {
            assert!(matches!(
                hip_status("absent", code),
                Err(DeviceError::NoDevice {
                    kind: Device::Hip,
                    ..
                })
            ));
        }
        assert!(matches!(
            hip_status("other", 700),
            Err(DeviceError::Launch {
                kind: Device::Hip,
                ..
            })
        ));
    }

    #[test]
    fn hip_status_to_ojas_maps_all_sentinel_classes() {
        assert!(matches!(
            hip_status_to_ojas("alloc", 2, 1024),
            Err(OjasError::CapacityExceeded {
                requested: 1024,
                ..
            })
        ));
        assert!(matches!(
            hip_status_to_ojas("wait", 702, 0),
            Err(OjasError::WaitTimeout {
                backend: BackendId::Hip,
                ..
            })
        ));
        assert!(matches!(
            hip_status_to_ojas("illegal", 700, 0),
            Err(OjasError::DeviceLost {
                backend: BackendId::Hip,
                ..
            })
        ));
    }

    #[test]
    fn default_build_reports_not_compiled() {
        #[cfg(not(feature = "hip"))]
        {
            assert!(matches!(
                HipDevice::open(),
                Err(DeviceError::NotCompiled { kind: Device::Hip })
            ));
        }
        #[cfg(feature = "hip")]
        {
            assert!(matches!(
                HipDevice::open(),
                Err(DeviceError::NoDevice {
                    kind: Device::Hip,
                    ..
                })
            ));
        }
    }

    #[test]
    fn check_ordinal_enforces_bounds() {
        assert!(check_ordinal(0, 2).is_ok());
        assert!(check_ordinal(1, 2).is_ok());
        assert!(matches!(
            check_ordinal(-1, 2),
            Err(DeviceError::NoDevice {
                kind: Device::Hip,
                ..
            })
        ));
        assert!(matches!(
            check_ordinal(2, 2),
            Err(DeviceError::NoDevice {
                kind: Device::Hip,
                ..
            })
        ));
    }

    #[test]
    fn copy_bytes_and_helpers_work() {
        assert_eq!(copy_bytes(4).unwrap(), 16);
        assert!(matches!(
            copy_bytes(usize::MAX),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        assert!(hip_free_covers(1024, 512).is_ok());
        assert!(matches!(
            hip_free_covers(100, 512),
            Err(DeviceError::Capacity {
                kind: Device::Hip,
                ..
            })
        ));
        assert!(!not_ready("q", HIP_ERROR_NOT_READY).unwrap());
        assert!(not_ready("q", 0).unwrap());
        let mut polls = 0;
        copy_wait(std::time::Duration::from_millis(50), || {
            polls += 1;
            Ok(polls >= 2)
        })
        .unwrap();
    }
}
