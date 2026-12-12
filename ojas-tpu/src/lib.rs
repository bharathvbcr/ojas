//! Native Google TPU backend (`TpuBackend`, `TpuBuffer`, `TpuMemory`, and `TpuDevice`).
//!
//! With the `tpu` feature off, [`TpuDevice::open`] and [`TpuBackend::open`]
//! return [`DeviceError::NotCompiled`] without falling back to the CPU.
//! With the feature on, the crate dynamically loads `libtpu.so` via OpenXLA's
//! PJRT C API (`GetPjrtApi`). A missing runtime or TPU device returns
//! [`DeviceError::NoDevice`]; HBM exhaustion returns [`DeviceError::Capacity`].
//! The `tpu` feature stays off by default.

#![cfg_attr(not(feature = "tpu"), forbid(unsafe_code))]

mod backend;
mod buffer;
mod error;
mod hlo;
mod memory;
#[cfg(feature = "tpu")]
mod pjrt;

pub use backend::{TpuBackend, TPU_SUPPORTED_OPS};
pub use buffer::TpuBuffer;
pub use memory::TpuMemory;

use ojas_device::{Device, DeviceError};

/// Proof that a Google TPU PJRT device opened.
#[derive(Debug)]
pub struct TpuDevice {
    devices: i32,
    ordinal: i32,
}

impl TpuDevice {
    /// Open TPU device 0. See [`TpuDevice::open_ordinal`].
    pub fn open() -> Result<Self, DeviceError> {
        Self::open_ordinal(0)
    }

    /// Open TPU device `ordinal`.
    ///
    /// Fails closed with [`DeviceError::NotCompiled`] when the `tpu` feature is
    /// disabled and [`DeviceError::NoDevice`] when `libtpu.so` or TPU hardware
    /// is absent.
    pub fn open_ordinal(ordinal: i32) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "tpu"))]
        {
            let _ = ordinal;
            Err(DeviceError::NotCompiled { kind: Device::Tpu })
        }
        #[cfg(feature = "tpu")]
        {
            let rt = pjrt::TpuRuntime::open(ordinal)?;
            Ok(Self {
                devices: rt.device_count,
                ordinal: rt.ordinal,
            })
        }
    }

    /// Number of addressable TPU devices seen at open.
    pub fn device_count(&self) -> i32 {
        self.devices
    }

    /// The TPU device ordinal this handle opened.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }
}

/// `ordinal` must name one of the `count` addressable TPU devices.
#[cfg_attr(not(feature = "tpu"), allow(dead_code))]
pub(crate) fn check_ordinal(ordinal: i32, count: i32) -> Result<(), DeviceError> {
    if (0..count).contains(&ordinal) {
        Ok(())
    } else {
        Err(DeviceError::NoDevice {
            kind: Device::Tpu,
            detail: format!("ordinal {ordinal} is outside the {count} TPU devices PJRT reported"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_past_device_count_is_no_device() {
        assert!(check_ordinal(0, 1).is_ok());
        assert!(check_ordinal(3, 4).is_ok());
        for (ordinal, count) in [(1, 1), (4, 4), (-1, 4), (0, 0)] {
            assert!(matches!(
                check_ordinal(ordinal, count),
                Err(DeviceError::NoDevice {
                    kind: Device::Tpu,
                    ..
                })
            ));
        }
    }

    #[cfg(not(feature = "tpu"))]
    #[test]
    fn default_build_fails_closed_as_not_compiled() {
        for ordinal in [0, 1, -1] {
            assert!(matches!(
                TpuDevice::open_ordinal(ordinal),
                Err(DeviceError::NotCompiled { kind: Device::Tpu })
            ));
        }
    }
}
