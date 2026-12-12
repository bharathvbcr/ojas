//! Native AWS Trainium backend (`TrainiumBackend`, `TrainiumBuffer`,
//! `TrainiumMemory`, and `TrainiumDevice`).
//!
//! With the `trainium` feature off, [`TrainiumDevice::open`] and
//! [`TrainiumBackend::open`] return [`DeviceError::NotCompiled`] without
//! falling back to the CPU. With the feature on, the crate dynamically loads
//! `libnrt.so` (AWS Neuron Runtime) and executes NKI NEFF kernels on the target
//! NeuronCore. A missing runtime or NeuronCore returns
//! [`DeviceError::NoDevice`]; HBM exhaustion returns [`DeviceError::Capacity`].
//! The `trainium` feature stays off by default.

#![cfg_attr(not(feature = "trainium"), forbid(unsafe_code))]

mod backend;
mod buffer;
mod error;
mod memory;
mod nki;
#[cfg(feature = "trainium")]
mod nrt;

pub use backend::{TrainiumBackend, TRAINIUM_SUPPORTED_OPS};
pub use buffer::TrainiumBuffer;
pub use memory::TrainiumMemory;

use ojas_device::{Device, DeviceError};

/// Proof that an AWS Trainium NeuronCore opened.
#[derive(Debug)]
pub struct TrainiumDevice {
    cores: i32,
    ordinal: i32,
}

impl TrainiumDevice {
    /// Open Trainium NeuronCore 0. See [`TrainiumDevice::open_ordinal`].
    pub fn open() -> Result<Self, DeviceError> {
        Self::open_ordinal(0)
    }

    /// Open Trainium NeuronCore `ordinal`.
    ///
    /// Fails closed with [`DeviceError::NotCompiled`] when the `trainium`
    /// feature is disabled and [`DeviceError::NoDevice`] when `libnrt.so` or
    /// NeuronCore hardware is absent.
    pub fn open_ordinal(ordinal: i32) -> Result<Self, DeviceError> {
        #[cfg(not(feature = "trainium"))]
        {
            let _ = ordinal;
            Err(DeviceError::NotCompiled {
                kind: Device::Trainium,
            })
        }
        #[cfg(feature = "trainium")]
        {
            let rt = nrt::TrainiumRuntime::open(ordinal)?;
            Ok(Self {
                cores: rt.nc_count,
                ordinal: rt.ordinal,
            })
        }
    }

    /// Total number of NeuronCores seen at open.
    pub fn device_count(&self) -> i32 {
        self.cores
    }

    /// The NeuronCore ordinal this handle opened.
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }
}

/// `ordinal` must name one of the `count` NeuronCores `nrt_get_total_nc_count` reported.
#[cfg_attr(not(feature = "trainium"), allow(dead_code))]
pub(crate) fn check_ordinal(ordinal: i32, count: i32) -> Result<(), DeviceError> {
    if (0..count).contains(&ordinal) {
        Ok(())
    } else {
        Err(DeviceError::NoDevice {
            kind: Device::Trainium,
            detail: format!(
                "ordinal {ordinal} is outside the {count} NeuronCores nrt_get_total_nc_count reported"
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_past_core_count_is_no_device() {
        assert!(check_ordinal(0, 1).is_ok());
        assert!(check_ordinal(3, 4).is_ok());
        for (ordinal, count) in [(1, 1), (4, 4), (-1, 4), (0, 0)] {
            assert!(matches!(
                check_ordinal(ordinal, count),
                Err(DeviceError::NoDevice {
                    kind: Device::Trainium,
                    ..
                })
            ));
        }
    }

    #[cfg(not(feature = "trainium"))]
    #[test]
    fn default_build_fails_closed_as_not_compiled() {
        for ordinal in [0, 1, -1] {
            assert!(matches!(
                TrainiumDevice::open_ordinal(ordinal),
                Err(DeviceError::NotCompiled {
                    kind: Device::Trainium
                })
            ));
        }
    }
}
