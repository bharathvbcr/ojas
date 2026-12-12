//! Device kinds for ojas.
//!
//! Callers name the device. This crate does not open a GPU runtime and does
//! not substitute [`Device::Cpu`] when a GPU kind was requested.
//! GPU probes live in the crates that link those runtimes; what they share,
//! the bounded wait ([`poll_until`]), what happens to a wait's buffers when
//! it fails ([`leak_unless_idle`]) and the free-memory check
//! ([`free_bytes_fit`]), lives here once.

#![deny(unsafe_code)]

mod bandwidth;
mod disk;
mod gpu;
mod host;
mod plan;
#[cfg(target_os = "macos")]
mod sysctl;
mod system;
#[cfg(test)]
mod testutil;
mod topology;
mod tuning;

use std::fmt;

pub use bandwidth::{
    cached_bandwidth, measure_bandwidth, Bandwidth, BandwidthConfig, BandwidthError,
    BANDWIDTH_DEFAULT_BYTES, BANDWIDTH_MAX_BYTES, BANDWIDTH_MAX_REPS, BANDWIDTH_MAX_TIME,
    BANDWIDTH_MIN_BYTES,
};
pub use disk::available_disk_bytes;
pub use gpu::{free_bytes_fit, leak_unless_idle, poll_until, FreeShortfall};
pub use host::{probe_host, HostMemory, MemoryReport};
pub use plan::{MemoryProbe, ResourcePlan, ResourcePolicy};
pub use system::{probe_pressure, probe_system, MemoryArchitecture, MemoryPressure, SystemProfile};
pub use topology::{probe_topology, CoreCluster, CpuTopology};
pub use tuning::{CacheBudget, GemmBlocks, GEMM_KC_MAX, GEMM_KC_STEP, GEMM_MC_MAX, GEMM_NC_MAX};

/// Where a call is allowed to run.
///
/// `Metal` is the Apple training path (tessl). `Vulkan` is the portable GPU
/// path (wgpu). On Apple that path uses wgpu's Metal HAL; it is still
/// `Vulkan` here so it does not replace tessl.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Metal,
    Cuda,
    Hip,
    Vulkan,
    Tpu,
    Trainium,
}

/// A device a compiled-in probe actually saw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub vendor: String,
    pub backend: Device,
}

/// Failure to use the device the caller named.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceError {
    /// The runtime for `kind` was not compiled into this build.
    NotCompiled { kind: Device },
    /// The runtime is compiled, and no usable device answered.
    NoDevice { kind: Device, detail: String },
    /// The caller asked for one kind and the call is bound to another.
    DeviceMismatch { expected: Device, actual: Device },
    /// A size or a grid did not fit. The device itself was present.
    Capacity { kind: Device, detail: String },
    /// A kernel failed to compile. The device itself was present.
    Compile { kind: Device, detail: String },
    /// A kernel failed to launch or finish. The device itself was present.
    Launch { kind: Device, detail: String },
    /// A device answered and this build does not run on it, such as a
    /// device generation other than the one the kernels target.
    Unsupported { kind: Device, detail: String },
    /// The device answered and the runtime around it failed to come up: a
    /// vendor library handle, a stream, or the first bounded wait.
    Init { kind: Device, detail: String },
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceError::NotCompiled { kind } => match kind {
                Device::Cuda => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (rebuild with --features cuda)"
                ),
                Device::Metal => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (rebuild with --features metal on macOS)"
                ),
                Device::Hip => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (rebuild with --features hip)"
                ),
                Device::Vulkan => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (enable the ojas-wgpu backend)"
                ),
                Device::Tpu => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (enable the ojas-pjrt backend with a TPU PJRT plugin)"
                ),
                Device::Trainium => write!(
                    f,
                    "{kind:?} runtime is not compiled into this build (enable the ojas-pjrt backend with a Neuron PJRT plugin)"
                ),
                Device::Cpu => write!(f, "{kind:?} runtime is not compiled into this build"),
            },
            DeviceError::NoDevice { kind, detail } => {
                write!(f, "no {kind:?} device: {detail}")
            }
            DeviceError::DeviceMismatch { expected, actual } => {
                write!(
                    f,
                    "device mismatch: expected {expected:?}, actual {actual:?}"
                )
            }
            DeviceError::Capacity { kind, detail } => write!(f, "{kind:?} capacity: {detail}"),
            DeviceError::Compile { kind, detail } => write!(f, "{kind:?} compile: {detail}"),
            DeviceError::Launch { kind, detail } => write!(f, "{kind:?} launch: {detail}"),
            DeviceError::Unsupported { kind, detail } => {
                write!(f, "{kind:?} device unsupported: {detail}")
            }
            DeviceError::Init { kind, detail } => write!(f, "{kind:?} init: {detail}"),
        }
    }
}

impl std::error::Error for DeviceError {}

impl Device {
    /// The [`ojas_core::BackendId`] this device selects. `Vulkan` is the wgpu path.
    pub fn backend_id(self) -> ojas_core::BackendId {
        match self {
            Device::Cpu => ojas_core::BackendId::Cpu,
            Device::Metal => ojas_core::BackendId::Metal,
            Device::Cuda => ojas_core::BackendId::Cuda,
            Device::Hip => ojas_core::BackendId::Hip,
            Device::Vulkan => ojas_core::BackendId::Wgpu,
            Device::Tpu => ojas_core::BackendId::Tpu,
            Device::Trainium => ojas_core::BackendId::Trainium,
        }
    }
}

/// Refuse a call whose kind is not the kind of the runtime that will execute it.
pub fn require_kind(expected: Device, actual: Device) -> Result<(), DeviceError> {
    if expected == actual {
        Ok(())
    } else {
        Err(DeviceError::DeviceMismatch { expected, actual })
    }
}

/// Devices this crate can see without linking a GPU runtime.
///
/// That set is the host CPU only. CUDA, HIP, Vulkan, and Metal are probed
/// by the crates that link those runtimes. An empty GPU list is not rewritten
/// into a CPU device.
pub fn probe() -> Vec<DeviceInfo> {
    vec![DeviceInfo {
        name: "host".to_string(),
        vendor: std::env::consts::ARCH.to_string(),
        backend: Device::Cpu,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_lists_cpu_and_nothing_else() {
        let found = probe();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].backend, Device::Cpu);
        assert!(found.iter().all(|d| d.backend != Device::Cuda));
        assert!(found.iter().all(|d| d.backend != Device::Hip));
        assert!(found.iter().all(|d| d.backend != Device::Vulkan));
        assert!(found.iter().all(|d| d.backend != Device::Metal));
        assert!(found.iter().all(|d| d.backend != Device::Tpu));
        assert!(found.iter().all(|d| d.backend != Device::Trainium));
    }

    #[test]
    fn mismatch_is_not_success() {
        let err = require_kind(Device::Vulkan, Device::Cpu).unwrap_err();
        assert_eq!(
            err,
            DeviceError::DeviceMismatch {
                expected: Device::Vulkan,
                actual: Device::Cpu,
            }
        );
    }

    #[test]
    fn not_compiled_displays() {
        let err = DeviceError::NotCompiled { kind: Device::Cuda };
        let text = err.to_string();
        assert!(text.contains("Cuda"), "{text}");
        assert!(text.contains("not compiled"), "{text}");
        assert!(text.contains("--features cuda"), "{text}");

        let hip = DeviceError::NotCompiled { kind: Device::Hip }.to_string();
        assert!(hip.contains("--features hip"), "{hip}");

        let metal = DeviceError::NotCompiled {
            kind: Device::Metal,
        }
        .to_string();
        assert!(metal.contains("--features metal"), "{metal}");

        let tpu = DeviceError::NotCompiled { kind: Device::Tpu }.to_string();
        assert!(tpu.contains("Tpu") && tpu.contains("ojas-pjrt"), "{tpu}");

        let trainium = DeviceError::NotCompiled {
            kind: Device::Trainium,
        }
        .to_string();
        assert!(
            trainium.contains("Trainium") && trainium.contains("ojas-pjrt"),
            "{trainium}"
        );
    }

    const ALL: [Device; 7] = [
        Device::Cpu,
        Device::Metal,
        Device::Cuda,
        Device::Hip,
        Device::Vulkan,
        Device::Tpu,
        Device::Trainium,
    ];

    #[test]
    fn require_kind_accepts_only_the_same_kind() {
        for expected in ALL {
            for actual in ALL {
                let got = require_kind(expected, actual);
                if expected == actual {
                    assert_eq!(got, Ok(()));
                } else {
                    assert_eq!(got, Err(DeviceError::DeviceMismatch { expected, actual }));
                }
            }
        }
    }

    #[test]
    fn errors_name_the_requested_kind() {
        for kind in ALL {
            let name = format!("{kind:?}");
            let no_device = DeviceError::NoDevice {
                kind,
                detail: "probe returned 0 adapters".to_string(),
            };
            let text = no_device.to_string();
            assert!(
                text.contains(&name) && text.contains("0 adapters"),
                "{text}"
            );
            assert!(DeviceError::NotCompiled { kind }
                .to_string()
                .contains(&name));
        }
    }

    #[test]
    fn cuda_and_hip_mismatch_is_constructible_and_not_success() {
        for (expected, actual) in [
            (Device::Cuda, Device::Hip),
            (Device::Hip, Device::Cuda),
            (Device::Cuda, Device::Vulkan),
            (Device::Hip, Device::Vulkan),
            (Device::Vulkan, Device::Cuda),
        ] {
            let err = require_kind(expected, actual).unwrap_err();
            assert_eq!(err, DeviceError::DeviceMismatch { expected, actual });
            let not_compiled = DeviceError::NotCompiled { kind: expected };
            assert_ne!(err, not_compiled);
            assert!(not_compiled.to_string().contains("not compiled"));
        }
        assert!(probe().iter().all(|d| d.backend == Device::Cpu));
    }

    #[test]
    fn capacity_compile_and_launch_are_not_no_device() {
        for kind in ALL {
            let capacity = DeviceError::Capacity {
                kind,
                detail: "n exceeds u32".to_string(),
            };
            let compile = DeviceError::Compile {
                kind,
                detail: "kernel source".to_string(),
            };
            let launch = DeviceError::Launch {
                kind,
                detail: "grid".to_string(),
            };
            let absent = DeviceError::NoDevice {
                kind,
                detail: "none".to_string(),
            };
            assert_ne!(capacity, absent);
            assert_ne!(compile, absent);
            assert_ne!(launch, absent);
            assert!(capacity.to_string().contains("capacity"));
            assert!(compile.to_string().contains("compile"));
            assert!(launch.to_string().contains("launch"));
            assert!(!capacity.to_string().contains("no "));
        }
    }

    #[test]
    fn device_maps_to_one_backend_id() {
        use ojas_core::BackendId;
        assert_eq!(Device::Cpu.backend_id(), BackendId::Cpu);
        assert_eq!(Device::Metal.backend_id(), BackendId::Metal);
        assert_eq!(Device::Cuda.backend_id(), BackendId::Cuda);
        assert_eq!(Device::Hip.backend_id(), BackendId::Hip);
        assert_eq!(Device::Vulkan.backend_id(), BackendId::Wgpu);
        assert_eq!(Device::Tpu.backend_id(), BackendId::Tpu);
        assert_eq!(Device::Trainium.backend_id(), BackendId::Trainium);
    }
}
