//! What the AMD ROCm/HIP device reports about its memory, as an
//! [`ojas_device::MemoryProbe`] for [`ojas_device::ResourcePlan`].

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// One reading of a HIP device's memory, from [`crate::HipBackend::memory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipMemory {
    /// Total device memory in bytes (`hipMemGetInfo`). `0` maps to
    /// [`MemoryReport::Unknown`].
    pub total_bytes: u64,
    /// Free device memory in bytes reported by `hipMemGetInfo`.
    pub free_bytes: u64,
    /// Live bytes currently reserved against this backend's
    /// [`ojas_core::Budget`].
    pub resident_bytes: u64,
    /// Maximum uncharged device memory the runtime may hold outside its
    /// [`ojas_core::Budget`].
    pub pool_cache_bytes: u64,
    /// `hipDeviceAttributeIntegrated != 0`: `true` for APUs / unified memory
    /// (e.g., MI300A), `false` for discrete GPUs (e.g., MI250X, MI300X, RDNA).
    pub is_integrated: bool,
}

impl MemoryProbe for HipMemory {
    fn kind(&self) -> Device {
        Device::Hip
    }

    fn memory_bytes(&self) -> MemoryReport {
        match self.total_bytes {
            0 => MemoryReport::Unknown,
            n => MemoryReport::Known(n),
        }
    }

    fn resident_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.resident_bytes)
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.pool_cache_bytes)
    }

    fn architecture(&self) -> MemoryArchitecture {
        if self.is_integrated {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_device::{HostMemory, ResourcePlan, ResourcePolicy, SystemProfile};

    #[test]
    fn zero_total_is_unknown_and_probe_fields_map_cleanly() {
        let m = HipMemory {
            total_bytes: 0,
            free_bytes: 0,
            resident_bytes: 256,
            pool_cache_bytes: 64,
            is_integrated: true,
        };
        assert_eq!(m.kind(), Device::Hip);
        assert_eq!(m.memory_bytes(), MemoryReport::Unknown);
        assert_eq!(m.resident_bytes(), MemoryReport::Known(256));
        assert_eq!(m.pool_cache_bytes(), MemoryReport::Known(64));
        assert_eq!(m.architecture(), MemoryArchitecture::Unified);

        let discrete = HipMemory {
            total_bytes: 192 << 30,
            free_bytes: 190 << 30,
            resident_bytes: 64 << 20,
            pool_cache_bytes: 0,
            is_integrated: false,
        };
        assert_eq!(discrete.kind(), Device::Hip);
        assert_eq!(discrete.memory_bytes(), MemoryReport::Known(192 << 30));
        assert_eq!(discrete.resident_bytes(), MemoryReport::Known(64 << 20));
        assert_eq!(discrete.pool_cache_bytes(), MemoryReport::Known(0));
        assert_eq!(discrete.architecture(), MemoryArchitecture::Discrete);
    }

    #[test]
    fn resource_plan_respects_discrete_and_unified_hip_memory() {
        const GIB: u64 = 1 << 30;
        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(8 * GIB);
        let profile = SystemProfile::from_memory(host);

        let mut policy = ResourcePolicy::new(32 * GIB);
        policy.devices = vec![Device::Hip, Device::Cpu];

        let discrete = HipMemory {
            total_bytes: 64 * GIB,
            free_bytes: 60 * GIB,
            resident_bytes: 4 * GIB,
            pool_cache_bytes: 0,
            is_integrated: false,
        };
        let plan = ResourcePlan::derive(&policy, &profile, &[discrete]);
        assert!(!plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Hip), Some(32 * GIB));

        let apu = HipMemory {
            total_bytes: 64 * GIB,
            free_bytes: 60 * GIB,
            resident_bytes: 4 * GIB,
            pool_cache_bytes: 0,
            is_integrated: true,
        };
        let plan_apu = ResourcePlan::derive(&policy, &profile, &[apu]);
        assert!(plan_apu.shared_budget);
        assert_eq!(plan_apu.device_budget(Device::Hip), Some(8 * GIB));
    }
}
