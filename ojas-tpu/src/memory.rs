//! What a Google TPU reports about its HBM, as an [`ojas_device::MemoryProbe`]
//! for [`ojas_device::ResourcePlan`].

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// One reading of a Google TPU core's HBM domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TpuMemory {
    /// Total HBM capacity in bytes (`PJRT_Device_MemoryStats.bytes_limit`).
    /// `0` maps to [`MemoryReport::Unknown`].
    pub total_bytes: u64,
    /// Live bytes currently reserved against this backend's [`ojas_core::Budget`].
    pub resident_bytes: u64,
    /// Maximum uncharged HBM bytes held by the PJRT/XLA runtime outside the budget.
    pub pool_cache_bytes: u64,
}

impl MemoryProbe for TpuMemory {
    fn kind(&self) -> Device {
        Device::Tpu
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
        MemoryArchitecture::Discrete
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_device::{HostMemory, ResourcePlan, ResourcePolicy, SystemProfile};

    #[test]
    fn zero_total_is_unknown_and_probe_fields_map_cleanly() {
        let m = TpuMemory {
            total_bytes: 0,
            resident_bytes: 256,
            pool_cache_bytes: 64,
        };
        assert_eq!(m.kind(), Device::Tpu);
        assert_eq!(m.memory_bytes(), MemoryReport::Unknown);
        assert_eq!(m.resident_bytes(), MemoryReport::Known(256));
        assert_eq!(m.pool_cache_bytes(), MemoryReport::Known(64));
        assert_eq!(m.architecture(), MemoryArchitecture::Discrete);

        let v5p = TpuMemory {
            total_bytes: 95 << 30,
            resident_bytes: 4 << 30,
            pool_cache_bytes: 0,
        };
        assert_eq!(v5p.memory_bytes(), MemoryReport::Known(95 << 30));
    }

    #[test]
    fn resource_plan_treats_tpu_hbm_as_discrete_memory() {
        const GIB: u64 = 1 << 30;
        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(16 * GIB);
        let profile = SystemProfile::from_memory(host);

        let mut policy = ResourcePolicy::new(32 * GIB);
        policy.devices = vec![Device::Tpu, Device::Cpu];

        let tpu = TpuMemory {
            total_bytes: 64 * GIB,
            resident_bytes: 2 * GIB,
            pool_cache_bytes: 0,
        };
        let plan = ResourcePlan::derive(&policy, &profile, &[tpu]);
        assert!(!plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Tpu), Some(32 * GIB));
    }
}
