//! What an AWS Trainium NeuronCore reports about its HBM, as an
//! [`ojas_device::MemoryProbe`] for [`ojas_device::ResourcePlan`].

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// One reading of an AWS Trainium NeuronCore's HBM domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainiumMemory {
    /// Total HBM capacity in bytes per NeuronCore (e.g., 16 GiB on Trn1,
    /// 24 GiB on Trn2). `0` maps to [`MemoryReport::Unknown`].
    pub total_bytes: u64,
    /// Live bytes currently reserved against this backend's [`ojas_core::Budget`].
    pub resident_bytes: u64,
    /// Maximum uncharged HBM bytes held by the Neuron Runtime outside the budget.
    pub pool_cache_bytes: u64,
}

impl MemoryProbe for TrainiumMemory {
    fn kind(&self) -> Device {
        Device::Trainium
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
        let m = TrainiumMemory {
            total_bytes: 0,
            resident_bytes: 512,
            pool_cache_bytes: 128,
        };
        assert_eq!(m.kind(), Device::Trainium);
        assert_eq!(m.memory_bytes(), MemoryReport::Unknown);
        assert_eq!(m.resident_bytes(), MemoryReport::Known(512));
        assert_eq!(m.pool_cache_bytes(), MemoryReport::Known(128));
        assert_eq!(m.architecture(), MemoryArchitecture::Discrete);

        let trn2 = TrainiumMemory {
            total_bytes: 24 << 30,
            resident_bytes: 2 << 30,
            pool_cache_bytes: 0,
        };
        assert_eq!(trn2.memory_bytes(), MemoryReport::Known(24 << 30));
    }

    #[test]
    fn resource_plan_treats_trainium_hbm_as_discrete_memory() {
        const GIB: u64 = 1 << 30;
        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(16 * GIB);
        let profile = SystemProfile::from_memory(host);

        let mut policy = ResourcePolicy::new(16 * GIB);
        policy.devices = vec![Device::Trainium, Device::Cpu];

        let trn = TrainiumMemory {
            total_bytes: 32 * GIB,
            resident_bytes: 2 * GIB,
            pool_cache_bytes: 0,
        };
        let plan = ResourcePlan::derive(&policy, &profile, &[trn]);
        assert!(!plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Trainium), Some(16 * GIB));
    }
}
