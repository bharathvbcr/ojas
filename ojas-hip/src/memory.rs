//! Memory reporting for an AMD ROCm HIP device as an [`ojas_device::MemoryProbe`].

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// Snapshot of a HIP device's VRAM and residency for [`ojas_device::ResourcePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipMemory {
    /// Total device VRAM reported by `hipMemGetInfo`, if available.
    pub total_bytes: Option<u64>,
    /// Free device VRAM reported by `hipMemGetInfo`, if available.
    pub free_bytes: Option<u64>,
    /// Bytes currently allocated by this backend on the device.
    pub resident_bytes: u64,
    /// Upper bound on uncharged runtime pool/scratch cache bytes.
    pub pool_cache_cap: u64,
}

impl MemoryProbe for HipMemory {
    fn kind(&self) -> Device {
        Device::Hip
    }

    fn memory_bytes(&self) -> MemoryReport {
        self.total_bytes
            .map_or(MemoryReport::Unknown, MemoryReport::Known)
    }

    fn resident_bytes(&self) -> MemoryReport {
        match (self.total_bytes, self.free_bytes) {
            (Some(total), Some(free)) => {
                let driver_used = total.saturating_sub(free);
                MemoryReport::Known(driver_used.max(self.resident_bytes))
            }
            _ => MemoryReport::Known(self.resident_bytes),
        }
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.pool_cache_cap)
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
    fn hip_memory_reports_discrete_vram_to_resource_plan() {
        let probe = HipMemory {
            total_bytes: Some(16 << 30),
            free_bytes: Some(12 << 30),
            resident_bytes: 1 << 30,
            pool_cache_cap: 64 << 20,
        };
        assert_eq!(probe.kind(), Device::Hip);
        assert_eq!(probe.memory_bytes(), MemoryReport::Known(16 << 30));
        assert_eq!(probe.resident_bytes(), MemoryReport::Known(4 << 30));
        assert_eq!(probe.pool_cache_bytes(), MemoryReport::Known(64 << 20));
        assert_eq!(probe.architecture(), MemoryArchitecture::Discrete);

        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(8 << 30);
        let mut profile = SystemProfile::from_memory(host);
        profile.architecture = MemoryArchitecture::Discrete;

        let mut policy = ResourcePolicy::new(20 << 30);
        policy.devices = vec![Device::Hip, Device::Cpu];
        let plan = ResourcePlan::derive(&policy, &profile, &[probe]);
        assert!(!plan.shared_budget);
        assert_eq!(plan.device_memory[0], MemoryReport::Known(16 << 30));
        // Room = 16 GiB - 4 GiB resident - 64 MiB pool cache
        assert_eq!(
            plan.device_budget(Device::Hip),
            Some((12 << 30) - (64 << 20))
        );
    }
}
