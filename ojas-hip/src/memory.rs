//! What an AMD ROCm HIP device reports about its memory, as an
//! [`ojas_device::MemoryProbe`] for [`ojas_device::ResourcePlan`].

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// One reading of a HIP device's memory, from `hipMemGetInfo` and
/// `hipDeviceGetAttribute(hipDeviceAttributeIntegrated)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipMemory {
    /// Total device memory reported by `hipMemGetInfo`, in bytes.
    pub total_bytes: Option<u64>,
    /// Free device memory reported by `hipMemGetInfo`, in bytes.
    pub free_bytes: Option<u64>,
    /// Idle pool cache held outside the session budget, in bytes.
    pub pool_cache_bytes: u64,
    /// `Some(true)` for an integrated APU sharing host memory, `Some(false)`
    /// for a discrete AMD GPU, `None` when unknown.
    pub integrated: Option<bool>,
}

impl HipMemory {
    /// Construct a reading from `hipMemGetInfo(free, total)` and the device's
    /// integrated attribute.
    pub fn from_mem_info(free: usize, total: usize, integrated: Option<bool>) -> Self {
        let total_u64 = u64::try_from(total).ok().filter(|&v| v > 0);
        let free_u64 = u64::try_from(free).ok();
        Self {
            total_bytes: total_u64,
            free_bytes: free_u64,
            pool_cache_bytes: 0,
            integrated,
        }
    }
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
            (Some(total), Some(free)) => MemoryReport::Known(total.saturating_sub(free)),
            _ => MemoryReport::Unknown,
        }
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.pool_cache_bytes)
    }

    fn architecture(&self) -> MemoryArchitecture {
        match self.integrated {
            Some(true) => MemoryArchitecture::Unified,
            Some(false) => MemoryArchitecture::Discrete,
            None => MemoryArchitecture::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_device::{HostMemory, ResourcePlan, ResourcePolicy, SystemProfile};

    #[test]
    fn discrete_hip_memory_reports_room_independently_of_host() {
        let m = HipMemory {
            total_bytes: Some(16 << 30),
            free_bytes: Some(12 << 30),
            pool_cache_bytes: 0,
            integrated: Some(false),
        };
        assert_eq!(m.kind(), Device::Hip);
        assert_eq!(m.memory_bytes(), MemoryReport::Known(16 << 30));
        assert_eq!(m.resident_bytes(), MemoryReport::Known(4 << 30));
        assert_eq!(m.pool_cache_bytes(), MemoryReport::Known(0));
        assert_eq!(m.architecture(), MemoryArchitecture::Discrete);

        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(2 << 30);
        let mut profile = SystemProfile::from_memory(host);
        profile.architecture = MemoryArchitecture::Discrete;
        let mut policy = ResourcePolicy::new(8 << 30);
        policy.devices = vec![Device::Hip, Device::Cpu];
        let plan = ResourcePlan::derive(&policy, &profile, &[m]);
        assert!(!plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Hip), Some(8 << 30));
    }

    #[test]
    fn integrated_hip_apu_shares_host_budget() {
        let m = HipMemory {
            total_bytes: Some(16 << 30),
            free_bytes: Some(14 << 30),
            pool_cache_bytes: 0,
            integrated: Some(true),
        };
        assert_eq!(m.architecture(), MemoryArchitecture::Unified);

        let mut host = HostMemory::all_unknown();
        host.cgroup_limit_bytes = MemoryReport::Known(1 << 30);
        let mut profile = SystemProfile::from_memory(host);
        profile.architecture = MemoryArchitecture::Unified;
        let mut policy = ResourcePolicy::new(8 << 30);
        policy.devices = vec![Device::Hip, Device::Cpu];
        let plan = ResourcePlan::derive(&policy, &profile, &[m]);
        assert!(plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Hip), Some(1 << 30));
    }
}
