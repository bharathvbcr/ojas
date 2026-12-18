//! What a wgpu device reports about its memory, as an
//! [`ojas_device::MemoryProbe`] for [`ojas_device::ResourcePlan`].
//!
//! wgpu 30.0.1's portable API does not expose device memory size directly, so
//! [`crate::WgpuContext::open`] probes the underlying HAL adapter when
//! available: Vulkan `VK_EXT_memory_budget` (falling back to `DEVICE_LOCAL`
//! memory heap sizes) and DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` /
//! `GetDesc1` on Windows. Platforms without a supported budget probe (such as
//! wgpu's Metal or GL HALs) leave [`WgpuMemory::capacity_bytes`] as `None`, and
//! [`WgpuMemory::memory_bytes`] falls back safely to [`MemoryReport::Unknown`].
//! Residency comes from `Device::generate_allocator_report` (kept by the Vulkan
//! and DX12 HALs, `None` on Metal and GL).

use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// Process-wide wgpu device memory and drop telemetry for `gusset.Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuProcessMemory {
    /// Total live reserved/resident device memory bytes across all open
    /// `WgpuContext` instances (both discrete and unified).
    pub device_live_bytes: u64,
    /// Portion of `device_live_bytes` on unified-memory adapters
    /// (`IntegratedGpu` or `Cpu`), excluding host staging buffers already
    /// tracked by Rust's global allocator.
    pub unified_device_bytes: u64,
    /// Currently parked `ojas-wgpu-queue-drop` threads holding GPU devices.
    pub parked_drops: usize,
}

/// One reading of a context's device, from [`crate::WgpuContext::memory`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgpuMemory {
    /// `AdapterInfo::device_type` of the opened adapter.
    pub device_type: wgpu::DeviceType,
    /// Probed device memory capacity/budget in bytes (Vulkan
    /// `VK_EXT_memory_budget` / `DEVICE_LOCAL` heaps or DXGI video memory
    /// budget). `None` when the HAL does not report a budget.
    pub capacity_bytes: Option<u64>,
    /// `AllocatorReport::total_reserved_bytes`: the memory blocks wgpu's
    /// allocator holds on the device, live allocations and their free
    /// space. `None` when the HAL keeps no report.
    pub reserved_bytes: Option<u64>,
    /// The most idle memory the context keeps outside the budget: freed
    /// buffers ([`crate::POOL_CAP_BYTES`]) and `MAP_READ` staging buffers
    /// ([`crate::STAGING_CACHE_BYTES`]). A read in flight holds one more
    /// staging buffer, at most [`crate::READ_STAGING_BYTES`].
    pub pool_cache_cap: u64,
}

impl MemoryProbe for WgpuMemory {
    /// The portable path's device kind (see the crate docs).
    fn kind(&self) -> Device {
        Device::Vulkan
    }

    fn memory_bytes(&self) -> MemoryReport {
        match self.capacity_bytes {
            Some(n) if n > 0 => MemoryReport::Known(n),
            _ => MemoryReport::Unknown,
        }
    }

    fn resident_bytes(&self) -> MemoryReport {
        self.reserved_bytes
            .map_or(MemoryReport::Unknown, MemoryReport::Known)
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.pool_cache_cap)
    }

    /// An integrated GPU and a CPU adapter draw on host RAM; a discrete
    /// GPU has its own. A virtual or unclassified adapter is unknown, and
    /// the host profile decides.
    fn architecture(&self) -> MemoryArchitecture {
        match self.device_type {
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu => MemoryArchitecture::Unified,
            wgpu::DeviceType::DiscreteGpu => MemoryArchitecture::Discrete,
            wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => MemoryArchitecture::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_device::{HostMemory, ResourcePlan, ResourcePolicy, SystemProfile};

    /// When capacity is unknown, the plan's room stays unknown; the adapter
    /// type decides whether the device shares the host budget, and the session
    /// budget is then the host-cut or the caller's number, never a default.
    #[test]
    fn the_plan_records_an_unknown_room_and_takes_the_adapter_type() {
        for (device_type, shares) in [
            (wgpu::DeviceType::IntegratedGpu, Some(true)),
            (wgpu::DeviceType::Cpu, Some(true)),
            (wgpu::DeviceType::DiscreteGpu, Some(false)),
            (wgpu::DeviceType::VirtualGpu, None),
            (wgpu::DeviceType::Other, None),
        ] {
            for reserved_bytes in [None, Some(0), Some(7 << 20)] {
                let m = WgpuMemory {
                    device_type,
                    capacity_bytes: None,
                    reserved_bytes,
                    pool_cache_cap: crate::POOL_CAP_BYTES,
                };
                assert_eq!(m.memory_bytes(), MemoryReport::Unknown);
                assert_eq!(
                    m.resident_bytes(),
                    reserved_bytes.map_or(MemoryReport::Unknown, MemoryReport::Known)
                );
                let mut host = HostMemory::all_unknown();
                host.available_bytes = MemoryReport::Known(2 << 30);
                let mut profile = SystemProfile::from_memory(host);
                profile.architecture = MemoryArchitecture::Discrete;
                let mut policy = ResourcePolicy::new(8 << 30);
                policy.devices = vec![Device::Vulkan, Device::Cpu];
                let plan = ResourcePlan::derive(&policy, &profile, &[m]);
                assert_eq!(plan.device_memory[0], MemoryReport::Unknown);
                assert_eq!(plan.device_room[0], MemoryReport::Unknown);
                assert_eq!(
                    plan.device_pool_cache[0],
                    MemoryReport::Known(crate::POOL_CAP_BYTES)
                );
                let shares = shares.unwrap_or(false);
                assert_eq!(plan.device_shares_host[0], shares, "{device_type:?}");
                assert_eq!(plan.shared_budget, shares);
                let want = if shares { 2 << 30 } else { 8 << 30 };
                assert_eq!(plan.device_budget(Device::Vulkan), Some(want));
            }
        }
        // An unclassified adapter on a host the profile calls unified (Apple
        // silicon, or a Linux host with no GPU of its own) stays on the
        // shared budget: host and cgroup limits bound it, not the caller's
        // number alone.
        let mut host = HostMemory::all_unknown();
        host.cgroup_limit_bytes = MemoryReport::Known(1 << 30);
        let mut profile = SystemProfile::from_memory(host);
        profile.architecture = MemoryArchitecture::Unified;
        let mut policy = ResourcePolicy::new(8 << 30);
        policy.devices = vec![Device::Vulkan, Device::Cpu];
        let other = WgpuMemory {
            device_type: wgpu::DeviceType::Other,
            capacity_bytes: None,
            reserved_bytes: None,
            pool_cache_cap: crate::POOL_CAP_BYTES,
        };
        let plan = ResourcePlan::derive(&policy, &profile, &[other]);
        assert!(plan.shared_budget);
        assert_eq!(plan.device_budget(Device::Vulkan), Some(1 << 30));
    }

    #[test]
    fn known_capacity_enforces_vram_headroom_in_resource_plan() {
        let mut host = HostMemory::all_unknown();
        host.available_bytes = MemoryReport::Known(64 << 30);
        let mut profile = SystemProfile::from_memory(host);
        profile.architecture = MemoryArchitecture::Discrete;
        let mut policy = ResourcePolicy::new(16 << 30);
        policy.devices = vec![Device::Vulkan, Device::Cpu];

        let m = WgpuMemory {
            device_type: wgpu::DeviceType::DiscreteGpu,
            capacity_bytes: Some(8 << 30),
            reserved_bytes: Some(1 << 30),
            pool_cache_cap: 512 << 20,
        };
        assert_eq!(m.memory_bytes(), MemoryReport::Known(8 << 30));
        let plan = ResourcePlan::derive(&policy, &profile, &[m]);
        assert_eq!(plan.device_memory[0], MemoryReport::Known(8 << 30));
        let room = match plan.device_room[0] {
            MemoryReport::Known(r) => r,
            MemoryReport::Unknown => panic!("known capacity must produce known device room"),
        };
        assert!(
            room <= (8 << 30) - (1 << 30) - (512 << 20),
            "device room {room} must respect reserved and pool cache bytes"
        );
        let budget = plan.device_budget(Device::Vulkan).unwrap();
        assert!(
            budget <= room,
            "session budget {budget} must be capped to VRAM headroom {room}"
        );

        // Zero capacity falls back safely to Unknown.
        let zero = WgpuMemory {
            capacity_bytes: Some(0),
            ..m
        };
        assert_eq!(zero.memory_bytes(), MemoryReport::Unknown);
    }
}
