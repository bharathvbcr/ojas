//! PJRT HBM memory probe implementing [`ojas_device::MemoryProbe`] for TPU and Trainium.

use std::sync::Arc;

use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryProbe, MemoryReport};

use crate::ffi::{PjrtClientHandle, PjrtTarget};

/// Queries device HBM capacity for a Google TPU or AWS Trainium PJRT device.
#[derive(Clone)]
pub struct PjrtMemory {
    client: Arc<PjrtClientHandle>,
    pool_cache_cap: u64,
}

impl std::fmt::Debug for PjrtMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtMemory")
            .field("device", &self.client.target().device())
            .field("pool_cache_cap", &self.pool_cache_cap)
            .finish()
    }
}

impl PjrtMemory {
    /// Open a memory probe for the given PJRT target and device ordinal.
    pub fn open(target: PjrtTarget, ordinal: usize) -> Result<Self, DeviceError> {
        let client = PjrtClientHandle::open_dynamic(target, ordinal)?;
        Ok(Self {
            client,
            pool_cache_cap: 0,
        })
    }

    pub(crate) fn from_client(client: Arc<PjrtClientHandle>) -> Self {
        Self {
            client,
            pool_cache_cap: 0,
        }
    }
}

impl MemoryProbe for PjrtMemory {
    fn kind(&self) -> Device {
        self.client.target().device()
    }

    fn memory_bytes(&self) -> MemoryReport {
        match self.client.memory_stats() {
            Ok((_, total)) => MemoryReport::Known(total),
            Err(_) => MemoryReport::Unknown,
        }
    }

    fn resident_bytes(&self) -> MemoryReport {
        match self.client.memory_stats() {
            Ok((free, total)) => MemoryReport::Known(total.saturating_sub(free)),
            Err(_) => MemoryReport::Unknown,
        }
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        MemoryReport::Known(self.pool_cache_cap)
    }

    fn architecture(&self) -> MemoryArchitecture {
        MemoryArchitecture::Discrete
    }
}
