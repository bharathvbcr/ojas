//! Safe registration hook for optional external backends (such as the private
//! `ojas-cuda` extension) without coupling public `ojas` to their crates or
//! linker archives.
//!
//! `ojas-capi` keeps `#![forbid(unsafe_code)]`: registration uses safe Rust
//! trait objects stored in a process-wide [`OnceLock`], never raw function
//! pointers.

use std::sync::{Arc, OnceLock};

use ojas_core::{Backend, Budget};
use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// Snapshot of an external device's memory probe for
/// [`ojas_device::ResourcePlan::derive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalMemoryProbe {
    pub kind: Device,
    pub memory_bytes: MemoryReport,
    pub resident_bytes: MemoryReport,
    pub pool_cache_bytes: MemoryReport,
    pub architecture: MemoryArchitecture,
}

impl MemoryProbe for ExternalMemoryProbe {
    fn kind(&self) -> Device {
        self.kind
    }

    fn memory_bytes(&self) -> MemoryReport {
        self.memory_bytes
    }

    fn resident_bytes(&self) -> MemoryReport {
        self.resident_bytes
    }

    fn pool_cache_bytes(&self) -> MemoryReport {
        self.pool_cache_bytes
    }

    fn architecture(&self) -> MemoryArchitecture {
        self.architecture
    }
}

/// An opened external backend session handle before it is wrapped in
/// [`crate::gate::Gated`].
pub trait ExternalBackend: Send + Sync + 'static {
    /// The [`ojas_core::Backend`] implementation for this session.
    fn backend(&self) -> Arc<dyn Backend + Send + Sync>;

    /// Return a handle on the same device charging `budget` instead.
    fn rebudget(&self, budget: Budget) -> Box<dyn ExternalBackend>;

    /// Query the device's memory probe for session budget planning.
    fn memory_probe(&self) -> Result<ExternalMemoryProbe, String>;
}

/// Factory registered by an external backend archive at engine startup to
/// open, rebudget (via [`ExternalBackend::rebudget`]), and probe an optional
/// device backend.
pub trait ExternalBackendProvider: Send + Sync + 'static {
    /// Open a new backend instance charging `budget`.
    fn open(&self, budget: Budget) -> Result<Box<dyn ExternalBackend>, String>;

    /// Query the device's memory probe without keeping a session open.
    ///
    /// The default implementation opens a backend with `budget`, reads its
    /// probe, and drops the backend.
    fn probe(&self, budget: Budget) -> Result<ExternalMemoryProbe, String> {
        let opened = self.open(budget)?;
        opened.memory_probe()
    }
}

static CUDA_PROVIDER: OnceLock<Arc<dyn ExternalBackendProvider>> = OnceLock::new();

/// Register the process-wide CUDA backend provider.
///
/// Succeeds at most once per process. A second registration returns the
/// rejected provider in `Err` and leaves the first registration intact.
pub fn register_cuda_provider(
    provider: Arc<dyn ExternalBackendProvider>,
) -> Result<(), Arc<dyn ExternalBackendProvider>> {
    CUDA_PROVIDER.set(provider)
}

/// Whether a CUDA backend provider has been registered in this process.
pub fn has_cuda_provider() -> bool {
    CUDA_PROVIDER.get().is_some()
}

pub(crate) fn cuda_provider() -> Option<Arc<dyn ExternalBackendProvider>> {
    CUDA_PROVIDER.get().map(Arc::clone)
}
