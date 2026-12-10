//! Safe plugin provider registry for external backends (CUDA).
//!
//! `ojas-capi` forbids `unsafe_code` and never links `ojas-cuda`. Dynamic
//! library loading (`dlopen`) and C ABI marshaling live in
//! `ojas-gusset-engine`, which registers a [`CudaProvider`] here once it has
//! validated the plugin path and ABI version.

use std::sync::{Arc, RwLock};

use ojas_core::{
    forward_backend_keep, forward_backend_methods, Backend, BackendCore, BackendFloat, BackendInt,
    BackendModule, Budget, OjasError,
};
use ojas_device::{Device, MemoryArchitecture, MemoryProbe, MemoryReport};

/// Memory probe reported by a dynamically loaded CUDA backend plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PluginMemory {
    pub memory_bytes: MemoryReport,
    pub resident_bytes: MemoryReport,
    pub pool_cache_bytes: MemoryReport,
    pub architecture: MemoryArchitecture,
}

impl MemoryProbe for PluginMemory {
    fn kind(&self) -> Device {
        Device::Cuda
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

/// Object-safe backend implemented by a dynamically loaded plugin bridge.
pub trait ExternalBackend: Backend + Send + Sync + 'static {
    /// Return a handle on the same device charging `budget` instead.
    fn rebudget(&self, budget: Budget) -> Result<Arc<dyn ExternalBackend>, String>;

    /// Probe the device's memory state for `ResourcePlan`.
    fn memory_probe(&self) -> Result<PluginMemory, String>;
}

/// Cloneable, `Send + Sync` backend handle wrapping a plugin's
/// [`ExternalBackend`].
#[derive(Clone)]
pub struct PluginBackend {
    inner: Arc<dyn ExternalBackend>,
}

impl PluginBackend {
    pub fn new(inner: Arc<dyn ExternalBackend>) -> Self {
        Self { inner }
    }

    pub fn rebudget(&self, budget: Budget) -> Result<Self, String> {
        self.inner.rebudget(budget).map(Self::new)
    }

    pub fn memory_probe(&self) -> Result<PluginMemory, String> {
        self.inner.memory_probe()
    }

    fn admit(&self, _op: &'static str) -> Result<(), OjasError> {
        Ok(())
    }
}

impl BackendCore for PluginBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, core }
    );
}

impl BackendFloat for PluginBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, float }
    );
}

impl BackendInt for PluginBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, int }
    );
}

impl BackendModule for PluginBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, module }
    );
}

/// Factory registered by `ojas-gusset-engine` after loading and validating a
/// CUDA backend plugin.
pub trait CudaProvider: Send + Sync + 'static {
    /// Open a CUDA backend session charging `budget`.
    fn open(&self, budget: Budget) -> Result<PluginBackend, String>;
}

static CUDA_PROVIDER: RwLock<Option<Arc<dyn CudaProvider>>> = RwLock::new(None);

/// Install or replace the active CUDA backend plugin provider.
pub fn register_cuda_provider(provider: Arc<dyn CudaProvider>) {
    let mut slot = CUDA_PROVIDER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = Some(provider);
}

/// Remove the registered CUDA provider. Intended for tests that verify
/// absent-plugin refusal after loading a mock plugin.
pub fn clear_cuda_provider() {
    let mut slot = CUDA_PROVIDER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = None;
}

/// Whether a CUDA backend plugin provider is currently registered.
pub fn has_cuda_provider() -> bool {
    CUDA_PROVIDER
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some()
}

/// Clone the currently registered CUDA provider, if any.
pub fn cuda_provider() -> Option<Arc<dyn CudaProvider>> {
    CUDA_PROVIDER
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}
