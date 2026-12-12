//! Backend-agnostic external device provider registration.
//!
//! Allows an out-of-tree backend crate to register a `Send + Sync`
//! [`ojas_core::Backend`] factory for a reserved device code (such as
//! [`crate::load::DEVICE_CUDA`]) at process startup, without this crate
//! depending on, fetching, or linking any external backend.
//!
//! When no provider is registered for a reserved device code, session creation
//! continues to refuse it with its built-in refusal error.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use ojas_core::{Backend, Budget};
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryProbe, MemoryReport};

use crate::load::{DEVICE_CUDA, DEVICE_HIP, DEVICE_TPU, DEVICE_TRAINIUM};
use crate::registry::{register_backend_factory, unregister_backend_factory, BackendFactory};

/// Memory readings reported by an [`ExternalDeviceProvider`] for budget
/// planning (`ResourcePlan::derive`).
#[derive(Clone, Copy, Debug)]
pub struct ExternalMemory {
    pub kind: Device,
    pub memory_bytes: MemoryReport,
    pub resident_bytes: MemoryReport,
    pub pool_cache_bytes: MemoryReport,
    pub architecture: MemoryArchitecture,
}

impl MemoryProbe for ExternalMemory {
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

/// Factory for an externally supplied [`Backend`] plugged into `ojas-capi` at
/// startup.
pub trait ExternalDeviceProvider: Send + Sync {
    /// Open a backend instance charging `budget`.
    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError>;

    /// Optional memory probe for session budget planning. Returning `None`
    /// keeps the caller's budget (already validated against the process
    /// ceiling).
    fn memory_probe(&self, _backend: &(dyn Backend + Send + Sync)) -> Option<ExternalMemory> {
        None
    }

    /// Rebind an opened backend to a smaller planned `budget`. Backends that
    /// support sharing device state across budgets override this; the default
    /// keeps `backend` as-is.
    fn rebudget(
        &self,
        backend: Arc<dyn Backend + Send + Sync>,
        _budget: Budget,
    ) -> Arc<dyn Backend + Send + Sync> {
        backend
    }
}

struct ExternalProviderAdapter {
    device: Device,
    provider: Arc<dyn ExternalDeviceProvider>,
}

impl BackendFactory for ExternalProviderAdapter {
    fn device(&self) -> Device {
        self.device
    }

    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        self.provider.open(budget)
    }

    fn memory_probe(
        &self,
        backend: &(dyn Backend + Send + Sync),
    ) -> Result<Option<Box<dyn MemoryProbe + Send + Sync>>, String> {
        Ok(self
            .provider
            .memory_probe(backend)
            .map(|m| Box::new(m) as Box<dyn MemoryProbe + Send + Sync>))
    }

    fn rebudget(
        &self,
        backend: Arc<dyn Backend + Send + Sync>,
        budget: Budget,
    ) -> Arc<dyn Backend + Send + Sync> {
        self.provider.rebudget(backend, budget)
    }
}

static PROVIDERS: LazyLock<RwLock<HashMap<u32, Arc<dyn ExternalDeviceProvider>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Map a reserved external device code to its [`Device`] kind.
pub(crate) fn external_device_for_code(device_code: u32) -> Option<Device> {
    match device_code {
        DEVICE_CUDA => Some(Device::Cuda),
        DEVICE_HIP => Some(Device::Hip),
        DEVICE_TPU => Some(Device::Tpu),
        DEVICE_TRAINIUM => Some(Device::Trainium),
        _ => None,
    }
}

/// Register an [`ExternalDeviceProvider`] for a reserved external device code
/// ([`DEVICE_CUDA`], [`DEVICE_HIP`], [`DEVICE_TPU`], or [`DEVICE_TRAINIUM`]).
///
/// Refuses built-in device codes and refuses overwriting an already registered
/// provider (call [`unregister_external_device_provider`] first to replace it).
pub fn register_external_device_provider(
    device_code: u32,
    provider: Arc<dyn ExternalDeviceProvider>,
) -> Result<(), String> {
    let Some(device) = external_device_for_code(device_code) else {
        return Err(format!(
            "external device provider: device {device_code} is not a reserved external device code"
        ));
    };
    let mut map = PROVIDERS.write().unwrap_or_else(|e| e.into_inner());
    if map.contains_key(&device_code) {
        return Err(format!(
            "external device provider: device {device_code} already has a registered provider"
        ));
    }
    let adapter = Arc::new(ExternalProviderAdapter {
        device,
        provider: Arc::clone(&provider),
    });
    register_backend_factory(adapter)?;
    map.insert(device_code, provider);
    Ok(())
}

/// Remove and return any registered [`ExternalDeviceProvider`] for
/// `device_code`.
pub fn unregister_external_device_provider(
    device_code: u32,
) -> Option<Arc<dyn ExternalDeviceProvider>> {
    let mut map = PROVIDERS.write().unwrap_or_else(|e| e.into_inner());
    let removed = map.remove(&device_code);
    if let Some(device) = external_device_for_code(device_code) {
        let _ = unregister_backend_factory(device);
    }
    removed
}

/// Whether a provider is currently registered for `device_code`.
#[cfg(test)]
pub(crate) fn has_external_provider(device_code: u32) -> bool {
    let map = PROVIDERS.read().unwrap_or_else(|e| e.into_inner());
    map.contains_key(&device_code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::{
        DEVICE_CPU, DEVICE_CPU_AUTO, DEVICE_CPU_PARALLEL, DEVICE_CUDA, DEVICE_METAL, DEVICE_WGPU,
    };

    struct DummyProvider;

    impl ExternalDeviceProvider for DummyProvider {
        fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
            Ok(Arc::new(ojas_cpu::CpuBackend::new(budget)))
        }
    }

    #[test]
    fn builtin_device_codes_cannot_be_registered_as_external() {
        for code in [
            DEVICE_CPU,
            DEVICE_CPU_PARALLEL,
            DEVICE_METAL,
            DEVICE_WGPU,
            DEVICE_CPU_AUTO,
            99,
        ] {
            let err = register_external_device_provider(code, Arc::new(DummyProvider)).unwrap_err();
            assert!(err.contains("not a reserved external device code"), "{err}");
        }
    }

    #[test]
    fn register_and_unregister_external_provider_lifecycle() {
        // Clean up in case a previous test left anything behind.
        let _ = unregister_external_device_provider(DEVICE_CUDA);
        assert!(!has_external_provider(DEVICE_CUDA));

        register_external_device_provider(DEVICE_CUDA, Arc::new(DummyProvider)).unwrap();
        assert!(has_external_provider(DEVICE_CUDA));

        // Double registration is refused.
        let err =
            register_external_device_provider(DEVICE_CUDA, Arc::new(DummyProvider)).unwrap_err();
        assert!(err.contains("already has a registered provider"), "{err}");

        assert!(unregister_external_device_provider(DEVICE_CUDA).is_some());
        assert!(!has_external_provider(DEVICE_CUDA));
    }
}
