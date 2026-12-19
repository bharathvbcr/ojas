//! Backend-agnostic external device provider registration.
//!
//! Allows an out-of-tree backend crate to register a `Send + Sync`
//! [`ojas_core::Backend`] factory for a reserved device code
//! ([`crate::DEVICE_CUDA`] or [`crate::DEVICE_METAL`]) at process
//! startup, without this crate depending on, fetching, or linking any external
//! backend. The Metal backend (`ojas-metal`) lives in the tessl repository,
//! which depends on ojas; a host that links it registers it here for
//! `DEVICE_METAL`.
//!
//! When no provider is registered for a reserved device code, session creation
//! continues to refuse it with its built-in refusal error.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use ojas_core::{Backend, Budget};
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryProbe, MemoryReport};

use crate::load::{DEVICE_CUDA, DEVICE_METAL};

/// Memory readings reported by an [`ExternalDeviceProvider`] for budget
/// planning (`ResourcePlan::derive`).
#[derive(Clone, Copy, Debug)]
pub struct ExternalMemory {
    /// Kind (`kind`).
    pub kind: Device,
    /// Memory bytes (`memory_bytes`).
    pub memory_bytes: MemoryReport,
    /// Resident bytes (`resident_bytes`).
    pub resident_bytes: MemoryReport,
    /// Pool cache bytes (`pool_cache_bytes`).
    pub pool_cache_bytes: MemoryReport,
    /// Architecture (`architecture`).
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

static PROVIDERS: LazyLock<RwLock<HashMap<u32, Arc<dyn ExternalDeviceProvider>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Device codes that may be satisfied by an external provider.
fn is_external_device_code(device_code: u32) -> bool {
    device_code == DEVICE_CUDA || device_code == DEVICE_METAL
}

/// Register an [`ExternalDeviceProvider`] for a reserved external device code
/// ([`crate::DEVICE_CUDA`] or [`crate::DEVICE_METAL`]).
///
/// Refuses built-in device codes and refuses overwriting an already registered
/// provider (call [`unregister_external_device_provider`] first to replace it).
pub fn register_external_device_provider(
    device_code: u32,
    provider: Arc<dyn ExternalDeviceProvider>,
) -> Result<(), String> {
    if !is_external_device_code(device_code) {
        return Err(format!(
            "external device provider: device {device_code} is not a reserved external device code"
        ));
    }
    let mut map = PROVIDERS.write().unwrap_or_else(|e| e.into_inner());
    if map.contains_key(&device_code) {
        return Err(format!(
            "external device provider: device {device_code} already has a registered provider"
        ));
    }
    map.insert(device_code, provider);
    Ok(())
}

/// Remove and return any registered [`ExternalDeviceProvider`] for
/// `device_code`.
pub fn unregister_external_device_provider(
    device_code: u32,
) -> Option<Arc<dyn ExternalDeviceProvider>> {
    let mut map = PROVIDERS.write().unwrap_or_else(|e| e.into_inner());
    map.remove(&device_code)
}

/// Look up the registered provider for `device_code`, if any.
pub(crate) fn external_provider(device_code: u32) -> Option<Arc<dyn ExternalDeviceProvider>> {
    let map = PROVIDERS.read().unwrap_or_else(|e| e.into_inner());
    map.get(&device_code).cloned()
}

/// Whether a provider is currently registered for `device_code`.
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

    /// `DEVICE_METAL` is a reserved external code: ojas-capi links no Metal
    /// backend, and tessl's `ojas-metal` plugs in here. Held under the session
    /// tests' lock, which also guards the Metal session tests that register
    /// and expect this slot.
    #[test]
    fn metal_is_a_reserved_external_device_code_with_the_same_lifecycle() {
        let _g = crate::tests::guard();
        assert!(!has_external_provider(DEVICE_METAL));
        assert!(external_provider(DEVICE_METAL).is_none());

        register_external_device_provider(DEVICE_METAL, Arc::new(DummyProvider)).unwrap();
        assert!(has_external_provider(DEVICE_METAL));

        let err =
            register_external_device_provider(DEVICE_METAL, Arc::new(DummyProvider)).unwrap_err();
        assert!(err.contains("already has a registered provider"), "{err}");

        assert!(unregister_external_device_provider(DEVICE_METAL).is_some());
        assert!(!has_external_provider(DEVICE_METAL));
        assert!(unregister_external_device_provider(DEVICE_METAL).is_none());
    }
}
