//! Backend-agnostic external device registration for out-of-tree backends.
//!
//! External crates (for example an optional private CUDA engine) can register
//! an [`ExternalDeviceProvider`] for a wire device code such as
//! [`crate::DEVICE_CUDA`] before the first session opens. Public `ojas` never
//! links any external backend: when no provider is registered for
//! `DEVICE_CUDA`, placement decoding returns [`crate::load::CUDA_REFUSED`]
//! immediately without opening files or devices.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

use ojas_core::{Backend, Budget, OjasError};
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryProbe, MemoryReport};

use crate::load::{DEVICE_CPU, DEVICE_CPU_AUTO, DEVICE_CPU_PARALLEL, DEVICE_METAL, DEVICE_WGPU};

/// An opened external backend, before `ojas-capi` wraps it in a cancellable
/// session engine.
pub trait ExternalBackend: Send + Sync + 'static {
    /// The object-safe [`Backend`] handle used by the session's model.
    fn backend(&self) -> Arc<dyn Backend + Send + Sync>;

    /// A snapshot of the device's memory for [`ojas_device::ResourcePlan::derive`],
    /// or `None` when the backend has no device probe.
    fn memory(&self) -> Result<Option<Box<dyn MemoryProbe>>, OjasError>;

    /// Return a handle on the same device charging `budget` instead.
    fn with_budget(&self, budget: Budget) -> Box<dyn ExternalBackend>;
}

/// Factory for an out-of-tree device backend registered for a wire device code.
pub trait ExternalDeviceProvider: Send + Sync + 'static {
    /// Short device label used in error prefixes and open-thread names (for
    /// example `"cuda"`).
    fn label(&self) -> &'static str;

    /// Open a new backend instance charging `budget`.
    fn open(&self, budget: Budget) -> Result<Box<dyn ExternalBackend>, DeviceError>;
}

/// A `Copy` snapshot of an external [`MemoryProbe`], so [`crate::model::DeviceProbe`]
/// stays `Clone + Copy + Debug`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalMemoryProbe {
    pub kind: Device,
    pub memory_bytes: MemoryReport,
    pub resident_bytes: MemoryReport,
    pub pool_cache_bytes: MemoryReport,
    pub architecture: MemoryArchitecture,
}

impl ExternalMemoryProbe {
    pub fn from_probe(probe: &dyn MemoryProbe) -> Self {
        Self {
            kind: probe.kind(),
            memory_bytes: probe.memory_bytes(),
            resident_bytes: probe.resident_bytes(),
            pool_cache_bytes: probe.pool_cache_bytes(),
            architecture: probe.architecture(),
        }
    }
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

static REGISTRY: LazyLock<RwLock<HashMap<u32, Arc<dyn ExternalDeviceProvider>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn is_builtin_device(device: u32) -> bool {
    matches!(
        device,
        DEVICE_CPU | DEVICE_CPU_PARALLEL | DEVICE_METAL | DEVICE_WGPU | DEVICE_CPU_AUTO
    )
}

/// Register an [`ExternalDeviceProvider`] for wire device code `device` (for
/// example [`crate::DEVICE_CUDA`]).
///
/// Refuses built-in device codes (`0..=4`) and duplicate registrations for the
/// same code. Call before the first session opens (typically inside
/// `ojas_engine_init`).
pub fn register_external_device(
    device: u32,
    provider: Arc<dyn ExternalDeviceProvider>,
) -> Result<(), String> {
    if is_builtin_device(device) {
        return Err(format!(
            "external device: cannot override built-in device {device}"
        ));
    }
    let mut reg = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    if reg.contains_key(&device) {
        return Err(format!(
            "external device: device {device} is already registered"
        ));
    }
    reg.insert(device, provider);
    Ok(())
}

/// Whether an external provider is registered for wire device code `device`.
pub fn is_external_device_registered(device: u32) -> bool {
    REGISTRY
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&device)
}

/// Look up the registered provider for wire device code `device`.
pub(crate) fn get_external_device(device: u32) -> Option<Arc<dyn ExternalDeviceProvider>> {
    REGISTRY
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&device)
        .cloned()
}

/// Remove a registered provider in tests so the process-global registry stays
/// clean across test cases.
#[cfg(test)]
pub(crate) fn unregister_external_device(device: u32) {
    REGISTRY
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&device);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    use ojas_cpu::CpuBackend;

    use crate::load::{self, DEVICE_CUDA};
    use crate::session::{self, DeviceKind};
    use crate::wire::{tag, Writer};

    struct ExternalGuard(u32);

    impl Drop for ExternalGuard {
        fn drop(&mut self) {
            unregister_external_device(self.0);
        }
    }

    #[derive(Clone, Copy)]
    struct FixedProbe {
        total: u64,
        resident: u64,
        pool: u64,
    }

    impl MemoryProbe for FixedProbe {
        fn kind(&self) -> Device {
            Device::Cuda
        }

        fn memory_bytes(&self) -> MemoryReport {
            MemoryReport::Known(self.total)
        }

        fn resident_bytes(&self) -> MemoryReport {
            MemoryReport::Known(self.resident)
        }

        fn pool_cache_bytes(&self) -> MemoryReport {
            MemoryReport::Known(self.pool)
        }

        fn architecture(&self) -> MemoryArchitecture {
            MemoryArchitecture::Discrete
        }
    }

    struct MockExternalBackend {
        cpu: Arc<CpuBackend>,
        probe: Option<FixedProbe>,
        rebudget_calls: Arc<AtomicUsize>,
        last_budget: Arc<AtomicU64>,
    }

    impl ExternalBackend for MockExternalBackend {
        fn backend(&self) -> Arc<dyn Backend + Send + Sync> {
            Arc::clone(&self.cpu) as Arc<dyn Backend + Send + Sync>
        }

        fn memory(&self) -> Result<Option<Box<dyn MemoryProbe>>, OjasError> {
            Ok(self.probe.map(|p| Box::new(p) as Box<dyn MemoryProbe>))
        }

        fn with_budget(&self, budget: Budget) -> Box<dyn ExternalBackend> {
            self.rebudget_calls.fetch_add(1, Ordering::Relaxed);
            self.last_budget
                .store(budget.cap_bytes(), Ordering::Relaxed);
            Box::new(Self {
                cpu: Arc::new(CpuBackend::new(budget)),
                probe: self.probe,
                rebudget_calls: Arc::clone(&self.rebudget_calls),
                last_budget: Arc::clone(&self.last_budget),
            })
        }
    }

    struct MockProvider {
        probe: Option<FixedProbe>,
        open_delay: Duration,
        rebudget_calls: Arc<AtomicUsize>,
        last_budget: Arc<AtomicU64>,
    }

    impl ExternalDeviceProvider for MockProvider {
        fn label(&self) -> &'static str {
            "cuda"
        }

        fn open(&self, budget: Budget) -> Result<Box<dyn ExternalBackend>, DeviceError> {
            if !self.open_delay.is_zero() {
                std::thread::sleep(self.open_delay);
            }
            self.last_budget
                .store(budget.cap_bytes(), Ordering::Relaxed);
            Ok(Box::new(MockExternalBackend {
                cpu: Arc::new(CpuBackend::new(budget)),
                probe: self.probe,
                rebudget_calls: Arc::clone(&self.rebudget_calls),
                last_budget: Arc::clone(&self.last_budget),
            }))
        }
    }

    #[test]
    fn register_refuses_builtin_devices_and_duplicates() {
        let provider = Arc::new(MockProvider {
            probe: None,
            open_delay: Duration::ZERO,
            rebudget_calls: Arc::new(AtomicUsize::new(0)),
            last_budget: Arc::new(AtomicU64::new(0)),
        });
        for builtin in [
            DEVICE_CPU,
            DEVICE_CPU_PARALLEL,
            DEVICE_METAL,
            DEVICE_WGPU,
            DEVICE_CPU_AUTO,
        ] {
            let err = register_external_device(builtin, Arc::clone(&provider) as _).unwrap_err();
            assert!(err.contains("built-in"), "{builtin}: {err}");
        }

        const TEST_DEV: u32 = 9001;
        let _guard = ExternalGuard(TEST_DEV);
        assert!(!is_external_device_registered(TEST_DEV));
        register_external_device(TEST_DEV, Arc::clone(&provider) as _).unwrap();
        assert!(is_external_device_registered(TEST_DEV));
        let err = register_external_device(TEST_DEV, provider).unwrap_err();
        assert!(err.contains("already registered"), "{err}");
    }

    #[test]
    fn registered_external_cuda_caps_budget_via_memory_probe_and_runs_lifecycle() {
        let (_g, dir) = crate::tests::fresh();
        crate::tests::write_bin(&dir, "tokens.bin");
        assert!(!is_external_device_registered(DEVICE_CUDA));

        let rebudget_calls = Arc::new(AtomicUsize::new(0));
        let last_budget = Arc::new(AtomicU64::new(0));
        // Report 16 MiB total, 4 MiB resident, 2 MiB pool -> 10 MiB room.
        let probe = FixedProbe {
            total: 16 << 20,
            resident: 4 << 20,
            pool: 2 << 20,
        };
        let expected_room = (16 << 20) - (4 << 20) - (2 << 20);
        let provider = Arc::new(MockProvider {
            probe: Some(probe),
            open_delay: Duration::ZERO,
            rebudget_calls: Arc::clone(&rebudget_calls),
            last_budget: Arc::clone(&last_budget),
        });
        let _guard = ExternalGuard(DEVICE_CUDA);
        register_external_device(DEVICE_CUDA, provider).unwrap();

        // Caller asks for 32 MiB, which exceeds the 10 MiB device room.
        let caller_budget = 32 << 20;
        let payload = Writer::default()
            .str(tag::PATH, "model.safetensors")
            .u32(tag::DEVICE, DEVICE_CUDA)
            .u64(tag::BUDGET, caller_budget)
            .finish();
        let sess = load::load_request(&payload, Box::new(|| Ok(()))).unwrap();
        assert_eq!(sess.device, DeviceKind::External(DEVICE_CUDA));
        assert_eq!(sess.budget_bytes, expected_room);
        assert_eq!(rebudget_calls.load(Ordering::Relaxed), 1);
        assert_eq!(last_budget.load(Ordering::Relaxed), expected_room);

        // Open trainer, run a step, save, and resume on the registered external CUDA device.
        let mut train_open = sess.id.to_le_bytes().to_vec();
        train_open.extend_from_slice(
            &crate::tests::train_fields(Writer::default(), "tokens.bin").finish(),
        );
        crate::tests::call(crate::OP_TRAIN_OPEN, &train_open).unwrap();

        let mut step = sess.id.to_le_bytes().to_vec();
        step.extend_from_slice(&0u32.to_le_bytes());
        let step_out = crate::tests::call(crate::OP_TRAIN_STEP, &step).unwrap();
        assert_eq!(step_out.len(), 40);

        let mut save = sess.id.to_le_bytes().to_vec();
        save.extend_from_slice(b"ext-ckpt");
        crate::tests::call(crate::OP_SAVE, &save).unwrap();

        let resume_payload = crate::tests::train_fields(Writer::default(), "tokens.bin")
            .str(tag::PATH, "ext-ckpt")
            .u32(tag::DEVICE, DEVICE_CUDA)
            .u64(tag::BUDGET, caller_budget)
            .finish();
        let resume_out = crate::tests::call(crate::OP_RESUME, &resume_payload).unwrap();
        let (resumed_id, resumed_budget) = crate::tests::session_reply(&resume_out);
        assert_eq!(resumed_budget, expected_room);

        session::try_free(sess.id).unwrap();
        session::try_free(resumed_id).unwrap();
    }

    #[test]
    fn cancelling_during_external_open_returns_without_waiting() {
        let (_g, _dir) = crate::tests::fresh();
        const SLOW_DEV: u32 = 9002;
        let _guard = ExternalGuard(SLOW_DEV);
        let provider = Arc::new(MockProvider {
            probe: None,
            open_delay: Duration::from_secs(5),
            rebudget_calls: Arc::new(AtomicUsize::new(0)),
            last_budget: Arc::new(AtomicU64::new(0)),
        });
        register_external_device(SLOW_DEV, provider).unwrap();

        let payload = Writer::default()
            .str(tag::PATH, "model.safetensors")
            .u32(tag::DEVICE, SLOW_DEV)
            .finish();
        let mut polls = 0u32;
        let start = std::time::Instant::now();
        let err = load::load_request(
            &payload,
            Box::new(move || {
                polls += 1;
                if polls >= 3 {
                    Err("cancelled: Explicit".to_string())
                } else {
                    Ok(())
                }
            }),
        )
        .unwrap_err();
        assert_eq!(err, "cancelled: Explicit");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancel waited for slow open: {:?}",
            start.elapsed()
        );
        assert_eq!(session::session_count(), 0);
    }
}
