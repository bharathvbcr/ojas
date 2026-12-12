//! Device opens on a short-lived thread, so a cancelled load does not wait
//! for the device. The Metal thread calls [`ojas_metal::MetalBackend::new`],
//! whose own device thread is the only owner of tessl's `GpuRuntime` (which is
//! not `Send`); this crate never opens a second one. The wgpu thread calls
//! [`ojas_wgpu::WgpuBackend::open`].

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use ojas_core::Budget;

/// Open a [`ojas_metal::MetalBackend`] charging `budget`.
///
/// `check` is polled while the device opens, so a cancelled job returns
/// without waiting for it. A backend that finishes opening after that is
/// dropped by the abandoned thread, because its reply receiver is gone, and
/// its device thread exits with it.
#[cfg(target_os = "macos")]
pub fn open_metal(
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<ojas_metal::MetalBackend, String> {
    open_on_thread(
        "metal",
        move || {
            ojas_metal::MetalBackend::new(budget).map_err(|err| crate::ojas_error("metal", &err))
        },
        check,
    )
}

/// Without macOS there is no Metal backend to open.
#[cfg(not(target_os = "macos"))]
pub fn open_metal(mut check: impl FnMut() -> Result<(), String>) -> Result<(), String> {
    check()?;
    Err("metal: Metal requires macOS".to_string())
}

/// Open a [`ojas_wgpu::WgpuBackend`] charging `budget`, polling `check` as
/// [`open_metal`] does. No adapter is the error `wgpu: ...`.
pub fn open_wgpu(
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<ojas_wgpu::WgpuBackend, String> {
    open_on_thread(
        "wgpu",
        move || {
            ojas_wgpu::WgpuBackend::open(budget).map_err(|err| crate::device_error("wgpu", &err))
        },
        check,
    )
}

/// Open a [`ojas_hip::HipBackend`] charging `budget`, polling `check` as
/// [`open_metal`] does. Fails closed when the `hip` feature is disabled or
/// no ROCm GPU is present.
pub fn open_hip(
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<ojas_hip::HipBackend, String> {
    open_on_thread(
        "hip",
        move || ojas_hip::HipBackend::open(budget).map_err(|err| crate::device_error("hip", &err)),
        check,
    )
}

/// Open a Google TPU [`ojas_pjrt::PjrtBackend`] charging `budget`, polling
/// `check` as [`open_metal`] does. Fails closed when `libtpu.so` or a TPU
/// device is absent.
pub fn open_tpu(
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<ojas_pjrt::PjrtBackend, String> {
    open_on_thread(
        "tpu",
        move || {
            ojas_pjrt::PjrtBackend::open_tpu(0, budget)
                .map_err(|err| crate::device_error("tpu", &err))
        },
        check,
    )
}

/// Open an AWS Trainium [`ojas_pjrt::PjrtBackend`] charging `budget`, polling
/// `check` as [`open_metal`] does. Fails closed when `libneuronpjrt.so` or a
/// Trainium device is absent.
pub fn open_trainium(
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<ojas_pjrt::PjrtBackend, String> {
    open_on_thread(
        "trainium",
        move || {
            ojas_pjrt::PjrtBackend::open_trainium(0, budget)
                .map_err(|err| crate::device_error("trainium", &err))
        },
        check,
    )
}

/// Open the backend of a registered external provider charging `budget`,
/// polling `check` as [`open_metal`] does, so a cancelled load returns
/// without waiting for the provider's device to initialize.
pub fn open_external(
    provider: std::sync::Arc<dyn crate::external::ExternalDeviceProvider>,
    budget: Budget,
    check: impl FnMut() -> Result<(), String>,
) -> Result<std::sync::Arc<dyn ojas_core::Backend + Send + Sync>, String> {
    open_on_thread(
        "external",
        move || {
            provider
                .open(budget)
                .map_err(|err| crate::device_error("load", &err))
        },
        check,
    )
}

fn open_on_thread<T: Send + 'static>(
    device: &'static str,
    open: impl FnOnce() -> Result<T, String> + Send + 'static,
    mut check: impl FnMut() -> Result<(), String>,
) -> Result<T, String> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("ojas-{device}-open"))
        .spawn(move || {
            let answer = catch_unwind(AssertUnwindSafe(open))
                .unwrap_or_else(|_| Err(format!("{device} open panicked")));
            let _ = tx.send(answer);
        })
        .map_err(|err| format!("{device} open thread: {err}"))?;
    wait_for(device, &rx, &mut check)
}

fn wait_for<T>(
    device: &str,
    rx: &Receiver<Result<T, String>>,
    check: &mut impl FnMut() -> Result<(), String>,
) -> Result<T, String> {
    loop {
        check()?;
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(answer) => return answer,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(format!("{device} open thread exited without an answer"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_returns_while_the_open_is_pending() {
        let (_tx, rx) = mpsc::channel::<Result<String, String>>();
        let mut calls = 0u32;
        let err = wait_for("metal", &rx, &mut || {
            calls += 1;
            if calls > 2 {
                Err("cancelled: Explicit".to_string())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(err, "cancelled: Explicit");
        assert_eq!(calls, 3);
    }

    #[test]
    fn an_open_thread_that_drops_its_reply_is_an_error() {
        let (tx, rx) = mpsc::channel::<Result<String, String>>();
        drop(tx);
        let err = wait_for("metal", &rx, &mut || Ok(())).unwrap_err();
        assert!(err.contains("without an answer"), "{err}");
    }

    #[test]
    fn a_panicking_open_is_an_error() {
        let err =
            open_on_thread::<()>("wgpu", || panic!("ojas test: open"), || Ok(())).unwrap_err();
        assert_eq!(err, "wgpu open panicked");
    }

    #[test]
    fn a_cancel_returns_while_an_external_provider_is_still_opening() {
        use std::sync::{Arc, Mutex};

        // Blocks in `open` until its sender is dropped.
        struct Blocking(Mutex<Receiver<()>>);
        impl crate::external::ExternalDeviceProvider for Blocking {
            fn open(
                &self,
                budget: Budget,
            ) -> Result<Arc<dyn ojas_core::Backend + Send + Sync>, ojas_device::DeviceError>
            {
                let _ = self.0.lock().unwrap_or_else(|e| e.into_inner()).recv();
                Ok(Arc::new(ojas_cpu::CpuBackend::new(budget)))
            }
        }

        let (release, gate) = mpsc::channel::<()>();
        let mut calls = 0u32;
        let err = open_external(
            Arc::new(Blocking(Mutex::new(gate))),
            Budget::new(1 << 20),
            || {
                calls += 1;
                if calls > 2 {
                    Err("cancelled: Explicit".to_string())
                } else {
                    Ok(())
                }
            },
        )
        .err()
        .expect("a cancelled external open must not wait for the provider");
        assert_eq!(err, "cancelled: Explicit");
        assert_eq!(calls, 3);
        drop(release);
    }

    #[test]
    fn an_external_provider_error_is_the_load_error() {
        use std::sync::Arc;

        struct NoDevice;
        impl crate::external::ExternalDeviceProvider for NoDevice {
            fn open(
                &self,
                _budget: Budget,
            ) -> Result<Arc<dyn ojas_core::Backend + Send + Sync>, ojas_device::DeviceError>
            {
                Err(ojas_device::DeviceError::NoDevice {
                    kind: ojas_device::Device::Cuda,
                    detail: "0 devices".to_string(),
                })
            }
        }

        let err = open_external(Arc::new(NoDevice), Budget::new(1 << 20), || Ok(()))
            .err()
            .expect("a provider error must surface");
        let no_device = ojas_device::DeviceError::NoDevice {
            kind: ojas_device::Device::Cuda,
            detail: "0 devices".to_string(),
        };
        assert_eq!(err, crate::device_error("load", &no_device));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn open_reports_the_metal_device_name() {
        let opened = open_metal(Budget::new(1 << 20), || Ok(()));
        if let Some(backend) = ojas_test_support::skip::open_or_skip(
            ojas_test_support::skip::Gpu::Metal,
            "open_metal",
            opened,
        ) {
            assert!(!backend.device_name().is_empty());
        }
    }
}
