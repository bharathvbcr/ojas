//! Unified control-plane opcode (`OP_CONTROL`).
//!
//! Dispatches configuration setters (`SetModelRoot`, `SetPluginRoot`,
//! `SetCUDAPlugin`, `ClearCUDAPlugin`) and `DeviceCUDA` memory profiling
//! through the Gusset worker pool so every call obeys `ctx` cancellation,
//! deadlines, panic isolation, and structured refusal headers.

use crate::gate::Check;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

/// Sub-operation: set the trusted model root directory.
pub const CONTROL_SET_MODEL_ROOT: u32 = 1;
/// Sub-operation: set the trusted dynamic plugin root directory.
pub const CONTROL_SET_PLUGIN_ROOT: u32 = 2;
/// Sub-operation: resolve, verify, and activate a dynamic CUDA plugin.
pub const CONTROL_SET_CUDA_PLUGIN: u32 = 3;
/// Sub-operation: deactivate the active dynamic CUDA plugin.
pub const CONTROL_CLEAR_CUDA_PLUGIN: u32 = 4;
/// Sub-operation: probe CUDA device memory and return a profile record.
pub const CONTROL_PROFILE_CUDA: u32 = 5;

/// Dispatch one `OP_CONTROL` request: `sub_op: u32`, then a bounded TLV
/// [`Fields`] record.
pub fn control_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let sub_op = r.u32()?;
    match sub_op {
        CONTROL_SET_MODEL_ROOT => {
            let f = Fields::read(&mut r, &[field(tag::PATH, Kind::Str)])?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            check()?;
            crate::session::set_model_root(path)?;
            Ok(Vec::new())
        }
        CONTROL_SET_PLUGIN_ROOT => {
            let f = Fields::read(&mut r, &[field(tag::PATH, Kind::Str)])?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            check()?;
            crate::plugin::set_plugin_root(path)?;
            Ok(Vec::new())
        }
        CONTROL_SET_CUDA_PLUGIN => {
            let f = Fields::read(&mut r, &[field(tag::PATH, Kind::Str)])?;
            r.finish()?;
            let path = required(f.str(tag::PATH), tag::PATH)?;
            check()?;
            let _ = crate::plugin::set_cuda_plugin(path)?;
            Ok(Vec::new())
        }
        CONTROL_CLEAR_CUDA_PLUGIN => {
            let _ = Fields::read(&mut r, &[])?;
            r.finish()?;
            check()?;
            crate::plugin::clear_cuda_plugin();
            Ok(Vec::new())
        }
        CONTROL_PROFILE_CUDA => {
            let f = Fields::read(&mut r, &[field(tag::BUDGET, Kind::U64)])?;
            r.finish()?;
            let budget = f.u64(tag::BUDGET).unwrap_or(u64::MAX);
            crate::profile::profile_cuda_request(budget, check)
        }
        other => Err(format!("control: shape: unknown sub-op {other}")),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ojas_core::{Backend, Budget};
    use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryReport};

    use super::*;
    use crate::external::{
        register_external_device_provider, unregister_external_device_provider,
        ExternalDeviceProvider, ExternalMemory,
    };
    use crate::load::DEVICE_CUDA;
    use crate::profile::{Field, ENTRY_BYTES, FIELD_COUNT, PROFILE_VERSION};
    use crate::tests::never;
    use crate::wire::Writer;

    fn payload(sub_op: u32, fields: Writer) -> Vec<u8> {
        let mut out = sub_op.to_le_bytes().to_vec();
        out.extend_from_slice(&fields.finish());
        out
    }

    #[test]
    fn control_rejects_unknown_subop_and_trailing_bytes() {
        let bad = payload(99, Writer::default());
        let err = control_request(&bad, never()).unwrap_err();
        assert!(err.contains("unknown sub-op 99"), "{err}");

        let mut trailing = payload(CONTROL_CLEAR_CUDA_PLUGIN, Writer::default());
        trailing.push(0xAA);
        let err = control_request(&trailing, never()).unwrap_err();
        assert!(err.contains("trailing"), "{err}");
    }

    #[test]
    fn control_honors_cancellation_before_work() {
        let req = payload(CONTROL_CLEAR_CUDA_PLUGIN, Writer::default());
        let err =
            control_request(&req, Box::new(|| Err("cancelled: Explicit".to_string()))).unwrap_err();
        assert_eq!(err, "cancelled: Explicit");
    }

    #[test]
    fn control_profile_cuda_refuses_when_unavailable_and_probes_external_provider() {
        let _ = unregister_external_device_provider(DEVICE_CUDA);
        crate::plugin::clear_cuda_plugin();

        let req = payload(
            CONTROL_PROFILE_CUDA,
            Writer::default().u64(tag::BUDGET, 1 << 30),
        );
        let err = control_request(&req, never()).unwrap_err();
        assert!(
            err.starts_with(
                "ojas:REFUSAL[class=device_unavailable,device=cuda,reason=not_compiled]:"
            ),
            "expected structured CUDA refusal, got: {err}"
        );

        struct MockCudaProvider;
        impl ExternalDeviceProvider for MockCudaProvider {
            fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
                Ok(Arc::new(ojas_cpu::CpuBackend::new(budget)))
            }

            fn memory_probe(
                &self,
                _backend: &(dyn Backend + Send + Sync),
            ) -> Option<ExternalMemory> {
                Some(ExternalMemory {
                    kind: Device::Cuda,
                    memory_bytes: MemoryReport::Known(16u64 << 30),
                    resident_bytes: MemoryReport::Known(1u64 << 30),
                    pool_cache_bytes: MemoryReport::Known(512u64 << 20),
                    architecture: MemoryArchitecture::Discrete,
                })
            }
        }

        register_external_device_provider(DEVICE_CUDA, Arc::new(MockCudaProvider)).unwrap();
        let res = control_request(&req, never());
        let _ = unregister_external_device_provider(DEVICE_CUDA);

        let out = res.expect("CUDA profile with registered provider");
        assert_eq!(
            u32::from_le_bytes(out[0..4].try_into().unwrap()),
            PROFILE_VERSION
        );
        let count = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!(count, FIELD_COUNT);
        assert_eq!(out.len(), 8 + (count as usize) * ENTRY_BYTES);

        let read = |f: Field| -> Option<u64> {
            let off = 8 + (f as usize) * ENTRY_BYTES;
            let known = out[off];
            let val = u64::from_le_bytes(out[off + 1..off + 9].try_into().unwrap());
            if known == 1 {
                Some(val)
            } else {
                None
            }
        };
        assert_eq!(read(Field::ProbeDevice), Some(u64::from(DEVICE_CUDA)));
        assert_eq!(read(Field::DeviceMemoryBytes), Some(16u64 << 30));
        assert_eq!(read(Field::DeviceResidentBytes), Some(1u64 << 30));
        assert_eq!(read(Field::DevicePoolCacheBytes), Some(512u64 << 20));
        assert_eq!(read(Field::DeviceSharesHost), Some(0));
        assert_eq!(read(Field::DeviceBudgetBytes), Some(1u64 << 30));
    }
}
