//! Integration test for registering an external CUDA backend provider via
//! `ojas_capi::register_cuda_provider` in its own test binary so the
//! process-wide `OnceLock` does not affect unit tests that expect no provider.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use gusset::pool::JobOutput;
use gusset::{CallHeader, JobContext};
use ojas_capi::{
    dispatch, has_cuda_provider, register_cuda_provider, reset_sessions, set_model_root,
    ExternalBackend, ExternalBackendProvider, ExternalMemoryProbe, CUDA_REFUSED, DEVICE_CUDA,
    FLAG_DEVICE_CUDA, OP_FREE, OP_NEW, OP_SAMPLE, OP_SYSTEM_PROFILE, OP_TRAIN_OPEN, OP_TRAIN_STEP,
};
use ojas_core::{Backend, Budget};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, MemoryArchitecture, MemoryReport};

// Wire option tags from `ojas-capi/src/wire.rs`.
const TAG_DEVICE: u32 = 2;
const TAG_BUDGET: u32 = 4;
const TAG_SEED: u32 = 6;
const TAG_VOCAB: u32 = 10;
const TAG_N_EMBD: u32 = 11;
const TAG_N_LAYER: u32 = 12;
const TAG_N_HEAD: u32 = 13;
const TAG_N_KV_HEAD: u32 = 14;
const TAG_HEAD_DIM: u32 = 15;
const TAG_HIDDEN: u32 = 16;
const TAG_MAX_SEQ: u32 = 17;
const TAG_ROPE_BASE: u32 = 18;
const TAG_RMS_EPS: u32 = 19;
const TAG_TOKEN_BIN: u32 = 20;
const TAG_BIN_FORMAT: u32 = 21;
const TAG_BATCH: u32 = 22;
const TAG_SEQ: u32 = 23;
const TAG_ACCUM: u32 = 24;
const TAG_DATA_SEED: u32 = 25;
const TAG_SCHEDULE: u32 = 26;
const TAG_WARMUP: u32 = 27;
const TAG_TOTAL: u32 = 28;
const TAG_MATRIX_LR: u32 = 30;
const TAG_ADAM_LR: u32 = 31;
const TAG_GRAD_CLIP: u32 = 32;
const TAG_ON_NONFINITE: u32 = 33;
const TAG_TEMPERATURE: u32 = 50;
const TAG_MAX_NEW: u32 = 53;
const TAG_PROMPT: u32 = 55;

struct MockExternalBackend {
    cpu: Arc<CpuBackend>,
    probe: ExternalMemoryProbe,
    rebudgets: Arc<AtomicUsize>,
}

impl ExternalBackend for MockExternalBackend {
    fn backend(&self) -> Arc<dyn Backend + Send + Sync> {
        Arc::clone(&self.cpu) as Arc<dyn Backend + Send + Sync>
    }

    fn rebudget(&self, budget: Budget) -> Box<dyn ExternalBackend> {
        self.rebudgets.fetch_add(1, Ordering::Relaxed);
        Box::new(Self {
            cpu: Arc::new(CpuBackend::new(budget)),
            probe: self.probe,
            rebudgets: Arc::clone(&self.rebudgets),
        })
    }

    fn memory_probe(&self) -> Result<ExternalMemoryProbe, String> {
        Ok(self.probe)
    }
}

struct MockCudaProvider {
    probe: ExternalMemoryProbe,
    rebudgets: Arc<AtomicUsize>,
}

impl ExternalBackendProvider for MockCudaProvider {
    fn open(&self, budget: Budget) -> Result<Box<dyn ExternalBackend>, String> {
        Ok(Box::new(MockExternalBackend {
            cpu: Arc::new(CpuBackend::new(budget)),
            probe: self.probe,
            rebudgets: Arc::clone(&self.rebudgets),
        }))
    }
}

fn call(opcode: u32, payload: &[u8]) -> Result<Vec<u8>, String> {
    let header = CallHeader {
        reserved: opcode,
        ..CallHeader::default()
    };
    let ctx = JobContext::new(header, Arc::new(AtomicBool::new(false)));
    match dispatch(&ctx, payload)? {
        JobOutput::Bytes(bytes) => Ok(bytes),
        JobOutput::Allocated(bytes) => Ok(bytes.to_vec()),
        _ => Ok(Vec::new()),
    }
}

#[derive(Default)]
struct Fields {
    entries: Vec<(u32, Vec<u8>)>,
}

impl Fields {
    fn u32(mut self, tag: u32, v: u32) -> Self {
        self.entries.push((tag, v.to_le_bytes().to_vec()));
        self
    }
    fn u64(mut self, tag: u32, v: u64) -> Self {
        self.entries.push((tag, v.to_le_bytes().to_vec()));
        self
    }
    fn f32(mut self, tag: u32, v: f32) -> Self {
        self.entries.push((tag, v.to_le_bytes().to_vec()));
        self
    }
    fn f64(mut self, tag: u32, v: f64) -> Self {
        self.entries.push((tag, v.to_le_bytes().to_vec()));
        self
    }
    fn str(mut self, tag: u32, s: &str) -> Self {
        self.entries.push((tag, s.as_bytes().to_vec()));
        self
    }
    fn u32s(mut self, tag: u32, vals: &[u32]) -> Self {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.entries.push((tag, bytes));
        self
    }
    fn finish(self) -> Vec<u8> {
        let mut out = (self.entries.len() as u32).to_le_bytes().to_vec();
        for (tag, bytes) in self.entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        out
    }
}

fn decode_profile(out: &[u8]) -> Vec<Option<u64>> {
    assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 1);
    let count = u32::from_le_bytes(out[4..8].try_into().unwrap()) as usize;
    assert_eq!(out.len(), 8 + count * 9);
    (0..count)
        .map(|i| {
            let e = &out[8 + i * 9..8 + (i + 1) * 9];
            let v = u64::from_le_bytes(e[1..9].try_into().unwrap());
            match e[0] {
                0 => None,
                1 => Some(v),
                k => panic!("unexpected known byte {k}"),
            }
        })
        .collect()
}

#[test]
fn registered_cuda_provider_profiles_opens_rebudgets_trains_and_samples() {
    assert!(!has_cuda_provider());

    // Before registration, FLAG_DEVICE_CUDA refuses with CUDA_REFUSED.
    let mut prof_payload = (64u64 << 20).to_le_bytes().to_vec();
    prof_payload.extend_from_slice(&FLAG_DEVICE_CUDA.to_le_bytes());
    let err = call(OP_SYSTEM_PROFILE, &prof_payload).unwrap_err();
    assert_eq!(err, CUDA_REFUSED);

    // Register a mock CUDA provider with 128 MiB discrete VRAM, 16 MiB resident,
    // 16 MiB pool cache -> 96 MiB room.
    let rebudgets = Arc::new(AtomicUsize::new(0));
    let probe = ExternalMemoryProbe {
        kind: Device::Cuda,
        memory_bytes: MemoryReport::Known(128 << 20),
        resident_bytes: MemoryReport::Known(16 << 20),
        pool_cache_bytes: MemoryReport::Known(16 << 20),
        architecture: MemoryArchitecture::Discrete,
    };
    let provider = Arc::new(MockCudaProvider {
        probe,
        rebudgets: Arc::clone(&rebudgets),
    });
    assert!(
        register_cuda_provider(Arc::clone(&provider) as Arc<dyn ExternalBackendProvider>).is_ok(),
        "first registration succeeds"
    );
    assert!(has_cuda_provider());
    // Second registration is rejected and leaves the first intact.
    assert!(register_cuda_provider(provider).is_err());

    // 1. Device profile queries the registered CUDA probe.
    let mut prof_payload = (256u64 << 20).to_le_bytes().to_vec();
    prof_payload.extend_from_slice(&FLAG_DEVICE_CUDA.to_le_bytes());
    let fields = decode_profile(&call(OP_SYSTEM_PROFILE, &prof_payload).unwrap());
    assert_eq!(fields[20], Some(u64::from(DEVICE_CUDA))); // ProbeDevice
    assert_eq!(fields[21], Some(128 << 20)); // DeviceMemoryBytes
    assert_eq!(fields[22], Some(16 << 20)); // DeviceResidentBytes
    assert_eq!(fields[23], Some(16 << 20)); // DevicePoolCacheBytes
    assert_eq!(fields[24], Some(96 << 20)); // DeviceRoomBytes
    assert_eq!(fields[25], Some(0)); // DeviceSharesHost (Discrete)
    assert_eq!(fields[27], Some(96 << 20)); // DeviceBudgetBytes (cut from 256 MiB to 96 MiB)

    // 2. OP_NEW on DEVICE_CUDA with caller budget 256 MiB > 96 MiB room triggers rebudget.
    let dir = std::env::temp_dir().join(format!("ojas-capi-ext-provider-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    set_model_root(dir.to_str().unwrap()).unwrap();

    // Write a tiny u16 LE token file (tokens in 0..64).
    let tokens: Vec<u8> = (0u16..256).flat_map(|t| (t % 64).to_le_bytes()).collect();
    std::fs::write(dir.join("tokens.bin"), tokens).unwrap();

    let new_req = Fields::default()
        .u32(TAG_DEVICE, DEVICE_CUDA)
        .u64(TAG_BUDGET, 256 << 20)
        .u64(TAG_SEED, 7)
        .u32(TAG_VOCAB, 64)
        .u32(TAG_N_EMBD, 16)
        .u32(TAG_N_LAYER, 1)
        .u32(TAG_N_HEAD, 2)
        .u32(TAG_N_KV_HEAD, 2)
        .u32(TAG_HEAD_DIM, 8)
        .u32(TAG_HIDDEN, 64)
        .u32(TAG_MAX_SEQ, 16)
        .f64(TAG_ROPE_BASE, 10000.0)
        .f64(TAG_RMS_EPS, 1e-6)
        .finish();
    let new_out = call(OP_NEW, &new_req).unwrap();
    let model_id = u64::from_le_bytes(new_out[0..8].try_into().unwrap());
    let planned_budget = u64::from_le_bytes(new_out[12..20].try_into().unwrap());
    assert_eq!(planned_budget, 96 << 20);
    assert!(
        rebudgets.load(Ordering::Relaxed) >= 1,
        "expected rebudget when caller budget exceeds probed room"
    );

    // 3. Open trainer and run a step.
    let mut open_req = model_id.to_le_bytes().to_vec();
    open_req.extend_from_slice(
        &Fields::default()
            .str(TAG_TOKEN_BIN, "tokens.bin")
            .u32(TAG_BIN_FORMAT, 0) // raw u16
            .u32(TAG_BATCH, 1)
            .u32(TAG_SEQ, 8)
            .u32(TAG_ACCUM, 1)
            .u64(TAG_DATA_SEED, 1)
            .u32(TAG_SCHEDULE, 0) // constant
            .u64(TAG_WARMUP, 0)
            .u64(TAG_TOTAL, 10)
            .f64(TAG_MATRIX_LR, 1e-3)
            .f64(TAG_ADAM_LR, 1e-3)
            .f32(TAG_GRAD_CLIP, 1.0)
            .u32(TAG_ON_NONFINITE, 0)
            .finish(),
    );
    call(OP_TRAIN_OPEN, &open_req).unwrap();

    let mut step_req = model_id.to_le_bytes().to_vec();
    step_req.extend_from_slice(&0u32.to_le_bytes()); // bin step
    let step_out = call(OP_TRAIN_STEP, &step_req).unwrap();
    let loss = f32::from_le_bytes(step_out[8..12].try_into().unwrap());
    assert!(loss.is_finite(), "expected finite loss, got {loss}");

    // 4. Sample from the registered external session.
    let mut sample_req = model_id.to_le_bytes().to_vec();
    sample_req.extend_from_slice(
        &Fields::default()
            .u32s(TAG_PROMPT, &[1, 2, 3])
            .f32(TAG_TEMPERATURE, 0.0)
            .u32(TAG_MAX_NEW, 4)
            .u64(TAG_SEED, 42)
            .finish(),
    );
    let sample_out = call(OP_SAMPLE, &sample_req).unwrap();
    assert_eq!(sample_out.len(), 16); // 4 u32 tokens

    // 5. Free the session cleanly.
    call(OP_FREE, &model_id.to_le_bytes()).unwrap();
    reset_sessions();
    let _ = std::fs::remove_dir_all(&dir);
}
