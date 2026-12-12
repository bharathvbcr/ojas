//! What opening a `TapeStepProvider` copies from the host onto its backend.
//!
//! `Copying` is the CPU backend with a device's upload: every upload of a host tensor makes a new
//! allocation charged to the backend's budget and copies the values in, as an upload to a GPU
//! does. On the plain CPU backend an upload is a shared handle, so neither test below could fail
//! there. The CPU's own ops run everything else.
//!
//! - The AdamW moments are made on the backend (`fill`), not built as host zeros and uploaded:
//!   before, a full open uploaded both moments of every trainable entry beside the base.
//! - The base is placed one tensor at a time (`place_hf_pinned`): on a backend with no direct
//!   route each tensor is staged on the host and uploaded, and dropped before the next, so no
//!   host tower exists. Before, the whole host tower was loaded and then uploaded tensor by
//!   tensor, and earlier still every host tensor stayed alive until the whole device tower
//!   existed, so the open's budget peak was at least two towers.

mod qwen35_common;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ojas_core::{
    forward_backend_methods, BackendCore, BackendFloat, BackendInt, BackendModule, Budget, DType,
    Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    load_hf, place_hf, DeviceHooks, LoraInit, OpenConfig, Qwen35Params, TapeStepProvider,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::StepProvider;
use qwen35_common::lora::*;
use qwen35_common::*;

const BASE_FILE: &str = "model.safetensors";

#[derive(Default)]
struct Counts {
    uploads: AtomicU64,
    upload_bytes: AtomicU64,
    fills: AtomicU64,
    fill_bytes: AtomicU64,
    /// Each upload's `(live bytes on entry, its own bytes)`, in order.
    entries: Mutex<Vec<(u64, u64)>>,
}

/// The CPU backend with a copying, charged upload, counting uploads and fills.
struct Copying(CpuBackend, Counts);

// `upload_from` is left to the trait default, the staging route: the source writes a host
// scratch and `Copying::upload` copies it, as on a device with no direct route.
macro_rules! all_but_upload_and_fill {
    (upload, { $($item:tt)* }) => {};
    (upload_from, { $($item:tt)* }) => {};
    (fill, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

impl BackendCore for Copying {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.0, none, all_but_upload_and_fill, core}
    );

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let budget = self.budget();
        let entry = (
            budget.live_bytes()?,
            (tensor.num_elements()? * tensor.dtype().size()) as u64,
        );
        self.1.entries.lock().unwrap().push(entry);
        let out = match tensor.dtype() {
            DType::F32 => Tensor::from_f32(tensor.f32_slice()?, tensor.shape(), budget)?,
            DType::Bf16 => Tensor::from_bf16_bits(tensor.bf16_slice()?, tensor.shape(), budget)?,
            DType::U32 => Tensor::from_u32(tensor.u32_slice()?, tensor.shape(), budget)?,
            other => panic!("Copying::upload: no {other:?} upload in this test"),
        };
        let bytes = tensor.num_elements()? * tensor.dtype().size();
        self.1.uploads.fetch_add(1, Ordering::Relaxed);
        self.1
            .upload_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(out)
    }
}

impl BackendFloat for Copying {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.0, none, all_but_upload_and_fill, float}
    );

    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        let out = self.0.fill(shape, dtype, value)?;
        let bytes = out.num_elements()? * dtype.size();
        self.1.fills.fetch_add(1, Ordering::Relaxed);
        self.1.fill_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(out)
    }
}

impl BackendInt for Copying {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.0, none, all_but_upload_and_fill, int}
    );
}

impl BackendModule for Copying {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.0, none, all_but_upload_and_fill, module}
    );
}

impl ojas_core::BackendOptim for Copying {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.0, none, all_but_upload_and_fill, optim}
    );
}

fn copying(budget: &Budget) -> Copying {
    Copying(
        CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact),
        Counts::default(),
    )
}

fn base_identity() -> BaseIdentity {
    static SHA: OnceLock<String> = OnceLock::new();
    let sha = SHA
        .get_or_init(|| open_sha256_hex(&dir().join(BASE_FILE)).unwrap().1)
        .clone();
    BaseIdentity {
        file_name: BASE_FILE.to_string(),
        sha256: sha,
        shards: Vec::new(),
        quantizer: None,
    }
}

fn open_config() -> OpenConfig {
    OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: dir().join(BASE_FILE),
        base_file: None,
        base_id: base_identity(),
        linears: DType::F32,
        table: DType::F32,
        widest: 16,
        chunk: DEFAULT_CE_CHUNK,
        activations: ActivationCheckpoint::Off,
    }
}

/// The fixture's base as `open_config` stores it, charged to `budget`.
fn host_tower(budget: &Budget) -> Qwen35Params<Tensor> {
    load_hf(
        &spec(),
        &base_file(),
        PREFIX,
        DType::F32,
        DType::F32,
        budget,
    )
    .unwrap()
}

/// The base tower's bytes as `open_config` stores it, and its largest tensor's.
fn tower_bytes() -> (u64, u64) {
    let budget = Budget::new(1 << 30);
    let host = host_tower(&budget);
    let largest = host
        .values()
        .iter()
        .map(|t| (t.num_elements().unwrap() * t.dtype().size()) as u64)
        .max()
        .unwrap();
    (budget.live_bytes().unwrap(), largest)
}

/// The mechanism behind the LoRA open test, both arms on one copying backend. A borrowing
/// `try_map` (what `load_base` did before) keeps every host tensor alive until the device tower
/// is complete, so its peak is two towers; `into_try_map` drops each host tensor after its
/// upload, so its peak is the tower plus the tensor in flight. The first arm is the failing
/// case the open test guards against, run in the same tree.
#[test]
fn a_borrowing_map_holds_two_towers_and_a_consuming_map_one_plus_a_tensor() {
    let (tower, largest) = tower_bytes();
    let peak = |consume: bool| {
        let budget = Budget::new(1 << 30);
        let backend = copying(&budget);
        let host = host_tower(&budget);
        let device = if consume {
            host.into_try_map(&mut |t| backend.upload(&t)).unwrap()
        } else {
            let device = host.try_map(&mut |t| backend.upload(t)).unwrap();
            drop(host);
            device
        };
        let peak = budget.peak_bytes();
        drop(device);
        peak
    };
    let borrowing = peak(false);
    let consuming = peak(true);
    assert!(
        borrowing >= 2 * tower,
        "borrowing peak {borrowing} B, tower {tower} B"
    );
    assert!(
        consuming <= tower + largest,
        "consuming peak {consuming} B, tower {tower} B, largest tensor {largest} B"
    );
    assert!(consuming < borrowing);
}

/// `place_hf` on a backend with no direct route stages each tensor on the host and uploads it
/// once, so the budget's peak is the tower plus one tensor in flight: the staged copy of the
/// tensor being uploaded, never a host tower.
#[test]
fn placing_the_base_stages_one_tensor_at_a_time_and_uploads_each_once() {
    let (tower, largest) = tower_bytes();
    let budget = Budget::new(1 << 30);
    let backend = copying(&budget);
    let device = place_hf(
        &backend,
        &spec(),
        &Arc::new(base_file()),
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .unwrap();
    let tensors = device.values().len() as u64;
    assert_eq!(backend.1.uploads.load(Ordering::Relaxed), tensors);
    assert_eq!(backend.1.upload_bytes.load(Ordering::Relaxed), tower);
    assert_eq!(budget.live_bytes().unwrap(), tower);
    // At each upload the budget holds the device tensors made so far and the
    // one staged tensor being copied, nothing else: a host tower loaded
    // first (the old open) would already hold every tensor at the first.
    let mut placed = 0u64;
    for (i, &(live, bytes)) in backend.1.entries.lock().unwrap().iter().enumerate() {
        assert_eq!(
            live,
            placed + bytes,
            "upload {i}: {live} B live on entry, {placed} B placed before it and {bytes} B staged"
        );
        placed += bytes;
    }
    assert_eq!(placed, tower);
    let peak = budget.peak_bytes();
    assert!(
        peak <= tower + largest,
        "peak {peak} B, tower {tower} B, largest tensor {largest} B: more than one staged tensor"
    );
}

#[test]
fn a_full_open_makes_the_moments_on_the_backend_and_uploads_the_base_once() {
    let budget = Budget::new(1 << 30);
    let p = TapeStepProvider::open_full(copying(&budget), DeviceHooks::default(), open_config())
        .unwrap();
    let trainable: u64 = p
        .parameters()
        .iter()
        .filter(|s| s.trainable)
        .map(|s| s.shape.iter().product::<usize>() as u64 * 4)
        .sum();
    assert!(trainable > 0);
    let counts = &p.backend().1;
    let fill_bytes = counts.fill_bytes.load(Ordering::Relaxed);
    let upload_bytes = counts.upload_bytes.load(Ordering::Relaxed);
    // Both moments of every trainable entry, f32, made on the backend.
    assert_eq!(
        fill_bytes,
        2 * trainable,
        "the moments were not made by fill (uploads {upload_bytes} B)"
    );
    // The base once (every entry is trainable and f32 here, so the base is `trainable` bytes)
    // plus the RoPE tables. Before, the two moments alone added another 2 x `trainable`.
    assert!(
        upload_bytes < 2 * trainable,
        "uploaded {upload_bytes} B for {trainable} B of trainable f32: the moments were uploaded"
    );
}

#[test]
fn a_lora_open_holds_the_base_once_plus_one_tensor_not_twice() {
    let (tower, largest) = tower_bytes();
    // The test separates the two loads only while one tensor is less than the whole tower.
    assert!(largest < tower, "largest {largest} B, tower {tower} B");
    let budget = Budget::new(1 << 30);
    let init = LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), true),
    };
    let p = TapeStepProvider::open_lora(
        copying(&budget),
        DeviceHooks::default(),
        open_config(),
        init,
    )
    .unwrap();
    let peak = budget.peak_bytes();
    let live = budget.live_bytes().unwrap();
    // Before, the host tower and the device tower were both live at the end of the base load:
    // a peak of at least 2 x `tower`. Now the host tower shrinks as the device tower grows,
    // so the load's peak is the tower plus one tensor plus what the open held before it.
    assert!(
        peak < 2 * tower,
        "peak {peak} B, tower {tower} B, largest tensor {largest} B, live after open {live} B: \
         the host tower outlived its uploads"
    );
    drop(p);
}
