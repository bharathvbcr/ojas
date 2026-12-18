//! Heap allocation bounds for streaming GGUF and ONNX loaders:
//! - Opening a model allocates only for header/index, not tensor payloads.
//! - Over-budget `read_tensor_f32` / `read_tensor_native` rejects before allocating decode buffers.
//! - Streaming decode fits in an exact-size `Budget` without a 2x decode spike.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ojas_core::Budget;
use ojas_io::{
    encode_gguf, encode_onnx_model, GgufDtype, GgufFile, GgufTensorOut, OnnxDtype, OnnxModel,
    OnnxTensorOut,
};

static SERIAL: Mutex<()> = Mutex::new(());

struct TrackingAlloc;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static MAX_SINGLE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every allocation and deallocation directly to `System` with
// identical layout/pointer arguments; counters are plain relaxed atomics.
unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            MAX_SINGLE.fetch_max(layout.size(), Ordering::Relaxed);
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: TrackingAlloc = TrackingAlloc;

fn reset_max_alloc() {
    MAX_SINGLE.store(0, Ordering::Relaxed);
    let live = LIVE.load(Ordering::Relaxed);
    PEAK.store(live, Ordering::Relaxed);
}

fn max_alloc() -> usize {
    MAX_SINGLE.load(Ordering::Relaxed)
}

fn peak_delta(base: usize) -> usize {
    PEAK.load(Ordering::Relaxed).saturating_sub(base)
}

fn tmp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("ojas-io-stream-{}-{name}", std::process::id()))
}

#[test]
fn pre_budget_rejection_does_not_allocate_decode_buffers() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    const N: usize = 32_768;
    let q4_bytes = vec![0u8; (N / 32) * 18];
    let bf16_bytes = vec![0u8; N * 2];
    let fp8_bytes = vec![0u8; N];
    let u32_bytes = vec![0u8; N * 4];

    let gguf_path = tmp_path("pre-budget.gguf");
    let gguf_raw = encode_gguf(
        3,
        &[],
        &[
            GgufTensorOut {
                name: "w.q4",
                shape: &[N],
                dtype: GgufDtype::Q4_0,
                data: &q4_bytes,
            },
            GgufTensorOut {
                name: "w.bf16",
                shape: &[N],
                dtype: GgufDtype::Bf16,
                data: &bf16_bytes,
            },
        ],
    )
    .unwrap();
    std::fs::write(&gguf_path, &gguf_raw).unwrap();

    let onnx_path = tmp_path("pre-budget.onnx");
    let onnx_raw = encode_onnx_model(
        9,
        "p",
        "g",
        19,
        &[
            OnnxTensorOut {
                name: "w.fp8",
                shape: &[N],
                dtype: OnnxDtype::Fp8E4m3,
                data: &fp8_bytes,
            },
            OnnxTensorOut {
                name: "w.bf16",
                shape: &[N],
                dtype: OnnxDtype::Bf16,
                data: &bf16_bytes,
            },
            OnnxTensorOut {
                name: "w.u32",
                shape: &[N],
                dtype: OnnxDtype::U32,
                data: &u32_bytes,
            },
        ],
    )
    .unwrap();
    std::fs::write(&onnx_path, &onnx_raw).unwrap();

    let gguf_file = GgufFile::open(&gguf_path).unwrap();
    let gguf_mem = GgufFile::parse(gguf_raw).unwrap();
    let onnx_file = OnnxModel::open(&onnx_path).unwrap();
    let onnx_mem = OnnxModel::parse(&onnx_raw).unwrap();

    let tiny_budget = Budget::new(64);

    for gguf in [&gguf_file, &gguf_mem] {
        reset_max_alloc();
        assert!(gguf.read_tensor_f32("w.q4", &tiny_budget).is_err());
        assert!(
            max_alloc() < N * 4,
            "gguf read_tensor_f32 allocated {} bytes before Budget check",
            max_alloc()
        );

        reset_max_alloc();
        assert!(gguf.read_tensor_native("w.bf16", &tiny_budget).is_err());
        assert!(
            max_alloc() < N * 2,
            "gguf read_tensor_native(bf16) allocated {} bytes before Budget check",
            max_alloc()
        );
    }

    for onnx in [&onnx_file, &onnx_mem] {
        reset_max_alloc();
        assert!(onnx.read_tensor_f32("w.fp8", &tiny_budget).is_err());
        assert!(
            max_alloc() < N * 4,
            "onnx read_tensor_f32 allocated {} bytes before Budget check",
            max_alloc()
        );

        reset_max_alloc();
        assert!(onnx.read_tensor_native("w.bf16", &tiny_budget).is_err());
        assert!(
            max_alloc() < N * 2,
            "onnx read_tensor_native(bf16) allocated {} bytes before Budget check",
            max_alloc()
        );

        reset_max_alloc();
        assert!(onnx.read_tensor_native("w.u32", &tiny_budget).is_err());
        assert!(
            max_alloc() < N * 4,
            "onnx read_tensor_native(u32) allocated {} bytes before Budget check",
            max_alloc()
        );
    }

    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&onnx_path);
}

#[test]
fn open_allocates_only_header_and_streaming_decode_avoids_2x_spike() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

    // 4 MiB F32 tensor = 1_048_576 elements.
    const ELEMS: usize = 1 << 20;
    const PAYLOAD_BYTES: usize = ELEMS * 4;

    // Build a sparse 4 MiB GGUF file (header written, payload is a zero-filled hole).
    let gguf_path = tmp_path("large-4m.gguf");
    {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        hdr.extend_from_slice(&0u64.to_le_bytes()); // kv_count = 0
                                                    // Tensor info: name="w", n_dims=1, ne=[ELEMS], dtype=F32(0), offset=0
        hdr.extend_from_slice(&1u64.to_le_bytes());
        hdr.extend_from_slice(b"w");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(ELEMS as u64).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let data_start = hdr.len().div_ceil(32) * 32;
        hdr.resize(data_start, 0);
        let mut f = std::fs::File::create(&gguf_path).unwrap();
        f.write_all(&hdr).unwrap();
        f.set_len(data_start as u64 + PAYLOAD_BYTES as u64).unwrap();
    }

    // Build a sparse 4 MiB ONNX file (protobuf prefix + 4 MiB raw_data hole).
    let onnx_path = tmp_path("large-4m.onnx");
    {
        fn push_varint(out: &mut Vec<u8>, mut v: u64) {
            loop {
                let b = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    out.push(b);
                    break;
                }
                out.push(b | 0x80);
            }
        }
        fn push_tag(out: &mut Vec<u8>, field: u32, wire: u8) {
            push_varint(out, ((field as u64) << 3) | u64::from(wire));
        }
        let mut tp_prefix = Vec::new();
        push_tag(&mut tp_prefix, 1, 0);
        push_varint(&mut tp_prefix, ELEMS as u64);
        push_tag(&mut tp_prefix, 2, 0);
        push_varint(&mut tp_prefix, OnnxDtype::F32.to_i32() as u64);
        push_tag(&mut tp_prefix, 8, 2);
        push_varint(&mut tp_prefix, 1);
        tp_prefix.push(b'w');
        push_tag(&mut tp_prefix, 9, 2);
        push_varint(&mut tp_prefix, PAYLOAD_BYTES as u64);
        let tp_total_len = tp_prefix.len() as u64 + PAYLOAD_BYTES as u64;

        let mut graph_prefix = Vec::new();
        push_tag(&mut graph_prefix, 5, 2);
        push_varint(&mut graph_prefix, tp_total_len);
        let graph_total_len = graph_prefix.len() as u64 + tp_total_len;

        let mut model_prefix = Vec::new();
        push_tag(&mut model_prefix, 1, 0);
        push_varint(&mut model_prefix, 9);
        push_tag(&mut model_prefix, 7, 2);
        push_varint(&mut model_prefix, graph_total_len);
        model_prefix.extend_from_slice(&graph_prefix);
        model_prefix.extend_from_slice(&tp_prefix);

        let mut f = std::fs::File::create(&onnx_path).unwrap();
        f.write_all(&model_prefix).unwrap();
        f.set_len(model_prefix.len() as u64 + PAYLOAD_BYTES as u64)
            .unwrap();
    }

    // 1. Opening must allocate far less than PAYLOAD_BYTES (only header/index).
    let base = LIVE.load(Ordering::Relaxed);
    reset_max_alloc();
    let gguf = GgufFile::open(&gguf_path).unwrap();
    let gguf_open_peak = peak_delta(base);
    assert!(
        gguf_open_peak < 256 * 1024,
        "GgufFile::open allocated {gguf_open_peak} bytes for a {PAYLOAD_BYTES}-byte payload"
    );

    let base = LIVE.load(Ordering::Relaxed);
    reset_max_alloc();
    let onnx = OnnxModel::open(&onnx_path).unwrap();
    let onnx_open_peak = peak_delta(base);
    assert!(
        onnx_open_peak < 256 * 1024,
        "OnnxModel::open allocated {onnx_open_peak} bytes for a {PAYLOAD_BYTES}-byte payload"
    );

    // 2. Streaming decode under exact-size Budget must succeed with no 2x heap spike.
    let exact_budget = Budget::new(PAYLOAD_BYTES as u64);
    let base = LIVE.load(Ordering::Relaxed);
    reset_max_alloc();
    let t_gguf = gguf.read_tensor_f32("w", &exact_budget).unwrap();
    let gguf_extra = peak_delta(base).saturating_sub(PAYLOAD_BYTES);
    assert_eq!(t_gguf.shape(), &[ELEMS]);
    assert!(
        gguf_extra < 256 * 1024,
        "GgufFile::read_tensor_f32 extra heap {gguf_extra} bytes (expected < 256 KiB)"
    );
    drop(t_gguf);

    let base = LIVE.load(Ordering::Relaxed);
    reset_max_alloc();
    let t_onnx = onnx.read_tensor_f32("w", &exact_budget).unwrap();
    let onnx_extra = peak_delta(base).saturating_sub(PAYLOAD_BYTES);
    assert_eq!(t_onnx.shape(), &[ELEMS]);
    assert!(
        onnx_extra < 256 * 1024,
        "OnnxModel::read_tensor_f32 extra heap {onnx_extra} bytes (expected < 256 KiB)"
    );
    drop(t_onnx);

    let _ = std::fs::remove_file(&gguf_path);
    let _ = std::fs::remove_file(&onnx_path);
}
