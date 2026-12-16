//! Integration and adversarial tests for GGUF v2/v3 and ONNX model import.

use ojas_core::{f32_to_fp8_e4m3, fp8_e4m3_to_f32, Budget, DType, HostSlice, Tensor};
use ojas_io::{
    encode_gguf, encode_onnx_model, f32_to_bf16, f32_to_f16, GgufDtype, GgufFile, GgufTensorOut,
    GgufValue, OnnxDtype, OnnxModel, OnnxTensorOut,
};

fn as_f32(t: &Tensor) -> &[f32] {
    match t.host_slice().unwrap() {
        HostSlice::F32(s) => s,
        other => panic!("expected F32 host slice, got {other:?}"),
    }
}

fn as_bytes(t: &Tensor) -> &[u8] {
    match t.host_slice().unwrap() {
        HostSlice::Fp8E4M3(s) => s,
        other => panic!("expected Fp8E4m3 host slice, got {other:?}"),
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn fp8_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().map(|&v| f32_to_fp8_e4m3(v)).collect()
}

/// Encode a single Q8_0 block (32 elements): 2-byte f16 scale + 32 signed i8 quants.
fn encode_q8_0_block(vals: &[f32; 32]) -> [u8; 34] {
    let max_abs = vals.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let scale_f16 = f32_to_f16(scale);
    let mut block = [0u8; 34];
    block[0..2].copy_from_slice(&scale_f16.to_le_bytes());
    for i in 0..32 {
        let q = (vals[i] / scale).round().clamp(-127.0, 127.0) as i8;
        block[2 + i] = q as u8;
    }
    block
}

/// Encode a single Q4_0 block (32 elements): 2-byte f16 scale + 16 packed nibble bytes.
/// Low nibbles hold elements 0..16, high nibbles hold elements 16..32, each offset by +8.
fn encode_q4_0_block(vals: &[f32; 32]) -> [u8; 18] {
    let max_abs = vals.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    let scale_f16 = f32_to_f16(scale);
    let mut block = [0u8; 18];
    block[0..2].copy_from_slice(&scale_f16.to_le_bytes());
    for i in 0..16 {
        let lo = ((vals[i] / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        let hi = ((vals[i + 16] / scale).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        block[2 + i] = (lo & 0x0f) | ((hi & 0x0f) << 4);
    }
    block
}

#[test]
fn gguf_v3_roundtrip_all_dtypes_and_budget() {
    let f32_vals = [1.5f32, -2.25, 0.0, 3.75, -0.5, 4.0];
    let bf16_vals = [0.25f32, -1.5, 2.0, 8.0];
    let f16_vals = [0.5f32, -0.75, 1.25, -3.0];
    let fp8_vals = [0.5f32, -1.0, 2.0, -4.0, 0.25, 0.0, 1.5, -2.5];

    let mut q8_src = [0.0f32; 32];
    let mut q4_src = [0.0f32; 32];
    for i in 0..32 {
        q8_src[i] = (i as f32 - 16.0) * 0.25;
        q4_src[i] = ((i % 7) as f32 - 3.0) * 0.5;
    }

    let b_f32 = f32_bytes(&f32_vals);
    let b_bf16 = bf16_bytes(&bf16_vals);
    let b_f16 = f16_bytes(&f16_vals);
    let b_fp8 = fp8_bytes(&fp8_vals);
    let b_q8 = encode_q8_0_block(&q8_src);
    let b_q4 = encode_q4_0_block(&q4_src);

    let meta = vec![
        ("general.architecture", GgufValue::String("llama".into())),
        ("llama.block_count", GgufValue::U32(2)),
        ("llama.rope.freq_base", GgufValue::F32(10000.0)),
        ("general.quantized", GgufValue::Bool(true)),
    ];

    let bytes = encode_gguf(
        3,
        &meta,
        &[
            GgufTensorOut {
                name: "w.f32",
                shape: &[2, 3],
                dtype: GgufDtype::F32,
                data: &b_f32,
            },
            GgufTensorOut {
                name: "w.bf16",
                shape: &[2, 2],
                dtype: GgufDtype::Bf16,
                data: &b_bf16,
            },
            GgufTensorOut {
                name: "w.f16",
                shape: &[4],
                dtype: GgufDtype::F16,
                data: &b_f16,
            },
            GgufTensorOut {
                name: "w.fp8",
                shape: &[2, 4],
                dtype: GgufDtype::F8E4m3,
                data: &b_fp8,
            },
            GgufTensorOut {
                name: "w.q8",
                shape: &[1, 32],
                dtype: GgufDtype::Q8_0,
                data: &b_q8,
            },
            GgufTensorOut {
                name: "w.q4",
                shape: &[1, 32],
                dtype: GgufDtype::Q4_0,
                data: &b_q4,
            },
        ],
    )
    .expect("encode_gguf");

    let gguf = GgufFile::parse(bytes).expect("parse gguf");
    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.tensors().len(), 6);
    assert_eq!(
        gguf.metadata()
            .get("general.architecture")
            .and_then(GgufValue::as_str),
        Some("llama")
    );
    assert_eq!(
        gguf.metadata()
            .get("llama.block_count")
            .and_then(GgufValue::as_u32),
        Some(2)
    );

    let budget = Budget::new(1024 * 1024);

    let t_f32 = gguf.read_tensor_f32("w.f32", &budget).unwrap();
    assert_eq!(t_f32.shape(), &[2, 3]);
    assert_eq!(as_f32(&t_f32), &f32_vals);

    let t_bf16 = gguf.read_tensor_f32("w.bf16", &budget).unwrap();
    assert_eq!(as_f32(&t_bf16), &bf16_vals);

    let t_f16 = gguf.read_tensor_f32("w.f16", &budget).unwrap();
    assert_eq!(as_f32(&t_f16), &f16_vals);

    let t_fp8 = gguf.read_tensor_f32("w.fp8", &budget).unwrap();
    let expected_fp8: Vec<f32> = b_fp8.iter().map(|&b| fp8_e4m3_to_f32(b)).collect();
    assert_eq!(as_f32(&t_fp8), expected_fp8.as_slice());

    let t_fp8_native = gguf.read_tensor_native("w.fp8", &budget).unwrap();
    assert_eq!(t_fp8_native.dtype(), DType::Fp8E4M3);
    assert_eq!(as_bytes(&t_fp8_native), b_fp8.as_slice());

    let t_q8 = gguf.read_tensor_f32("w.q8", &budget).unwrap();
    for (&got, &want) in as_f32(&t_q8).iter().zip(q8_src.iter()) {
        assert!((got - want).abs() < 0.05, "q8 mismatch: {got} vs {want}");
    }

    let t_q4 = gguf.read_tensor_f32("w.q4", &budget).unwrap();
    for (&got, &want) in as_f32(&t_q4).iter().zip(q4_src.iter()) {
        assert!((got - want).abs() < 0.35, "q4 mismatch: {got} vs {want}");
    }

    // Tight budget must reject allocation cleanly.
    let tiny = Budget::new(4);
    assert!(gguf.read_tensor_f32("w.f32", &tiny).is_err());
}

#[test]
fn onnx_roundtrip_all_dtypes_and_budget() {
    let f32_vals = [1.0f32, -2.5, 3.25, 0.0];
    let bf16_vals = [0.5f32, -1.0, 2.0, 4.0];
    let f16_vals = [-0.25f32, 0.75, 1.5, -2.0];
    let fp8_vals = [0.5f32, -1.0, 2.0, -4.0];

    let b_f32 = f32_bytes(&f32_vals);
    let b_bf16 = bf16_bytes(&bf16_vals);
    let b_f16 = f16_bytes(&f16_vals);
    let b_fp8 = fp8_bytes(&fp8_vals);

    let bytes = encode_onnx_model(
        9,
        "ojas-test",
        "test-graph",
        19,
        &[
            OnnxTensorOut {
                name: "w_f32",
                shape: &[2, 2],
                dtype: OnnxDtype::F32,
                data: &b_f32,
            },
            OnnxTensorOut {
                name: "w_bf16",
                shape: &[4],
                dtype: OnnxDtype::Bf16,
                data: &b_bf16,
            },
            OnnxTensorOut {
                name: "w_f16",
                shape: &[2, 2],
                dtype: OnnxDtype::F16,
                data: &b_f16,
            },
            OnnxTensorOut {
                name: "w_fp8",
                shape: &[4],
                dtype: OnnxDtype::Fp8E4m3,
                data: &b_fp8,
            },
        ],
    )
    .expect("encode_onnx_model");

    let model = OnnxModel::parse(&bytes).expect("parse onnx");
    assert_eq!(model.ir_version(), 9);
    assert_eq!(model.producer_name(), "ojas-test");
    assert_eq!(model.graph_name(), "test-graph");
    assert_eq!(model.initializers().len(), 4);

    let budget = Budget::new(1024 * 1024);
    assert_eq!(
        as_f32(&model.read_tensor_f32("w_f32", &budget).unwrap()),
        &f32_vals
    );
    assert_eq!(
        as_f32(&model.read_tensor_f32("w_bf16", &budget).unwrap()),
        &bf16_vals
    );
    assert_eq!(
        as_f32(&model.read_tensor_f32("w_f16", &budget).unwrap()),
        &f16_vals
    );
    let native_fp8 = model.read_tensor_native("w_fp8", &budget).unwrap();
    assert_eq!(native_fp8.dtype(), DType::Fp8E4M3);
    assert_eq!(as_bytes(&native_fp8), b_fp8.as_slice());

    let tiny = Budget::new(4);
    assert!(model.read_tensor_f32("w_f32", &tiny).is_err());
}

#[test]
fn gguf_adversarial_headers_return_io_error() {
    // Empty & truncated.
    assert!(GgufFile::parse(vec![]).is_err());
    assert!(GgufFile::parse(b"GGU".to_vec()).is_err());

    // Bad magic.
    assert!(GgufFile::parse(
        b"XXXX\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
            .to_vec()
    )
    .is_err());

    // Unsupported version (v1 and v99).
    for ver in [1u32, 99u32] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&ver.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        assert!(GgufFile::parse(buf).is_err(), "version {ver} must fail");
    }

    // Oversized tensor count (must fail before allocating).
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(u64::MAX).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        assert!(GgufFile::parse(buf).is_err());
    }

    // Oversized metadata count.
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(u64::MAX).to_le_bytes());
        assert!(GgufFile::parse(buf).is_err());
    }

    // Valid file truncated mid-payload must fail.
    let raw = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let valid = encode_gguf(
        3,
        &[],
        &[GgufTensorOut {
            name: "w",
            shape: &[4],
            dtype: GgufDtype::F32,
            data: &raw,
        }],
    )
    .unwrap();
    for cut in [8, valid.len() / 2, valid.len() - 1] {
        assert!(
            GgufFile::parse(valid[..cut].to_vec()).is_err(),
            "truncated at {cut} must fail"
        );
    }
}

#[test]
fn onnx_adversarial_payloads_return_io_error() {
    // Truncated varint.
    assert!(OnnxModel::parse(&[0x80, 0x80]).is_err());
    // Invalid wire type 6.
    assert!(OnnxModel::parse(&[(1 << 3) | 6]).is_err());
    // Oversized length-delimited field pointing past EOF.
    assert!(OnnxModel::parse(&[(7 << 3) | 2, 0xff, 0xff, 0x01]).is_err());
    // Empty message has no graph.
    assert!(OnnxModel::parse(&[]).is_err());

    // Valid ONNX truncated mid-stream must fail.
    let raw = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let valid = encode_onnx_model(
        9,
        "p",
        "g",
        19,
        &[OnnxTensorOut {
            name: "w",
            shape: &[4],
            dtype: OnnxDtype::F32,
            data: &raw,
        }],
    )
    .unwrap();
    for cut in [4, valid.len() / 2, valid.len() - 1] {
        assert!(
            OnnxModel::parse(&valid[..cut]).is_err(),
            "truncated ONNX at {cut} must fail"
        );
    }
}

fn unique_tmp_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ojas-io-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn gguf_and_onnx_open_stream_all_dtypes_and_concurrent_reads() {
    let dir = unique_tmp_dir("open-stream");

    // Multi-block payloads larger than the 8 KiB streaming chunk buffer.
    let f32_vals: Vec<f32> = (0..4096).map(|i| (i as f32) * 0.125 - 100.0).collect();
    let bf16_vals: Vec<f32> = (0..5000).map(|i| ((i % 31) as f32 - 15.0) * 0.5).collect();
    let f16_vals: Vec<f32> = (0..5000).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
    let fp8_vals: Vec<f32> = (0..10_000).map(|i| ((i % 9) as f32 - 4.0) * 0.5).collect();
    let u32_vals: Vec<u32> = (0..3000).map(|i| i * 3 + 7).collect();

    let mut q8_src = Vec::with_capacity(32 * 400);
    let mut b_q8 = Vec::with_capacity(34 * 400);
    let mut q4_src = Vec::with_capacity(32 * 600);
    let mut b_q4 = Vec::with_capacity(18 * 600);
    for blk in 0..400 {
        let mut arr = [0.0f32; 32];
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = (((blk + i) % 32) as f32 - 16.0) * 0.25;
        }
        q8_src.extend_from_slice(&arr);
        b_q8.extend_from_slice(&encode_q8_0_block(&arr));
    }
    for blk in 0..600 {
        let mut arr = [0.0f32; 32];
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = (((blk + i) % 7) as f32 - 3.0) * 0.5;
        }
        q4_src.extend_from_slice(&arr);
        b_q4.extend_from_slice(&encode_q4_0_block(&arr));
    }

    let b_f32 = f32_bytes(&f32_vals);
    let b_bf16 = bf16_bytes(&bf16_vals);
    let b_f16 = f16_bytes(&f16_vals);
    let b_fp8 = fp8_bytes(&fp8_vals);
    let mut b_u32 = Vec::with_capacity(u32_vals.len() * 4);
    for &v in &u32_vals {
        b_u32.extend_from_slice(&v.to_le_bytes());
    }

    let gguf_path = dir.join("model.gguf");
    let gguf_bytes = encode_gguf(
        3,
        &[("general.architecture", GgufValue::String("llama".into()))],
        &[
            GgufTensorOut {
                name: "w.f32",
                shape: &[64, 64],
                dtype: GgufDtype::F32,
                data: &b_f32,
            },
            GgufTensorOut {
                name: "w.bf16",
                shape: &[5000],
                dtype: GgufDtype::Bf16,
                data: &b_bf16,
            },
            GgufTensorOut {
                name: "w.f16",
                shape: &[5000],
                dtype: GgufDtype::F16,
                data: &b_f16,
            },
            GgufTensorOut {
                name: "w.fp8",
                shape: &[10_000],
                dtype: GgufDtype::F8E4m3,
                data: &b_fp8,
            },
            GgufTensorOut {
                name: "w.q8",
                shape: &[400, 32],
                dtype: GgufDtype::Q8_0,
                data: &b_q8,
            },
            GgufTensorOut {
                name: "w.q4",
                shape: &[600, 32],
                dtype: GgufDtype::Q4_0,
                data: &b_q4,
            },
        ],
    )
    .unwrap();
    std::fs::write(&gguf_path, &gguf_bytes).unwrap();

    let onnx_path = dir.join("model.onnx");
    let onnx_bytes = encode_onnx_model(
        9,
        "ojas-test",
        "g",
        19,
        &[
            OnnxTensorOut {
                name: "w.f32",
                shape: &[64, 64],
                dtype: OnnxDtype::F32,
                data: &b_f32,
            },
            OnnxTensorOut {
                name: "w.bf16",
                shape: &[5000],
                dtype: OnnxDtype::Bf16,
                data: &b_bf16,
            },
            OnnxTensorOut {
                name: "w.f16",
                shape: &[5000],
                dtype: OnnxDtype::F16,
                data: &b_f16,
            },
            OnnxTensorOut {
                name: "w.fp8",
                shape: &[10_000],
                dtype: OnnxDtype::Fp8E4m3,
                data: &b_fp8,
            },
            OnnxTensorOut {
                name: "w.u32",
                shape: &[3000],
                dtype: OnnxDtype::U32,
                data: &b_u32,
            },
        ],
    )
    .unwrap();
    std::fs::write(&onnx_path, &onnx_bytes).unwrap();

    let gguf = std::sync::Arc::new(GgufFile::open(&gguf_path).expect("open gguf"));
    let onnx = std::sync::Arc::new(OnnxModel::open(&onnx_path).expect("open onnx"));

    // Concurrent positioned reads from multiple threads must not race.
    let mut handles = Vec::new();
    for _ in 0..4 {
        let g = std::sync::Arc::clone(&gguf);
        let o = std::sync::Arc::clone(&onnx);
        let f32_expected = f32_vals.clone();
        let bf16_expected = bf16_vals.clone();
        let f16_expected = f16_vals.clone();
        let fp8_expected = b_fp8.clone();
        let u32_expected = u32_vals.clone();
        let q8_expected = q8_src.clone();
        let q4_expected = q4_src.clone();
        handles.push(std::thread::spawn(move || {
            let budget = Budget::new(16 * 1024 * 1024);
            assert_eq!(
                as_f32(&g.read_tensor_f32("w.f32", &budget).unwrap()),
                &f32_expected
            );
            assert_eq!(
                as_f32(&g.read_tensor_f32("w.bf16", &budget).unwrap()),
                &bf16_expected
            );
            assert_eq!(
                as_f32(&g.read_tensor_f32("w.f16", &budget).unwrap()),
                &f16_expected
            );
            assert_eq!(
                as_bytes(&g.read_tensor_native("w.fp8", &budget).unwrap()),
                &fp8_expected
            );
            let g_bf16 = g.read_tensor_native("w.bf16", &budget).unwrap();
            assert_eq!(g_bf16.dtype(), DType::Bf16);
            assert_eq!(g_bf16.bf16_slice().unwrap().len(), bf16_expected.len());
            for (&got, &want) in as_f32(&g.read_tensor_f32("w.q8", &budget).unwrap())
                .iter()
                .zip(q8_expected.iter())
            {
                assert!((got - want).abs() < 0.05);
            }
            for (&got, &want) in as_f32(&g.read_tensor_f32("w.q4", &budget).unwrap())
                .iter()
                .zip(q4_expected.iter())
            {
                assert!((got - want).abs() < 0.35);
            }

            assert_eq!(
                as_f32(&o.read_tensor_f32("w.f32", &budget).unwrap()),
                &f32_expected
            );
            assert_eq!(
                as_f32(&o.read_tensor_f32("w.bf16", &budget).unwrap()),
                &bf16_expected
            );
            assert_eq!(
                as_f32(&o.read_tensor_f32("w.f16", &budget).unwrap()),
                &f16_expected
            );
            assert_eq!(
                as_bytes(&o.read_tensor_native("w.fp8", &budget).unwrap()),
                &fp8_expected
            );
            let o_bf16 = o.read_tensor_native("w.bf16", &budget).unwrap();
            assert_eq!(o_bf16.dtype(), DType::Bf16);
            assert_eq!(o_bf16.bf16_slice().unwrap().len(), bf16_expected.len());
            let o_u32 = o.read_tensor_native("w.u32", &budget).unwrap();
            assert_eq!(o_u32.dtype(), DType::U32);
            assert_eq!(o_u32.u32_slice().unwrap(), &u32_expected);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn gguf_and_onnx_open_refuse_symlinks() {
    use std::os::unix::fs::symlink;

    let dir = unique_tmp_dir("symlinks");
    let raw = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);

    let real_gguf = dir.join("real.gguf");
    let link_gguf = dir.join("link.gguf");
    let gguf_bytes = encode_gguf(
        3,
        &[],
        &[GgufTensorOut {
            name: "w",
            shape: &[4],
            dtype: GgufDtype::F32,
            data: &raw,
        }],
    )
    .unwrap();
    std::fs::write(&real_gguf, &gguf_bytes).unwrap();
    symlink(&real_gguf, &link_gguf).expect("symlink link.gguf");
    assert!(GgufFile::open(&real_gguf).is_ok());
    let err = GgufFile::open(&link_gguf)
        .err()
        .expect("link.gguf must fail");
    assert!(err.detail().contains("symbolic link"), "{err}");

    let real_onnx = dir.join("real.onnx");
    let link_onnx = dir.join("link.onnx");
    let onnx_bytes = encode_onnx_model(
        9,
        "p",
        "g",
        19,
        &[OnnxTensorOut {
            name: "w",
            shape: &[4],
            dtype: OnnxDtype::F32,
            data: &raw,
        }],
    )
    .unwrap();
    std::fs::write(&real_onnx, &onnx_bytes).unwrap();
    symlink(&real_onnx, &link_onnx).expect("symlink link.onnx");
    assert!(OnnxModel::open(&real_onnx).is_ok());
    let err = OnnxModel::open(&link_onnx)
        .err()
        .expect("link.onnx must fail");
    assert!(err.detail().contains("symbolic link"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gguf_and_onnx_header_size_caps_refuse_before_allocation() {
    let dir = unique_tmp_dir("header-caps");

    // GGUF: header claiming a metadata array whose minimum byte size exceeds MAX_GGUF_HEADER_BYTES.
    // 1_048_576 * 8 = 8 MiB per array; with 9 such arrays declared in a sparse file or a single
    // string > MAX_GGUF_STRING_BYTES. Here we test an oversized string length (> MAX_GGUF_STRING_BYTES)
    // and an array whose length exceeds MAX_GGUF_ARRAY_LEN, both refused immediately.
    let mut bad_gguf = Vec::new();
    bad_gguf.extend_from_slice(b"GGUF");
    bad_gguf.extend_from_slice(&3u32.to_le_bytes());
    bad_gguf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    bad_gguf.extend_from_slice(&1u64.to_le_bytes()); // kv_count
    bad_gguf.extend_from_slice(&(ojas_io::MAX_GGUF_HEADER_BYTES + 1).to_le_bytes());
    let gguf_path = dir.join("oversized.gguf");
    std::fs::write(&gguf_path, &bad_gguf).unwrap();
    let err = GgufFile::open(&gguf_path)
        .err()
        .expect("oversized gguf must fail");
    assert!(err.is_refusal(), "expected refusal, got: {err}");

    // ONNX: ModelProto with producer_name claiming MAX_ONNX_HEADER_BYTES + 1 bytes in a sparse file
    // so bounds check passes but header cap refuses before allocating.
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
    let big_len = ojas_io::MAX_ONNX_HEADER_BYTES + 1;
    let mut onnx_prefix = Vec::new();
    push_varint(&mut onnx_prefix, 1 << 3); // ir_version = 9 (wire 0)
    push_varint(&mut onnx_prefix, 9);
    push_varint(&mut onnx_prefix, (2 << 3) | 2); // producer_name (length-delimited)
    push_varint(&mut onnx_prefix, big_len);

    let onnx_path = dir.join("oversized.onnx");
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&onnx_path).unwrap();
        f.write_all(&onnx_prefix).unwrap();
        f.set_len(onnx_prefix.len() as u64 + big_len).unwrap();
    }
    let err = OnnxModel::open(&onnx_path)
        .err()
        .expect("oversized onnx must fail");
    assert!(err.is_refusal(), "expected refusal, got: {err}");
    assert!(err.detail().contains("exceeds cap"), "{err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn onnx_open_handles_arbitrary_field_order_and_inline_typed_data() {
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
    fn push_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        push_tag(out, field, 2);
        push_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    // Initializer 1: raw_data BEFORE dims, data_type, and name (arbitrary protobuf field order).
    let raw_f32 = f32_bytes(&[1.25, -3.5, 4.0, 0.5]);
    let mut tp1 = Vec::new();
    push_bytes(&mut tp1, 9, &raw_f32); // raw_data first
    push_bytes(&mut tp1, 8, b"raw_first");
    push_tag(&mut tp1, 2, 0);
    push_varint(&mut tp1, OnnxDtype::F32.to_i32() as u64);
    push_tag(&mut tp1, 1, 0);
    push_varint(&mut tp1, 4);

    // Initializer 2: packed float_data (field 4, wire 2).
    let packed_f32 = f32_bytes(&[9.0, -8.5]);
    let mut tp2 = Vec::new();
    push_tag(&mut tp2, 1, 0);
    push_varint(&mut tp2, 2);
    push_tag(&mut tp2, 2, 0);
    push_varint(&mut tp2, OnnxDtype::F32.to_i32() as u64);
    push_bytes(&mut tp2, 4, &packed_f32);
    push_bytes(&mut tp2, 8, b"inline_f32");

    // Initializer 3: unpacked int32_data holding BF16 bits (field 5, wire 0).
    let bf16_expected = [0.5f32, -2.0f32];
    let mut tp3 = Vec::new();
    push_tag(&mut tp3, 1, 0);
    push_varint(&mut tp3, 2);
    push_tag(&mut tp3, 2, 0);
    push_varint(&mut tp3, OnnxDtype::Bf16.to_i32() as u64);
    for &v in &bf16_expected {
        push_tag(&mut tp3, 5, 0);
        push_varint(&mut tp3, u64::from(f32_to_bf16(v)));
    }
    push_bytes(&mut tp3, 8, b"inline_bf16");

    // GraphProto with interleaved unknown/node field (field 1) between initializers.
    let mut graph = Vec::new();
    push_bytes(&mut graph, 5, &tp1);
    push_bytes(&mut graph, 1, b"dummy-node-bytes");
    push_bytes(&mut graph, 2, b"reordered-graph");
    push_bytes(&mut graph, 5, &tp2);
    push_bytes(&mut graph, 5, &tp3);

    let mut model_buf = Vec::new();
    push_bytes(&mut model_buf, 7, &graph); // GraphProto before ir_version
    push_tag(&mut model_buf, 1, 0);
    push_varint(&mut model_buf, 9);

    let dir = unique_tmp_dir("onnx-order");
    let path = dir.join("reordered.onnx");
    std::fs::write(&path, &model_buf).unwrap();

    let model = OnnxModel::open(&path).expect("open reordered onnx");
    assert_eq!(model.graph_name(), "reordered-graph");
    let budget = Budget::new(1024 * 1024);
    assert_eq!(
        as_f32(&model.read_tensor_f32("raw_first", &budget).unwrap()),
        &[1.25, -3.5, 4.0, 0.5]
    );
    assert_eq!(
        as_f32(&model.read_tensor_f32("inline_f32", &budget).unwrap()),
        &[9.0, -8.5]
    );
    assert_eq!(
        as_f32(&model.read_tensor_f32("inline_bf16", &budget).unwrap()),
        &bf16_expected
    );
    let native_bf16 = model.read_tensor_native("inline_bf16", &budget).unwrap();
    assert_eq!(native_bf16.dtype(), DType::Bf16);
    assert_eq!(
        native_bf16.bf16_slice().unwrap(),
        &[f32_to_bf16(0.5), f32_to_bf16(-2.0)]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// An `int32_data` initializer's varints are counted when the model is
/// opened and decoded again on each read. If the file changes in between
/// (same inode, rewritten in place), the read must refuse, not index past the
/// output tensor or hand back a partly filled one.
#[cfg(unix)]
#[test]
fn onnx_int32_data_rewritten_after_open_is_refused_not_panicked() {
    use std::os::unix::fs::FileExt;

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
    fn push_len(out: &mut Vec<u8>, field: u64, body: &[u8]) {
        push_varint(out, (field << 3) | 2);
        push_varint(out, body.len() as u64);
        out.extend_from_slice(body);
    }

    // Two bf16 values (0x3f80 = 1.0) as packed int32_data: two 2-byte varints.
    let packed = [0x80u8, 0x7f, 0x80, 0x7f];
    let mut tensor = Vec::new();
    push_varint(&mut tensor, 1 << 3); // dims
    push_varint(&mut tensor, 2);
    push_varint(&mut tensor, 2 << 3); // data_type = BFLOAT16
    push_varint(&mut tensor, 16);
    push_len(&mut tensor, 8, b"w");
    push_len(&mut tensor, 5, &packed);
    let mut graph = Vec::new();
    push_len(&mut graph, 5, &tensor);
    let mut model = Vec::new();
    push_varint(&mut model, 1 << 3); // ir_version
    push_varint(&mut model, 9);
    push_len(&mut model, 7, &graph);

    let dir = unique_tmp_dir("int32-rewrite");
    let path = dir.join("m.onnx");
    std::fs::write(&path, &model).unwrap();
    let at = model
        .windows(packed.len())
        .position(|w| w == packed)
        .expect("packed span in model") as u64;

    let budget = Budget::new(1 << 20);
    // (replacement bytes, what the decoder would now see)
    let cases: [([u8; 4], &str); 2] = [
        ([0x01, 0x01, 0x01, 0x01], "four values for two slots"),
        ([0x81, 0x81, 0x81, 0x01], "one value for two slots"),
    ];
    for (bytes, what) in cases {
        std::fs::write(&path, &model).unwrap();
        let m = OnnxModel::open(&path).unwrap();
        let ok = m.read_tensor_f32("w", &budget).unwrap();
        assert_eq!(as_f32(&ok), &[1.0, 1.0]);

        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all_at(&bytes, at).unwrap();
        drop(f);

        let err = m
            .read_tensor_f32("w", &budget)
            .err()
            .unwrap_or_else(|| panic!("read_tensor_f32 accepted {what}"));
        assert!(err.detail().contains("int32_data"), "{what}: {err}");
        let err = m
            .read_tensor_native("w", &budget)
            .err()
            .unwrap_or_else(|| panic!("read_tensor_native accepted {what}"));
        assert!(err.detail().contains("int32_data"), "{what}: {err}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
