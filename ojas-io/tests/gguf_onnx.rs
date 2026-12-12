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
        HostSlice::Fp8E4m3(s) => s,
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
    assert_eq!(t_fp8_native.dtype(), DType::Fp8E4m3);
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
    assert_eq!(native_fp8.dtype(), DType::Fp8E4m3);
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
