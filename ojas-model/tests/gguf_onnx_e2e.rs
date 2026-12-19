//! End-to-end tests for safe-Rust GGUF quantized model execution (`Q4_K`, `Q6_K`,
//! `Q8_0`) and ONNX graph lowering & execution across `CpuBackend` and `WgpuBackend`,
//! including fail-closed zero-allocation validation on unsupported ops and cycles.

use std::collections::BTreeMap;

use ojas_core::{quantize_q4_k_block, quantize_q6_k_block, Budget, Numerics, Tensor, QK_K};
use ojas_cpu::CpuBackend;
use ojas_io::gguf_quant::{encode_gguf, GgufFile, GgufTensorOut, GgufType, GgufValue};
use ojas_io::onnx_graph::{
    encode_onnx, OnnxAttr, OnnxDType, OnnxError, OnnxGraph, OnnxModel, OnnxNode, OnnxTensor,
    OnnxValueInfo,
};
use ojas_model::{GgufFeedForward, OnnxLowerError, OnnxProgram};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        })
        .collect()
}

fn pack_q4k_matrix(rows: usize, cols: usize, data: &[f32]) -> Vec<u8> {
    assert_eq!(cols % QK_K, 0);
    let mut out = Vec::new();
    for r in 0..rows {
        for blk in 0..(cols / QK_K) {
            let start = r * cols + blk * QK_K;
            let arr: &[f32; QK_K] = data[start..start + QK_K].try_into().unwrap();
            out.extend_from_slice(&quantize_q4_k_block(arr).unwrap());
        }
    }
    out
}

fn pack_q6k_matrix(rows: usize, cols: usize, data: &[f32]) -> Vec<u8> {
    assert_eq!(cols % QK_K, 0);
    let mut out = Vec::new();
    for r in 0..rows {
        for blk in 0..(cols / QK_K) {
            let start = r * cols + blk * QK_K;
            let arr: &[f32; QK_K] = data[start..start + QK_K].try_into().unwrap();
            out.extend_from_slice(&quantize_q6_k_block(arr).unwrap());
        }
    }
    out
}

#[test]
fn gguf_q4k_q6k_feedforward_runs_end_to_end_on_cpu() {
    let d_model = 256usize;
    let d_hidden = 256usize;
    let norm = vec![1.0f32; d_model];
    let gate_f32 = det_vec(d_hidden * d_model, 11, 0.25);
    let up_f32 = det_vec(d_hidden * d_model, 22, 0.25);
    let down_f32 = det_vec(d_model * d_hidden, 33, 0.25);

    let norm_bytes: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gate_q4k = pack_q4k_matrix(d_hidden, d_model, &gate_f32);
    let up_q6k = pack_q6k_matrix(d_hidden, d_model, &up_f32);
    let down_q4k = pack_q4k_matrix(d_model, d_hidden, &down_f32);

    let bytes = encode_gguf(
        &[("general.architecture", GgufValue::String("llama".into()))],
        &[
            GgufTensorOut {
                name: "norm.weight",
                shape: &[d_model],
                ggml_type: GgufType::F32,
                data: &norm_bytes,
            },
            GgufTensorOut {
                name: "gate.weight",
                shape: &[d_hidden, d_model],
                ggml_type: GgufType::Q4K,
                data: &gate_q4k,
            },
            GgufTensorOut {
                name: "up.weight",
                shape: &[d_hidden, d_model],
                ggml_type: GgufType::Q6K,
                data: &up_q6k,
            },
            GgufTensorOut {
                name: "down.weight",
                shape: &[d_model, d_hidden],
                ggml_type: GgufType::Q4K,
                data: &down_q4k,
            },
        ],
    )
    .unwrap();

    let gf = GgufFile::parse(bytes).unwrap();
    let budget = Budget::new(64 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let ffn = GgufFeedForward::load(cpu, &gf, 1e-5).unwrap();

    let x_vals = det_vec(2 * d_model, 99, 0.5);
    let x = Tensor::from_f32(&x_vals, &[2, d_model], &budget).unwrap();
    let y = ffn.forward(&x).unwrap();
    assert_eq!(y.shape(), &[2, d_model]);
    let y_vals = y.to_f32_vec().unwrap();
    assert!(y_vals.iter().all(|v| v.is_finite()));

    // Verify deterministic repeatability.
    let y2 = ffn.forward(&x).unwrap();
    assert_eq!(y_vals, y2.to_f32_vec().unwrap());
}

#[test]
fn onnx_lowering_executes_transformer_mlp_and_fails_closed_before_allocation() {
    let d_in = 8usize;
    let d_mid = 16usize;
    let d_out = 6usize;

    let mut initializers = BTreeMap::new();
    initializers.insert(
        "ln_w".into(),
        OnnxTensor::from_f32("ln_w", vec![d_in], &vec![1.0; d_in]),
    );
    initializers.insert(
        "ln_b".into(),
        OnnxTensor::from_f32("ln_b", vec![d_in], &vec![0.0; d_in]),
    );
    initializers.insert(
        "W1".into(),
        OnnxTensor::from_f32("W1", vec![d_in, d_mid], &det_vec(d_in * d_mid, 10, 0.3)),
    );
    initializers.insert(
        "B1".into(),
        OnnxTensor::from_f32("B1", vec![d_mid], &det_vec(d_mid, 11, 0.1)),
    );
    initializers.insert(
        "W2".into(),
        OnnxTensor::from_f32("W2", vec![d_out, d_mid], &det_vec(d_out * d_mid, 12, 0.3)),
    );

    let mut gemm_attrs = BTreeMap::new();
    gemm_attrs.insert("transB".into(), OnnxAttr::Int(1));

    let model = OnnxModel {
        ir_version: 9,
        opset_version: 17,
        graph: OnnxGraph {
            name: "mlp".into(),
            inputs: vec![OnnxValueInfo {
                name: "X".into(),
                dtype: OnnxDType::Float,
                shape: vec![2, d_in],
            }],
            outputs: vec![OnnxValueInfo {
                name: "Y".into(),
                dtype: OnnxDType::Float,
                shape: vec![2, d_out],
            }],
            initializers,
            nodes: vec![
                OnnxNode {
                    name: "ln".into(),
                    op_type: "LayerNormalization".into(),
                    inputs: vec!["X".into(), "ln_w".into(), "ln_b".into()],
                    outputs: vec!["H0".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    name: "fc1".into(),
                    op_type: "MatMul".into(),
                    inputs: vec!["H0".into(), "W1".into()],
                    outputs: vec!["H1".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    name: "b1".into(),
                    op_type: "Add".into(),
                    inputs: vec!["H1".into(), "B1".into()],
                    outputs: vec!["H2".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    name: "act".into(),
                    op_type: "Gelu".into(),
                    inputs: vec!["H2".into()],
                    outputs: vec!["H3".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    name: "fc2".into(),
                    op_type: "Gemm".into(),
                    inputs: vec!["H3".into(), "W2".into()],
                    outputs: vec!["Y".into()],
                    attrs: gemm_attrs,
                },
            ],
        },
    };

    // Round-trip through real ONNX protobuf wire bytes.
    let wire = encode_onnx(&model);
    let parsed = OnnxModel::parse(&wire).unwrap();

    let budget = Budget::new(32 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let prog = OnnxProgram::lower(cpu, &parsed).unwrap();

    let x_vals = det_vec(2 * d_in, 77, 1.0);
    let x = Tensor::from_f32(&x_vals, &[2, d_in], &budget).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert("X".into(), x);
    let out = prog.run(&inputs).unwrap();
    let y = out.get("Y").unwrap();
    assert_eq!(y.shape(), &[2, d_out]);
    assert!(y.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

    // Unsupported custom op must fail closed with ZERO bytes allocated on backend budget.
    let mut bad_model = parsed.clone();
    bad_model.graph.nodes[3].op_type = "CustomPythonOp".into();
    let fail_budget = Budget::new(32 << 20);
    let before = fail_budget.live_bytes().unwrap();
    let fail_cpu = CpuBackend::new(fail_budget.clone()).with_numerics(Numerics::Exact);
    let err = match OnnxProgram::lower(fail_cpu, &bad_model) {
        Ok(_) => panic!("expected UnsupportedOp"),
        Err(e) => e,
    };
    assert!(
        matches!(err, OnnxLowerError::UnsupportedOp { ref op_type, .. } if op_type == "CustomPythonOp"),
        "expected UnsupportedOp, got {err:?}"
    );
    assert_eq!(
        fail_budget.live_bytes().unwrap(),
        before,
        "unsupported ONNX graph must not allocate device memory"
    );

    // Cyclic ONNX graph is rejected at parse time.
    let mut cyc = parsed;
    cyc.graph.nodes[0].inputs[0] = "H1".into();
    let cyc_wire = encode_onnx(&cyc);
    assert!(matches!(
        OnnxModel::parse(&cyc_wire),
        Err(OnnxError::CyclicGraph(_))
    ));
}
