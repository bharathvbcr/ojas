//! In-process mock PJRT C API plugin (`#[repr(C)] PjrtApi`) and unit test suite.
//!
//! Exercises the exact `PJRT_Api` C ABI vtable without requiring `libtpu.so`
//! or `libneuronpjrt.so`. Parses and executes the StableHLO MLIR modules
//! emitted by [`crate::StableHloModule`] and [`crate::StableHloGraph`] using
//! `ojas_cpu::CpuBackend` as the numerical reference inside the mock device.

#![allow(unsafe_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_char;
use std::ptr;
use std::slice;

use ojas_core::{
    BackendCore, BackendFloat, BackendId, BackendInt, BackendModule, Budget, CeChunk, DType,
    MuonNs5Config, Ns5Precision, Numerics, OjasError, Tensor,
};
use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
use ojas_data::TokenBin;
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryProbe, MemoryReport};
use ojas_model::{
    bind, forward_logits, forward_loss, init_params, ActivationCheckpoint, Eval, ModelSpec, Rope,
    TrainConfig, Trainer,
};

use crate::backend::PjrtBackend;
use crate::error::{pjrt_error_to_ojas, PjrtErrorCode};
use crate::ffi::{
    PjrtApi, PjrtApiVersion, PjrtBuffer, PjrtBufferDestroyArgs, PjrtBufferOnDeviceSizeInBytesArgs,
    PjrtBufferToHostBufferArgs, PjrtBufferType, PjrtClient, PjrtClientAddressableDevicesArgs,
    PjrtClientBufferFromHostBufferArgs, PjrtClientCompileArgs, PjrtClientCreateArgs,
    PjrtClientDestroyArgs, PjrtClientHandle, PjrtDevice, PjrtDeviceMemoryStatsArgs, PjrtError,
    PjrtErrorDestroyArgs, PjrtErrorGetCodeArgs, PjrtErrorMessageArgs, PjrtEvent,
    PjrtEventAwaitArgs, PjrtEventDestroyArgs, PjrtLoadedExecutable,
    PjrtLoadedExecutableDestroyArgs, PjrtLoadedExecutableExecuteArgs, PjrtTarget,
};
use crate::graph::StableHloGraph;

// ---------------------------------------------------------------------------
// Mock PJRT runtime objects behind opaque C pointers
// ---------------------------------------------------------------------------

struct MockError {
    code: i32,
    message: String,
}

struct MockDevice {
    bytes_limit: i64,
    bytes_in_use: i64,
}

struct MockClient {
    devices: Vec<*mut PjrtDevice>,
    cpu: CpuBackend,
}

struct MockBuffer {
    tensor: Tensor,
    bytes: Vec<u8>,
}

struct ParsedOp {
    ojas_op: String,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    attrs: HashMap<String, String>,
}

struct MockExecutable {
    arg_specs: Vec<(usize, Vec<usize>)>,
    ops: Vec<ParsedOp>,
    results: Vec<usize>,
}

struct MockEvent {
    error: Option<(i32, String)>,
}

thread_local! {
    static INJECTED_EVENT_ERROR: RefCell<Option<(i32, String)>> = const { RefCell::new(None) };
}

fn make_error(code: PjrtErrorCode, msg: impl Into<String>) -> *mut PjrtError {
    Box::into_raw(Box::new(MockError {
        code: code as i32,
        message: msg.into(),
    })) as *mut PjrtError
}

fn dtype_from_pjrt(ty: PjrtBufferType) -> Result<DType, String> {
    match ty {
        PjrtBufferType::F32 => Ok(DType::F32),
        PjrtBufferType::U32 => Ok(DType::U32),
        PjrtBufferType::Bf16 => Ok(DType::Bf16),
        PjrtBufferType::F16 => Ok(DType::F16),
        PjrtBufferType::Invalid => Err("invalid PJRT buffer type".to_string()),
    }
}

fn tensor_to_raw_bytes(t: &Tensor) -> Vec<u8> {
    match t.dtype() {
        DType::F32 => {
            let vals = t.to_f32_vec().unwrap();
            let mut out = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        DType::U32 => {
            let vals = t.to_u32_vec().unwrap();
            let mut out = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        other => panic!("unexpected dtype {other:?} in mock_pjrt"),
    }
}

fn bytes_to_tensor(budget: &Budget, bytes: &[u8], shape: Vec<usize>, dtype: DType) -> Tensor {
    match dtype {
        DType::F32 => {
            let vals: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Tensor::from_f32(&vals, &shape, budget).unwrap()
        }
        DType::U32 => {
            let vals: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Tensor::from_u32(&vals, &shape, budget).unwrap()
        }
        other => panic!("unexpected dtype {other:?} in mock_pjrt"),
    }
}

fn parse_mlir_shape(ty: &str) -> Vec<usize> {
    let inner = ty
        .trim()
        .strip_prefix("tensor<")
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or("");
    let parts: Vec<&str> = inner.split('x').collect();
    if parts.len() <= 1 {
        return vec![];
    }
    parts[..parts.len() - 1]
        .iter()
        .filter_map(|p| p.parse::<usize>().ok())
        .collect()
}

/// Parse the StableHLO MLIR module emitted by [`crate::StableHloModule::emit_mlir`].
fn parse_mlir(code: &str) -> Result<MockExecutable, String> {
    let mut arg_specs = Vec::new();
    let mut ops = Vec::new();
    let mut results = Vec::new();
    for raw_line in code.lines() {
        let line = raw_line.trim();
        if line.starts_with("func.func @main(") {
            let after = line.trim_start_matches("func.func @main(");
            let params_part = after.split(") -> ").next().unwrap_or("");
            for tok in params_part.split(',') {
                let tok = tok.trim();
                if tok.is_empty() {
                    continue;
                }
                if let Some((name, ty)) = tok.split_once(':') {
                    let id: usize = name
                        .trim()
                        .strip_prefix("%v")
                        .ok_or_else(|| format!("bad arg name {name}"))?
                        .parse()
                        .map_err(|_| format!("bad arg id {name}"))?;
                    arg_specs.push((id, parse_mlir_shape(ty)));
                }
            }
        } else if line.starts_with("return ") {
            let body = line.trim_start_matches("return ");
            let vals_part = body.split(" : ").next().unwrap_or("");
            for tok in vals_part.split(',') {
                let tok = tok.trim();
                if let Some(num) = tok.strip_prefix("%v") {
                    let id: usize = num.parse().map_err(|_| format!("bad return id {tok}"))?;
                    results.push(id);
                }
            }
        } else if line.starts_with("%v") && line.contains(" = \"") {
            let (lhs, rhs) = line
                .split_once(" = \"")
                .ok_or_else(|| format!("malformed op line: {line}"))?;
            let mut outputs = Vec::new();
            for tok in lhs.split(',') {
                let tok = tok.trim();
                let id: usize = tok
                    .strip_prefix("%v")
                    .ok_or_else(|| format!("bad output id {tok}"))?
                    .parse()
                    .map_err(|_| format!("bad output num {tok}"))?;
                outputs.push(id);
            }
            let after_op = rhs
                .split_once("\"(")
                .ok_or_else(|| format!("missing args in {line}"))?
                .1;
            let (args_part, after_args) = after_op
                .split_once(") {")
                .ok_or_else(|| format!("missing attrs in {line}"))?;
            let mut inputs = Vec::new();
            for tok in args_part.split(',') {
                let tok = tok.trim();
                if let Some(num) = tok.strip_prefix("%v") {
                    let id: usize = num.parse().map_err(|_| format!("bad input id {tok}"))?;
                    inputs.push(id);
                }
            }
            let attrs_part = after_args
                .split_once("} :")
                .ok_or_else(|| format!("missing attr close in {line}"))?
                .0;
            let mut attrs = HashMap::new();
            let mut ojas_op = String::new();
            for kv in attrs_part.split(", ") {
                if let Some((k, v)) = kv.split_once(" = ") {
                    let k = k.trim().to_string();
                    let v = v.trim().trim_matches('"').to_string();
                    if k == "ojas_op" {
                        ojas_op = v;
                    } else {
                        attrs.insert(k, v);
                    }
                }
            }
            ops.push(ParsedOp {
                ojas_op,
                inputs,
                outputs,
                attrs,
            });
        }
    }
    if results.is_empty() {
        return Err("StableHLO module has no return values".to_string());
    }
    Ok(MockExecutable {
        arg_specs,
        ops,
        results,
    })
}

fn execute_parsed(
    cpu: &CpuBackend,
    exec: &MockExecutable,
    args: &[Tensor],
) -> Result<Vec<Tensor>, String> {
    let mut vals: HashMap<usize, Tensor> = HashMap::new();
    for ((id, shape), t) in exec.arg_specs.iter().zip(args.iter()) {
        let shaped = if t.shape() == shape.as_slice() {
            t.clone()
        } else {
            t.reshape(shape).map_err(|e| e.to_string())?
        };
        vals.insert(*id, shaped);
    }
    let get = |vals: &HashMap<usize, Tensor>, id: usize| -> Result<Tensor, String> {
        vals.get(&id)
            .cloned()
            .ok_or_else(|| format!("missing SSA value %v{id}"))
    };
    let attr_f32 = |a: &HashMap<String, String>, k: &str| -> f32 {
        a.get(k).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0)
    };
    let attr_f64 = |a: &HashMap<String, String>, k: &str| -> f64 {
        a.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0)
    };
    let attr_usize = |a: &HashMap<String, String>, k: &str| -> usize {
        a.get(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0)
    };
    let attr_opt_u32 = |a: &HashMap<String, String>, k: &str| -> Option<u32> {
        a.get(k).and_then(|v| v.parse::<u32>().ok())
    };
    let attr_opt_window = |a: &HashMap<String, String>| -> Option<usize> {
        let w = attr_usize(a, "window");
        if w == 0 {
            None
        } else {
            Some(w)
        }
    };

    for op in &exec.ops {
        let outs: Vec<Tensor> = match op.ojas_op.as_str() {
            "silu_forward" => vec![cpu
                .silu_forward(&get(&vals, op.inputs[0])?)
                .map_err(|e| e.to_string())?],
            "silu_backward" => vec![cpu
                .silu_backward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "sigmoid_forward" => vec![cpu
                .sigmoid_forward(&get(&vals, op.inputs[0])?)
                .map_err(|e| e.to_string())?],
            "sigmoid_backward" => vec![cpu
                .sigmoid_backward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "mul_forward" => vec![cpu
                .mul_forward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "mul_backward" => {
                let (da, db) = cpu
                    .mul_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                    )
                    .map_err(|e| e.to_string())?;
                vec![da, db]
            }
            "add_forward" | "accumulate_grad" => vec![cpu
                .residual_add_forward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "add_backward" => {
                let g = get(&vals, op.inputs[0])?;
                let (dx, dy) = cpu
                    .residual_add_backward(&g, &g, &g)
                    .map_err(|e| e.to_string())?;
                vec![dx, dy]
            }
            "scale_forward" | "scale_grad" => {
                let s = attr_f32(&op.attrs, "scale");
                vec![cpu
                    .scale_forward(&get(&vals, op.inputs[0])?, s)
                    .map_err(|e| e.to_string())?]
            }
            "sum_sq_norm" => {
                let x = get(&vals, op.inputs[0])?;
                let sq: f64 = x
                    .to_f32_vec()
                    .map_err(|e| e.to_string())?
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                vec![Tensor::from_f32(&[sq as f32], &[], cpu.budget()).map_err(|e| e.to_string())?]
            }
            "linear_accumulate" => {
                let raw_acc = get(&vals, op.inputs[0])?;
                let mut acc = Tensor::from_f32(
                    &raw_acc.to_f32_vec().map_err(|e| e.to_string())?,
                    raw_acc.shape(),
                    cpu.budget(),
                )
                .map_err(|e| e.to_string())?;
                cpu.linear_accumulate(
                    &mut acc,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?;
                vec![acc]
            }
            "permute" => {
                let dims: Vec<usize> = op
                    .attrs
                    .get("permutation")
                    .map(|s| {
                        s.split(',')
                            .filter(|p| !p.is_empty())
                            .map(|p| p.parse::<usize>().unwrap())
                            .collect()
                    })
                    .unwrap_or_default();
                vec![cpu
                    .permute(&get(&vals, op.inputs[0])?, &dims)
                    .map_err(|e| e.to_string())?]
            }
            "reshape" => {
                let shape: Vec<usize> = op
                    .attrs
                    .get("shape")
                    .map(|s| {
                        s.split(',')
                            .filter(|p| !p.is_empty())
                            .map(|p| p.parse::<usize>().unwrap())
                            .collect()
                    })
                    .unwrap_or_default();
                let x = get(&vals, op.inputs[0])?;
                vec![x.reshape(&shape).map_err(|e| e.to_string())?]
            }
            "argmax_rows" => vec![cpu
                .argmax_rows(&get(&vals, op.inputs[0])?)
                .map_err(|e| e.to_string())?],
            "topk_rows" => {
                let k = attr_usize(&op.attrs, "k");
                let (v, i) = cpu
                    .topk_rows(&get(&vals, op.inputs[0])?, k)
                    .map_err(|e| e.to_string())?;
                vec![v, i]
            }
            "embedding_forward" => vec![cpu
                .embedding_forward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "embedding_backward" => {
                vec![cpu
                    .embedding_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                    )
                    .map_err(|e| e.to_string())?]
            }
            "linear_forward" => vec![cpu
                .linear_forward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?)
                .map_err(|e| e.to_string())?],
            "linear_backward" => {
                let (dx, dw) = cpu
                    .linear_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                    )
                    .map_err(|e| e.to_string())?;
                vec![dx, dw]
            }
            "linear_backward_input" => vec![cpu
                .linear_backward_input(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?],
            "linear_backward_weight" => vec![cpu
                .linear_backward_weight(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?],
            "rms_norm_forward" => {
                let eps = attr_f32(&op.attrs, "eps");
                vec![cpu
                    .rms_norm_forward(&get(&vals, op.inputs[0])?, &get(&vals, op.inputs[1])?, eps)
                    .map_err(|e| e.to_string())?]
            }
            "rms_norm_backward" => {
                let eps = attr_f32(&op.attrs, "eps");
                let (dx, dw) = cpu
                    .rms_norm_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        eps,
                    )
                    .map_err(|e| e.to_string())?;
                vec![dx, dw]
            }
            "rope_half_split_forward" => vec![cpu
                .rope_half_split_forward(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?],
            "rope_half_split_backward" => vec![cpu
                .rope_half_split_backward(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?],
            "causal_sdpa_forward" => {
                let w = attr_opt_window(&op.attrs);
                let (y, lse) = cpu
                    .causal_sdpa_forward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        w,
                    )
                    .map_err(|e| e.to_string())?;
                vec![y, lse]
            }
            "causal_sdpa_backward" => {
                let w = attr_opt_window(&op.attrs);
                let (dq, dk, dv) = cpu
                    .causal_sdpa_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        &get(&vals, op.inputs[3])?,
                        &get(&vals, op.inputs[4])?,
                        &get(&vals, op.inputs[5])?,
                        w,
                    )
                    .map_err(|e| e.to_string())?;
                vec![dq, dk, dv]
            }
            "per_head_sigmoid_gate_forward" => vec![cpu
                .per_head_sigmoid_gate_forward(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                    &get(&vals, op.inputs[3])?,
                )
                .map_err(|e| e.to_string())?],
            "per_head_sigmoid_gate_backward" => {
                let g = cpu
                    .per_head_sigmoid_gate_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        &get(&vals, op.inputs[3])?,
                        &get(&vals, op.inputs[4])?,
                    )
                    .map_err(|e| e.to_string())?;
                vec![g.input, g.weight, g.bias, g.attn_out]
            }
            "value_residual_blend_forward" => vec![cpu
                .value_residual_blend_forward(
                    &get(&vals, op.inputs[0])?,
                    &get(&vals, op.inputs[1])?,
                    &get(&vals, op.inputs[2])?,
                )
                .map_err(|e| e.to_string())?],
            "value_residual_blend_backward" => {
                let g = cpu
                    .value_residual_blend_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        &get(&vals, op.inputs[3])?,
                    )
                    .map_err(|e| e.to_string())?;
                vec![g.value, g.value0, g.lambda]
            }
            "cross_entropy_mean_forward" => {
                let ig = attr_opt_u32(&op.attrs, "ignore_index");
                vec![cpu
                    .cross_entropy_mean_forward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        ig,
                    )
                    .map_err(|e| e.to_string())?]
            }
            "cross_entropy_mean_backward" => {
                let ig = attr_opt_u32(&op.attrs, "ignore_index");
                vec![cpu
                    .cross_entropy_mean_backward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        ig,
                    )
                    .map_err(|e| e.to_string())?]
            }
            "adamw_step" => {
                let p = get(&vals, op.inputs[0])?;
                let g = get(&vals, op.inputs[1])?;
                let m = get(&vals, op.inputs[2])?;
                let v = get(&vals, op.inputs[3])?;
                let lr = attr_f64(&op.attrs, "lr");
                let wd = attr_f64(&op.attrs, "wd");
                let b1 = attr_f64(&op.attrs, "b1");
                let b2 = attr_f64(&op.attrs, "b2");
                let eps = attr_f64(&op.attrs, "eps");
                let bc1 = attr_f64(&op.attrs, "bc1");
                let bc2 = attr_f64(&op.attrs, "bc2");
                let mut p_s = p.to_f32_vec().map_err(|e| e.to_string())?;
                let g_s = g.to_f32_vec().map_err(|e| e.to_string())?;
                let mut m_s = m.to_f32_vec().map_err(|e| e.to_string())?;
                let mut v_s = v.to_f32_vec().map_err(|e| e.to_string())?;
                for i in 0..p_s.len() {
                    let gi = g_s[i] as f64;
                    let mi = b1 * (m_s[i] as f64) + (1.0 - b1) * gi;
                    let vi = b2 * (v_s[i] as f64) + (1.0 - b2) * gi * gi;
                    m_s[i] = mi as f32;
                    v_s[i] = vi as f32;
                    let m_hat = mi / bc1;
                    let v_hat = vi / bc2;
                    let pi = (p_s[i] as f64) * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
                    p_s[i] = pi as f32;
                }
                let np =
                    Tensor::from_f32(&p_s, p.shape(), cpu.budget()).map_err(|e| e.to_string())?;
                let nm =
                    Tensor::from_f32(&m_s, m.shape(), cpu.budget()).map_err(|e| e.to_string())?;
                let nv =
                    Tensor::from_f32(&v_s, v.shape(), cpu.budget()).map_err(|e| e.to_string())?;
                vec![np, nm, nv]
            }
            "muon_ns5_step" => {
                let raw_p = get(&vals, op.inputs[0])?;
                let mut p = Tensor::from_f32(
                    &raw_p.to_f32_vec().map_err(|e| e.to_string())?,
                    raw_p.shape(),
                    cpu.budget(),
                )
                .map_err(|e| e.to_string())?;
                let g = get(&vals, op.inputs[1])?;
                let raw_m = get(&vals, op.inputs[2])?;
                let mut m = Tensor::from_f32(
                    &raw_m.to_f32_vec().map_err(|e| e.to_string())?,
                    raw_m.shape(),
                    cpu.budget(),
                )
                .map_err(|e| e.to_string())?;
                let cfg = MuonNs5Config {
                    lr: attr_f64(&op.attrs, "lr"),
                    momentum: attr_f64(&op.attrs, "momentum"),
                    weight_decay: attr_f64(&op.attrs, "wd"),
                    nesterov: op
                        .attrs
                        .get("nesterov")
                        .map(|v| v == "true")
                        .unwrap_or(true),
                    ns5: Ns5Precision::F32,
                };
                cpu.muon_ns5_step(&mut p, &g, &mut m, cfg)
                    .map_err(|e| e.to_string())?;
                vec![p, m]
            }
            "cached_attention_forward" => {
                let kv_len = attr_usize(&op.attrs, "kv_len");
                let w = attr_opt_window(&op.attrs);
                vec![cpu
                    .cached_attention_forward(
                        &get(&vals, op.inputs[0])?,
                        &get(&vals, op.inputs[1])?,
                        &get(&vals, op.inputs[2])?,
                        kv_len,
                        w,
                    )
                    .map_err(|e| e.to_string())?]
            }
            "kv_cache_write" => {
                let raw_c = get(&vals, op.inputs[0])?;
                let mut cache = Tensor::from_f32(
                    &raw_c.to_f32_vec().map_err(|e| e.to_string())?,
                    raw_c.shape(),
                    cpu.budget(),
                )
                .map_err(|e| e.to_string())?;
                let src = get(&vals, op.inputs[1])?;
                let at = attr_usize(&op.attrs, "at");
                cpu.kv_cache_write(&mut cache, &src, at)
                    .map_err(|e| e.to_string())?;
                vec![cache]
            }
            other => return Err(format!("mock PJRT unsupported op: {other}")),
        };
        for (&out_id, t) in op.outputs.iter().zip(outs) {
            vals.insert(out_id, t);
        }
    }

    let mut ret = Vec::with_capacity(exec.results.len());
    for &id in &exec.results {
        ret.push(get(&vals, id)?);
    }
    Ok(ret)
}

// ---------------------------------------------------------------------------
// extern "C" PJRT_Api mock plugin functions
// ---------------------------------------------------------------------------

unsafe extern "C" fn mock_error_destroy(args: *mut PjrtErrorDestroyArgs) {
    let args = unsafe { &mut *args };
    if !args.error.is_null() {
        let _ = unsafe { Box::from_raw(args.error as *mut MockError) };
    }
}

unsafe extern "C" fn mock_error_message(args: *mut PjrtErrorMessageArgs) {
    let args = unsafe { &mut *args };
    let err = unsafe { &*(args.error as *const MockError) };
    args.message = err.message.as_ptr() as *const c_char;
    args.message_size = err.message.len();
}

unsafe extern "C" fn mock_error_get_code(args: *mut PjrtErrorGetCodeArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let err = unsafe { &*(args.error as *const MockError) };
    args.code = err.code;
    ptr::null_mut()
}

unsafe extern "C" fn mock_client_create(args: *mut PjrtClientCreateArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let dev = Box::into_raw(Box::new(MockDevice {
        bytes_limit: 32 * 1024 * 1024 * 1024, // 32 GiB HBM
        bytes_in_use: 1024 * 1024 * 1024,     // 1 GiB in use
    })) as *mut PjrtDevice;
    let client = Box::into_raw(Box::new(MockClient {
        devices: vec![dev],
        cpu: CpuBackend::new(Budget::new(u64::MAX / 2)).with_numerics(Numerics::Exact),
    })) as *mut PjrtClient;
    args.client = client;
    ptr::null_mut()
}

unsafe extern "C" fn mock_client_destroy(args: *mut PjrtClientDestroyArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    if !args.client.is_null() {
        let client = unsafe { Box::from_raw(args.client as *mut MockClient) };
        for d in client.devices {
            let _ = unsafe { Box::from_raw(d as *mut MockDevice) };
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn mock_client_addressable_devices(
    args: *mut PjrtClientAddressableDevicesArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let client = unsafe { &*(args.client as *const MockClient) };
    args.addressable_devices = client.devices.as_ptr();
    args.num_addressable_devices = client.devices.len();
    ptr::null_mut()
}

unsafe extern "C" fn mock_device_memory_stats(
    args: *mut PjrtDeviceMemoryStatsArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let dev = unsafe { &*(args.device as *const MockDevice) };
    args.bytes_in_use = dev.bytes_in_use;
    args.bytes_limit = dev.bytes_limit;
    ptr::null_mut()
}

unsafe extern "C" fn mock_buffer_from_host(
    args: *mut PjrtClientBufferFromHostBufferArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let client = unsafe { &*(args.client as *const MockClient) };
    let dtype = match dtype_from_pjrt(args.buffer_type) {
        Ok(d) => d,
        Err(e) => return make_error(PjrtErrorCode::InvalidArgument, e),
    };
    let shape: Vec<usize> = if args.num_dims == 0 {
        vec![]
    } else {
        unsafe { slice::from_raw_parts(args.dims, args.num_dims) }
            .iter()
            .map(|&d| d as usize)
            .collect()
    };
    let elems: usize = shape.iter().product();
    let byte_len = elems * dtype.size();
    let bytes = if byte_len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(args.data as *const u8, byte_len) }.to_vec()
    };
    let tensor = bytes_to_tensor(client.cpu.budget(), &bytes, shape, dtype);
    let buf = Box::into_raw(Box::new(MockBuffer { tensor, bytes })) as *mut PjrtBuffer;
    args.buffer = buf;
    args.done_with_host_buffer = ptr::null_mut();
    ptr::null_mut()
}

unsafe extern "C" fn mock_buffer_destroy(args: *mut PjrtBufferDestroyArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    if !args.buffer.is_null() {
        let _ = unsafe { Box::from_raw(args.buffer as *mut MockBuffer) };
    }
    ptr::null_mut()
}

unsafe extern "C" fn mock_buffer_to_host(args: *mut PjrtBufferToHostBufferArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let buf = unsafe { &*(args.src as *const MockBuffer) };
    if args.dst_size < buf.bytes.len() {
        return make_error(PjrtErrorCode::InvalidArgument, "dst buffer too small");
    }
    if !buf.bytes.is_empty() {
        unsafe {
            ptr::copy_nonoverlapping(buf.bytes.as_ptr(), args.dst as *mut u8, buf.bytes.len());
        }
    }
    args.event = ptr::null_mut();
    ptr::null_mut()
}

unsafe extern "C" fn mock_buffer_on_device_size(
    args: *mut PjrtBufferOnDeviceSizeInBytesArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let buf = unsafe { &*(args.buffer as *const MockBuffer) };
    args.on_device_size_in_bytes = buf.bytes.len();
    ptr::null_mut()
}

unsafe extern "C" fn mock_client_compile(args: *mut PjrtClientCompileArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let prog = unsafe { &*args.program };
    let code_bytes = unsafe { slice::from_raw_parts(prog.code as *const u8, prog.code_size) };
    let code = std::str::from_utf8(code_bytes).unwrap_or("");
    match parse_mlir(code) {
        Ok(exec) => {
            args.executable = Box::into_raw(Box::new(exec)) as *mut PjrtLoadedExecutable;
            ptr::null_mut()
        }
        Err(e) => make_error(PjrtErrorCode::InvalidArgument, e),
    }
}

unsafe extern "C" fn mock_executable_destroy(
    args: *mut PjrtLoadedExecutableDestroyArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    if !args.executable.is_null() {
        let _ = unsafe { Box::from_raw(args.executable as *mut MockExecutable) };
    }
    ptr::null_mut()
}

unsafe extern "C" fn mock_executable_execute(
    args: *mut PjrtLoadedExecutableExecuteArgs,
) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    let exec = unsafe { &*(args.executable as *const MockExecutable) };
    let in_list = if args.num_args == 0 {
        &[]
    } else {
        let first = unsafe { *args.argument_lists };
        unsafe { slice::from_raw_parts(first, args.num_args) }
    };
    let mut in_tensors = Vec::with_capacity(in_list.len());
    for &p in in_list {
        let mb = unsafe { &*(p as *const MockBuffer) };
        in_tensors.push(mb.tensor.clone());
    }
    let cpu = CpuBackend::new(Budget::new(u64::MAX / 2)).with_numerics(Numerics::Exact);
    let outs = match execute_parsed(&cpu, exec, &in_tensors) {
        Ok(o) => o,
        Err(e) => return make_error(PjrtErrorCode::Internal, e),
    };
    if outs.len() != args.num_outputs {
        return make_error(
            PjrtErrorCode::Internal,
            format!("expected {} outputs, got {}", args.num_outputs, outs.len()),
        );
    }
    let out_list = if args.num_outputs == 0 {
        &mut []
    } else {
        let first = unsafe { *args.output_lists };
        unsafe { slice::from_raw_parts_mut(first, args.num_outputs) }
    };
    for (slot, t) in out_list.iter_mut().zip(outs) {
        let bytes = tensor_to_raw_bytes(&t);
        *slot = Box::into_raw(Box::new(MockBuffer { tensor: t, bytes })) as *mut PjrtBuffer;
    }
    let injected = INJECTED_EVENT_ERROR.with(|slot| slot.borrow_mut().take());
    if !args.device_complete_events.is_null() {
        let ev = Box::into_raw(Box::new(MockEvent { error: injected })) as *mut PjrtEvent;
        unsafe {
            *args.device_complete_events = ev;
        }
    }
    ptr::null_mut()
}

unsafe extern "C" fn mock_event_destroy(args: *mut PjrtEventDestroyArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    if !args.event.is_null() {
        let _ = unsafe { Box::from_raw(args.event as *mut MockEvent) };
    }
    ptr::null_mut()
}

unsafe extern "C" fn mock_event_await(args: *mut PjrtEventAwaitArgs) -> *mut PjrtError {
    let args = unsafe { &mut *args };
    if !args.event.is_null() {
        let ev = unsafe { &*(args.event as *const MockEvent) };
        if let Some((code, ref msg)) = ev.error {
            return make_error(PjrtErrorCode::from_raw(code), msg.clone());
        }
    }
    ptr::null_mut()
}

static MOCK_PJRT_API: PjrtApi = PjrtApi {
    struct_size: std::mem::size_of::<PjrtApi>(),
    extension_start: ptr::null_mut(),
    pjrt_api_version: PjrtApiVersion {
        struct_size: std::mem::size_of::<PjrtApiVersion>(),
        extension_start: ptr::null_mut(),
        major_version: 0,
        minor_version: 50,
    },
    error_destroy: Some(mock_error_destroy),
    error_message: Some(mock_error_message),
    error_get_code: Some(mock_error_get_code),
    client_create: Some(mock_client_create),
    client_destroy: Some(mock_client_destroy),
    client_addressable_devices: Some(mock_client_addressable_devices),
    device_memory_stats: Some(mock_device_memory_stats),
    client_buffer_from_host_buffer: Some(mock_buffer_from_host),
    buffer_destroy: Some(mock_buffer_destroy),
    buffer_to_host_buffer: Some(mock_buffer_to_host),
    buffer_on_device_size_in_bytes: Some(mock_buffer_on_device_size),
    client_compile: Some(mock_client_compile),
    loaded_executable_destroy: Some(mock_executable_destroy),
    loaded_executable_execute: Some(mock_executable_execute),
    event_destroy: Some(mock_event_destroy),
    event_await: Some(mock_event_await),
};

// SAFETY: MOCK_PJRT_API contains only immutable function pointers and null extension pointers.
unsafe impl Sync for PjrtApi {}

fn mock_backend(target: PjrtTarget, budget_bytes: u64) -> PjrtBackend {
    let client = PjrtClientHandle::from_static_api(&MOCK_PJRT_API, target, 0).unwrap();
    PjrtBackend::from_client(client, Budget::new(budget_bytes))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[test]
fn pjrt_open_tpu_and_trainium_fail_closed_without_plugins() {
    let tpu_err = match PjrtBackend::open_tpu(0, Budget::new(1 << 20)) {
        Ok(_) => panic!("open_tpu must fail closed without libtpu.so"),
        Err(e) => e,
    };
    assert!(
        matches!(
            tpu_err,
            DeviceError::NoDevice {
                kind: Device::Tpu,
                ..
            }
        ),
        "expected DeviceError::NoDevice for Tpu, got {tpu_err:?}"
    );

    let trn_err = match PjrtBackend::open_trainium(0, Budget::new(1 << 20)) {
        Ok(_) => panic!("open_trainium must fail closed without libneuronpjrt.so"),
        Err(e) => e,
    };
    assert!(
        matches!(
            trn_err,
            DeviceError::NoDevice {
                kind: Device::Trainium,
                ..
            }
        ),
        "expected DeviceError::NoDevice for Trainium, got {trn_err:?}"
    );
}

#[test]
fn pjrt_error_to_ojas_maps_all_sentinel_classes() {
    assert!(pjrt_error_to_ojas(BackendId::Tpu, "op", PjrtErrorCode::Ok, "", 0).is_ok());
    assert!(matches!(
        pjrt_error_to_ojas(
            BackendId::Tpu,
            "alloc",
            PjrtErrorCode::ResourceExhausted,
            "oom",
            4096
        ),
        Err(OjasError::CapacityExceeded {
            requested: 4096,
            ..
        })
    ));
    assert!(matches!(
        pjrt_error_to_ojas(
            BackendId::Trainium,
            "exec",
            PjrtErrorCode::DeadlineExceeded,
            "timeout",
            0
        ),
        Err(OjasError::WaitTimeout {
            backend: BackendId::Trainium,
            ..
        })
    ));
    assert!(matches!(
        pjrt_error_to_ojas(
            BackendId::Tpu,
            "exec",
            PjrtErrorCode::Unavailable,
            "device reset",
            0
        ),
        Err(OjasError::DeviceLost {
            backend: BackendId::Tpu,
            ..
        })
    ));
    assert!(matches!(
        pjrt_error_to_ojas(
            BackendId::Trainium,
            "step",
            PjrtErrorCode::FailedPrecondition,
            "nonfinite gradient detected",
            0
        ),
        Err(OjasError::NonFinite { op: "step" })
    ));
    assert!(matches!(
        pjrt_error_to_ojas(
            BackendId::Tpu,
            "step",
            PjrtErrorCode::FailedPrecondition,
            "device poisoned after fault",
            0
        ),
        Err(OjasError::Poisoned)
    ));
}

#[test]
fn pjrt_memory_probe_reports_hbm_for_tpu_and_trainium() {
    for target in [PjrtTarget::Tpu, PjrtTarget::Trainium] {
        let backend = mock_backend(target, 64 << 20);
        let mem = backend.memory();
        assert_eq!(mem.kind(), target.device());
        assert_eq!(mem.architecture(), MemoryArchitecture::Discrete);
        assert_eq!(
            mem.memory_bytes(),
            MemoryReport::Known(32 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            mem.resident_bytes(),
            MemoryReport::Known(1024 * 1024 * 1024)
        );
    }
}

#[test]
fn pjrt_argmax_and_topk_stay_on_device_for_tpu_and_trainium() {
    let cpu = CpuBackend::new(Budget::new(16 << 20));
    let host_x = Tensor::from_f32(
        &[0.1, 2.5, -0.0, 0.0, 2.5, -1.0, 3.0, 3.0, 1.0, 0.5],
        &[2, 5],
        cpu.budget(),
    )
    .unwrap();
    let cpu_arg = cpu.argmax_rows(&host_x).unwrap();
    let (cpu_vals, cpu_ids) = cpu.topk_rows(&host_x, 3).unwrap();

    for target in [PjrtTarget::Tpu, PjrtTarget::Trainium] {
        let pjrt = mock_backend(target, 16 << 20);
        let dev_x = pjrt.upload(&host_x).unwrap();

        let dev_arg = pjrt.argmax_rows(&dev_x).unwrap();
        assert_eq!(
            dev_arg.device(),
            Some(target.backend_id()),
            "argmax_rows must remain device-resident on {:?}",
            target
        );
        assert_eq!(
            pjrt.download(&dev_arg).unwrap().to_u32_vec().unwrap(),
            cpu_arg.to_u32_vec().unwrap()
        );

        let (dev_vals, dev_ids) = pjrt.topk_rows(&dev_x, 3).unwrap();
        assert_eq!(dev_vals.device(), Some(target.backend_id()));
        assert_eq!(dev_ids.device(), Some(target.backend_id()));
        assert_eq!(
            pjrt.download(&dev_vals).unwrap().to_f32_vec().unwrap(),
            cpu_vals.to_f32_vec().unwrap()
        );
        assert_eq!(
            pjrt.download(&dev_ids).unwrap().to_u32_vec().unwrap(),
            cpu_ids.to_u32_vec().unwrap()
        );
    }
}

#[test]
fn pjrt_enforces_budget_placement_and_deferred_sync_faults() {
    let pjrt = mock_backend(PjrtTarget::Tpu, 128);
    let host_big = Tensor::from_f32(&[0.0; 64], &[64], &Budget::new(1 << 20)).unwrap();
    assert!(matches!(
        pjrt.upload(&host_big),
        Err(OjasError::CapacityExceeded { .. })
    ));

    let pjrt = mock_backend(PjrtTarget::Trainium, 16 << 20);
    let host_small = Tensor::from_f32(&[1.0, 2.0], &[2], &Budget::new(1 << 20)).unwrap();
    assert!(matches!(
        pjrt.silu_forward(&host_small),
        Err(OjasError::Placement {
            expected: Some(BackendId::Trainium),
            found: None,
            ..
        })
    ));

    // Deferred fault reported at sync boundary.
    let dev_x = pjrt.upload(&host_small).unwrap();
    INJECTED_EVENT_ERROR.with(|slot| {
        *slot.borrow_mut() = Some((
            PjrtErrorCode::Unavailable as i32,
            "trainium core lost".to_string(),
        ));
    });
    let _y = pjrt.silu_forward(&dev_x).unwrap();
    let sync_err = pjrt.sync().unwrap_err();
    assert!(matches!(
        sync_err,
        OjasError::DeviceLost {
            backend: BackendId::Trainium,
            ..
        }
    ));
}

#[test]
fn stablehlo_graph_lowers_nanolab_gpt_and_compiles_once_per_shape() {
    let spec = ModelSpec::tiny();
    let cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
    let params = init_params(&spec, 13, cpu.budget()).unwrap();
    let rope = Rope::new(&spec, 8, cpu.budget()).unwrap();
    let ids = Tensor::from_u32(&[1, 2, 3, 4, 5, 6, 7, 8], &[1, 8], cpu.budget()).unwrap();
    let targets = Tensor::from_u32(&[2, 3, 4, 5, 6, 7, 8, 9], &[1, 8], cpu.budget()).unwrap();

    // Reference CPU logits & loss.
    let mut cpu_eval = Eval::new(&cpu);
    let cpu_p = bind(&mut cpu_eval, &spec, &params).unwrap();
    let cpu_logits = forward_logits(&mut cpu_eval, &spec, &cpu_p, &ids, &rope).unwrap();
    let mut cpu_eval2 = Eval::new(&cpu);
    let cpu_p2 = bind(&mut cpu_eval2, &spec, &params).unwrap();
    let cpu_loss = forward_loss(
        &mut cpu_eval2,
        &spec,
        &cpu_p2,
        &ids,
        &targets,
        &rope,
        None,
        CeChunk { rows: 64, cols: 64 },
        ActivationCheckpoint::Off,
    )
    .unwrap();

    for target in [PjrtTarget::Tpu, PjrtTarget::Trainium] {
        let pjrt = mock_backend(target, 64 << 20);

        // First lowering & execution: compiles the full graph once.
        let mut g1 = StableHloGraph::new(&pjrt);
        let g1_p = bind(&mut g1, &spec, &params).unwrap();
        let out_v1 = forward_logits(&mut g1, &spec, &g1_p, &ids, &rope).unwrap();
        let mlir = g1.emit_mlir(&[&out_v1]);
        assert!(mlir.contains("module @ojas_graph"));
        assert!(mlir.contains("stablehlo.gather"));
        assert!(mlir.contains("stablehlo.dot_general"));
        assert!(mlir.contains("stablehlo.transpose"));
        assert!(g1.op_count() > 10);

        let pjrt_logits = g1.execute_one(&out_v1).unwrap();
        assert_eq!(pjrt_logits.device(), Some(target.backend_id()));
        assert_eq!(pjrt.executable_cache().compile_count(), 1);
        assert_eq!(pjrt.executable_cache().cache_hits(), 0);

        let got = pjrt.download(&pjrt_logits).unwrap();
        for (a, b) in got
            .to_f32_vec()
            .unwrap()
            .iter()
            .zip(cpu_logits.to_f32_vec().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-4, "logits mismatch: {a} vs {b}");
        }

        // Second lowering with the same shape: must hit the executable cache (no recompile!).
        let mut g2 = StableHloGraph::new(&pjrt);
        let g2_p = bind(&mut g2, &spec, &params).unwrap();
        let out_v2 = forward_logits(&mut g2, &spec, &g2_p, &ids, &rope).unwrap();
        let _pjrt_logits2 = g2.execute_one(&out_v2).unwrap();
        assert_eq!(
            pjrt.executable_cache().compile_count(),
            1,
            "same-shape graph must not recompile"
        );
        assert_eq!(pjrt.executable_cache().cache_hits(), 1);

        // Loss graph parity.
        let mut g_loss = StableHloGraph::new(&pjrt);
        let gl_p = bind(&mut g_loss, &spec, &params).unwrap();
        let loss_v = forward_loss(
            &mut g_loss,
            &spec,
            &gl_p,
            &ids,
            &targets,
            &rope,
            None,
            CeChunk { rows: 64, cols: 64 },
            ActivationCheckpoint::Off,
        )
        .unwrap();
        let pjrt_loss = g_loss.execute_one(&loss_v).unwrap();
        let loss_val = pjrt.download(&pjrt_loss).unwrap().to_f32_vec().unwrap()[0];
        let cpu_loss_val = cpu_loss.to_f32_vec().unwrap()[0];
        assert!(
            (loss_val - cpu_loss_val).abs() < 1e-4,
            "loss mismatch: {loss_val} vs {cpu_loss_val}"
        );
    }
}

#[test]
fn pjrt_trainer_step_matches_cpu_for_tpu_and_trainium() {
    let spec = ModelSpec::tiny();
    let params = init_params(&spec, 42, &Budget::new(64 << 20)).unwrap();

    let mut bytes = Vec::with_capacity(256 * 2);
    for i in 0..256u16 {
        bytes.extend_from_slice(&((i * 7 + 3) % (spec.vocab as u16)).to_le_bytes());
    }
    let path = std::env::temp_dir().join(format!("ojas-pjrt-parity-{}.bin", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();

    let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 20).unwrap());
    let cfg = TrainConfig::nanolab(1, 8, 1, 1337, schedule);

    let cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
    let mut cpu_trainer = Trainer::new(
        cpu,
        spec,
        &params,
        TokenBin::open_headerless(&path).unwrap(),
        cfg,
    )
    .unwrap();
    let cpu_m = cpu_trainer.step().unwrap();

    for target in [PjrtTarget::Tpu, PjrtTarget::Trainium] {
        let pjrt = mock_backend(target, 64 << 20);
        let mut pjrt_trainer = Trainer::new(
            pjrt,
            spec,
            &params,
            TokenBin::open_headerless(&path).unwrap(),
            cfg,
        )
        .unwrap();
        let pjrt_m = pjrt_trainer.step().unwrap();
        assert!(
            (cpu_m.loss - pjrt_m.loss).abs() < 1e-4,
            "{target:?} loss {} vs cpu {}",
            pjrt_m.loss,
            cpu_m.loss
        );
        assert!(
            (cpu_m.grad_norm - pjrt_m.grad_norm).abs() < 1e-3,
            "{target:?} grad_norm {} vs cpu {}",
            pjrt_m.grad_norm,
            cpu_m.grad_norm
        );
    }

    let _ = std::fs::remove_file(&path);
}
