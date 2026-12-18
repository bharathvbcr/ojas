//! Deterministic WGSL lowering for [`ojas_core::IrGraph`].
//!
//! Lowered WGSL shaders are shape- and stride-agnostic: tensor dimensions,
//! broadcast strides, and element offsets are passed at dispatch time via
//! the `ir_meta` storage buffer (`binding(2)`), so repeated invocations with
//! different shapes or non-contiguous views hit the bounded [`IrPipelineCache`]
//! without recompiling.

use std::fmt::Write as _;

use ojas_core::{
    mix_seed_stream, DType, IrBinaryOp, IrCapabilities, IrGraph, IrNode, IrOutput, IrReduceOp,
    IrUnaryOp, OjasError, MAX_IR_INPUTS, MAX_IR_NODES, MAX_IR_OUTPUTS, MAX_IR_RANK,
};

use crate::context::Slot;

/// Capabilities of the wgpu WGSL IR backend.
///
/// Unsupported dtypes (`F64`, `I64`, `I8`, `I16`, `U8`, `Bool`, `Fp8E4M3`,
/// `Fp8E5M2`) fail closed with [`OjasError::Dtype`] — zero silent CPU fallback.
pub const WGPU_IR_CAPS: IrCapabilities = IrCapabilities {
    supported_dtypes: &[DType::F32, DType::Bf16, DType::F16, DType::I32, DType::U32],
    supports_strided: true,
    supports_broadcast: true,
    supports_reduce_all: true,
    supports_reduce_axis: true,
    max_rank: MAX_IR_RANK,
    max_inputs: MAX_IR_INPUTS,
    max_outputs: MAX_IR_OUTPUTS,
    max_nodes: MAX_IR_NODES,
};

/// Workgroup size for elementwise and `ReduceAxis` IR kernels.
pub const IR_WG_SIZE: u32 = 256;

/// Lowering mode selected from `graph.outputs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WgpuIrMode {
    /// One thread per element (all outputs are 4-byte dtypes).
    Elementwise1,
    /// One thread per 2 elements (at least one output is 2-byte `Bf16`/`F16`).
    Elementwise2,
    /// Single-workgroup tree reduction over all elements.
    ReduceAll,
    /// One thread per output element, reducing over `axis`.
    ReduceAxis { axis: usize },
}

/// Output of lowering an [`IrGraph`] to WGSL.
pub(crate) struct LoweredWgsl {
    pub wgsl: String,
    pub entry: &'static str,
    pub slots: Vec<Slot>,
    pub mode: WgpuIrMode,
}

/// Pack `ir_meta: Vec<u32>` for a validated [`IrGraph`] whose input layouts
/// have been broadcast to `graph.out_shape`.
pub(crate) fn pack_ir_meta(
    op: &'static str,
    graph: &IrGraph,
    total_elems: usize,
) -> Result<Vec<u32>, OjasError> {
    let rank = graph.out_shape.len();
    let mut meta = Vec::with_capacity(10 + graph.inputs.len() * 9);
    meta.push(rank as u32);
    meta.push(
        u32::try_from(total_elems).map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("IR total_elems {total_elems} exceeds u32"),
        })?,
    );
    for d in 0..MAX_IR_RANK {
        let dim = graph.out_shape.get(d).copied().unwrap_or(1);
        meta.push(u32::try_from(dim).map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("IR dim {dim} exceeds u32"),
        })?);
    }
    for layout in &graph.inputs {
        let bcast = layout.broadcast_to(op, &graph.out_shape)?;
        meta.push(
            u32::try_from(bcast.elem_offset).map_err(|_| OjasError::OutOfRange {
                op,
                detail: format!("IR elem_offset {} exceeds u32", bcast.elem_offset),
            })?,
        );
        for d in 0..MAX_IR_RANK {
            let st = bcast.strides.get(d).copied().unwrap_or(0);
            meta.push(u32::try_from(st).map_err(|_| OjasError::OutOfRange {
                op,
                detail: format!("IR stride {st} exceeds u32"),
            })?);
        }
    }
    for node in &graph.nodes {
        if let IrNode::DropoutMask { seed, stream, .. } = *node {
            let base = mix_seed_stream(seed, stream);
            meta.push(base as u32);
            meta.push((base >> 32) as u32);
        }
    }
    Ok(meta)
}

/// Format an `f32` literal in valid WGSL syntax.
fn wgsl_f32(v: f32) -> String {
    if v.is_nan() {
        return "bitcast<f32>(0x7fc00000u)".to_string();
    }
    if v == f32::INFINITY {
        return "bitcast<f32>(0x7f800000u)".to_string();
    }
    if v == f32::NEG_INFINITY {
        return "bitcast<f32>(0xff800000u)".to_string();
    }
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}

/// Lower a validated [`IrGraph`] into deterministic WGSL source.
pub(crate) fn lower_to_wgsl(op: &'static str, graph: &IrGraph) -> Result<LoweredWgsl, OjasError> {
    graph.validate(op)?;
    graph.check_capabilities(op, &WGPU_IR_CAPS)?;

    let mode = if graph
        .outputs
        .iter()
        .all(|o| matches!(o, IrOutput::Elementwise { .. }))
    {
        let has_16bit_out = graph.outputs.iter().any(|o| match o {
            IrOutput::Elementwise { dtype, .. } => matches!(dtype, DType::Bf16 | DType::F16),
            _ => false,
        });
        if has_16bit_out {
            WgpuIrMode::Elementwise2
        } else {
            WgpuIrMode::Elementwise1
        }
    } else if graph.outputs.len() == 1 {
        match graph.outputs[0] {
            IrOutput::ReduceAll { .. } => WgpuIrMode::ReduceAll,
            IrOutput::ReduceAxis { axis, .. } => WgpuIrMode::ReduceAxis { axis },
            IrOutput::Elementwise { .. } => unreachable!(),
        }
    } else {
        return Err(OjasError::Unsupported {
            op,
            detail: "wgpu IR does not support multiple outputs when a reduction output is present"
                .to_string(),
        });
    };

    // Build storage slots: binding 2 = ir_meta, 3..3+N = inputs, 3+N.. = outputs.
    let mut slots = Vec::with_capacity(1 + graph.inputs.len() + graph.outputs.len());
    slots.push(Slot::R(2));
    for i in 0..graph.inputs.len() {
        slots.push(Slot::R(3 + i as u32));
    }
    let out_base = 3 + graph.inputs.len() as u32;
    for j in 0..graph.outputs.len() {
        slots.push(Slot::W(out_base + j as u32));
    }

    let mut s = String::with_capacity(4096);
    // Shared fault/math prelude from ojas-kernels/src/wgsl/common.wgsl.
    s.push_str(ojas_kernels::common_wgsl());
    s.push_str(WGSL_IR_PRELUDE);

    // Bindings: ir_meta, inputs, outputs.
    s.push_str("@group(0) @binding(2) var<storage, read> ir_meta: array<u32>;\n");
    for (i, inp) in graph.inputs.iter().enumerate() {
        let b = 3 + i;
        let ty = match inp.dtype {
            DType::F32 => "f32",
            DType::I32 => "i32",
            DType::U32 | DType::Bf16 | DType::F16 => "u32",
            _ => unreachable!("validated by WGPU_IR_CAPS"),
        };
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, read> in_{i}: array<{ty}>;"
        );
    }
    for (j, out) in graph.outputs.iter().enumerate() {
        let b = out_base as usize + j;
        let dtype = match *out {
            IrOutput::Elementwise { dtype, .. }
            | IrOutput::ReduceAll { dtype, .. }
            | IrOutput::ReduceAxis { dtype, .. } => dtype,
        };
        let staged_reduce_axis = matches!(mode, WgpuIrMode::ReduceAxis { .. })
            && matches!(dtype, DType::Bf16 | DType::F16);
        let ty = if staged_reduce_axis {
            "f32"
        } else {
            match dtype {
                DType::F32 => "f32",
                DType::I32 => "i32",
                DType::U32 | DType::Bf16 | DType::F16 => "u32",
                _ => unreachable!("validated by WGPU_IR_CAPS"),
            }
        };
        let _ = writeln!(
            s,
            "@group(0) @binding({b}) var<storage, read_write> out_{j}: array<{ty}>;"
        );
    }
    s.push('\n');

    // Emit input reader helpers (strided N-D coordinate -> storage element index).
    for (i, inp) in graph.inputs.iter().enumerate() {
        let meta_base = 10 + i * 9;
        let _ = writeln!(s, "fn read_in_{i}(coords: array<u32, 8>) -> f32 {{");
        let _ = writeln!(s, "    let rank = ir_meta[0u];");
        let _ = writeln!(s, "    var idx: u32 = ir_meta[{meta_base}u];");
        let _ = writeln!(s, "    for (var d: u32 = 0u; d < rank; d = d + 1u) {{");
        let _ = writeln!(
            s,
            "        idx = idx + coords[d] * ir_meta[{meta_base}u + 1u + d];"
        );
        let _ = writeln!(s, "    }}");
        match inp.dtype {
            DType::F32 => {
                let _ = writeln!(s, "    let v = in_{i}[idx];");
                let _ = writeln!(s, "    report(v);");
                let _ = writeln!(s, "    return v;");
            }
            DType::I32 => {
                let _ = writeln!(s, "    return f32(in_{i}[idx]);");
            }
            DType::U32 => {
                let _ = writeln!(s, "    return f32(in_{i}[idx]);");
            }
            DType::Bf16 => {
                let _ = writeln!(s, "    let word = in_{i}[idx >> 1u];");
                let _ = writeln!(
                    s,
                    "    let bits = select(word & 0xffffu, word >> 16u, (idx & 1u) != 0u);"
                );
                let _ = writeln!(s, "    let v = bitcast<f32>(bits << 16u);");
                let _ = writeln!(s, "    report(v);");
                let _ = writeln!(s, "    return v;");
            }
            DType::F16 => {
                let _ = writeln!(s, "    let word = in_{i}[idx >> 1u];");
                let _ = writeln!(s, "    let pair = unpack2x16float(word);");
                let _ = writeln!(s, "    let v = select(pair.x, pair.y, (idx & 1u) != 0u);");
                let _ = writeln!(s, "    report(v);");
                let _ = writeln!(s, "    return v;");
            }
            _ => unreachable!("validated by WGPU_IR_CAPS"),
        }
        s.push_str("}\n\n");
    }

    // Emit DAG evaluator returning all node values needed by outputs.
    // We inline the DAG inside `eval_dag` returning a struct `IrRes` with fields `o0, o1, ...`.
    s.push_str("struct IrRes {\n");
    for j in 0..graph.outputs.len() {
        let _ = writeln!(s, "    o{j}: f32,");
    }
    s.push_str("}\n\n");

    s.push_str("fn eval_dag(flat: u32, coords: array<u32, 8>) -> IrRes {\n");
    let mut dropout_idx = 0usize;
    for (i, node) in graph.nodes.iter().enumerate() {
        match *node {
            IrNode::Input(inp_idx) => {
                let _ = writeln!(s, "    let n{i}: f32 = read_in_{inp_idx}(coords);");
            }
            IrNode::ConstF32(v) => {
                let _ = writeln!(s, "    let n{i}: f32 = {};", wgsl_f32(v));
            }
            IrNode::ConstF64(v) => {
                let _ = writeln!(s, "    let n{i}: f32 = {};", wgsl_f32(v as f32));
            }
            IrNode::ConstI64(v) => {
                let _ = writeln!(s, "    let n{i}: f32 = {};", wgsl_f32(v as f32));
            }
            IrNode::ConstU32(v) => {
                let _ = writeln!(s, "    let n{i}: f32 = {};", wgsl_f32(v as f32));
            }
            IrNode::ConstBool(v) => {
                let _ = writeln!(
                    s,
                    "    let n{i}: f32 = {};",
                    if v { "1.0f" } else { "0.0f" }
                );
            }
            IrNode::Unary { op: uop, x } => {
                let xv = format!("n{}", x.0);
                let expr = match uop {
                    IrUnaryOp::Identity => xv,
                    IrUnaryOp::Neg => format!("-({xv})"),
                    IrUnaryOp::Abs => format!("abs({xv})"),
                    IrUnaryOp::Sqrt => format!("safe_sqrt({xv})"),
                    IrUnaryOp::Exp => format!("safe_exp({xv})"),
                    IrUnaryOp::Log => format!("safe_log({xv})"),
                    IrUnaryOp::Tanh => format!("ir_tanh({xv})"),
                    IrUnaryOp::Erf => format!("ir_erf({xv})"),
                    IrUnaryOp::Relu => format!("ir_relu({xv})"),
                    IrUnaryOp::Silu => format!("({xv} * sigmoid({xv}))"),
                    IrUnaryOp::Sigmoid => format!("sigmoid({xv})"),
                    IrUnaryOp::GeluErf => {
                        format!("(0.5f * {xv} * (1.0f + ir_erf({xv} * 0.7071067811865475f)))")
                    }
                    IrUnaryOp::GeluTanh => format!("ir_gelu_tanh({xv})"),
                    IrUnaryOp::Sign => format!("ir_sign({xv})"),
                    IrUnaryOp::PowConst(e) => format!("safe_pow({xv}, {})", wgsl_f32(e)),
                    IrUnaryOp::ScaleConst(c) => format!("({xv} * {})", wgsl_f32(c)),
                };
                let _ = writeln!(s, "    let n{i}: f32 = {expr};");
            }
            IrNode::Binary { op: bop, a, b } => {
                let av = format!("n{}", a.0);
                let bv = format!("n{}", b.0);
                let expr = match bop {
                    IrBinaryOp::Add => format!("({av} + {bv})"),
                    IrBinaryOp::Sub => format!("({av} - {bv})"),
                    IrBinaryOp::Mul => format!("({av} * {bv})"),
                    IrBinaryOp::Div => format!("safe_div({av}, {bv})"),
                    IrBinaryOp::Pow => format!("safe_pow({av}, {bv})"),
                    IrBinaryOp::Max => format!("ir_max({av}, {bv})"),
                    IrBinaryOp::Min => format!("ir_min({av}, {bv})"),
                    IrBinaryOp::Eq => format!("select(0.0f, 1.0f, {av} == {bv})"),
                    IrBinaryOp::Lt => format!("select(0.0f, 1.0f, {av} < {bv})"),
                    IrBinaryOp::Le => format!("select(0.0f, 1.0f, {av} <= {bv})"),
                    IrBinaryOp::Gt => format!("select(0.0f, 1.0f, {av} > {bv})"),
                    IrBinaryOp::Ge => format!("select(0.0f, 1.0f, {av} >= {bv})"),
                };
                let _ = writeln!(s, "    let n{i}: f32 = {expr};");
            }
            IrNode::Select { cond, t, f } => {
                let _ = writeln!(
                    s,
                    "    let n{i}: f32 = select(n{}, n{}, n{} != 0.0f);",
                    f.0, t.0, cond.0
                );
            }
            IrNode::Cast { x, to } => {
                let xv = format!("n{}", x.0);
                let expr = match to {
                    DType::Bf16 => format!("bf16_round({xv})"),
                    DType::F16 => {
                        format!("unpack2x16float(pack2x16float(vec2<f32>({xv}, 0.0f))).x")
                    }
                    DType::I32 => format!("ir_cast_i32({xv})"),
                    DType::U32 => format!("ir_cast_u32({xv})"),
                    DType::F32 => xv,
                    _ => unreachable!("validated by WGPU_IR_CAPS"),
                };
                let _ = writeln!(s, "    let n{i}: f32 = {expr};");
            }
            IrNode::DropoutMask { p, .. } => {
                let meta_off = 10 + graph.inputs.len() * 9 + dropout_idx * 2;
                dropout_idx += 1;
                if p == 0.0 {
                    let _ = writeln!(s, "    let n{i}: f32 = 1.0f;");
                } else {
                    let scale = (1.0f64 / (1.0f64 - f64::from(p))) as f32;
                    let _ = writeln!(
                        s,
                        "    let n{i}: f32 = ir_dropout_mask(vec2<u32>(ir_meta[{meta_off}u], ir_meta[{}u]), flat, {}, {});",
                        meta_off + 1,
                        wgsl_f32(p),
                        wgsl_f32(scale)
                    );
                }
            }
            IrNode::HuberElem { diff, delta } => {
                let _ = writeln!(
                    s,
                    "    let n{i}: f32 = ir_huber_elem(n{}, {});",
                    diff.0,
                    wgsl_f32(delta)
                );
            }
            IrNode::HuberGrad { diff, delta, inv_n } => {
                let _ = writeln!(
                    s,
                    "    let n{i}: f32 = ir_huber_grad(n{}, {}, {});",
                    diff.0,
                    wgsl_f32(delta),
                    wgsl_f32(inv_n)
                );
            }
        }
    }
    s.push_str("    var res: IrRes;\n");
    for (j, out) in graph.outputs.iter().enumerate() {
        let node_id = match *out {
            IrOutput::Elementwise { node, .. }
            | IrOutput::ReduceAll { node, .. }
            | IrOutput::ReduceAxis { node, .. } => node.0,
        };
        let _ = writeln!(s, "    res.o{j} = n{node_id};");
    }
    s.push_str("    return res;\n}\n\n");

    // Emit entry point according to mode.
    match mode {
        WgpuIrMode::Elementwise1 => {
            let _ = writeln!(s, "@compute @workgroup_size({IR_WG_SIZE}, 1, 1)");
            s.push_str(
                "fn ir_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n",
            );
            let _ = writeln!(
                s,
                "    let flat = flat_group(wg, nwg) * {IR_WG_SIZE}u + lid.x;"
            );
            s.push_str("    let total = pw(0u);\n");
            s.push_str("    if (flat >= total) { return; }\n");
            s.push_str("    let coords = decode_coords(flat);\n");
            s.push_str("    let res = eval_dag(flat, coords);\n");
            for (j, out) in graph.outputs.iter().enumerate() {
                let dtype = match *out {
                    IrOutput::Elementwise { dtype, .. } => dtype,
                    _ => unreachable!(),
                };
                emit_store_scalar(&mut s, j, dtype, "flat", &format!("res.o{j}"));
            }
            s.push_str("}\n");
        }
        WgpuIrMode::Elementwise2 => {
            let _ = writeln!(s, "@compute @workgroup_size({IR_WG_SIZE}, 1, 1)");
            s.push_str(
                "fn ir_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n",
            );
            let _ = writeln!(
                s,
                "    let word_idx = flat_group(wg, nwg) * {IR_WG_SIZE}u + lid.x;"
            );
            s.push_str("    let total = pw(0u);\n");
            s.push_str("    let i0 = word_idx * 2u;\n");
            s.push_str("    if (i0 >= total) { return; }\n");
            s.push_str("    let i1 = i0 + 1u;\n");
            s.push_str("    let has1 = i1 < total;\n");
            s.push_str("    let r0 = eval_dag(i0, decode_coords(i0));\n");
            s.push_str("    var r1: IrRes;\n");
            s.push_str("    if (has1) { r1 = eval_dag(i1, decode_coords(i1)); }\n");
            for (j, out) in graph.outputs.iter().enumerate() {
                let dtype = match *out {
                    IrOutput::Elementwise { dtype, .. } => dtype,
                    _ => unreachable!(),
                };
                match dtype {
                    DType::Bf16 => {
                        let _ = writeln!(s, "    let b0_{j} = bf16_bits(bitcast<u32>(r0.o{j}));");
                        let _ = writeln!(
                            s,
                            "    let b1_{j} = select(0u, bf16_bits(bitcast<u32>(r1.o{j})), has1);"
                        );
                        let _ = writeln!(s, "    report(bitcast<f32>(b0_{j} << 16u));");
                        let _ = writeln!(
                            s,
                            "    if (has1) {{ report(bitcast<f32>(b1_{j} << 16u)); }}"
                        );
                        let _ = writeln!(s, "    out_{j}[word_idx] = b0_{j} | (b1_{j} << 16u);");
                    }
                    DType::F16 => {
                        let _ = writeln!(s, "    let v1_{j} = select(0.0f, r1.o{j}, has1);");
                        let _ = writeln!(
                            s,
                            "    let p_{j} = pack2x16float(vec2<f32>(r0.o{j}, v1_{j}));"
                        );
                        let _ = writeln!(
                            s,
                            "    report(select(r0.o{j}, bitcast<f32>(0x7f800000u), (p_{j} & 0x7c00u) == 0x7c00u));"
                        );
                        let _ = writeln!(
                            s,
                            "    if (has1) {{ report(select(r1.o{j}, bitcast<f32>(0x7f800000u), (p_{j} & 0x7c000000u) == 0x7c000000u)); }}"
                        );
                        let _ = writeln!(s, "    out_{j}[word_idx] = p_{j};");
                    }
                    _ => {
                        emit_store_scalar(&mut s, j, dtype, "i0", &format!("r0.o{j}"));
                        s.push_str("    if (has1) {\n");
                        emit_store_scalar(&mut s, j, dtype, "i1", &format!("r1.o{j}"));
                        s.push_str("    }\n");
                    }
                }
            }
            s.push_str("}\n");
        }
        WgpuIrMode::ReduceAll => {
            let (rop, dtype) = match graph.outputs[0] {
                IrOutput::ReduceAll { op, dtype, .. } => (op, dtype),
                _ => unreachable!(),
            };
            s.push_str("var<workgroup> smem_val: array<f32, 256>;\n");
            s.push_str("var<workgroup> smem_has: array<u32, 256>;\n\n");
            s.push_str("@compute @workgroup_size(256, 1, 1)\n");
            s.push_str("fn ir_main(@builtin(local_invocation_id) lid: vec3<u32>) {\n");
            s.push_str("    let tid = lid.x;\n");
            s.push_str("    let total = pw(0u);\n");
            s.push_str("    var acc: f32 = 0.0f;\n");
            s.push_str("    var has: u32 = 0u;\n");
            s.push_str("    var idx: u32 = tid;\n");
            s.push_str("    while (idx < total) {\n");
            s.push_str("        let v = eval_dag(idx, decode_coords(idx)).o0;\n");
            s.push_str("        report(v);\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("        acc = acc + v;\n");
                    s.push_str("        has = 1u;\n");
                }
                IrReduceOp::Max => {
                    s.push_str("        if (has == 0u || v > acc) { acc = v; has = 1u; }\n");
                }
                IrReduceOp::Min => {
                    s.push_str("        if (has == 0u || v < acc) { acc = v; has = 1u; }\n");
                }
            }
            s.push_str("        idx = idx + 256u;\n");
            s.push_str("    }\n");
            s.push_str("    smem_val[tid] = acc;\n");
            s.push_str("    smem_has[tid] = has;\n");
            s.push_str("    workgroupBarrier();\n");
            s.push_str("    var stride: u32 = 128u;\n");
            s.push_str("    while (stride > 0u) {\n");
            s.push_str("        if (tid < stride) {\n");
            s.push_str("            let o_has = smem_has[tid + stride];\n");
            s.push_str("            if (o_has != 0u) {\n");
            s.push_str("                let o_val = smem_val[tid + stride];\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("                smem_val[tid] = smem_val[tid] + o_val;\n");
                    s.push_str("                smem_has[tid] = 1u;\n");
                }
                IrReduceOp::Max => {
                    s.push_str("                if (smem_has[tid] == 0u || o_val > smem_val[tid]) { smem_val[tid] = o_val; smem_has[tid] = 1u; }\n");
                }
                IrReduceOp::Min => {
                    s.push_str("                if (smem_has[tid] == 0u || o_val < smem_val[tid]) { smem_val[tid] = o_val; smem_has[tid] = 1u; }\n");
                }
            }
            s.push_str("            }\n");
            s.push_str("        }\n");
            s.push_str("        workgroupBarrier();\n");
            s.push_str("        stride = stride >> 1u;\n");
            s.push_str("    }\n");
            s.push_str("    if (tid == 0u) {\n");
            match rop {
                IrReduceOp::Mean => {
                    s.push_str("        let final_v = smem_val[0u] / f32(total);\n");
                }
                _ => {
                    s.push_str("        let final_v = smem_val[0u];\n");
                }
            }
            emit_store_scalar_single(&mut s, 0, dtype, "0u", "final_v");
            s.push_str("    }\n");
            s.push_str("}\n");
        }
        WgpuIrMode::ReduceAxis { axis } => {
            let (rop, dtype) = match graph.outputs[0] {
                IrOutput::ReduceAxis { op, dtype, .. } => (op, dtype),
                _ => unreachable!(),
            };
            let _ = writeln!(s, "@compute @workgroup_size({IR_WG_SIZE}, 1, 1)");
            s.push_str(
                "fn ir_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {\n",
            );
            let _ = writeln!(
                s,
                "    let out_idx = flat_group(wg, nwg) * {IR_WG_SIZE}u + lid.x;"
            );
            s.push_str("    let out_elems = pw(0u);\n");
            s.push_str("    if (out_idx >= out_elems) { return; }\n");
            s.push_str("    let rank = ir_meta[0u];\n");
            let _ = writeln!(s, "    let axis = {axis}u;");
            s.push_str("    let red_dim = ir_meta[2u + axis];\n");
            // Decode out_idx into full coords with coords[axis] = 0.
            s.push_str("    var coords: array<u32, 8>;\n");
            s.push_str("    var rem = out_idx;\n");
            s.push_str("    var d_rev: u32 = rank;\n");
            s.push_str("    while (d_rev > 0u) {\n");
            s.push_str("        d_rev = d_rev - 1u;\n");
            s.push_str("        if (d_rev == axis) {\n");
            s.push_str("            coords[d_rev] = 0u;\n");
            s.push_str("        } else {\n");
            s.push_str("            let dim = ir_meta[2u + d_rev];\n");
            s.push_str("            coords[d_rev] = rem % dim;\n");
            s.push_str("            rem = rem / dim;\n");
            s.push_str("        }\n");
            s.push_str("    }\n");
            s.push_str("    var acc: f32 = 0.0f;\n");
            s.push_str("    for (var k: u32 = 0u; k < red_dim; k = k + 1u) {\n");
            s.push_str("        coords[axis] = k;\n");
            s.push_str("        let flat = encode_coords(coords);\n");
            s.push_str("        let v = eval_dag(flat, coords).o0;\n");
            s.push_str("        report(v);\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("        acc = acc + v;\n");
                }
                IrReduceOp::Max => {
                    s.push_str("        if (k == 0u || v > acc) { acc = v; }\n");
                }
                IrReduceOp::Min => {
                    s.push_str("        if (k == 0u || v < acc) { acc = v; }\n");
                }
            }
            s.push_str("    }\n");
            match rop {
                IrReduceOp::Mean => {
                    s.push_str("    let final_v = acc / f32(red_dim);\n");
                }
                _ => {
                    s.push_str("    let final_v = acc;\n");
                }
            }
            // 16-bit ReduceAxis writes f32 results into a job-scoped staging
            // buffer so one thread still handles one output element; a second
            // narrowing pass packs pairs and checks post-narrowing finiteness.
            let store_dtype = match dtype {
                DType::Bf16 | DType::F16 => DType::F32,
                other => other,
            };
            emit_store_scalar_single(&mut s, 0, store_dtype, "out_idx", "final_v");
            s.push_str("}\n");
        }
    }

    Ok(LoweredWgsl {
        wgsl: s,
        entry: "ir_main",
        slots,
        mode,
    })
}

fn emit_store_scalar(s: &mut String, out_idx: usize, dtype: DType, idx_expr: &str, val_expr: &str) {
    match dtype {
        DType::F32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = {val_expr};");
        }
        DType::I32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = i32({val_expr});");
        }
        DType::U32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(
                s,
                "    out_{out_idx}[{idx_expr}] = u32(max({val_expr}, 0.0f));"
            );
        }
        _ => unreachable!("16-bit outputs handled in Elementwise2"),
    }
}

fn emit_store_scalar_single(
    s: &mut String,
    out_idx: usize,
    dtype: DType,
    idx_expr: &str,
    val_expr: &str,
) {
    match dtype {
        DType::F32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = {val_expr};");
        }
        DType::I32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = i32({val_expr});");
        }
        DType::U32 => {
            let _ = writeln!(s, "    report({val_expr});");
            let _ = writeln!(
                s,
                "    out_{out_idx}[{idx_expr}] = u32(max({val_expr}, 0.0f));"
            );
        }
        DType::Bf16 => {
            let _ = writeln!(
                s,
                "    let b_{out_idx} = bf16_bits(bitcast<u32>({val_expr}));"
            );
            let _ = writeln!(s, "    report(bitcast<f32>(b_{out_idx} << 16u));");
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = b_{out_idx};");
        }
        DType::F16 => {
            let _ = writeln!(
                s,
                "    let p_{out_idx} = pack2x16float(vec2<f32>({val_expr}, 0.0f));"
            );
            let _ = writeln!(
                s,
                "    report(select({val_expr}, bitcast<f32>(0x7f800000u), (p_{out_idx} & 0x7c00u) == 0x7c00u));"
            );
            let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = p_{out_idx};");
        }
        _ => unreachable!("validated by WGPU_IR_CAPS"),
    }
}

const WGSL_IR_PRELUDE: &str = r#"// Auto-generated deterministic strided IR WGSL helpers.
fn ir_tanh(x: f32) -> f32 {
    if (x > 10.0f) { return 1.0f; }
    if (x < -10.0f) { return -1.0f; }
    return tanh(x);
}
fn ir_erf(x: f32) -> f32 {
    let s = select(1.0f, -1.0f, x < 0.0f);
    let ax = abs(x);
    let t = 1.0f / (1.0f + 0.3275911f * ax);
    let y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}
fn ir_gelu_tanh(x: f32) -> f32 {
    let k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + ir_tanh(k * (x + 0.044715f * x * x * x)));
}
fn ir_relu(x: f32) -> f32 {
    if (nonfinite(x)) { return x; }
    return select(0.0f, x, x > 0.0f);
}
fn ir_max(a: f32, b: f32) -> f32 {
    if (nonfinite(a)) { return a; }
    if (nonfinite(b)) { return b; }
    return max(a, b);
}
fn ir_min(a: f32, b: f32) -> f32 {
    if (nonfinite(a)) { return a; }
    if (nonfinite(b)) { return b; }
    return min(a, b);
}
fn ir_sign(x: f32) -> f32 {
    if (nonfinite(x)) { return x; }
    if (x > 0.0f) { return 1.0f; }
    if (x < 0.0f) { return -1.0f; }
    return 0.0f;
}
fn ir_cast_i32(x: f32) -> f32 {
    if (nonfinite(x)) { return x; }
    return f32(i32(x));
}
fn ir_cast_u32(x: f32) -> f32 {
    if (nonfinite(x)) { return x; }
    return f32(u32(max(x, 0.0f)));
}
fn qnan() -> f32 { return bitcast<f32>(0x7fc00000u); }
fn safe_div(a: f32, b: f32) -> f32 {
    if (b == 0.0f) { return qnan(); }
    return a / b;
}
fn safe_sqrt(x: f32) -> f32 {
    if (x < 0.0f) { return qnan(); }
    return sqrt(x);
}
fn safe_log(x: f32) -> f32 {
    if (x <= 0.0f) { return qnan(); }
    return log(x);
}
fn safe_exp(x: f32) -> f32 {
    return exp(x);
}
fn safe_pow(x: f32, e: f32) -> f32 {
    if (nonfinite(x) || nonfinite(e)) { return qnan(); }
    if (e == 0.0f) { return 1.0f; }
    if (e == 1.0f) { return x; }
    if (e == 2.0f) { return x * x; }
    if (x == 0.0f) {
        if (e > 0.0f) { return 0.0f; }
        return qnan();
    }
    if (x > 0.0f) {
        return pow(x, e);
    }
    if (trunc(e) == e) {
        let m = pow(-x, e);
        let odd = (i32(abs(e)) & 1) != 0;
        return select(m, -m, odd);
    }
    return qnan();
}
fn ir_huber_elem(diff: f32, delta: f32) -> f32 {
    let a = abs(diff);
    if (a <= delta) { return 0.5f * a * a; }
    return delta * (a - 0.5f * delta);
}
fn ir_huber_grad(diff: f32, delta: f32, inv_n: f32) -> f32 {
    if (nonfinite(diff)) { return diff; }
    let a = abs(diff);
    if (a <= delta) { return diff * inv_n; }
    return select(-delta, delta, diff > 0.0f) * inv_n;
}

// Exact 64-bit SplitMix64 emulated over vec2<u32> (x = lo, y = hi).
fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}
fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}
fn u64_mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}
fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p = u64_mul32(a.x, b.x);
    let hi = p.y + a.x * b.y + a.y * b.x;
    return vec2<u32>(p.x, hi);
}
fn splitmix64_mix(z_in: vec2<u32>) -> vec2<u32> {
    var z = z_in;
    z = u64_mul(vec2<u32>(z.x ^ u64_shr(z, 30u).x, z.y ^ u64_shr(z, 30u).y), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = u64_mul(vec2<u32>(z.x ^ u64_shr(z, 27u).x, z.y ^ u64_shr(z, 27u).y), vec2<u32>(0x133111ebu, 0x94d049bbu));
    let s31 = u64_shr(z, 31u);
    return vec2<u32>(z.x ^ s31.x, z.y ^ s31.y);
}
fn ir_dropout_mask(base: vec2<u32>, counter: u32, p: f32, scale: f32) -> f32 {
    let c1 = u64_add(vec2<u32>(counter, 0u), vec2<u32>(1u, 0u));
    let mul = u64_mul(c1, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    let state = u64_add(base, mul);
    let word = splitmix64_mix(state);
    let u = f32(word.y >> 8u) / 16777216.0f;
    return select(0.0f, scale, u >= p);
}

fn decode_coords(flat_in: u32) -> array<u32, 8> {
    var coords: array<u32, 8>;
    let rank = ir_meta[0u];
    var rem = flat_in;
    var d_rev: u32 = rank;
    while (d_rev > 0u) {
        d_rev = d_rev - 1u;
        let dim = ir_meta[2u + d_rev];
        coords[d_rev] = rem % dim;
        rem = rem / dim;
    }
    return coords;
}

fn encode_coords(coords: array<u32, 8>) -> u32 {
    let rank = ir_meta[0u];
    var flat: u32 = 0u;
    for (var d: u32 = 0u; d < rank; d = d + 1u) {
        flat = flat * ir_meta[2u + d] + coords[d];
    }
    return flat;
}

"#;

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{Budget, IrBuilder, Tensor};

    #[test]
    fn lowered_wgsl_uses_nan_propagating_helpers_and_reports_integer_stores() {
        let budget = Budget::new(1 << 20);
        let a = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        let b = Tensor::from_f32(&[3.0, 4.0], &[2], &budget).unwrap();

        // Elementwise graph exercising Relu, Sign, Max, Min and I32/U32 outputs.
        let mut bld = IrBuilder::from_tensors("wgsl_nan_helpers", &[&a, &b]).unwrap();
        let x = bld.input(0);
        let y = bld.input(1);
        let r = bld.unary(IrUnaryOp::Relu, x);
        let sg = bld.unary(IrUnaryOp::Sign, y);
        let mx = bld.binary(IrBinaryOp::Max, r, sg);
        let mn = bld.binary(IrBinaryOp::Min, mx, y);
        bld.output_elementwise(mn, DType::I32);
        bld.output_elementwise(mx, DType::U32);
        let graph = bld.build("wgsl_nan_helpers").unwrap();

        let lowered = lower_to_wgsl("wgsl_nan_helpers", &graph).unwrap();
        let dag_start = lowered.wgsl.find("fn eval_dag(").unwrap();
        let dag_end = lowered.wgsl[dag_start..].find("}\n\n").unwrap() + dag_start;
        let eval_dag_src = &lowered.wgsl[dag_start..dag_end];

        assert!(
            eval_dag_src.contains("ir_relu("),
            "missing ir_relu:\n{eval_dag_src}"
        );
        assert!(
            eval_dag_src.contains("ir_sign("),
            "missing ir_sign:\n{eval_dag_src}"
        );
        assert!(
            eval_dag_src.contains("ir_max("),
            "missing ir_max:\n{eval_dag_src}"
        );
        assert!(
            eval_dag_src.contains("ir_min("),
            "missing ir_min:\n{eval_dag_src}"
        );
        assert!(
            !eval_dag_src.contains(" max("),
            "raw max in eval_dag:\n{eval_dag_src}"
        );
        assert!(
            !eval_dag_src.contains(" min("),
            "raw min in eval_dag:\n{eval_dag_src}"
        );

        let main_start = lowered.wgsl.find("fn ir_main(").unwrap();
        let main_src = &lowered.wgsl[main_start..];
        assert!(
            main_src.contains("report(res.o0);\n    out_0[flat] = i32(res.o0);"),
            "missing report before I32 store:\n{main_src}"
        );
        assert!(
            main_src.contains("report(res.o1);\n    out_1[flat] = u32(max(res.o1, 0.0f));"),
            "missing report before U32 store:\n{main_src}"
        );
    }

    #[test]
    fn lowered_wgsl_guards_pow_huber_grad_and_integer_casts() {
        let budget = Budget::new(1 << 20);
        let a = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();

        let mut bld = IrBuilder::from_tensors("wgsl_nf_guards", &[&a]).unwrap();
        let x = bld.input(0);
        let p = bld.unary(IrUnaryOp::PowConst(0.0), x);
        let hg = bld.push(IrNode::HuberGrad {
            diff: p,
            delta: 1.0,
            inv_n: 0.5,
        });
        let ci = bld.cast(hg, DType::I32);
        let cu = bld.cast(ci, DType::U32);
        bld.output_elementwise(cu, DType::F32);
        let graph = bld.build("wgsl_nf_guards").unwrap();

        let lowered = lower_to_wgsl("wgsl_nf_guards", &graph).unwrap();
        let dag_start = lowered.wgsl.find("fn eval_dag(").unwrap();
        let dag_end = lowered.wgsl[dag_start..].find("}\n\n").unwrap() + dag_start;
        let eval_dag_src = &lowered.wgsl[dag_start..dag_end];

        assert!(
            eval_dag_src.contains("ir_cast_i32("),
            "missing ir_cast_i32 in eval_dag:\n{eval_dag_src}"
        );
        assert!(
            eval_dag_src.contains("ir_cast_u32("),
            "missing ir_cast_u32 in eval_dag:\n{eval_dag_src}"
        );
        assert!(
            lowered
                .wgsl
                .contains("fn safe_pow(x: f32, e: f32) -> f32 {\n    if (nonfinite(x) || nonfinite(e)) { return qnan(); }"),
            "missing nonfinite guard in safe_pow"
        );
        assert!(
            lowered
                .wgsl
                .contains("fn ir_huber_grad(diff: f32, delta: f32, inv_n: f32) -> f32 {\n    if (nonfinite(diff)) { return diff; }"),
            "missing nonfinite guard in ir_huber_grad"
        );
    }
}
