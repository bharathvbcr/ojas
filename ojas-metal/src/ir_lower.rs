//! Deterministic Metal Shading Language (MSL) lowering for [`ojas_core::IrGraph`].
//!
//! Lowered MSL kernels are shape- and stride-agnostic: tensor dimensions,
//! broadcast strides, and element offsets are passed via `ir_meta` (`buffer(0)`),
//! so repeated invocations with different shapes or non-contiguous views hit the
//! bounded [`ojas_core::IrPipelineCache`] without recompiling.

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use ojas_core::{
    mix_seed_stream, DType, IrBinaryOp, IrCapabilities, IrGraph, IrNode, IrOutput, IrReduceOp,
    IrUnaryOp, OjasError, MAX_IR_INPUTS, MAX_IR_NODES, MAX_IR_OUTPUTS, MAX_IR_RANK,
};

/// Capabilities of the Metal MSL IR backend.
///
/// Metal natively supports `float`, `half`, `bfloat`, `char`, `short`, `int`,
/// `uchar`, `uint`, and `bool`. Unsupported dtypes (`F64`, `I64`, `Fp8E4M3`,
/// `Fp8E5M2`) fail closed with [`OjasError::Dtype`] — zero silent CPU fallback.
pub const METAL_IR_CAPS: IrCapabilities = IrCapabilities {
    supported_dtypes: &[
        DType::F32,
        DType::F16,
        DType::Bf16,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::U8,
        DType::U32,
        DType::Bool,
    ],
    supports_strided: true,
    supports_broadcast: true,
    supports_reduce_all: true,
    supports_reduce_axis: true,
    max_rank: MAX_IR_RANK,
    max_inputs: MAX_IR_INPUTS,
    max_outputs: MAX_IR_OUTPUTS,
    max_nodes: MAX_IR_NODES,
};

/// Threadgroup size for Metal IR kernels.
pub const METAL_IR_TG_SIZE: u32 = 256;

/// Execution mode for a lowered Metal IR kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalIrMode {
    /// Elementwise kernel writing one output element per thread.
    Elementwise,
    /// Full reduction kernel reducing all elements into a scalar.
    ReduceAll,
    /// Axis reduction kernel reducing along a single axis.
    ReduceAxis {
        /// Axis index to reduce.
        axis: usize,
    },
}

/// Output of lowering an [`IrGraph`] to MSL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredMsl {
    /// Generated Metal Shading Language source code.
    pub msl: String,
    /// Kernel entry-point function name.
    pub entry: String,
    /// Execution mode of the lowered kernel.
    pub mode: MetalIrMode,
}

/// Pack `ir_meta: Vec<u32>` for a validated [`IrGraph`] (identical layout to wgpu).
pub fn pack_ir_meta(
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

fn msl_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "float",
        DType::F16 => "half",
        DType::Bf16 => "bfloat",
        DType::I8 => "char",
        DType::I16 => "short",
        DType::I32 => "int",
        DType::U8 => "uchar",
        DType::U32 => "uint",
        DType::Bool => "uchar",
        _ => unreachable!("validated by METAL_IR_CAPS"),
    }
}

fn msl_f32(v: f32) -> String {
    if v.is_nan() {
        return "as_type<float>(0x7fc00000u)".to_string();
    }
    if v == f32::INFINITY {
        return "as_type<float>(0x7f800000u)".to_string();
    }
    if v == f32::NEG_INFINITY {
        return "as_type<float>(0xff800000u)".to_string();
    }
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}

/// Lower a validated [`IrGraph`] into deterministic MSL source.
pub fn lower_to_msl(op: &'static str, graph: &IrGraph) -> Result<LoweredMsl, OjasError> {
    graph.validate(op)?;
    graph.check_capabilities(op, &METAL_IR_CAPS)?;

    let mode = if graph
        .outputs
        .iter()
        .all(|o| matches!(o, IrOutput::Elementwise { .. }))
    {
        MetalIrMode::Elementwise
    } else if graph.outputs.len() == 1 {
        match graph.outputs[0] {
            IrOutput::ReduceAll { .. } => MetalIrMode::ReduceAll,
            IrOutput::ReduceAxis { axis, .. } => MetalIrMode::ReduceAxis { axis },
            IrOutput::Elementwise { .. } => unreachable!(),
        }
    } else {
        return Err(OjasError::Unsupported {
            op,
            detail: "Metal IR does not support multiple outputs when a reduction output is present"
                .to_string(),
        });
    };

    let mut hasher = DefaultHasher::new();
    graph.cache_key().hash(&mut hasher);
    let entry = format!("ojas_ir_{:016x}", hasher.finish());

    let mut s = String::with_capacity(4096);
    s.push_str(MSL_IR_PRELUDE);

    // Emit DAG evaluation helper.
    s.push_str("struct IrRes {\n");
    for j in 0..graph.outputs.len() {
        let _ = writeln!(s, "    float o{j};");
    }
    s.push_str("};\n\n");

    s.push_str("static inline IrRes eval_dag(\n");
    s.push_str("    uint flat,\n");
    s.push_str("    const thread uint coords[8],\n");
    s.push_str("    device const uint* ir_meta,\n");
    s.push_str("    device atomic_uint* fault");
    for (i, inp) in graph.inputs.iter().enumerate() {
        let ty = msl_dtype(inp.dtype);
        let _ = write!(s, ",\n    device const {ty}* in_{i}");
    }
    s.push_str("\n) {\n");
    s.push_str("    uint rank = ir_meta[0];\n");

    let mut dropout_idx = 0usize;
    for (i, node) in graph.nodes.iter().enumerate() {
        match *node {
            IrNode::Input(inp_idx) => {
                let meta_base = 10 + inp_idx * 9;
                let dtype = graph.inputs[inp_idx].dtype;
                let _ = writeln!(s, "    uint idx_{i} = ir_meta[{meta_base}];");
                let _ = writeln!(s, "    for (uint d = 0; d < rank; ++d) {{ idx_{i} += coords[d] * ir_meta[{meta_base} + 1 + d]; }}");
                let _ = writeln!(s, "    float n{i} = float(in_{inp_idx}[idx_{i}]);");
                if dtype.is_float() {
                    let _ = writeln!(s, "    ir_report(fault, n{i});");
                }
            }
            IrNode::ConstF32(v) => {
                let _ = writeln!(s, "    float n{i} = {};", msl_f32(v));
            }
            IrNode::ConstF64(v) => {
                let _ = writeln!(s, "    float n{i} = {};", msl_f32(v as f32));
            }
            IrNode::ConstI64(v) => {
                let _ = writeln!(s, "    float n{i} = {};", msl_f32(v as f32));
            }
            IrNode::ConstU32(v) => {
                let _ = writeln!(s, "    float n{i} = {};", msl_f32(v as f32));
            }
            IrNode::ConstBool(v) => {
                let _ = writeln!(s, "    float n{i} = {};", if v { "1.0f" } else { "0.0f" });
            }
            IrNode::Unary { op: uop, x } => {
                let xv = format!("n{}", x.0);
                let expr = match uop {
                    IrUnaryOp::Identity => xv,
                    IrUnaryOp::Neg => format!("-({xv})"),
                    IrUnaryOp::Abs => format!("fabs({xv})"),
                    IrUnaryOp::Sqrt => format!("ir_safe_sqrt({xv})"),
                    IrUnaryOp::Exp => format!("exp({xv})"),
                    IrUnaryOp::Log => format!("ir_safe_log({xv})"),
                    IrUnaryOp::Tanh => format!("ir_tanh({xv})"),
                    IrUnaryOp::Erf => format!("ir_erf({xv})"),
                    IrUnaryOp::Relu => format!("fmax({xv}, 0.0f)"),
                    IrUnaryOp::Silu => format!("({xv} * ir_sigmoid({xv}))"),
                    IrUnaryOp::Sigmoid => format!("ir_sigmoid({xv})"),
                    IrUnaryOp::GeluErf => {
                        format!("(0.5f * {xv} * (1.0f + ir_erf({xv} * 0.7071067811865475f)))")
                    }
                    IrUnaryOp::GeluTanh => format!("ir_gelu_tanh({xv})"),
                    IrUnaryOp::Sign => format!("ir_sign({xv})"),
                    IrUnaryOp::PowConst(e) => format!("ir_safe_pow({xv}, {})", msl_f32(e)),
                    IrUnaryOp::ScaleConst(c) => format!("({xv} * {})", msl_f32(c)),
                };
                let _ = writeln!(s, "    float n{i} = {expr};");
            }
            IrNode::Binary { op: bop, a, b } => {
                let av = format!("n{}", a.0);
                let bv = format!("n{}", b.0);
                let expr = match bop {
                    IrBinaryOp::Add => format!("({av} + {bv})"),
                    IrBinaryOp::Sub => format!("({av} - {bv})"),
                    IrBinaryOp::Mul => format!("({av} * {bv})"),
                    IrBinaryOp::Div => format!("ir_safe_div({av}, {bv})"),
                    IrBinaryOp::Pow => format!("ir_safe_pow({av}, {bv})"),
                    IrBinaryOp::Max => format!("fmax({av}, {bv})"),
                    IrBinaryOp::Min => format!("fmin({av}, {bv})"),
                    IrBinaryOp::Eq => format!("({av} == {bv} ? 1.0f : 0.0f)"),
                    IrBinaryOp::Lt => format!("({av} < {bv} ? 1.0f : 0.0f)"),
                    IrBinaryOp::Le => format!("({av} <= {bv} ? 1.0f : 0.0f)"),
                    IrBinaryOp::Gt => format!("({av} > {bv} ? 1.0f : 0.0f)"),
                    IrBinaryOp::Ge => format!("({av} >= {bv} ? 1.0f : 0.0f)"),
                };
                let _ = writeln!(s, "    float n{i} = {expr};");
            }
            IrNode::Select { cond, t, f } => {
                let _ = writeln!(
                    s,
                    "    float n{i} = (n{} != 0.0f) ? n{} : n{};",
                    cond.0, t.0, f.0
                );
            }
            IrNode::Cast { x, to } => {
                let xv = format!("n{}", x.0);
                let ty = msl_dtype(to);
                let expr = if to == DType::Bool {
                    format!("({xv} != 0.0f ? 1.0f : 0.0f)")
                } else {
                    format!("float({ty}({xv}))")
                };
                let _ = writeln!(s, "    float n{i} = {expr};");
            }
            IrNode::DropoutMask { p, .. } => {
                let meta_off = 10 + graph.inputs.len() * 9 + dropout_idx * 2;
                dropout_idx += 1;
                if p == 0.0 {
                    let _ = writeln!(s, "    float n{i} = 1.0f;");
                } else {
                    let scale = (1.0f64 / (1.0f64 - f64::from(p))) as f32;
                    let _ = writeln!(
                        s,
                        "    float n{i} = ir_dropout_mask(ulong(ir_meta[{meta_off}]) | (ulong(ir_meta[{}]) << 32ull), ulong(flat), {}, {});",
                        meta_off + 1,
                        msl_f32(p),
                        msl_f32(scale)
                    );
                }
            }
            IrNode::HuberElem { diff, delta } => {
                let _ = writeln!(
                    s,
                    "    float n{i} = ir_huber_elem(n{}, {});",
                    diff.0,
                    msl_f32(delta)
                );
            }
            IrNode::HuberGrad { diff, delta, inv_n } => {
                let _ = writeln!(
                    s,
                    "    float n{i} = ir_huber_grad(n{}, {}, {});",
                    diff.0,
                    msl_f32(delta),
                    msl_f32(inv_n)
                );
            }
        }
    }

    s.push_str("    IrRes res;\n");
    for (j, out) in graph.outputs.iter().enumerate() {
        let _ = writeln!(s, "    res.o{j} = n{};", out.node().0);
    }
    s.push_str("    return res;\n}\n\n");

    // Kernel signature:
    // buffer(0) = ir_meta, buffer(1) = fault, buffer(2) = count (uint),
    // buffer(3..3+N) = inputs, buffer(3+N..) = outputs.
    let _ = writeln!(s, "kernel void {entry}(");
    s.push_str("    device const uint* ir_meta [[buffer(0)]],\n");
    s.push_str("    device atomic_uint* fault [[buffer(1)]],\n");
    s.push_str("    constant uint& count [[buffer(2)]]");
    for (i, inp) in graph.inputs.iter().enumerate() {
        let b = 3 + i;
        let ty = msl_dtype(inp.dtype);
        let _ = write!(s, ",\n    device const {ty}* in_{i} [[buffer({b})]]");
    }
    let out_base = 3 + graph.inputs.len();
    for (j, out) in graph.outputs.iter().enumerate() {
        let b = out_base + j;
        let ty = msl_dtype(out.dtype());
        let _ = write!(s, ",\n    device {ty}* out_{j} [[buffer({b})]]");
    }
    let in_args: String = (0..graph.inputs.len())
        .map(|i| format!(", in_{i}"))
        .collect();

    match mode {
        MetalIrMode::Elementwise => {
            s.push_str(",\n    uint flat [[thread_position_in_grid]]\n) {\n");
            s.push_str("    if (flat >= count) return;\n");
            s.push_str("    uint coords[8];\n");
            s.push_str("    ir_decode_coords(flat, ir_meta, coords);\n");
            let _ = writeln!(
                s,
                "    IrRes res = eval_dag(flat, coords, ir_meta, fault{in_args});"
            );
            for (j, out) in graph.outputs.iter().enumerate() {
                emit_msl_store(&mut s, j, out.dtype(), "flat", &format!("res.o{j}"));
            }
            s.push_str("}\n");
        }
        MetalIrMode::ReduceAll => {
            let (rop, dtype) = match graph.outputs[0] {
                IrOutput::ReduceAll { op, dtype, .. } => (op, dtype),
                _ => unreachable!(),
            };
            s.push_str(",\n    uint tid [[thread_index_in_threadgroup]]\n) {\n");
            s.push_str("    threadgroup float smem_val[256];\n");
            s.push_str("    threadgroup uint smem_has[256];\n");
            s.push_str("    float acc = 0.0f;\n");
            s.push_str("    uint has = 0u;\n");
            s.push_str("    for (uint idx = tid; idx < count; idx += 256u) {\n");
            s.push_str("        uint coords[8];\n");
            s.push_str("        ir_decode_coords(idx, ir_meta, coords);\n");
            let _ = writeln!(
                s,
                "        float v = eval_dag(idx, coords, ir_meta, fault{in_args}).o0;"
            );
            s.push_str("        ir_report(fault, v);\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("        acc += v; has = 1u;\n");
                }
                IrReduceOp::Max => {
                    s.push_str("        if (has == 0u || v > acc) { acc = v; has = 1u; }\n");
                }
                IrReduceOp::Min => {
                    s.push_str("        if (has == 0u || v < acc) { acc = v; has = 1u; }\n");
                }
            }
            s.push_str("    }\n");
            s.push_str("    smem_val[tid] = acc;\n");
            s.push_str("    smem_has[tid] = has;\n");
            s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            s.push_str("    for (uint stride = 128u; stride > 0u; stride >>= 1u) {\n");
            s.push_str("        if (tid < stride && smem_has[tid + stride] != 0u) {\n");
            s.push_str("            float ov = smem_val[tid + stride];\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("            smem_val[tid] += ov; smem_has[tid] = 1u;\n");
                }
                IrReduceOp::Max => {
                    s.push_str("            if (smem_has[tid] == 0u || ov > smem_val[tid]) { smem_val[tid] = ov; smem_has[tid] = 1u; }\n");
                }
                IrReduceOp::Min => {
                    s.push_str("            if (smem_has[tid] == 0u || ov < smem_val[tid]) { smem_val[tid] = ov; smem_has[tid] = 1u; }\n");
                }
            }
            s.push_str("        }\n");
            s.push_str("        threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            s.push_str("    }\n");
            s.push_str("    if (tid == 0u) {\n");
            match rop {
                IrReduceOp::Mean => {
                    s.push_str("        float final_v = smem_val[0] / float(count);\n");
                }
                _ => {
                    s.push_str("        float final_v = smem_val[0];\n");
                }
            }
            emit_msl_store(&mut s, 0, dtype, "0u", "final_v");
            s.push_str("    }\n");
            s.push_str("}\n");
        }
        MetalIrMode::ReduceAxis { axis } => {
            let (rop, dtype) = match graph.outputs[0] {
                IrOutput::ReduceAxis { op, dtype, .. } => (op, dtype),
                _ => unreachable!(),
            };
            s.push_str(",\n    uint out_idx [[thread_position_in_grid]]\n) {\n");
            s.push_str("    if (out_idx >= count) return;\n");
            s.push_str("    uint rank = ir_meta[0];\n");
            let _ = writeln!(s, "    uint axis = {axis}u;");
            s.push_str("    uint red_dim = ir_meta[2u + axis];\n");
            s.push_str("    uint coords[8];\n");
            s.push_str("    uint rem = out_idx;\n");
            s.push_str("    for (int d = int(rank) - 1; d >= 0; --d) {\n");
            s.push_str("        if (uint(d) == axis) { coords[d] = 0u; }\n");
            s.push_str("        else { uint dim = ir_meta[2u + uint(d)]; coords[d] = rem % dim; rem /= dim; }\n");
            s.push_str("    }\n");
            s.push_str("    float acc = 0.0f;\n");
            s.push_str("    for (uint k = 0u; k < red_dim; ++k) {\n");
            s.push_str("        coords[axis] = k;\n");
            s.push_str("        uint flat = ir_encode_coords(coords, ir_meta);\n");
            let _ = writeln!(
                s,
                "        float v = eval_dag(flat, coords, ir_meta, fault{in_args}).o0;"
            );
            s.push_str("        ir_report(fault, v);\n");
            match rop {
                IrReduceOp::Sum | IrReduceOp::Mean => {
                    s.push_str("        acc += v;\n");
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
                    s.push_str("    float final_v = acc / float(red_dim);\n");
                }
                _ => {
                    s.push_str("    float final_v = acc;\n");
                }
            }
            emit_msl_store(&mut s, 0, dtype, "out_idx", "final_v");
            s.push_str("}\n");
        }
    }

    Ok(LoweredMsl {
        msl: s,
        entry,
        mode,
    })
}

fn emit_msl_store(s: &mut String, out_idx: usize, dtype: DType, idx_expr: &str, val_expr: &str) {
    if dtype.is_float() {
        let _ = writeln!(s, "    ir_report(fault, {val_expr});");
    }
    let ty = msl_dtype(dtype);
    if dtype == DType::Bool {
        let _ = writeln!(
            s,
            "    out_{out_idx}[{idx_expr}] = ({val_expr} != 0.0f) ? uchar(1) : uchar(0);"
        );
    } else {
        let _ = writeln!(s, "    out_{out_idx}[{idx_expr}] = {ty}({val_expr});");
    }
}

const MSL_IR_PRELUDE: &str = r#"#include <metal_stdlib>
using namespace metal;

static inline bool ir_nonfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) == 0x7f800000u;
}
static inline void ir_report(device atomic_uint* fault, float x) {
    if (ir_nonfinite(x)) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
}
static inline float ir_qnan() { return as_type<float>(0x7fc00000u); }
static inline float ir_sigmoid(float x) {
    if (x >= 0.0f) { return 1.0f / (1.0f + exp(-x)); }
    float z = exp(x);
    return z / (1.0f + z);
}
static inline float ir_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return tanh(x);
}
static inline float ir_erf(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}
static inline float ir_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + ir_tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
static inline float ir_sign(float x) {
    if (x > 0.0f) return 1.0f;
    if (x < 0.0f) return -1.0f;
    return 0.0f;
}
static inline float ir_safe_div(float a, float b) {
    if (b == 0.0f) return ir_qnan();
    return a / b;
}
static inline float ir_safe_sqrt(float x) {
    if (x < 0.0f) return ir_qnan();
    return sqrt(x);
}
static inline float ir_safe_log(float x) {
    if (x <= 0.0f) return ir_qnan();
    return log(x);
}
static inline float ir_safe_pow(float x, float e) {
    if (e == 0.0f) return 1.0f;
    if (e == 1.0f) return x;
    if (e == 2.0f) return x * x;
    if (x == 0.0f) return e > 0.0f ? 0.0f : ir_qnan();
    if (x > 0.0f) return pow(x, e);
    if (trunc(e) == e) {
        float m = pow(-x, e);
        bool odd = (int(fabs(e)) & 1) != 0;
        return odd ? -m : m;
    }
    return ir_qnan();
}
static inline float ir_huber_elem(float diff, float delta) {
    float a = fabs(diff);
    return (a <= delta) ? (0.5f * a * a) : (delta * (a - 0.5f * delta));
}
static inline float ir_huber_grad(float diff, float delta, float inv_n) {
    float a = fabs(diff);
    if (a <= delta) return diff * inv_n;
    return ((diff > 0.0f) ? delta : -delta) * inv_n;
}
static inline ulong ir_splitmix64(ulong z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static inline float ir_dropout_mask(ulong base, ulong counter, float p, float scale) {
    ulong state = base + (counter + 1ull) * 0x9e3779b97f4a7c15ull;
    ulong word = ir_splitmix64(state);
    float u = float(word >> 40) / 16777216.0f;
    return (u >= p) ? scale : 0.0f;
}
static inline void ir_decode_coords(uint flat, device const uint* ir_meta, thread uint coords[8]) {
    uint rank = ir_meta[0];
    uint rem = flat;
    for (int d = int(rank) - 1; d >= 0; --d) {
        uint dim = ir_meta[2u + uint(d)];
        coords[d] = rem % dim;
        rem /= dim;
    }
}
static inline uint ir_encode_coords(const thread uint coords[8], device const uint* ir_meta) {
    uint rank = ir_meta[0];
    uint flat = 0u;
    for (uint d = 0u; d < rank; ++d) {
        flat = flat * ir_meta[2u + d] + coords[d];
    }
    return flat;
}

"#;

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use ojas_core::{ir, Budget, DType, IrPipelineCache, OjasError, Tensor};

    use super::*;

    #[test]
    fn lowers_all_20_ops_and_strided_f16_deterministically() {
        let b = Budget::new(1 << 20);
        let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &b).unwrap();
        let x = Tensor::from_f32(&[0.5, 1.5, 2.5, 3.5], &[2, 2], &b).unwrap();
        let g = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[2, 2], &b).unwrap();

        let graphs = [
            ("sub_forward", ir::ops::sub_forward(&a, &x).unwrap()),
            ("sub_backward", ir::ops::sub_backward(&g).unwrap()),
            ("div_forward", ir::ops::div_forward(&a, &x).unwrap()),
            ("div_backward", ir::ops::div_backward(&a, &x, &g).unwrap()),
            ("pow_forward", ir::ops::pow_forward(&a, 2.5).unwrap()),
            ("pow_backward", ir::ops::pow_backward(&a, &g, 2.5).unwrap()),
            ("sqrt_forward", ir::ops::sqrt_forward(&a).unwrap()),
            ("sqrt_backward", ir::ops::sqrt_backward(&a, &g).unwrap()),
            ("exp_forward", ir::ops::exp_forward(&a).unwrap()),
            ("exp_backward", ir::ops::exp_backward(&a, &g).unwrap()),
            ("log_forward", ir::ops::log_forward(&a).unwrap()),
            ("log_backward", ir::ops::log_backward(&a, &g).unwrap()),
            (
                "dropout_forward",
                ir::ops::dropout_forward(&a, 0.5, 7, 11).unwrap(),
            ),
            (
                "dropout_backward",
                ir::ops::dropout_backward(&a, &g).unwrap(),
            ),
            (
                "mse_loss_forward",
                ir::ops::mse_loss_forward(&a, &x).unwrap(),
            ),
            (
                "mse_loss_backward",
                ir::ops::mse_loss_backward(&a, &x).unwrap(),
            ),
            ("l1_loss_forward", ir::ops::l1_loss_forward(&a, &x).unwrap()),
            (
                "l1_loss_backward",
                ir::ops::l1_loss_backward(&a, &x).unwrap(),
            ),
            (
                "huber_loss_forward",
                ir::ops::huber_loss_forward(&a, &x, 1.0).unwrap(),
            ),
            (
                "huber_loss_backward",
                ir::ops::huber_loss_backward(&a, &x, 1.0).unwrap(),
            ),
        ];

        for (name, graph) in &graphs {
            let l1 = lower_to_msl(name, graph).unwrap();
            let l2 = lower_to_msl(name, graph).unwrap();
            assert_eq!(l1, l2, "{name}: MSL lowering must be deterministic");
            assert!(l1.msl.contains("kernel void ojas_ir_"));
        }

        // F16 + non-contiguous strided broadcast lowers cleanly.
        let f16_t = Tensor::zeros(&[3, 4], DType::F16, &b).unwrap();
        let f16_v = f16_t.view(&[4, 3], &[1, 4], 0).unwrap();
        let f16_row = Tensor::zeros(&[1, 3], DType::F16, &b).unwrap();
        let g_f16 = ir::ops::sub_forward(&f16_v, &f16_row).unwrap();
        let lowered_f16 = lower_to_msl("sub_forward", &g_f16).unwrap();
        assert!(lowered_f16.msl.contains("device const half* in_0"));
        assert!(lowered_f16.msl.contains("device half* out_0"));
    }

    #[test]
    fn metal_ir_fails_closed_on_unsupported_dtypes_and_enforces_cache_bounds() {
        let b = Budget::new(1 << 20);
        for bad_dt in [DType::F64, DType::I64, DType::Fp8E4M3, DType::Fp8E5M2] {
            let t = Tensor::zeros(&[4], bad_dt, &b).unwrap();
            let g = ir::ops::exp_forward(&t).unwrap();
            let err = lower_to_msl("exp_forward", &g).unwrap_err();
            assert!(
                matches!(err, OjasError::Dtype { got, .. } if got == bad_dt),
                "expected Dtype error for {bad_dt:?}, got {err:?}"
            );
        }

        let mut cache: IrPipelineCache<LoweredMsl> =
            IrPipelineCache::new(2, 128 * 1024, Some(Duration::from_secs(5))).unwrap();
        for shape in [&[2usize, 4][..], &[4, 8][..]] {
            let t1 = Tensor::zeros(shape, DType::F32, &b).unwrap();
            let t2 = Tensor::zeros(shape, DType::F32, &b).unwrap();
            let g = ir::ops::sub_forward(&t1, &t2).unwrap();
            let _ = cache
                .get_or_compile("sub_forward", g.cache_key(), Some(&b), || {
                    let l = lower_to_msl("sub_forward", &g)?;
                    let bytes = (l.msl.len() as u64).max(1);
                    Ok((l, bytes))
                })
                .unwrap();
        }
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 1);
    }
}
