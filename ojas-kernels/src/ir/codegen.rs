//! Multi-target code generators lowering [`KernelIr`] to WGSL, CUDA C, HIP C++, and MSL.

use std::fmt::Write as _;

use ojas_core::OjasError;

use super::catalog::{all_ops, kernel_ir};
use super::{
    BinOp, BufferAccess, Expr, KernelIr, KernelNumerics, OpKind, ScalarType, Stmt, Target, UnaryOp,
};

/// A single compiled kernel source emitted from the portable IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledKernel {
    pub op: OpKind,
    pub entry_point: String,
    pub target: Target,
    pub numerics: KernelNumerics,
    pub source: String,
}

/// A complete compiled module containing all 120 `Backend` ops for one target and numerics mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledModule {
    pub target: Target,
    pub numerics: KernelNumerics,
    pub kernels: Vec<CompiledKernel>,
    pub source: String,
}

/// Lower `(op, numerics)` to a validated target kernel source.
pub fn emit_kernel(
    op: OpKind,
    target: Target,
    numerics: KernelNumerics,
) -> Result<CompiledKernel, OjasError> {
    let ir = kernel_ir(op, numerics)?;
    emit_ir(&ir, target)
}

/// Lower a validated [`KernelIr`] to target source text.
pub fn emit_ir(ir: &KernelIr, target: Target) -> Result<CompiledKernel, OjasError> {
    ir.validate()?;
    let mut source = String::new();
    emit_header(&mut source, target, ir.numerics);
    emit_kernel_body(&mut source, ir, target);
    Ok(CompiledKernel {
        op: ir.op,
        entry_point: ir.entry_point.clone(),
        target,
        numerics: ir.numerics,
        source,
    })
}

/// Compile all 120 `Backend` ops into a single target module for `(target, numerics)`.
pub fn emit_module(target: Target, numerics: KernelNumerics) -> Result<CompiledModule, OjasError> {
    let mut module_source = String::new();
    emit_header(&mut module_source, target, numerics);
    let mut kernels = Vec::with_capacity(all_ops().len());
    for &op in all_ops() {
        let ir = kernel_ir(op, numerics)?;
        let mut kernel_src = String::new();
        emit_kernel_body(&mut kernel_src, &ir, target);
        module_source.push_str(&kernel_src);
        module_source.push('\n');
        let mut standalone = String::new();
        emit_header(&mut standalone, target, numerics);
        standalone.push_str(&kernel_src);
        kernels.push(CompiledKernel {
            op,
            entry_point: ir.entry_point,
            target,
            numerics,
            source: standalone,
        });
    }
    Ok(CompiledModule {
        target,
        numerics,
        kernels,
        source: module_source,
    })
}

fn emit_header(out: &mut String, target: Target, numerics: KernelNumerics) {
    match target {
        Target::Wgsl => {
            let _ = writeln!(
                out,
                "// ojas portable IR -> WGSL ({})\n\
                 @group(0) @binding(0) var<uniform> params: array<vec4<u32>, 4>;\n\
                 @group(0) @binding(1) var<storage, read_write> fault: array<atomic<u32>, 4>;\n\
                 fn param_u32(idx: u32) -> u32 {{ return params[idx / 4u][idx % 4u]; }}\n\
                 fn param_f32(idx: u32) -> f32 {{ return bitcast<f32>(param_u32(idx)); }}\n\
                 fn ojas_erf_f32(x: f32) -> f32 {{\n\
                     let s = select(-1.0, 1.0, x >= 0.0);\n\
                     let ax = abs(x);\n\
                     let t = 1.0 / (1.0 + 0.3275911 * ax);\n\
                     let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;\n\
                     return s * (1.0 - p * exp(-(ax * ax)));\n\
                 }}\n\
                 fn ojas_report_fault(v: f32) {{\n\
                     let bits = bitcast<u32>(v);\n\
                     if ((bits & 0x7f800000u) == 0x7f800000u) {{\n\
                         let op_id = param_u32(15u);\n\
                         atomicMax(&fault[2u], op_id);\n\
                     }}\n\
                 }}\n",
                numerics.suffix()
            );
        }
        Target::Cuda => {
            if numerics == KernelNumerics::Exact {
                let _ = writeln!(
                    out,
                    "// ojas portable IR -> CUDA C (exact: IEEE-754 single-precision, no contraction)\n\
                     #pragma STDC FP_CONTRACT OFF\n\
                     __device__ __forceinline__ float ojas_add_rn(float a, float b) {{ return __fadd_rn(a, b); }}\n\
                     __device__ __forceinline__ float ojas_sub_rn(float a, float b) {{ return __fsub_rn(a, b); }}\n\
                     __device__ __forceinline__ float ojas_mul_rn(float a, float b) {{ return __fmul_rn(a, b); }}\n\
                     __device__ __forceinline__ float ojas_div_rn(float a, float b) {{ return __fdiv_rn(a, b); }}\n\
                     __device__ __forceinline__ float ojas_sqrt_rn(float a) {{ return __fsqrt_rn(a); }}\n"
                );
            } else {
                let _ = writeln!(out, "// ojas portable IR -> CUDA C (fast)");
            }
            let _ = writeln!(
                out,
                "__device__ __forceinline__ float ojas_bits_to_f32(unsigned int u) {{ return __uint_as_float(u); }}\n\
                 __device__ __forceinline__ void ojas_report_fault(unsigned int* fault, const unsigned int* params, float v) {{\n\
                     unsigned int bits = __float_as_uint(v);\n\
                     if ((bits & 0x7f800000u) == 0x7f800000u) {{ atomicMax(&fault[2], params[15]); }}\n\
                 }}\n"
            );
        }
        Target::Hip => {
            let _ = writeln!(
                out,
                "// ojas portable IR -> HIP C++ ({})\n\
                 #include <hip/hip_runtime.h>",
                numerics.suffix()
            );
            if numerics == KernelNumerics::Exact {
                let _ = writeln!(
                    out,
                    "#pragma STDC FP_CONTRACT OFF\n\
                     #pragma clang fp contract(off)\n\
                     __device__ __forceinline__ float ojas_add_rn(float a, float b) {{ return a + b; }}\n\
                     __device__ __forceinline__ float ojas_sub_rn(float a, float b) {{ return a - b; }}\n\
                     __device__ __forceinline__ float ojas_mul_rn(float a, float b) {{ return a * b; }}\n\
                     __device__ __forceinline__ float ojas_div_rn(float a, float b) {{ return a / b; }}\n\
                     __device__ __forceinline__ float ojas_sqrt_rn(float a) {{ return sqrtf(a); }}\n"
                );
            }
            let _ = writeln!(
                out,
                "__device__ __forceinline__ float ojas_bits_to_f32(unsigned int u) {{ return __uint_as_float(u); }}\n\
                 __device__ __forceinline__ void ojas_report_fault(unsigned int* fault, const unsigned int* params, float v) {{\n\
                     unsigned int bits = __float_as_uint(v);\n\
                     if ((bits & 0x7f800000u) == 0x7f800000u) {{ atomicMax(&fault[2], params[15]); }}\n\
                 }}\n"
            );
        }
        Target::Msl => {
            let _ = writeln!(
                out,
                "// ojas portable IR -> MSL ({})\n\
                 // Platform constraint: Apple Silicon hardware flushes subnormal f32 values to zero.\n\
                 #include <metal_stdlib>\n\
                 using namespace metal;",
                numerics.suffix()
            );
            if numerics == KernelNumerics::Exact {
                let _ = writeln!(
                    out,
                    "#pragma clang fp contract(off)\n\
                     inline float ojas_add_rn(float a, float b) {{ return a + b; }}\n\
                     inline float ojas_sub_rn(float a, float b) {{ return a - b; }}\n\
                     inline float ojas_mul_rn(float a, float b) {{ return a * b; }}\n\
                     inline float ojas_div_rn(float a, float b) {{ return a / b; }}\n\
                     inline float ojas_sqrt_rn(float a) {{ return precise::sqrt(a); }}\n"
                );
            }
            let _ = writeln!(
                out,
                "inline float ojas_erf_f32(float x) {{\n\
                     float s = (x >= 0.0f) ? 1.0f : -1.0f;\n\
                     float ax = abs(x);\n\
                     float t = 1.0f / (1.0f + 0.3275911f * ax);\n\
                     float p = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;\n\
                     return s * (1.0f - p * exp(-(ax * ax)));\n\
                 }}\n\
                 inline void ojas_report_fault(device atomic_uint* fault, constant uint* params, float v) {{\n\
                     uint bits = as_type<uint>(v);\n\
                     if ((bits & 0x7f800000u) == 0x7f800000u) {{ atomic_fetch_max_explicit(&fault[2], params[15], memory_order_relaxed); }}\n\
                 }}\n"
            );
        }
    }
}

fn emit_kernel_body(out: &mut String, ir: &KernelIr, target: Target) {
    match target {
        Target::Wgsl => {
            for buf in &ir.buffers {
                let access = match buf.access {
                    BufferAccess::Read => "read",
                    BufferAccess::ReadWrite => "read_write",
                };
                let _ = writeln!(
                    out,
                    "@group(0) @binding({}) var<storage, {access}> {}_{}: array<{}>;",
                    buf.binding,
                    ir.entry_point,
                    buf.name,
                    scalar_ty(buf.ty, target)
                );
            }
            let _ = writeln!(
                out,
                "@compute @workgroup_size({})\n\
                 fn {}(\n\
                     @builtin(global_invocation_id) ojas_gid: vec3<u32>,\n\
                     @builtin(local_invocation_id) ojas_lid: vec3<u32>,\n\
                     @builtin(workgroup_id) ojas_wgid: vec3<u32>,\n\
                 ) {{",
                ir.workgroup_size, ir.entry_point
            );
            for stmt in &ir.body {
                emit_stmt(out, stmt, ir, target, 1);
            }
            let _ = writeln!(out, "}}");
        }
        Target::Cuda | Target::Hip => {
            let _ = write!(
                out,
                "extern \"C\" __global__ void {}(\n    const unsigned int* params,\n    unsigned int* fault",
                ir.entry_point
            );
            for buf in &ir.buffers {
                let qualifier = match buf.access {
                    BufferAccess::Read => "const ",
                    BufferAccess::ReadWrite => "",
                };
                let _ = write!(
                    out,
                    ",\n    {qualifier}{}* {}",
                    scalar_ty(buf.ty, target),
                    buf.name
                );
            }
            let _ = writeln!(out, "\n) {{");
            for stmt in &ir.body {
                emit_stmt(out, stmt, ir, target, 1);
            }
            let _ = writeln!(out, "}}");
        }
        Target::Msl => {
            let _ = write!(
                out,
                "kernel void {}(\n    constant uint* params [[buffer(0)]],\n    device atomic_uint* fault [[buffer(1)]]",
                ir.entry_point
            );
            for buf in &ir.buffers {
                let qualifier = match buf.access {
                    BufferAccess::Read => "const ",
                    BufferAccess::ReadWrite => "",
                };
                let _ = write!(
                    out,
                    ",\n    device {qualifier}{}* {} [[buffer({})]]",
                    scalar_ty(buf.ty, target),
                    buf.name,
                    buf.binding
                );
            }
            let _ = writeln!(
                out,
                ",\n    uint ojas_gid [[thread_position_in_grid]],\n    uint ojas_lid [[thread_position_in_threadgroup]],\n    uint ojas_wgid [[threadgroup_position_in_grid]],\n    uint ojas_wgsize [[threads_per_threadgroup]]\n) {{"
            );
            for stmt in &ir.body {
                emit_stmt(out, stmt, ir, target, 1);
            }
            let _ = writeln!(out, "}}");
        }
    }
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn scalar_ty(ty: ScalarType, target: Target) -> &'static str {
    match (ty, target) {
        (ScalarType::F32, Target::Wgsl) => "f32",
        (ScalarType::U32, Target::Wgsl) => "u32",
        (ScalarType::I32, Target::Wgsl) => "i32",
        (ScalarType::Bool, Target::Wgsl) => "bool",
        (ScalarType::F32, Target::Cuda | Target::Hip | Target::Msl) => "float",
        (ScalarType::U32, Target::Cuda | Target::Hip) => "unsigned int",
        (ScalarType::U32, Target::Msl) => "uint",
        (ScalarType::I32, Target::Cuda | Target::Hip | Target::Msl) => "int",
        (ScalarType::Bool, Target::Cuda | Target::Hip | Target::Msl) => "bool",
    }
}

fn buf_ident(buf: &'static str, ir: &KernelIr, target: Target) -> String {
    match target {
        Target::Wgsl => format!("{}_{buf}", ir.entry_point),
        Target::Cuda | Target::Hip | Target::Msl => buf.to_string(),
    }
}

fn emit_stmt(out: &mut String, stmt: &Stmt, ir: &KernelIr, target: Target, depth: usize) {
    match stmt {
        Stmt::Comment(text) => {
            indent(out, depth);
            let _ = writeln!(out, "// {text}");
        }
        Stmt::Let { name, ty, value } => {
            indent(out, depth);
            let val = format_expr(value, ir, target);
            match target {
                Target::Wgsl => {
                    let _ = writeln!(out, "let {name}: {} = {val};", scalar_ty(*ty, target));
                }
                Target::Cuda | Target::Hip | Target::Msl => {
                    let _ = writeln!(out, "const {} {name} = {val};", scalar_ty(*ty, target));
                }
            }
        }
        Stmt::Var { name, ty, value } => {
            indent(out, depth);
            let val = format_expr(value, ir, target);
            match target {
                Target::Wgsl => {
                    let _ = writeln!(out, "var {name}: {} = {val};", scalar_ty(*ty, target));
                }
                Target::Cuda | Target::Hip | Target::Msl => {
                    let _ = writeln!(out, "{} {name} = {val};", scalar_ty(*ty, target));
                }
            }
        }
        Stmt::Assign { name, value } => {
            indent(out, depth);
            let val = format_expr(value, ir, target);
            let _ = writeln!(out, "{name} = {val};");
        }
        Stmt::Store { buf, index, value } => {
            indent(out, depth);
            let b = buf_ident(buf, ir, target);
            let idx = format_expr(index, ir, target);
            let val = format_expr(value, ir, target);
            let _ = writeln!(out, "{b}[{idx}] = {val};");
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            indent(out, depth);
            let c = format_expr(cond, ir, target);
            let _ = writeln!(out, "if ({c}) {{");
            for s in then_body {
                emit_stmt(out, s, ir, target, depth + 1);
            }
            if else_body.is_empty() {
                indent(out, depth);
                let _ = writeln!(out, "}}");
            } else {
                indent(out, depth);
                let _ = writeln!(out, "}} else {{");
                for s in else_body {
                    emit_stmt(out, s, ir, target, depth + 1);
                }
                indent(out, depth);
                let _ = writeln!(out, "}}");
            }
        }
        Stmt::ForAscending {
            var,
            start,
            end,
            body,
        } => {
            indent(out, depth);
            let s = format_expr(start, ir, target);
            let e = format_expr(end, ir, target);
            match target {
                Target::Wgsl => {
                    let _ = writeln!(
                        out,
                        "for (var {var}: u32 = {s}; {var} < {e}; {var} = {var} + 1u) {{"
                    );
                }
                Target::Cuda | Target::Hip => {
                    let _ = writeln!(
                        out,
                        "for (unsigned int {var} = {s}; {var} < {e}; {var} = {var} + 1u) {{"
                    );
                }
                Target::Msl => {
                    let _ = writeln!(
                        out,
                        "for (uint {var} = {s}; {var} < {e}; {var} = {var} + 1u) {{"
                    );
                }
            }
            for st in body {
                emit_stmt(out, st, ir, target, depth + 1);
            }
            indent(out, depth);
            let _ = writeln!(out, "}}");
        }
        Stmt::Return => {
            indent(out, depth);
            let _ = writeln!(out, "return;");
        }
        Stmt::FaultCheck(expr) => {
            indent(out, depth);
            let val = format_expr(expr, ir, target);
            match target {
                Target::Wgsl => {
                    let _ = writeln!(out, "ojas_report_fault({val});");
                }
                Target::Cuda | Target::Hip | Target::Msl => {
                    let _ = writeln!(out, "ojas_report_fault(fault, params, {val});");
                }
            }
        }
    }
}

fn format_f32_lit(v: f32, target: Target) -> String {
    let mut s = format!("{v:?}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    match target {
        Target::Wgsl => s,
        Target::Cuda | Target::Hip | Target::Msl => {
            s.push('f');
            s
        }
    }
}

fn format_expr(expr: &Expr, ir: &KernelIr, target: Target) -> String {
    let exact = ir.numerics == KernelNumerics::Exact;
    match expr {
        Expr::Var(name) => (*name).to_string(),
        Expr::LitF32(v) => format_f32_lit(*v, target),
        Expr::LitU32(v) => format!("{v}u"),
        Expr::LitI32(v) => format!("{v}"),
        Expr::LitBool(v) => if *v { "true" } else { "false" }.to_string(),
        Expr::ParamU32(i) => match target {
            Target::Wgsl => format!("param_u32({i}u)"),
            Target::Cuda | Target::Hip | Target::Msl => format!("params[{i}u]"),
        },
        Expr::ParamF32(i) => match target {
            Target::Wgsl => format!("param_f32({i}u)"),
            Target::Cuda | Target::Hip => format!("ojas_bits_to_f32(params[{i}u])"),
            Target::Msl => format!("as_type<float>(params[{i}u])"),
        },
        Expr::GlobalIdX => match target {
            Target::Wgsl => "ojas_gid.x".to_string(),
            Target::Cuda => "(blockIdx.x * blockDim.x + threadIdx.x)".to_string(),
            Target::Hip => "(hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x)".to_string(),
            Target::Msl => "ojas_gid".to_string(),
        },
        Expr::LocalIdX => match target {
            Target::Wgsl => "ojas_lid.x".to_string(),
            Target::Cuda => "threadIdx.x".to_string(),
            Target::Hip => "hipThreadIdx_x".to_string(),
            Target::Msl => "ojas_lid".to_string(),
        },
        Expr::GroupIdX => match target {
            Target::Wgsl => "ojas_wgid.x".to_string(),
            Target::Cuda => "blockIdx.x".to_string(),
            Target::Hip => "hipBlockIdx_x".to_string(),
            Target::Msl => "ojas_wgid".to_string(),
        },
        Expr::WorkgroupSizeX => match target {
            Target::Wgsl => format!("{}u", ir.workgroup_size),
            Target::Cuda => "blockDim.x".to_string(),
            Target::Hip => "hipBlockDim_x".to_string(),
            Target::Msl => "ojas_wgsize".to_string(),
        },
        Expr::Load { buf, index } => {
            format!(
                "{}[{}]",
                buf_ident(buf, ir, target),
                format_expr(index, ir, target)
            )
        }
        Expr::Unary(op, e) => {
            let inner = format_expr(e, ir, target);
            match (op, target) {
                (UnaryOp::Neg, _) => format!("(-({inner}))"),
                (UnaryOp::Abs, Target::Wgsl | Target::Msl) => format!("abs({inner})"),
                (UnaryOp::Abs, Target::Cuda | Target::Hip) => format!("fabsf({inner})"),
                (UnaryOp::Sqrt, Target::Wgsl) => format!("sqrt({inner})"),
                (UnaryOp::Sqrt, Target::Cuda | Target::Hip | Target::Msl) if exact => {
                    format!("ojas_sqrt_rn({inner})")
                }
                (UnaryOp::Sqrt, Target::Cuda | Target::Hip) => format!("sqrtf({inner})"),
                (UnaryOp::Sqrt, Target::Msl) => format!("sqrt({inner})"),
                (UnaryOp::Exp, Target::Wgsl | Target::Msl) => format!("exp({inner})"),
                (UnaryOp::Exp, Target::Cuda | Target::Hip) => format!("expf({inner})"),
                (UnaryOp::Log, Target::Wgsl | Target::Msl) => format!("log({inner})"),
                (UnaryOp::Log, Target::Cuda | Target::Hip) => format!("logf({inner})"),
                (UnaryOp::Tanh, Target::Wgsl | Target::Msl) => format!("tanh({inner})"),
                (UnaryOp::Tanh, Target::Cuda | Target::Hip) => format!("tanhf({inner})"),
                (UnaryOp::Erf, Target::Wgsl | Target::Msl) => format!("ojas_erf_f32({inner})"),
                (UnaryOp::Erf, Target::Cuda | Target::Hip) => format!("erff({inner})"),
                (UnaryOp::CastF32, Target::Wgsl) => format!("f32({inner})"),
                (UnaryOp::CastF32, Target::Cuda | Target::Hip | Target::Msl) => {
                    format!("static_cast<float>({inner})")
                }
                (UnaryOp::CastU32, Target::Wgsl) => format!("u32({inner})"),
                (UnaryOp::CastU32, Target::Cuda | Target::Hip) => {
                    format!("static_cast<unsigned int>({inner})")
                }
                (UnaryOp::CastU32, Target::Msl) => format!("static_cast<uint>({inner})"),
                (UnaryOp::CastI32, Target::Wgsl) => format!("i32({inner})"),
                (UnaryOp::CastI32, Target::Cuda | Target::Hip | Target::Msl) => {
                    format!("static_cast<int>({inner})")
                }
            }
        }
        Expr::Binary(op, lhs, rhs) => {
            let l = format_expr(lhs, ir, target);
            let r = format_expr(rhs, ir, target);
            let is_float_exact_c = exact
                && matches!(target, Target::Cuda | Target::Hip | Target::Msl)
                && is_float_expr(lhs)
                && is_float_expr(rhs);
            match op {
                BinOp::Add if is_float_exact_c => format!("ojas_add_rn({l}, {r})"),
                BinOp::Sub if is_float_exact_c => format!("ojas_sub_rn({l}, {r})"),
                BinOp::Mul if is_float_exact_c => format!("ojas_mul_rn({l}, {r})"),
                BinOp::Div if is_float_exact_c => format!("ojas_div_rn({l}, {r})"),
                BinOp::Add => format!("({l} + {r})"),
                BinOp::Sub => format!("({l} - {r})"),
                BinOp::Mul => format!("({l} * {r})"),
                BinOp::Div => format!("({l} / {r})"),
                BinOp::Mod => format!("({l} % {r})"),
                BinOp::BitAnd => format!("({l} & {r})"),
                BinOp::BitOr => format!("({l} | {r})"),
                BinOp::Shl => format!("({l} << {r})"),
                BinOp::Shr => format!("({l} >> {r})"),
                BinOp::Min => match target {
                    Target::Wgsl | Target::Msl => format!("min({l}, {r})"),
                    Target::Cuda | Target::Hip => format!("fminf({l}, {r})"),
                },
                BinOp::Max => match target {
                    Target::Wgsl | Target::Msl => format!("max({l}, {r})"),
                    Target::Cuda | Target::Hip => format!("fmaxf({l}, {r})"),
                },
                BinOp::Lt => format!("({l} < {r})"),
                BinOp::Le => format!("({l} <= {r})"),
                BinOp::Gt => format!("({l} > {r})"),
                BinOp::Ge => format!("({l} >= {r})"),
                BinOp::Eq => format!("({l} == {r})"),
                BinOp::Ne => format!("({l} != {r})"),
            }
        }
        Expr::Fma(a, b, c) => {
            let fa = format_expr(a, ir, target);
            let fb = format_expr(b, ir, target);
            let fc = format_expr(c, ir, target);
            match target {
                Target::Wgsl | Target::Msl => format!("fma({fa}, {fb}, {fc})"),
                Target::Cuda | Target::Hip => format!("fmaf({fa}, {fb}, {fc})"),
            }
        }
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c = format_expr(cond, ir, target);
            let t = format_expr(then_val, ir, target);
            let e = format_expr(else_val, ir, target);
            match target {
                Target::Wgsl => format!("select({e}, {t}, {c})"),
                Target::Cuda | Target::Hip | Target::Msl => format!("(({c}) ? ({t}) : ({e}))"),
            }
        }
    }
}

/// Conservative check for float expressions so integer index arithmetic stays
/// on integer `+`/`*`/`/` while float arithmetic in Exact C/HIP/MSL uses `*_rn`.
fn is_float_expr(expr: &Expr) -> bool {
    match expr {
        Expr::LitF32(_)
        | Expr::ParamF32(_)
        | Expr::Fma(_, _, _)
        | Expr::Unary(
            UnaryOp::Neg
            | UnaryOp::Abs
            | UnaryOp::Sqrt
            | UnaryOp::Exp
            | UnaryOp::Log
            | UnaryOp::Tanh
            | UnaryOp::Erf
            | UnaryOp::CastF32,
            _,
        ) => true,
        Expr::LitU32(_)
        | Expr::LitI32(_)
        | Expr::LitBool(_)
        | Expr::ParamU32(_)
        | Expr::GlobalIdX
        | Expr::LocalIdX
        | Expr::GroupIdX
        | Expr::WorkgroupSizeX
        | Expr::Unary(UnaryOp::CastU32 | UnaryOp::CastI32, _) => false,
        Expr::Load { buf, .. } => *buf != "out_idx" && *buf != "in0_u32",
        Expr::Var(name) => !matches!(
            *name,
            "gid"
                | "n"
                | "m"
                | "k_dim"
                | "total"
                | "row"
                | "col"
                | "k"
                | "rows"
                | "cols"
                | "base"
                | "c"
                | "outer"
                | "rlen"
                | "inner"
                | "o"
                | "i"
                | "r"
                | "rows_q"
                | "cols_k"
                | "d_head"
                | "q_row"
                | "d_idx"
                | "kj"
                | "d"
                | "out_n"
                | "win_n"
                | "w"
                | "idx"
                | "best_i"
        ),
        Expr::Binary(_, a, b) => is_float_expr(a) || is_float_expr(b),
        Expr::Select {
            then_val, else_val, ..
        } => is_float_expr(then_val) || is_float_expr(else_val),
    }
}

#[cfg(test)]
mod tests {
    use ojas_core::BACKEND_METHODS;

    use super::*;

    #[test]
    fn op_kind_matches_all_120_backend_methods_in_order() {
        assert_eq!(OpKind::ALL.len(), 120);
        assert_eq!(OpKind::ALL.len(), BACKEND_METHODS.len());
        for (op, &expected_name) in OpKind::ALL.iter().zip(BACKEND_METHODS.iter()) {
            assert_eq!(op.method_name(), expected_name);
            assert_eq!(OpKind::from_method_name(expected_name), Some(*op));
        }
    }

    #[test]
    fn all_120_ops_compile_for_every_target_and_numerics_mode() {
        for target in Target::ALL {
            for numerics in KernelNumerics::ALL {
                let module = emit_module(target, numerics).unwrap_or_else(|e| {
                    panic!("emit_module({target:?}, {numerics:?}) failed: {e}")
                });
                assert_eq!(module.kernels.len(), 120);
                assert!(!module.source.is_empty());
                for kernel in &module.kernels {
                    assert!(
                        kernel.source.contains(&kernel.entry_point),
                        "{target:?}/{numerics:?} missing entry {}",
                        kernel.entry_point
                    );
                    if numerics == KernelNumerics::Exact {
                        assert!(
                            !kernel.source.contains("f64") && !kernel.source.contains("double"),
                            "Exact kernel {} for {target:?} must not contain f64/double",
                            kernel.entry_point
                        );
                        assert!(
                            !kernel.source.contains("fma(") && !kernel.source.contains("fmaf("),
                            "Exact kernel {} for {target:?} must not contain fma/fmaf",
                            kernel.entry_point
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_ir_validator_rejects_fma() {
        let mut ir = kernel_ir(OpKind::LinearForward, KernelNumerics::Fast).unwrap();
        ir.numerics = KernelNumerics::Exact;
        let err = ir.validate().unwrap_err();
        assert!(matches!(err, OjasError::Unsupported { .. }), "{err}");
    }
}
