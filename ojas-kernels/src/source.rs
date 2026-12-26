//! Kernel source text. Backends compile these strings. An out-of-tree
//! backend keeps its own kernel sources.

use ojas_core::OjasError;

use crate::geometry::{AttentionTiles, ATTENTION_MAX_HEAD_DIM, ATTENTION_PARTS};

/// Executes or returns affine wgsl.
pub const fn affine_wgsl() -> &'static str {
    r#"
struct Params {
    scale: f32,
    bias: f32,
}

@group(0) @binding(0) var<storage, read> input_values: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_values: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let index = gid.y * groups.x * 64u + gid.x;
    if (index >= arrayLength(&input_values)) {
        return;
    }
    output_values[index] = input_values[index] * params.scale + params.bias;
}
"#
}

const COMMON: &str = include_str!("wgsl/common.wgsl");

/// Shared WGSL prelude (`common.wgsl`) prepended to every module.
pub const fn common_wgsl() -> &'static str {
    COMMON
}
const TREE: &str = include_str!("wgsl/tree.wgsl");
const GEMM: &str = include_str!("wgsl/gemm.wgsl");
const GEMM_COOP: &str = include_str!("wgsl/gemm_coop.wgsl");
const POINTWISE: &str = include_str!("wgsl/pointwise.wgsl");
const REDUCE: &str = include_str!("wgsl/reduce.wgsl");
const NORM: &str = include_str!("wgsl/norm.wgsl");
const LOSS: &str = include_str!("wgsl/loss.wgsl");
const OPTIM: &str = include_str!("wgsl/optim.wgsl");
const ATTENTION: &str = include_str!("wgsl/attention.wgsl");
const CACHED_ATTENTION: &str = include_str!("wgsl/cached_attention.wgsl");
const LAYOUT: &str = include_str!("wgsl/layout.wgsl");
const FAULT: &str = include_str!("wgsl/fault.wgsl");
const CLIP: &str = include_str!("wgsl/clip.wgsl");
const HYBRID: &str = include_str!("wgsl/hybrid.wgsl");
const GDN: &str = include_str!("wgsl/gdn.wgsl");
const GENERAL_ATTENTION: &str = include_str!("wgsl/general_attention.wgsl");
const SPATIAL: &str = include_str!("wgsl/spatial.wgsl");
const MATH_OPS: &str = include_str!("wgsl/math_ops.wgsl");
const QUANT: &str = include_str!("wgsl/quant.wgsl");
const QUANT_UNIFIED: &str = include_str!("wgsl/quant_unified.wgsl");
const PAGED_KV: &str = include_str!("wgsl/paged_kv.wgsl");
const PAGED_KV_BLOCK: &str = include_str!("wgsl/paged_kv_block.wgsl");
const EXACT: &str = include_str!("wgsl/exact.wgsl");
const GENERATED_MATH: &str = include_str!("wgsl/generated_math.wgsl");
/// The one WGSL definition of the subnormal flush, `GenWideFloat` and its
/// helpers, and the rescale, quotient and halving helpers, emitted by
/// `ojas-kernelgen` (`emit_wgsl_prelude`). [`wgsl_module`] prepends it, after
/// `common.wgsl`, to every module that calls them; no other source defines
/// any of its names.
const GENERATED_WIDE: &str = include_str!("wgsl/generated_wide.wgsl");

/// Most gradients one multi-tensor norm or scale dispatch binds.
pub const CLIP_MAX_SLOTS: u32 = 16;

/// Storage bindings `norm_partial` uses besides its gradients: the fault
/// words, the partials, the slot table and the status words.
const CLIP_FIXED_BINDINGS: u32 = 4;

/// Gradients one multi-tensor norm dispatch binds on a device that allows
/// `max_storage` storage buffers per shader stage: [`CLIP_MAX_SLOTS`], or
/// fewer to fit. A device with no room for one is `Unsupported`.
pub fn clip_slots(max_storage: u32) -> Result<u32, OjasError> {
    let room = max_storage.saturating_sub(CLIP_FIXED_BINDINGS);
    if room == 0 {
        return Err(OjasError::Unsupported {
            op: "clip_grad_norm",
            detail: format!(
                "the norm binds {CLIP_FIXED_BINDINGS} storage buffers besides one gradient; the \
                 device allows {max_storage}"
            ),
        });
    }
    Ok(room.min(CLIP_MAX_SLOTS))
}

/// Binding of norm slot `s` (read-only); scale slot `s` is
/// `CLIP_SCALE_BASE + s` (read-write).
pub const CLIP_NORM_BASE: u32 = 10;
/// Constant `CLIP_SCALE_BASE`.
pub const CLIP_SCALE_BASE: u32 = CLIP_NORM_BASE + CLIP_MAX_SLOTS;

/// WGSL module families for the device-resident wgpu backend.
///
/// Every module starts with the shared header: binding 0 is sixteen u32
/// parameter words (word 15 is the launching op's fault id, its index + 1)
/// and binding 1 is the fault words: a 64-bit op mask in words 0 and 1, the
/// first faulting op in word 2. Kernel bindings start at 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WgslModule {
    /// `Gemm` variant (gemm).
    Gemm,
    /// Cooperative-matrix f32 GEMM (`wgpu_cooperative_matrix`, 8x8x8 f32).
    GemmCoop,
    /// Tiled GEMM reading packed `u32` storage buffers with per-operand BF16
    /// inline unpacking (`pw(11u)` bits 0..1) and non-finite fault raising.
    GemmBf16,
    /// `Pointwise` variant (pointwise).
    Pointwise,
    /// `Reduce` variant (reduce).
    Reduce,
    /// `Norm` variant (norm).
    Norm,
    /// `Loss` variant (loss).
    Loss,
    /// `Optim` variant (optim).
    Optim,
    /// Bit-exact moves (permute) over `u32` words.
    Layout,
    /// The host hand-off of the fault words (`fault_hold`).
    Fault,
    /// Tiled flash attention for one padded head width and block plan.
    Attention(AttentionTiles),
    /// Tiled flash attention reading packed `u32` storage buffers with
    /// per-operand BF16 inline unpacking (`pw(6u)` bits 0..3) and non-finite
    /// fault raising.
    AttentionBf16(AttentionTiles),
    /// Split-key causal attention of new queries against a time-major KV
    /// cache (decode, and prefill onto a non-empty cache).
    CachedAttention,
    /// The multi-tensor global norm and scale over this many gradient
    /// bindings (1..=[`CLIP_MAX_SLOTS`], from [`clip_slots`]).
    Clip(u32),
    /// Qwen3.5's causal conv1d + SiLU, gated RMSNorm and partial RoPE, each
    /// entry within seven data bindings.
    Hybrid,
    /// The gated delta rule's forward and backward stages, each entry within
    /// seven data bindings.
    Gdn,
    /// General scaled dot-product attention (bidirectional/causal, Tq != Tk,
    /// window/radius, broadcast bias, per-batch key_lens, GQA, D <= 256).
    GeneralAttention,
    /// Spatial (2D vision + interleaved RoPE) kernels, gather-only backwards.
    Spatial,
    /// Strided/broadcasted F32/F16 elementwise ops, math ops, dropout, and regression losses.
    MathOps,
    /// Affine Q4/Q8 and OCP FP8 E4M3FN weight dequantisation into BF16.
    Quant,
    /// Unified quantization kernels (dequant_affine_bf16_gs, fused linear_quant_fwd).
    QuantUnified,
    /// Typed (F32/BF16/FP8) and paged KV-cache write and attention kernels.
    PagedKv,
    /// Block-table paged KV cache write and paged causal attention (F32, Bf16, Q8).
    PagedKvBlock,
    /// Fixed-order, non-FMA `Numerics::Exact` kernels.
    Exact,
    /// Pointwise math, dropout, and regression loss kernels generated by `ojas-kernelgen`.
    GeneratedMath,
}

/// The multi-tensor clip template with `k` gradient bindings of each kind.
fn clip_source(k: u32) -> Result<String, OjasError> {
    if !(1..=CLIP_MAX_SLOTS).contains(&k) {
        return Err(OjasError::OutOfRange {
            op: "wgsl_module",
            detail: format!("clip slot count {k} is outside 1..={CLIP_MAX_SLOTS}"),
        });
    }
    let mut decls = String::new();
    let mut load = String::new();
    let mut store = String::new();
    for s in 0..k {
        decls.push_str(&format!(
            "@group(0) @binding({}) var<storage, read> g{s}: array<f32>;\n\
             @group(0) @binding({}) var<storage, read_write> w{s}: array<f32>;\n",
            CLIP_NORM_BASE + s,
            CLIP_SCALE_BASE + s
        ));
        load.push_str(&format!("        case {s}u: {{ return g{s}[i]; }}\n"));
        store.push_str(&format!(
            "        case {s}u: {{ let r = w{s}[i] * k; w{s}[i] = r; report(r); }}\n"
        ));
    }
    Ok(CLIP
        .replace("{{K}}", &k.to_string())
        .replace("{{DECLS}}", &decls)
        .replace("{{LOAD}}", &load)
        .replace("{{STORE}}", &store))
}

/// The GEMM template for pure F32 (`bf16 == false`) or mixed/BF16
/// (`bf16 == true`, where `pw(11u)` bit 0 marks A as BF16 and bit 1 marks B).
fn gemm_source(bf16: bool) -> String {
    let (ty, helpers, sfx) = if bf16 {
        (
            "u32",
            "fn ld_a(i: u32) -> f32 {\n\
                 if ((pw(11u) & 1u) != 0u) {\n\
                     let w = ((ga[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(ga[i]);\n\
             }\n\
             fn ld_b(i: u32) -> f32 {\n\
                 if ((pw(11u) & 2u) != 0u) {\n\
                     let w = ((gb[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(gb[i]);\n\
             }",
            "_bf16",
        )
    } else {
        (
            "f32",
            "fn ld_a(i: u32) -> f32 { return ga[i]; }\n\
             fn ld_b(i: u32) -> f32 { return gb[i]; }",
            "",
        )
    };
    GEMM.replace("{{A_TY}}", ty)
        .replace("{{B_TY}}", ty)
        .replace("{{LD_HELPERS}}", helpers)
        .replace("{{SFX}}", sfx)
}

/// The tiled attention template for `tiles`. A plan the template cannot
/// realise (padded width not 16/32/64/128/256, a block not a multiple of
/// [`ATTENTION_PARTS`]) is refused, never adjusted.
fn attention_source(tiles: AttentionTiles, bf16: bool) -> Result<String, OjasError> {
    let AttentionTiles {
        padded_dim: dp,
        fwd_rows: fq,
        fwd_keys: fk,
        bwd_block: bb,
        ..
    } = tiles;
    let parts = ATTENTION_PARTS;
    let ok_dim = matches!(dp, 16 | 32 | 64 | 128 | 256) && dp <= ATTENTION_MAX_HEAD_DIM;
    let ok_block = |b: u32| (parts..=32).contains(&b) && b.is_multiple_of(parts);
    if !(ok_dim && ok_block(fq) && ok_block(fk) && ok_block(bb)) {
        return Err(OjasError::OutOfRange {
            op: "wgsl_module",
            detail: format!("attention plan {tiles:?} is not a valid template"),
        });
    }
    let dp4 = dp / 4;
    let sp = dp4 + 1;
    let cv = dp4 / parts;
    let fkpt = fk / parts;
    let bkpt = bb / parts;
    let words: [(&str, u32); 20] = [
        ("{{DP4}}", dp4),
        ("{{SP}}", sp),
        ("{{CV}}", cv),
        ("{{FQ}}", fq),
        ("{{FKP}}", fk + 1),
        ("{{FKPT}}", fkpt),
        ("{{FK}}", fk),
        ("{{FWG}}", fq * parts),
        ("{{BBP}}", bb + 1),
        ("{{BKPT}}", bkpt),
        ("{{BWG}}", bb * parts),
        ("{{FK_SP}}", fk * sp),
        ("{{FQ_FKP}}", fq * (fk + 1)),
        ("{{FQ_PARTS}}", fq * parts),
        ("{{BB_SP}}", bb * sp),
        ("{{BB_BBP}}", bb * (bb + 1)),
        ("{{BB2}}", 2 * bb),
        ("{{BB}}", bb),
        ("{{PARTS}}", parts),
        ("{{DP}}", dp),
    ];
    let mut fwd_acc_fields = String::new();
    let mut fwd_acc_init = String::new();
    let mut fwd_acc_scale = String::new();
    let mut fwd_acc_madd = String::new();
    let mut fwd_acc_store = String::new();
    let mut dq_acc_init = String::new();
    let mut dq_acc_madd = String::new();
    let mut dq_acc_store = String::new();
    let mut dkv_acc_init = String::new();
    let mut dkv_acc_madd = String::new();
    let mut dkv_acc_store = String::new();
    for c in 0..cv {
        fwd_acc_fields.push_str(&format!("    acc{c}: vec4<f32>,\n"));
        fwd_acc_init.push_str(&format!("    st.acc{c} = vec4<f32>(0.0);\n"));
        fwd_acc_scale.push_str(&format!("        st.acc{c} = st.acc{c} * alpha;\n"));
        fwd_acc_madd.push_str(&format!(
            "                st.acc{c} = st.acc{c} + p * f_kv[kv_col + {c}u];\n"
        ));
        fwd_acc_store.push_str(&format!(
            "        st4_0(base, qi, (part * CV + {c}u) * 4u, st.acc{c} * inv);\n"
        ));
        dq_acc_init.push_str(&format!("    var acc{c} = vec4<f32>(0.0);\n"));
        dq_acc_madd.push_str(&format!(
            "                acc{c} = acc{c} + ds * b_a[kv_col + {c}u];\n"
        ));
        dq_acc_store.push_str(&format!(
            "        st4_0(base, qi, (part * CV + {c}u) * 4u, acc{c});\n"
        ));
        dkv_acc_init.push_str(&format!(
            "    var dk{c} = vec4<f32>(0.0);\n    var dv{c} = vec4<f32>(0.0);\n"
        ));
        dkv_acc_madd.push_str(&format!(
            "                    dv{c} = dv{c} + pv * b_b[q_col + {c}u];\n\
             \x20                   dk{c} = dk{c} + ds * b_a[q_col + {c}u];\n"
        ));
        dkv_acc_store.push_str(&format!(
            "        st4_0(kvb, kj, (part * CV + {c}u) * 4u, dk{c});\n        st4_1(kvb, kj, (part * CV + {c}u) * 4u, dv{c});\n"
        ));
    }

    let mut fwd_dots = String::new();
    for c in 0..fkpt {
        fwd_dots.push_str(&format!("        var fdot{c} = vec4<f32>(0.0);\n"));
    }
    fwd_dots.push_str("        if (live_row && qi >= kb && row_first < kb + FK) {\n            for (var d4 = 0u; d4 < DP4; d4 = d4 + 1u) {\n                let qv = ld4_q(base, qi, d4 * 4u);\n");
    for c in 0..fkpt {
        fwd_dots.push_str(&format!(
            "                fdot{c} = fdot{c} + qv * f_kv[(part * FKPT + {c}u) * SP + d4];\n"
        ));
    }
    fwd_dots.push_str("            }\n        }\n");
    for c in 0..fkpt {
        fwd_dots.push_str(&format!(
            "        {{\n            let jj = part * FKPT + {c}u;\n            var sv = 0.0;\n            if (live_row && live_key(qi, kb + jj)) {{\n                let sc = hsum(fdot{c}) * scale;\n                if (nonfinite(sc)) {{\n                    raise();\n                }} else {{\n                    sv = sc;\n                    live_mask = live_mask | (1u << {c}u);\n                    if (has_bmax) {{\n                        bmax = max(bmax, sc);\n                    }} else {{\n                        bmax = sc;\n                        has_bmax = true;\n                    }}\n                }}\n            }}\n            f_p[r * FKP + jj] = sv;\n        }}\n"
        ));
    }

    // dQ dots: dP = dO · V^T (V in b_b) then S = Q · K^T (K in b_a), writing dS to b_s
    // with no barrier between the two loops.
    let mut dq_dots = String::new();
    for c in 0..bkpt {
        dq_dots.push_str(&format!("        var dpdot{c} = vec4<f32>(0.0);\n"));
    }
    dq_dots.push_str("        if (live_row && qi >= kb && row_first < kb + BB) {\n            for (var d4 = 0u; d4 < DP4; d4 = d4 + 1u) {\n                let dov = ld4_do(base, qi, d4 * 4u);\n");
    for c in 0..bkpt {
        dq_dots.push_str(&format!(
            "                dpdot{c} = dpdot{c} + dov * b_b[(part * BKPT + {c}u) * SP + d4];\n"
        ));
    }
    dq_dots.push_str("            }\n        }\n");
    for c in 0..bkpt {
        dq_dots.push_str(&format!(
            "        let dpv{c} = hsum(dpdot{c});\n        var sdot{c} = vec4<f32>(0.0);\n"
        ));
    }
    dq_dots.push_str("        if (live_row && qi >= kb && row_first < kb + BB) {\n            for (var d4 = 0u; d4 < DP4; d4 = d4 + 1u) {\n                let qv = ld4_q(base, qi, d4 * 4u);\n");
    for c in 0..bkpt {
        dq_dots.push_str(&format!(
            "                sdot{c} = sdot{c} + qv * b_a[(part * BKPT + {c}u) * SP + d4];\n"
        ));
    }
    dq_dots.push_str("            }\n        }\n");
    for c in 0..bkpt {
        dq_dots.push_str(&format!(
            "        {{\n            let jj = part * BKPT + {c}u;\n            var ds = 0.0;\n            if (live_row && live_key(qi, kb + jj)) {{\n                let s = hsum(sdot{c}) * scale;\n                report(s);\n                let p = exp(s - lse);\n                ds = scale * (p * (dpv{c} - delta));\n            }}\n            b_s[r * BBP + jj] = ds;\n        }}\n"
        ));
    }

    // dK/dV dots: S = Q · K^T (Q in b_a) -> P in b_p, then dP = dO · V^T (dO in b_b) -> dS in b_s,
    // with no barrier between the two loops.
    let mut dkv_dots = String::new();
    for c in 0..bkpt {
        dkv_dots.push_str(&format!("            var ksdot{c} = vec4<f32>(0.0);\n"));
    }
    dkv_dots.push_str("            if (live_key_row) {\n                for (var d4 = 0u; d4 < DP4; d4 = d4 + 1u) {\n                    let kv = ld4_k(kvb, kj, d4 * 4u);\n");
    for c in 0..bkpt {
        dkv_dots.push_str(&format!(
            "                    ksdot{c} = ksdot{c} + b_a[(part * BKPT + {c}u) * SP + d4] * kv;\n"
        ));
    }
    dkv_dots.push_str("                }\n            }\n");
    for c in 0..bkpt {
        dkv_dots.push_str(&format!(
            "            {{\n                let ii = part * BKPT + {c}u;\n                let i = qb + ii;\n                var pv = 0.0;\n                if (live_key_row && i < time && live_key(i, kj)) {{\n                    let s = hsum(ksdot{c}) * scale;\n                    report(s);\n                    pv = exp(s - b_st[ii]);\n                }}\n                b_p[r * BBP + ii] = pv;\n            }}\n"
        ));
    }
    for c in 0..bkpt {
        dkv_dots.push_str(&format!("            var kdpdot{c} = vec4<f32>(0.0);\n"));
    }
    dkv_dots.push_str("            if (live_key_row) {\n                for (var d4 = 0u; d4 < DP4; d4 = d4 + 1u) {\n                    let vv = ld4_v(kvb, kj, d4 * 4u);\n");
    for c in 0..bkpt {
        dkv_dots.push_str(&format!(
            "                    kdpdot{c} = kdpdot{c} + b_b[(part * BKPT + {c}u) * SP + d4] * vv;\n"
        ));
    }
    dkv_dots.push_str("                }\n            }\n");
    for c in 0..bkpt {
        dkv_dots.push_str(&format!(
            "            {{\n                let ii = part * BKPT + {c}u;\n                let i = qb + ii;\n                let pv = b_p[r * BBP + ii];\n                var ds = 0.0;\n                if (live_key_row && i < time && live_key(i, kj)) {{\n                    ds = scale * (pv * (hsum(kdpdot{c}) - b_st[BB + ii]));\n                }}\n                b_s[r * BBP + ii] = ds;\n            }}\n"
        ));
    }

    let (in_ty, ld_helpers, sfx) = if bf16 {
        (
            "u32",
            "fn ld_q(i: u32) -> f32 {\n\
                 if ((pw(6u) & 1u) != 0u) {\n\
                     let e = pw(7u) + i;\n\
                     let w = ((aq[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(aq[i]);\n\
             }\n\
             fn ld_k(i: u32) -> f32 {\n\
                 if ((pw(6u) & 2u) != 0u) {\n\
                     let e = pw(8u) + i;\n\
                     let w = ((ak[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(ak[i]);\n\
             }\n\
             fn ld_v(i: u32) -> f32 {\n\
                 if ((pw(6u) & 4u) != 0u) {\n\
                     let e = pw(9u) + i;\n\
                     let w = ((av[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(av[i]);\n\
             }\n\
             fn ld_do(i: u32) -> f32 {\n\
                 if ((pw(6u) & 8u) != 0u) {\n\
                     let e = pw(10u) + i;\n\
                     let w = ((ado[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu) << 16u;\n\
                     if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }\n\
                     return bitcast<f32>(w);\n\
                 }\n\
                 return bitcast<f32>(ado[i]);\n\
             }",
            "_bf16",
        )
    } else {
        (
            "f32",
            "fn ld_q(i: u32) -> f32 { return aq[i]; }\n\
             fn ld_k(i: u32) -> f32 { return ak[i]; }\n\
             fn ld_v(i: u32) -> f32 { return av[i]; }\n\
             fn ld_do(i: u32) -> f32 { return ado[i]; }",
            "",
        )
    };

    let blocks: [(&str, &str); 17] = [
        ("{{IN_TY}}", in_ty),
        ("{{LD_HELPERS}}", ld_helpers),
        ("{{SFX}}", sfx),
        ("{{FWD_ACC_FIELDS}}", &fwd_acc_fields),
        ("{{FWD_ACC_INIT}}", &fwd_acc_init),
        ("{{FWD_ACC_SCALE}}", &fwd_acc_scale),
        ("{{FWD_ACC_MADD}}", &fwd_acc_madd),
        ("{{FWD_ACC_STORE}}", &fwd_acc_store),
        ("{{DQ_ACC_INIT}}", &dq_acc_init),
        ("{{DQ_ACC_MADD}}", &dq_acc_madd),
        ("{{DQ_ACC_STORE}}", &dq_acc_store),
        ("{{DKV_ACC_INIT}}", &dkv_acc_init),
        ("{{DKV_ACC_MADD}}", &dkv_acc_madd),
        ("{{DKV_ACC_STORE}}", &dkv_acc_store),
        ("{{FWD_DOTS}}", &fwd_dots),
        ("{{DQ_DOTS}}", &dq_dots),
        ("{{DKV_DOTS}}", &dkv_dots),
    ];
    let mut body = ATTENTION.to_string();
    for (name, value) in blocks {
        body = body.replace(name, value);
    }
    for (name, value) in words {
        body = body.replace(name, &value.to_string());
    }
    Ok(body)
}

/// Full source for `module`. The attention template is checked against the
/// head-dimension cap and its own tile rule; it is never truncated to fit.
pub fn wgsl_module(module: WgslModule) -> Result<String, OjasError> {
    let mut src = String::new();
    if matches!(module, WgslModule::GemmCoop) {
        src.push_str("enable wgpu_cooperative_matrix;\n\n");
    }
    src.push_str(COMMON);
    match module {
        WgslModule::Gemm => src.push_str(&gemm_source(false)),
        WgslModule::GemmCoop => src.push_str(GEMM_COOP),
        WgslModule::GemmBf16 => src.push_str(&gemm_source(true)),
        WgslModule::Pointwise => src.push_str(POINTWISE),
        WgslModule::Reduce => {
            src.push_str(TREE);
            src.push_str(REDUCE);
        }
        WgslModule::Norm => {
            src.push_str(GENERATED_WIDE);
            src.push_str(TREE);
            src.push_str(NORM);
        }
        WgslModule::Loss => {
            src.push_str(TREE);
            src.push_str(LOSS);
        }
        WgslModule::Optim => {
            src.push_str(TREE);
            src.push_str(OPTIM);
        }
        WgslModule::Layout => src.push_str(LAYOUT),
        WgslModule::Fault => src.push_str(FAULT),
        WgslModule::Attention(tiles) => src.push_str(&attention_source(tiles, false)?),
        WgslModule::AttentionBf16(tiles) => src.push_str(&attention_source(tiles, true)?),
        WgslModule::CachedAttention => src.push_str(CACHED_ATTENTION),
        WgslModule::Clip(k) => {
            src.push_str(TREE);
            src.push_str(&clip_source(k)?);
        }
        WgslModule::Hybrid => {
            src.push_str(TREE);
            src.push_str(HYBRID);
        }
        WgslModule::Gdn => {
            src.push_str(TREE);
            src.push_str(GDN);
        }
        WgslModule::GeneralAttention => {
            src.push_str(TREE);
            src.push_str(GENERAL_ATTENTION);
        }
        WgslModule::Spatial => {
            src.push_str(TREE);
            src.push_str(SPATIAL);
        }
        WgslModule::MathOps => {
            src.push_str(TREE);
            src.push_str(MATH_OPS);
        }
        WgslModule::Quant => src.push_str(QUANT),
        WgslModule::QuantUnified => src.push_str(QUANT_UNIFIED),
        WgslModule::PagedKv => src.push_str(PAGED_KV),
        WgslModule::PagedKvBlock => src.push_str(PAGED_KV_BLOCK),
        WgslModule::Exact => {
            src.push_str(EXACT);
        }
        WgslModule::GeneratedMath => {
            src.push_str(GENERATED_WIDE);
            src.push_str(TREE);
            src.push_str(GENERATED_MATH);
        }
    }
    Ok(src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::attention_tiles;

    /// Every module variant `wgsl_module` composes, the templates at sample
    /// parameters.
    fn every_module() -> Vec<WgslModule> {
        let tiles = attention_tiles(64, 32 * 1024).unwrap();
        vec![
            WgslModule::Gemm,
            WgslModule::GemmCoop,
            WgslModule::GemmBf16,
            WgslModule::Pointwise,
            WgslModule::Reduce,
            WgslModule::Norm,
            WgslModule::Loss,
            WgslModule::Optim,
            WgslModule::Layout,
            WgslModule::Fault,
            WgslModule::Attention(tiles),
            WgslModule::AttentionBf16(tiles),
            WgslModule::CachedAttention,
            WgslModule::Clip(1),
            WgslModule::Clip(CLIP_MAX_SLOTS),
            WgslModule::Hybrid,
            WgslModule::Gdn,
            WgslModule::GeneralAttention,
            WgslModule::Spatial,
            WgslModule::MathOps,
            WgslModule::Quant,
            WgslModule::QuantUnified,
            WgslModule::PagedKv,
            WgslModule::PagedKvBlock,
            WgslModule::Exact,
            WgslModule::GeneratedMath,
        ]
    }

    #[test]
    fn every_module_carries_the_header_and_no_placeholder() {
        for module in every_module() {
            let src = wgsl_module(module).unwrap();
            assert!(
                src.contains("@binding(1) var<storage, read_write> fault"),
                "{module:?}"
            );
            assert!(!src.contains("{{"), "{module:?} left a placeholder");
        }
    }

    /// The module-scope names `src` declares (`fn`, `struct`, `var`,
    /// `const`, `override`, `alias`), duplicates kept, in order. Only brace
    /// depth zero counts: the generated helpers are unindented, so a `var`
    /// inside a body starts a line too.
    fn top_level_names(src: &str) -> Vec<String> {
        let mut names = Vec::new();
        let mut depth = 0usize;
        for raw in src.lines() {
            let line = raw.split("//").next().unwrap_or("");
            if depth == 0 {
                let mut decl = line.trim();
                while decl.starts_with('@') {
                    // Skip one attribute: `@name` or `@name(...)`.
                    let end = match (decl.find('('), decl.find(' ')) {
                        (Some(p), Some(s)) if p < s => decl.find(')').map_or(decl.len(), |c| c + 1),
                        (_, Some(s)) => s,
                        _ => decl.len(),
                    };
                    decl = decl[end..].trim_start();
                }
                let rest = ["fn ", "struct ", "const ", "override ", "alias ", "var "]
                    .iter()
                    .find_map(|kw| decl.strip_prefix(kw))
                    .or_else(|| {
                        decl.strip_prefix("var<")
                            .and_then(|r| r.find('>').map(|g| &r[g + 1..]))
                    });
                if let Some(rest) = rest {
                    let name: String = rest
                        .trim_start()
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() {
                        names.push(name);
                    }
                }
            }
            for c in line.chars() {
                match c {
                    '{' => depth += 1,
                    '}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
        names
    }

    fn duplicates(names: &[String]) -> Vec<String> {
        let mut seen = std::collections::BTreeSet::new();
        let mut dup = std::collections::BTreeSet::new();
        for name in names {
            if !seen.insert(name.as_str()) {
                dup.insert(name.clone());
            }
        }
        dup.into_iter().collect()
    }

    #[test]
    fn the_name_scan_sees_helpers_and_skips_bodies() {
        let src = "@group(0) @binding(2) var<storage, read> x0: array<f32>;\n\
                   var<workgroup> red: array<f32, 256>;\n\
                   const N: u32 = 4u;\n\
                   struct S {\n\
                   m: f32,\n\
                   }\n\
                   fn f(a: f32) -> f32 {\n\
                   var b = a;\n\
                   if (b > 0.0) {\n\
                   const k = 2.0;\n\
                   }\n\
                   return b;\n\
                   }\n\
                   // fn commented_out() {}\n\
                   fn f(a: f32) -> f32 { return a; }\n";
        assert_eq!(top_level_names(src), ["x0", "red", "N", "S", "f", "f"]);
        assert_eq!(duplicates(&top_level_names(src)), ["f"]);
    }

    /// No composed module declares a name twice. WGSL itself refuses that,
    /// but only for a module some test compiles; this checks them all.
    #[test]
    fn no_composed_module_declares_a_name_twice() {
        for module in every_module() {
            let src = wgsl_module(module).unwrap();
            let dup = duplicates(&top_level_names(&src));
            assert!(dup.is_empty(), "{module:?} declares {dup:?} more than once");
        }
    }

    /// Every name `generated_wide.wgsl` or `common.wgsl` declares is declared
    /// there once and in no other WGSL source, so a hand-written module that
    /// needs a wide-float, rescale, quotient or power-of-two scaling helper
    /// takes the shared one instead of carrying a copy (which no composed
    /// module would catch if the copy's module never meets the prelude).
    /// Every `.wgsl` file in `src/wgsl` is read, so a new one is covered
    /// without being listed.
    #[test]
    fn the_shared_helpers_have_exactly_one_definition() {
        let wide = top_level_names(GENERATED_WIDE);
        assert!(
            wide.iter().any(|n| n == "GenWideFloat") && wide.iter().any(|n| n == "gen_quot"),
            "the prelude lost its helpers: {wide:?}"
        );
        let common = top_level_names(COMMON);
        assert!(
            common.iter().any(|n| n == "pow2_scale") && common.iter().any(|n| n == "div_pow2"),
            "common.wgsl lost its scaling helpers: {common:?}"
        );
        for (owner, names) in [("generated_wide.wgsl", &wide), ("common.wgsl", &common)] {
            let dup = duplicates(names);
            assert!(dup.is_empty(), "{owner} declares {dup:?} twice");
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/wgsl");
        let mut files = 0usize;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
            if path.extension().and_then(|e| e.to_str()) != Some("wgsl")
                || file == "generated_wide.wgsl"
                || file == "common.wgsl"
            {
                continue;
            }
            files += 1;
            let text = std::fs::read_to_string(&path).unwrap();
            let names = top_level_names(&text);
            for (owner, shared) in [("generated_wide.wgsl", &wide), ("common.wgsl", &common)] {
                let copies: Vec<&String> = shared.iter().filter(|n| names.contains(n)).collect();
                assert!(
                    copies.is_empty(),
                    "{} redefines {copies:?}, which {owner} owns",
                    path.display()
                );
            }
        }
        assert!(
            files >= 20,
            "only {files} WGSL sources found in {}",
            dir.display()
        );
    }

    /// The norm and clip kernels never divide by a row's or chunk's scale
    /// with a bare `/`: the scale is `pow2_scale`'s power of two, and they
    /// multiply by its exact reciprocal or divide through `div_pow2`. wgpu
    /// compiles with fast math, so `d / m` is `d * (1 / m)`, zero once m
    /// passes 2^126 (a ±3e38 row then normalized to zeros or faulted, and
    /// clip_grad_norm reported a norm of 0 where it overflows). The two
    /// allowlisted clip divides keep their bits below 2^126 and sit behind
    /// the exponent guard pinned below. Structural, because no host run
    /// reproduces the reciprocal; `fast_math_range_parity.rs` in
    /// `ojas-wgpu` is the behavioural check.
    #[test]
    fn norm_and_clip_never_divide_by_their_scales() {
        const SCALES: [&str; 8] = ["m", "M", "scale", "scale_m", "big", "p", "ps", "rs"];
        const ALLOWED: [(&str, &str); 2] = [
            ("let r = v[j] / m;", "m below 2^126"),
            ("let r = part[i].x / big;", "big below 2^126"),
        ];
        for (allowed, why) in ALLOWED {
            assert_eq!(
                CLIP.lines().filter(|l| l.trim() == allowed).count(),
                1,
                "clip.wgsl must hold `{allowed}` ({why}) exactly once"
            );
        }
        for (file, src) in [("norm.wgsl", NORM), ("clip.wgsl", CLIP)] {
            for (n, line) in src.lines().enumerate() {
                if file == "clip.wgsl" && ALLOWED.iter().any(|(a, _)| line.trim() == *a) {
                    continue;
                }
                let code = line.split("//").next().unwrap_or("");
                for (at, _) in code.match_indices(" / ") {
                    let divisor: String = code[at + 3..]
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    assert!(
                        !SCALES.contains(&divisor.as_str()),
                        "{file}:{}: divides by the scale `{divisor}` with a bare `/`: {}",
                        n + 1,
                        line.trim()
                    );
                }
            }
        }
        for (file, src, calls) in [
            (
                "norm.wgsl",
                NORM,
                &[
                    "let u = d * ps.y;",
                    "div_pow2(div_pow2(eps, ps.x), ps.x)",
                    "return div_pow2(d, rs.y) * rs.x;",
                    "let u = x0[base + c] * ps.y;",
                    "v = div_pow2(x0[base + c], scale_m) / denom;",
                    "let d = (x0[(img * ch + c) * sp + s] - mean) * ps.y;",
                    "let d = (x0[base + j] - mean) * ps.y;",
                    "let r = div_pow2(x0[base + k * 2u], M);",
                    "gen_rescale3(rv_u, M, M)",
                    "xhat = div_pow2(d, x2[2u * ng + row]) * x2[ng + row];",
                    "mean = ldexp(mean_scaled, k);",
                ][..],
            ),
            (
                "clip.wgsl",
                CLIP,
                &[
                    "if (bitcast<u32>(m) >= 0x7e800000u) {",
                    "let r = v[j] * ps.y;",
                    "if (bitcast<u32>(big) >= 0x7e800000u) {",
                    "let r = div_pow2(part[i].x, big);",
                ][..],
            ),
        ] {
            for call in calls {
                assert!(src.contains(call), "{file} lost `{call}`");
            }
        }
    }

    #[test]
    fn cached_attention_kernel_agrees_with_the_host_plan() {
        use crate::geometry::{CACHED_ATTENTION_LANES, CACHED_ATTENTION_MAX_SPLIT};
        let src = wgsl_module(WgslModule::CachedAttention).unwrap();
        for needle in [
            format!("const LANES: u32 = {CACHED_ATTENTION_LANES}u;"),
            format!("const MAX_SPLIT: u32 = {CACHED_ATTENTION_MAX_SPLIT}u;"),
            format!("const MAX_D: u32 = {ATTENTION_MAX_HEAD_DIM}u;"),
            format!("@workgroup_size({CACHED_ATTENTION_LANES}, 1, 1)"),
            format!("@workgroup_size({ATTENTION_MAX_HEAD_DIM}, 1, 1)"),
        ] {
            assert!(src.contains(&needle), "missing `{needle}`");
        }
    }

    #[test]
    fn attention_template_refuses_bad_shapes() {
        let good = attention_tiles(64, 32 * 1024).unwrap();
        for bad in [
            AttentionTiles {
                padded_dim: 48,
                ..good
            },
            AttentionTiles {
                padded_dim: 512,
                ..good
            },
            AttentionTiles {
                fwd_rows: 6,
                ..good
            },
            AttentionTiles {
                fwd_keys: 0,
                ..good
            },
            AttentionTiles {
                bwd_block: 64,
                ..good
            },
        ] {
            assert!(wgsl_module(WgslModule::Attention(bad)).is_err(), "{bad:?}");
        }
        for d in [16u32, 32, 64, 128, 129, 192, 256] {
            for cap in [16 * 1024, 32 * 1024] {
                let t = attention_tiles(d, cap).unwrap();
                for m in [WgslModule::Attention(t), WgslModule::AttentionBf16(t)] {
                    let src = wgsl_module(m).unwrap();
                    assert!(!src.contains("{{"), "{m:?}");
                }
            }
        }
    }

    #[test]
    fn paged_kv_block_wgsl_uses_raise_range_skip_sentinel_and_status_gate() {
        let src = wgsl_module(WgslModule::PagedKvBlock).unwrap();
        let body = src
            .split_once("fn paged_kv_write_f32(")
            .expect("paged_kv_write_f32 present")
            .1;
        assert_eq!(
            body.matches("raise_range();").count(),
            6,
            "all six range guards in paged_kv_block.wgsl must call raise_range()"
        );
        assert_eq!(
            body.matches("if (slot == 0xffffffffu) { return; }").count(),
            3,
            "all three paged_kv_write_* kernels must skip 0xffffffffu"
        );
        assert_eq!(
            body.matches("if (idx == 0u) { raise(); }").count(),
            3,
            "all three paged_kv_write_* kernels must gate on the status buffer"
        );
    }

    #[test]
    fn paged_kv_block_wgsl_guards_writes_and_uses_raise_range() {
        let body = PAGED_KV_BLOCK;
        // All 6 range checks (3 write kernels + 3 in paged_attn_fwd) use raise_range().
        assert_eq!(body.matches("raise_range();").count(), 6);
        // All 3 write kernels skip 0xffffffffu and guard on all 7 mask words of pkv_idx1.
        assert_eq!(
            body.matches("if (slot == 0xffffffffu) { return; }").count(),
            3
        );
        assert_eq!(
            body.matches(
                "pkv_idx1[0] | pkv_idx1[1] | pkv_idx1[2] | pkv_idx1[3] | pkv_idx1[4] | pkv_idx1[5] | pkv_idx1[6]"
            )
            .count(),
            3
        );
    }
}

#[cfg(test)]
mod clip_tests {
    use super::*;

    #[test]
    fn clip_slots_fit_the_device_and_refuse_a_device_without_room() {
        // The WebGPU minimum of 8 storage buffers leaves 4 gradients.
        assert_eq!(clip_slots(8).unwrap(), 4);
        assert_eq!(clip_slots(5).unwrap(), 1);
        assert_eq!(clip_slots(29).unwrap(), CLIP_MAX_SLOTS);
        assert!(matches!(clip_slots(4), Err(OjasError::Unsupported { .. })));
        assert!(matches!(
            wgsl_module(WgslModule::Clip(0)),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            wgsl_module(WgslModule::Clip(CLIP_MAX_SLOTS + 1)),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    #[test]
    fn the_clip_template_declares_every_slot_once() {
        let src = wgsl_module(WgslModule::Clip(3)).unwrap();
        for s in 0..3 {
            assert_eq!(src.matches(&format!(" g{s}: array<f32>")).count(), 1);
            assert_eq!(src.matches(&format!(" w{s}: array<f32>")).count(), 1);
        }
        assert!(!src.contains(" g3: "));
    }
}
