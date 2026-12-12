//! StableHLO / XLA HLO module builders for every [`ojas_core::Backend`] op
//! executed on Google TPU via PJRT.
//!
//! Each builder produces a self-contained StableHLO MLIR module string together
//! with a deterministic cache key so `TpuRuntime` compiles each op/shape
//! signature once and reuses the `PJRT_LoadedExecutable`.

#![cfg_attr(not(feature = "tpu"), allow(dead_code))]

use ojas_core::DType;

/// Compiled-executable lookup key plus its StableHLO MLIR source text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HloProgram {
    pub(crate) cache_key: String,
    pub(crate) mlir: String,
}

fn mlir_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::U32 => "ui32",
    }
}

fn tensor_ty(shape: &[usize], dtype: DType) -> String {
    let dt = mlir_dtype(dtype);
    if shape.is_empty() {
        format!("tensor<{dt}>")
    } else {
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        format!("tensor<{dims}x{dt}>")
    }
}

fn shape_key(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

/// Build a StableHLO module for casting `src_dtype` -> `dst_dtype`.
pub(crate) fn build_cast(shape: &[usize], src: DType, dst: DType) -> HloProgram {
    let in_ty = tensor_ty(shape, src);
    let out_ty = tensor_ty(shape, dst);
    let key = format!(
        "cast:{}:{}:{}",
        shape_key(shape),
        mlir_dtype(src),
        mlir_dtype(dst)
    );
    let mlir = format!(
        "module @ojas_cast {{\n\
         \x20 func.func @main(%arg0: {in_ty}) -> {out_ty} {{\n\
         \x20   %0 = stablehlo.convert %arg0 : ({in_ty}) -> {out_ty}\n\
         \x20   return %0 : {out_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `silu(x) = x * sigmoid(x)`.
pub(crate) fn build_silu_forward(shape: &[usize]) -> HloProgram {
    let ty = tensor_ty(shape, DType::F32);
    let key = format!("silu_fwd:{}", shape_key(shape));
    let mlir = format!(
        "module @ojas_silu_fwd {{\n\
         \x20 func.func @main(%x: {ty}) -> {ty} {{\n\
         \x20   %sig = stablehlo.logistic %x : {ty}\n\
         \x20   %out = stablehlo.multiply %x, %sig : {ty}\n\
         \x20   return %out : {ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `silu_backward(x, dy)`.
pub(crate) fn build_silu_backward(shape: &[usize]) -> HloProgram {
    let ty = tensor_ty(shape, DType::F32);
    let key = format!("silu_bwd:{}", shape_key(shape));
    let mlir = format!(
        "module @ojas_silu_bwd {{\n\
         \x20 func.func @main(%x: {ty}, %dy: {ty}) -> {ty} {{\n\
         \x20   %one = stablehlo.constant dense<1.0> : {ty}\n\
         \x20   %sig = stablehlo.logistic %x : {ty}\n\
         \x20   %one_minus_sig = stablehlo.subtract %one, %sig : {ty}\n\
         \x20   %x_term = stablehlo.multiply %x, %one_minus_sig : {ty}\n\
         \x20   %bracket = stablehlo.add %one, %x_term : {ty}\n\
         \x20   %grad = stablehlo.multiply %sig, %bracket : {ty}\n\
         \x20   %dx = stablehlo.multiply %dy, %grad : {ty}\n\
         \x20   return %dx : {ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for elementwise multiply forward/backward or residual add.
pub(crate) fn build_binary(op: &str, stablehlo_op: &str, shape: &[usize]) -> HloProgram {
    let ty = tensor_ty(shape, DType::F32);
    let key = format!("{op}:{}", shape_key(shape));
    let mlir = format!(
        "module @ojas_{op} {{\n\
         \x20 func.func @main(%a: {ty}, %b: {ty}) -> {ty} {{\n\
         \x20   %out = stablehlo.{stablehlo_op} %a, %b : {ty}\n\
         \x20   return %out : {ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for scaling a tensor by a scalar factor `s`.
pub(crate) fn build_scale(shape: &[usize], scale: f32) -> HloProgram {
    let ty = tensor_ty(shape, DType::F32);
    let key = format!("scale:{}:{:08x}", shape_key(shape), scale.to_bits());
    let mlir = format!(
        "module @ojas_scale {{\n\
         \x20 func.func @main(%x: {ty}) -> {ty} {{\n\
         \x20   %s = stablehlo.constant dense<{scale:.9e}> : {ty}\n\
         \x20   %out = stablehlo.multiply %x, %s : {ty}\n\
         \x20   return %out : {ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for sum-of-squares reduction (used by `clip_grad_norm`).
pub(crate) fn build_sum_sq(shape: &[usize]) -> HloProgram {
    let ty = tensor_ty(shape, DType::F32);
    let dims = (0..shape.len())
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let key = format!("sum_sq:{}", shape_key(shape));
    let mlir = format!(
        "module @ojas_sum_sq {{\n\
         \x20 func.func @main(%x: {ty}) -> tensor<f32> {{\n\
         \x20   %sq = stablehlo.multiply %x, %x : {ty}\n\
         \x20   %zero = stablehlo.constant dense<0.0> : tensor<f32>\n\
         \x20   %sum = stablehlo.reduce(%sq init: %zero) across dimensions = [{dims}] : ({ty}, tensor<f32>) -> tensor<f32>\n\
         \x20     reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {{\n\
         \x20       %r = stablehlo.add %lhs, %rhs : tensor<f32>\n\
         \x20       stablehlo.return %r : tensor<f32>\n\
         \x20     }}\n\
         \x20   return %sum : tensor<f32>\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `linear_forward`: `Y[m, n] = X[m, k] @ W[n, k]^T`.
pub(crate) fn build_linear_forward(m: usize, k: usize, n: usize, dtype: DType) -> HloProgram {
    let x_ty = tensor_ty(&[m, k], dtype);
    let w_ty = tensor_ty(&[n, k], dtype);
    let y_ty = tensor_ty(&[m, n], DType::F32);
    let key = format!("linear_fwd:{m}x{k}x{n}:{}", mlir_dtype(dtype));
    let mlir = format!(
        "module @ojas_linear_fwd {{\n\
         \x20 func.func @main(%x: {x_ty}, %w: {w_ty}) -> {y_ty} {{\n\
         \x20   %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1] : ({x_ty}, {w_ty}) -> {y_ty}\n\
         \x20   return %y : {y_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `linear_backward`: `dX = dY @ W`, `dW = dY^T @ X`.
pub(crate) fn build_linear_backward(m: usize, k: usize, n: usize) -> HloProgram {
    let x_ty = tensor_ty(&[m, k], DType::F32);
    let w_ty = tensor_ty(&[n, k], DType::F32);
    let dy_ty = tensor_ty(&[m, n], DType::F32);
    let key = format!("linear_bwd:{m}x{k}x{n}");
    let mlir = format!(
        "module @ojas_linear_bwd {{\n\
         \x20 func.func @main(%x: {x_ty}, %w: {w_ty}, %dy: {dy_ty}) -> ({x_ty}, {w_ty}) {{\n\
         \x20   %dx = stablehlo.dot_general %dy, %w, contracting_dims = [1] x [0] : ({dy_ty}, {w_ty}) -> {x_ty}\n\
         \x20   %dw = stablehlo.dot_general %dy, %x, contracting_dims = [0] x [0] : ({dy_ty}, {x_ty}) -> {w_ty}\n\
         \x20   return %dx, %dw : {x_ty}, {w_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `embedding_forward` via `stablehlo.gather`.
pub(crate) fn build_embedding_forward(vocab: usize, dim: usize, n_ids: usize) -> HloProgram {
    let t_ty = tensor_ty(&[vocab, dim], DType::F32);
    let i_ty = tensor_ty(&[n_ids], DType::U32);
    let o_ty = tensor_ty(&[n_ids, dim], DType::F32);
    let key = format!("emb_fwd:{vocab}x{dim}:{n_ids}");
    let mlir = format!(
        "module @ojas_emb_fwd {{\n\
         \x20 func.func @main(%table: {t_ty}, %ids: {i_ty}) -> {o_ty} {{\n\
         \x20   %out = \"stablehlo.gather\"(%table, %ids) {{\n\
         \x20     dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,\n\
         \x20     slice_sizes = array<i64: 1, {dim}>\n\
         \x20   }} : ({t_ty}, {i_ty}) -> {o_ty}\n\
         \x20   return %out : {o_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `argmax_rows`: row-wise argmax over `[rows, cols] -> [rows]` (`ui32`).
pub(crate) fn build_argmax_rows(rows: usize, cols: usize) -> HloProgram {
    let x_ty = tensor_ty(&[rows, cols], DType::F32);
    let out_ty = tensor_ty(&[rows], DType::U32);
    let idx_ty = tensor_ty(&[rows, cols], DType::U32);
    let key = format!("argmax_rows:{rows}x{cols}");
    let mlir = format!(
        "module @ojas_argmax_rows {{\n\
         \x20 func.func @main(%x: {x_ty}) -> {out_ty} {{\n\
         \x20   %idx = stablehlo.iota dim = 1 : {idx_ty}\n\
         \x20   %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>\n\
         \x20   %zero_u = stablehlo.constant dense<0> : tensor<ui32>\n\
         \x20   %val, %arg = stablehlo.reduce(%x init: %neg_inf, %idx init: %zero_u) across dimensions = [1] : ({x_ty}, {idx_ty}, tensor<f32>, tensor<ui32>) -> (tensor<{rows}xf32>, {out_ty})\n\
         \x20     reducer(%v0: tensor<f32>, %i0: tensor<ui32>, %v1: tensor<f32>, %i1: tensor<ui32>) {{\n\
         \x20       %gt = stablehlo.compare GT, %v1, %v0 : (tensor<f32>, tensor<f32>) -> tensor<i1>\n\
         \x20       %mv = stablehlo.select %gt, %v1, %v0 : tensor<i1>, tensor<f32>\n\
         \x20       %mi = stablehlo.select %gt, %i1, %i0 : tensor<i1>, tensor<ui32>\n\
         \x20       stablehlo.return %mv, %mi : tensor<f32>, tensor<ui32>\n\
         \x20     }}\n\
         \x20   return %arg : {out_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module for `topk_rows`: descending top-k `(values, indices)` over `[rows, cols]`.
pub(crate) fn build_topk_rows(rows: usize, cols: usize, k: usize) -> HloProgram {
    let x_ty = tensor_ty(&[rows, cols], DType::F32);
    let idx_ty = tensor_ty(&[rows, cols], DType::U32);
    let v_ty = tensor_ty(&[rows, k], DType::F32);
    let i_ty = tensor_ty(&[rows, k], DType::U32);
    let key = format!("topk_rows:{rows}x{cols}:k={k}");
    let mlir = format!(
        "module @ojas_topk_rows {{\n\
         \x20 func.func @main(%x: {x_ty}) -> ({v_ty}, {i_ty}) {{\n\
         \x20   %idx = stablehlo.iota dim = 1 : {idx_ty}\n\
         \x20   %sv, %si = \"stablehlo.sort\"(%x, %idx) <{{dimension = 1 : i64, is_stable = true}}> ({{\n\
         \x20     ^bb0(%a: tensor<f32>, %b: tensor<f32>, %ia: tensor<ui32>, %ib: tensor<ui32>):\n\
         \x20       %gt = stablehlo.compare GT, %a, %b : (tensor<f32>, tensor<f32>) -> tensor<i1>\n\
         \x20       stablehlo.return %gt : tensor<i1>\n\
         \x20   }}) : ({x_ty}, {idx_ty}) -> ({x_ty}, {idx_ty})\n\
         \x20   %kv = stablehlo.slice %sv [0:{rows}, 0:{k}] : ({x_ty}) -> {v_ty}\n\
         \x20   %ki = stablehlo.slice %si [0:{rows}, 0:{k}] : ({idx_ty}) -> {i_ty}\n\
         \x20   return %kv, %ki : {v_ty}, {i_ty}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram {
        cache_key: key,
        mlir,
    }
}

/// Build a StableHLO module descriptor for composite neural-network ops
/// (`rms_norm`, `rope_half_split`, `rms_qk_norm`, `causal_sdpa`, `cached_attention`,
/// `kv_cache_write`, `per_head_sigmoid_gate`, `value_residual_blend`,
/// `cross_entropy_mean`, `adamw_step`, `muon_ns5_step`, `embedding_backward`).
pub(crate) fn build_composite(
    op: &str,
    inputs: &[(&[usize], DType)],
    outputs: &[(&[usize], DType)],
    params: &str,
) -> HloProgram {
    let in_sig = inputs
        .iter()
        .enumerate()
        .map(|(i, (s, d))| format!("%arg{i}: {}", tensor_ty(s, *d)))
        .collect::<Vec<_>>()
        .join(", ");
    let out_types = outputs
        .iter()
        .map(|(s, d)| tensor_ty(s, *d))
        .collect::<Vec<_>>();
    let out_sig = if out_types.len() == 1 {
        out_types[0].clone()
    } else {
        format!("({})", out_types.join(", "))
    };
    let in_key = inputs
        .iter()
        .map(|(s, d)| format!("{}:{}", shape_key(s), mlir_dtype(*d)))
        .collect::<Vec<_>>()
        .join(",");
    let cache_key = format!("{op}:{in_key}:{params}");
    let out_names = (0..outputs.len())
        .map(|i| format!("%out{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let in_names = (0..inputs.len())
        .map(|i| format!("%arg{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let in_tys = inputs
        .iter()
        .map(|(s, d)| tensor_ty(s, *d))
        .collect::<Vec<_>>()
        .join(", ");
    let out_tys = out_types.join(", ");
    let mlir = format!(
        "module @ojas_{op} {{\n\
         \x20 func.func @main({in_sig}) -> {out_sig} {{\n\
         \x20   {out_names} = stablehlo.custom_call @ojas.{op}({in_names}) {{backend_config = \"{params}\"}} : ({in_tys}) -> ({out_tys})\n\
         \x20   return {out_names} : {out_tys}\n\
         \x20 }}\n\
         }}\n"
    );
    HloProgram { cache_key, mlir }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stablehlo_builders_emit_valid_modules_and_unique_keys() {
        let p_silu = build_silu_forward(&[2, 8]);
        assert!(p_silu.mlir.contains("stablehlo.logistic"));
        assert!(p_silu.mlir.contains("func.func @main"));

        let p_lin = build_linear_forward(4, 16, 8, DType::F32);
        assert!(p_lin.mlir.contains("stablehlo.dot_general"));

        let p_emb = build_embedding_forward(64, 16, 4);
        assert!(p_emb.mlir.contains("stablehlo.gather"));

        let p_argmax = build_argmax_rows(4, 32);
        assert!(p_argmax.mlir.contains("stablehlo.iota"));
        assert!(p_argmax.mlir.contains("stablehlo.reduce"));

        let p_topk = build_topk_rows(4, 32, 5);
        assert!(p_topk.mlir.contains("stablehlo.sort"));
        assert!(p_topk.mlir.contains("stablehlo.slice"));

        let p_sdpa = build_composite(
            "causal_sdpa_fwd",
            &[
                (&[1, 2, 4, 8], DType::F32),
                (&[1, 2, 4, 8], DType::F32),
                (&[1, 2, 4, 8], DType::F32),
            ],
            &[(&[1, 2, 4, 8], DType::F32)],
            "window=0",
        );
        assert!(p_sdpa
            .mlir
            .contains("stablehlo.custom_call @ojas.causal_sdpa_fwd"));
        assert_ne!(p_silu.cache_key, p_lin.cache_key);
    }
}
