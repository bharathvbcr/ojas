//! Shared backend-agnostic 64-token chunked WY decomposition for Gated
//! DeltaNet (GDN) training, forward and backward.
//!
//! Implements the chunked WY equations from `tessl/kernels/gdn_train.metal`
//! over [`BackendModule`] batched GEMM (`batched_gemm`) and pointwise ops,
//! backed by two minimal per-backend primitives:
//! 1. [`BackendModule::gdn_wy_tril_solve`] — chunk-local cumulative log-decay,
//!    exponential decay masking, and lower-triangular `(I + A)^{-1}` solve.
//! 2. [`BackendModule::gdn_state_recurrence_forward`] /
//!    [`BackendModule::gdn_state_recurrence_backward`] — inter-chunk state
//!    recurrence (`S_0 -> S_C` forward and `dS_C -> dS_0` backward).
//!
//! Every intermediate tensor is allocated through `backend` (and thus charged
//! to its [`crate::Budget`]) and dropped as soon as its last consumer finishes.

use crate::backend::{
    sdpa_scale, BackendCore, BackendFloat, BackendModule, GdnForward, GdnGrad, GdnInputs,
};
use crate::dtype::DType;
use crate::error::OjasError;
use crate::shapes::{chunked_gdn_backward_dims, chunked_gdn_forward_dims};
use crate::tensor::Tensor;
use crate::{GDN_CHECKPOINT_TOKENS, GDN_L2NORM_EPS};

/// Permute `[B, T, H, D]` to `[B, H, T, D]`, zero-pad `T` to `NC * C`, and
/// reshape to `[B, H, NC, C, D]`.
#[allow(clippy::too_many_arguments)]
fn to_chunked_4d<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x: &Tensor,
    b: usize,
    t: usize,
    h: usize,
    nc: usize,
    c: usize,
    d: usize,
) -> Result<Tensor, OjasError> {
    let bh_t = if h == 1 {
        x.reshape(&[b, 1, t, d])?
    } else {
        backend.permute(x, &[0, 2, 1, 3])?
    };
    let tp = nc * c;
    let padded = if tp == t {
        bh_t
    } else {
        let zeros = backend.fill(&[b, h, tp - t, d], DType::F32, 0.0)?;
        backend.concat(&[&bh_t, &zeros], 2)?
    };
    padded.reshape(&[b, h, nc, c, d])
}

/// Permute `[B, T, H]` to `[B, H, T]`, zero-pad `T` to `NC * C`, and reshape
/// to `[B, H, NC, C]`.
fn to_chunked_3d<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x: &Tensor,
    b: usize,
    t: usize,
    h: usize,
    nc: usize,
    c: usize,
) -> Result<Tensor, OjasError> {
    let bh_t = if h == 1 {
        x.reshape(&[b, 1, t])?
    } else {
        backend.permute(x, &[0, 2, 1])?
    };
    let tp = nc * c;
    let padded = if tp == t {
        bh_t
    } else {
        let zeros = backend.fill(&[b, h, tp - t], DType::F32, 0.0)?;
        backend.concat(&[&bh_t, &zeros], 2)?
    };
    padded.reshape(&[b, h, nc, c])
}

/// Reshape `[B, H, NC, C, D]` to `[B, H, Tp, D]`, slice `0..T`, and permute
/// back to `[B, T, H, D]`.
fn from_chunked_4d<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x: Tensor,
    b: usize,
    t: usize,
    h: usize,
    tp: usize,
    d: usize,
) -> Result<Tensor, OjasError> {
    let flat = x.reshape(&[b, h, tp, d])?;
    let trimmed = if tp == t {
        flat
    } else {
        backend.slice(&flat, 2, 0, t)?
    };
    if h == 1 {
        trimmed.reshape(&[b, t, 1, d])
    } else {
        backend.permute(&trimmed, &[0, 2, 1, 3])
    }
}

/// Reshape `[B, H, NC, C]` to `[B, H, Tp]`, slice `0..T`, and permute back to
/// `[B, T, H]`.
fn from_chunked_3d<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x: Tensor,
    b: usize,
    t: usize,
    h: usize,
    tp: usize,
) -> Result<Tensor, OjasError> {
    let flat = x.reshape(&[b, h, tp])?;
    let trimmed = if tp == t {
        flat
    } else {
        backend.slice(&flat, 2, 0, t)?
    };
    if h == 1 {
        trimmed.reshape(&[b, t, 1])
    } else {
        backend.permute(&trimmed, &[0, 2, 1])
    }
}

/// Upload a small constant `[shape]` host `f32` tensor onto `backend`.
fn upload_const<B: BackendCore + ?Sized>(
    backend: &B,
    data: &[f32],
    shape: &[usize],
) -> Result<Tensor, OjasError> {
    let host = Tensor::from_f32(data, shape, backend.budget())?;
    let dev = backend.upload(&host)?;
    drop(host);
    Ok(dev)
}

/// Map a sub-op's `NonFinite` error to carry the enclosing GDN op name.
fn map_gdn_err(op: &'static str, err: OjasError) -> OjasError {
    match err {
        OjasError::NonFinite { .. } => OjasError::NonFinite { op },
        other => other,
    }
}

/// Refuse non-contiguous inputs under the enclosing GDN op name before any
/// `reshape` call can surface `Tensor::reshape`.
fn require_contiguous(op: &'static str, name: &str, t: &Tensor) -> Result<(), OjasError> {
    if !t.is_contiguous()? {
        return Err(OjasError::Shape {
            op,
            detail: format!("{name} must be contiguous"),
        });
    }
    Ok(())
}

/// GDN L2 normalization `x / sqrt(||x||_2^2 + GDN_L2NORM_EPS)`.
///
/// `BackendFloat::l2_normalize_forward` computes `x / max(||x||_2, eps)`.
/// Appending a constant `sqrt(eps)` column yields
/// `||[x, sqrt(eps)]||_2 = sqrt(||x||_2^2 + eps) >= sqrt(eps) > eps`, so the
/// clamped op computes the exact additive-eps GDN norm while preserving
/// overflow-safe scaling for extreme (`1e30`) rows.
fn gdn_l2norm_forward<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x_2d: &Tensor,
    rows: usize,
    dk: usize,
) -> Result<Tensor, OjasError> {
    let eps_sqrt = f64::from(GDN_L2NORM_EPS).sqrt() as f32;
    let pad = backend.fill(&[rows, 1], DType::F32, eps_sqrt)?;
    let aug = backend.concat(&[x_2d, &pad], 1)?;
    drop(pad);
    let y_aug = backend.l2_normalize_forward(&aug, GDN_L2NORM_EPS)?;
    drop(aug);
    backend.slice(&y_aug, 1, 0, dk)
}

/// Backward of `x / sqrt(||x||_2^2 + GDN_L2NORM_EPS)`.
fn gdn_l2norm_backward<B: BackendCore + BackendFloat + ?Sized>(
    backend: &B,
    x_2d: &Tensor,
    dy_2d: &Tensor,
    rows: usize,
    dk: usize,
) -> Result<Tensor, OjasError> {
    let eps_sqrt = f64::from(GDN_L2NORM_EPS).sqrt() as f32;
    let x_pad = backend.fill(&[rows, 1], DType::F32, eps_sqrt)?;
    let x_aug = backend.concat(&[x_2d, &x_pad], 1)?;
    drop(x_pad);
    let dy_pad = backend.fill(&[rows, 1], DType::F32, 0.0)?;
    let dy_aug = backend.concat(&[dy_2d, &dy_pad], 1)?;
    drop(dy_pad);
    let dx_aug = backend.l2_normalize_backward(&x_aug, &dy_aug, GDN_L2NORM_EPS)?;
    drop(x_aug);
    drop(dy_aug);
    backend.slice(&dx_aug, 1, 0, dk)
}

/// Shared backend-agnostic 64-token WY forward orchestration for
/// [`BackendModule::chunked_gdn_forward`].
pub fn chunked_gdn_forward_wy<B: BackendCore + BackendFloat + BackendModule + ?Sized>(
    backend: &B,
    inputs: GdnInputs<'_>,
) -> Result<GdnForward, OjasError> {
    chunked_gdn_forward_wy_inner(backend, inputs).map_err(|e| map_gdn_err("chunked_gdn_forward", e))
}

fn chunked_gdn_forward_wy_inner<B: BackendCore + BackendFloat + BackendModule + ?Sized>(
    backend: &B,
    inputs: GdnInputs<'_>,
) -> Result<GdnForward, OjasError> {
    let d = chunked_gdn_forward_dims(inputs)?;
    const OP: &str = "chunked_gdn_forward";
    require_contiguous(OP, "q", inputs.q)?;
    require_contiguous(OP, "k", inputs.k)?;
    require_contiguous(OP, "v", inputs.v)?;
    require_contiguous(OP, "g", inputs.g)?;
    require_contiguous(OP, "beta", inputs.beta)?;
    if let Some(s0) = inputs.initial_state {
        require_contiguous(OP, "initial_state", s0)?;
    }
    let (b, t, h, dk, dv, nc) = (
        d.batch,
        d.seq,
        d.heads,
        d.key_dim,
        d.value_dim,
        d.checkpoints,
    );
    let rows = d.rows();
    let c = GDN_CHECKPOINT_TOKENS;
    let tp = nc * c;
    let dk_u32 = u32::try_from(dk).map_err(|_| OjasError::OutOfRange {
        op: "chunked_gdn_forward",
        detail: format!("key_dim {dk} exceeds u32"),
    })?;
    let scale = sdpa_scale(dk_u32)?;

    // 1. L2-normalize q (scaled by 1/sqrt(Dk)) and k, and lay out chunked tensors.
    let q_2d = inputs.q.reshape(&[rows, dk])?;
    let qn = gdn_l2norm_forward(backend, &q_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    let qh = backend.scale_forward(&qn, scale)?;
    drop(qn);
    let qh_c = to_chunked_4d(backend, &qh, b, t, h, nc, c, dk)?;
    drop(qh);

    let k_2d = inputs.k.reshape(&[rows, dk])?;
    let kh = gdn_l2norm_forward(backend, &k_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    let kh_c = to_chunked_4d(backend, &kh, b, t, h, nc, c, dk)?;
    drop(kh);

    let v_c = to_chunked_4d(backend, inputs.v, b, t, h, nc, c, dv)?;
    let g_c = to_chunked_3d(backend, inputs.g, b, t, h, nc, c)?;
    let beta_c = to_chunked_3d(backend, inputs.beta, b, t, h, nc, c)?;

    // 2. Chunk-local Gram matrices K K^T and Q K^T via batched_gemm.
    let kk = backend.batched_gemm(&kh_c, &kh_c, false, true)?;
    let qk = backend.batched_gemm(&qh_c, &kh_c, false, true)?;

    // 3. Chunk-local lower-triangular solve W = (I + A)^{-1} and M = E * (Q K^T).
    let wy = backend.gdn_wy_tril_solve(&kk, &qk, &g_c, &beta_c, false)?;
    drop(kk);
    drop(qk);
    drop(g_c);
    drop(wy.g_cum);

    // 4. Form W R = U - W_k @ S0 factors via batched_gemm.
    let beta_col = beta_c.reshape(&[b, h, nc, c, 1])?;
    let gamma_col = wy.gamma.reshape(&[b, h, nc, c, 1])?;
    let e_last_col = wy.e_last.reshape(&[b, h, nc, c, 1])?;

    let bv = backend.broadcast_mul_forward(&v_c, &beta_col)?;
    drop(v_c);
    drop(beta_col);
    let u = backend.batched_gemm(&wy.w, &bv, false, false)?;
    drop(bv);

    let bg = backend.mul_forward(&beta_c, &wy.gamma)?;
    drop(beta_c);
    let bg_col = bg.reshape(&[b, h, nc, c, 1])?;
    let bgk = backend.broadcast_mul_forward(&kh_c, &bg_col)?;
    drop(bg_col);
    drop(bg);
    let w_k = backend.batched_gemm(&wy.w, &bgk, false, false)?;
    drop(bgk);
    drop(wy.w);

    let k_e_last = backend.broadcast_mul_forward(&kh_c, &e_last_col)?;
    drop(kh_c);
    drop(e_last_col);
    drop(wy.e_last);

    let gamma_last = backend
        .slice(&wy.gamma, 3, c - 1, 1)?
        .reshape(&[b, h, nc])?;

    // 5. Inter-chunk state recurrence S_0 -> S_C.
    let state = backend.gdn_state_recurrence_forward(
        &k_e_last,
        &u,
        &w_k,
        &gamma_last,
        inputs.initial_state,
    )?;
    drop(k_e_last);
    drop(u);
    drop(w_k);
    drop(gamma_last);

    // 6. Output o = (gamma * q) @ S0 + M @ D via batched_gemm.
    let gq = backend.broadcast_mul_forward(&qh_c, &gamma_col)?;
    drop(qh_c);
    drop(gamma_col);
    drop(wy.gamma);

    let o_state = backend.batched_gemm(&gq, &state.checkpoints, false, false)?;
    drop(gq);
    let o_intra = backend.batched_gemm(&wy.m, &state.d_buf, false, false)?;
    drop(wy.m);
    drop(state.d_buf);

    let o_pad = backend.residual_add_forward(&o_state, &o_intra)?;
    drop(o_state);
    drop(o_intra);

    let output = from_chunked_4d(backend, o_pad, b, t, h, tp, dv)?;
    Ok(GdnForward {
        output,
        final_state: state.final_state,
        checkpoints: state.checkpoints,
    })
}

/// Shared backend-agnostic 64-token WY backward orchestration for
/// [`BackendModule::chunked_gdn_backward`].
pub fn chunked_gdn_backward_wy<B: BackendCore + BackendFloat + BackendModule + ?Sized>(
    backend: &B,
    inputs: GdnInputs<'_>,
    checkpoints: &Tensor,
    grad_output: &Tensor,
    grad_final_state: Option<&Tensor>,
) -> Result<GdnGrad, OjasError> {
    chunked_gdn_backward_wy_inner(backend, inputs, checkpoints, grad_output, grad_final_state)
        .map_err(|e| map_gdn_err("chunked_gdn_backward", e))
}

fn chunked_gdn_backward_wy_inner<B: BackendCore + BackendFloat + BackendModule + ?Sized>(
    backend: &B,
    inputs: GdnInputs<'_>,
    checkpoints: &Tensor,
    grad_output: &Tensor,
    grad_final_state: Option<&Tensor>,
) -> Result<GdnGrad, OjasError> {
    let d = chunked_gdn_backward_dims(inputs, checkpoints, grad_output, grad_final_state)?;
    const OP: &str = "chunked_gdn_backward";
    require_contiguous(OP, "q", inputs.q)?;
    require_contiguous(OP, "k", inputs.k)?;
    require_contiguous(OP, "v", inputs.v)?;
    require_contiguous(OP, "g", inputs.g)?;
    require_contiguous(OP, "beta", inputs.beta)?;
    if let Some(s0) = inputs.initial_state {
        require_contiguous(OP, "initial_state", s0)?;
    }
    require_contiguous(OP, "checkpoints", checkpoints)?;
    require_contiguous(OP, "grad_output", grad_output)?;
    if let Some(ds_fin) = grad_final_state {
        require_contiguous(OP, "grad_final_state", ds_fin)?;
    }
    let (b, t, h, dk, dv, nc) = (
        d.batch,
        d.seq,
        d.heads,
        d.key_dim,
        d.value_dim,
        d.checkpoints,
    );
    let rows = d.rows();
    let c = GDN_CHECKPOINT_TOKENS;
    let tp = nc * c;
    let dk_u32 = u32::try_from(dk).map_err(|_| OjasError::OutOfRange {
        op: "chunked_gdn_backward",
        detail: format!("key_dim {dk} exceeds u32"),
    })?;
    let scale = sdpa_scale(dk_u32)?;

    // Validate finiteness of initial_state even though checkpoints[0] supplies it.
    if let Some(s0) = inputs.initial_state {
        let _ = backend.scale_forward(s0, 1.0)?;
    }

    // 1. Re-normalize q, k and lay out chunked operands.
    let q_2d = inputs.q.reshape(&[rows, dk])?;
    let qn = gdn_l2norm_forward(backend, &q_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    let qh = backend.scale_forward(&qn, scale)?;
    drop(qn);
    let qh_c = to_chunked_4d(backend, &qh, b, t, h, nc, c, dk)?;
    drop(qh);

    let k_2d = inputs.k.reshape(&[rows, dk])?;
    let kh = gdn_l2norm_forward(backend, &k_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    let kh_c = to_chunked_4d(backend, &kh, b, t, h, nc, c, dk)?;
    drop(kh);

    let v_c = to_chunked_4d(backend, inputs.v, b, t, h, nc, c, dv)?;
    let do_c = to_chunked_4d(backend, grad_output, b, t, h, nc, c, dv)?;
    let g_c = to_chunked_3d(backend, inputs.g, b, t, h, nc, c)?;
    let beta_c = to_chunked_3d(backend, inputs.beta, b, t, h, nc, c)?;

    // 2. Chunk-local Gram matrices and triangular solve (including E_tril and E_strict * KK^T).
    let kk = backend.batched_gemm(&kh_c, &kh_c, false, true)?;
    let qk = backend.batched_gemm(&qh_c, &kh_c, false, true)?;
    let wy = backend.gdn_wy_tril_solve(&kk, &qk, &g_c, &beta_c, true)?;
    drop(kk);
    drop(qk);
    drop(g_c);
    drop(wy.g_cum);

    let e_tril = wy.e_tril.ok_or_else(|| OjasError::Unsupported {
        op: "gdn_wy_tril_solve",
        detail: "backend did not return e_tril when need_backward_mats=true".to_string(),
    })?;
    let e_strict_kk = wy.e_strict_kk.ok_or_else(|| OjasError::Unsupported {
        op: "gdn_wy_tril_solve",
        detail: "backend did not return e_strict_kk when need_backward_mats=true".to_string(),
    })?;

    let beta_col = beta_c.reshape(&[b, h, nc, c, 1])?;
    let gamma_col = wy.gamma.reshape(&[b, h, nc, c, 1])?;
    let e_last_col = wy.e_last.reshape(&[b, h, nc, c, 1])?;

    // 3. Recompute D = W (beta * v) - (W (beta * gamma * k)) @ S0 in parallel across chunks.
    let bg = backend.mul_forward(&beta_c, &wy.gamma)?;
    let bg_col = bg.reshape(&[b, h, nc, c, 1])?;
    let bv = backend.broadcast_mul_forward(&v_c, &beta_col)?;
    let bgk = backend.broadcast_mul_forward(&kh_c, &bg_col)?;

    let u = backend.batched_gemm(&wy.w, &bv, false, false)?;
    drop(bv);
    let w_k = backend.batched_gemm(&wy.w, &bgk, false, false)?;
    let d_state = backend.batched_gemm(&w_k, checkpoints, false, false)?;
    drop(w_k);
    let neg_d_state = backend.scale_forward(&d_state, -1.0)?;
    drop(d_state);
    let d_buf = backend.residual_add_forward(&u, &neg_d_state)?;
    drop(u);
    drop(neg_d_state);

    // 4. Prepare reverse inter-chunk recurrence inputs.
    let dd_intra = backend.batched_gemm(&wy.m, &do_c, true, false)?;
    let dr_intra = backend.batched_gemm(&wy.w, &dd_intra, true, false)?;
    drop(dd_intra);

    let k_e_last = backend.broadcast_mul_forward(&kh_c, &e_last_col)?;
    let w_ke = backend.batched_gemm(&wy.w, &k_e_last, true, false)?;
    drop(wy.w);

    let gq = backend.broadcast_mul_forward(&qh_c, &gamma_col)?;
    let q_do = backend.batched_gemm(&gq, &do_c, true, false)?;
    let gamma_last = backend
        .slice(&wy.gamma, 3, c - 1, 1)?
        .reshape(&[b, h, nc])?;

    // 5. Reverse inter-chunk state recurrence dS_C -> dS_0.
    let bwd_state = backend.gdn_state_recurrence_backward(
        &bgk,
        &q_do,
        &dr_intra,
        &w_ke,
        &gamma_last,
        grad_final_state,
        inputs.initial_state.is_some(),
    )?;
    drop(bgk);
    drop(q_do);
    drop(dr_intra);
    drop(w_ke);

    // 6. dv = beta * dR.
    let dv_c = backend.broadcast_mul_forward(&bwd_state.dr, &beta_col)?;

    // 7. dM = dO @ D^T and dA = -strict_tril(dR @ D^T).
    let dm = backend.batched_gemm(&do_c, &d_buf, false, true)?;
    let da_pos = backend.batched_gemm(&bwd_state.dr, &d_buf, false, true)?;
    let da_raw = backend.scale_forward(&da_pos, -1.0)?;
    drop(da_pos);

    let mut l_strict_data = vec![0.0f32; c * c];
    for i in 1..c {
        for j in 0..i {
            l_strict_data[i * c + j] = 1.0;
        }
    }
    let l_strict = upload_const(backend, &l_strict_data, &[1, 1, 1, c, c])?;
    let da_strict = backend.broadcast_mul_forward(&da_raw, &l_strict)?;
    drop(da_raw);
    drop(l_strict);

    let p_m = backend.mul_forward(&e_tril, &dm)?;
    let p_a_unscaled = backend.mul_forward(&e_tril, &da_strict)?;
    drop(e_tril);
    let p_a = backend.broadcast_mul_forward(&p_a_unscaled, &beta_col)?;
    drop(p_a_unscaled);

    // 8. dq = gamma * (dO @ S0^T) + P_M @ k.
    let s0_do = backend.batched_gemm(&do_c, checkpoints, false, true)?;
    let dq_state = backend.broadcast_mul_forward(&s0_do, &gamma_col)?;
    drop(s0_do);
    let dq_intra = backend.batched_gemm(&p_m, &kh_c, false, false)?;
    let dq_c = backend.residual_add_forward(&dq_state, &dq_intra)?;
    drop(dq_state);
    drop(dq_intra);

    // 9. dk = P_M^T @ q + e_last * (D @ dS_C^T) - (gamma * beta) * (dR @ S0^T) + (P_A + P_A^T) @ k.
    let dk_1 = backend.batched_gemm(&p_m, &qh_c, true, false)?;
    drop(p_m);
    drop(qh_c);

    let ds_d = backend.batched_gemm(&d_buf, &bwd_state.ds_chunks, false, true)?;
    let dk_2 = backend.broadcast_mul_forward(&ds_d, &e_last_col)?;
    drop(ds_d);
    drop(e_last_col);
    drop(wy.e_last);

    let dk_12 = backend.residual_add_forward(&dk_1, &dk_2)?;
    drop(dk_1);
    drop(dk_2);

    let s0_dr = backend.batched_gemm(&bwd_state.dr, checkpoints, false, true)?;
    let neg_bg_col = backend.scale_forward(&bg_col, -1.0)?;
    drop(bg_col);
    drop(bg);
    let dk_3 = backend.broadcast_mul_forward(&s0_dr, &neg_bg_col)?;
    drop(s0_dr);
    drop(neg_bg_col);

    let dk_123 = backend.residual_add_forward(&dk_12, &dk_3)?;
    drop(dk_12);
    drop(dk_3);

    let p_a_t = backend.permute(&p_a, &[0, 1, 2, 4, 3])?;
    let p_a_sym = backend.residual_add_forward(&p_a, &p_a_t)?;
    drop(p_a);
    drop(p_a_t);
    let dk_4 = backend.batched_gemm(&p_a_sym, &kh_c, false, false)?;
    drop(p_a_sym);

    let dk_c = backend.residual_add_forward(&dk_123, &dk_4)?;
    drop(dk_123);
    drop(dk_4);

    // 10. dbeta = dR . (v - gamma * S0^T k) + sum_{j<i} dA_ij E_ij (k_i . k_j).
    let s0_k = backend.batched_gemm(&kh_c, checkpoints, false, false)?;
    drop(kh_c);
    let gs0_k = backend.broadcast_mul_forward(&s0_k, &gamma_col)?;
    drop(s0_k);
    drop(gamma_col);
    drop(wy.gamma);

    let neg_gs0_k = backend.scale_forward(&gs0_k, -1.0)?;
    let v_minus_gs0k = backend.residual_add_forward(&v_c, &neg_gs0_k)?;
    drop(v_c);
    drop(neg_gs0_k);

    let dr_v_prod = backend.mul_forward(&bwd_state.dr, &v_minus_gs0k)?;
    drop(v_minus_gs0k);
    let dbeta_1 = backend.reduce_sum(&dr_v_prod, 4)?;
    drop(dr_v_prod);

    let da_ekk = backend.mul_forward(&da_strict, &e_strict_kk)?;
    drop(da_strict);
    drop(e_strict_kk);
    let dbeta_2 = backend.reduce_sum(&da_ekk, 4)?;
    let dbeta_c = backend.residual_add_forward(&dbeta_1, &dbeta_2)?;
    drop(dbeta_1);
    drop(dbeta_2);

    // 11. dG and dg = reverse_cumsum(dG) + last_term.
    let m_dm = backend.mul_forward(&wy.m, &dm)?;
    drop(wy.m);
    drop(dm);
    let m_row = backend.reduce_sum(&m_dm, 4)?;
    let m_col = backend.reduce_sum(&m_dm, 3)?;
    drop(m_dm);
    let neg_m_col = backend.scale_forward(&m_col, -1.0)?;
    drop(m_col);
    let dg_m = backend.residual_add_forward(&m_row, &neg_m_col)?;
    drop(m_row);
    drop(neg_m_col);

    let a_da = backend.broadcast_mul_forward(&da_ekk, &beta_col)?;
    drop(da_ekk);
    let a_row = backend.reduce_sum(&a_da, 4)?;
    let a_col = backend.reduce_sum(&a_da, 3)?;
    drop(a_da);
    let neg_a_col = backend.scale_forward(&a_col, -1.0)?;
    drop(a_col);
    let dg_a = backend.residual_add_forward(&a_row, &neg_a_col)?;
    drop(a_row);
    drop(neg_a_col);

    let dg_ma = backend.residual_add_forward(&dg_m, &dg_a)?;
    drop(dg_m);
    drop(dg_a);

    let gq_s0 = backend.batched_gemm(&gq, checkpoints, false, false)?;
    drop(gq);
    let gq_s0_do = backend.mul_forward(&gq_s0, &do_c)?;
    drop(gq_s0);
    drop(do_c);
    let dg_q = backend.reduce_sum(&gq_s0_do, 4)?;
    drop(gq_s0_do);

    let dg_maq = backend.residual_add_forward(&dg_ma, &dg_q)?;
    drop(dg_ma);
    drop(dg_q);

    let bgs0_k = backend.broadcast_mul_forward(&gs0_k, &beta_col)?;
    drop(gs0_k);
    drop(beta_col);
    drop(beta_c);
    let bgs0_k_dr = backend.mul_forward(&bgs0_k, &bwd_state.dr)?;
    drop(bgs0_k);
    drop(bwd_state.dr);
    let dg_k_pos = backend.reduce_sum(&bgs0_k_dr, 4)?;
    drop(bgs0_k_dr);
    let dg_k = backend.scale_forward(&dg_k_pos, -1.0)?;
    drop(dg_k_pos);

    let dg_maqk = backend.residual_add_forward(&dg_maq, &dg_k)?;
    drop(dg_maq);
    drop(dg_k);

    let ke_ds = backend.batched_gemm(&k_e_last, &bwd_state.ds_chunks, false, false)?;
    drop(k_e_last);
    let ke_ds_d = backend.mul_forward(&ke_ds, &d_buf)?;
    drop(ke_ds);
    drop(d_buf);
    let e_kd = backend.reduce_sum(&ke_ds_d, 4)?;
    drop(ke_ds_d);
    let neg_e_kd = backend.scale_forward(&e_kd, -1.0)?;

    let dg_local = backend.residual_add_forward(&dg_maqk, &neg_e_kd)?;
    drop(dg_maqk);
    drop(neg_e_kd);

    // Last-row contribution: gamma_C <S0, dS_C> + sum_i E_{C,i} (dS_C^T k_i) . D_i.
    // Because dg_s = sum_{t >= s} dG_t always includes t = C - 1, adding this
    // scalar at row C - 1 is identical to adding it to every dg_s in the chunk.
    let s0_ds_prod = backend.mul_forward(checkpoints, &bwd_state.ds_chunks)?;
    drop(bwd_state.ds_chunks);
    let s0_ds_v = backend.reduce_sum(&s0_ds_prod, 4)?;
    drop(s0_ds_prod);
    let s0_ds = backend.reduce_sum(&s0_ds_v, 3)?;
    drop(s0_ds_v);
    let gamma_s0_ds = backend.mul_forward(&gamma_last, &s0_ds)?;
    drop(gamma_last);
    drop(s0_ds);

    let sum_e_kd = backend.reduce_sum(&e_kd, 3)?;
    drop(e_kd);
    let last_term = backend
        .residual_add_forward(&gamma_s0_ds, &sum_e_kd)?
        .reshape(&[b, h, nc, 1])?;
    drop(gamma_s0_ds);
    drop(sum_e_kd);

    // Reverse cumulative sum over axis 3 via linear_forward with upper-triangular ones.
    let mut u_tri_data = vec![0.0f32; c * c];
    for s in 0..c {
        for tt in s..c {
            u_tri_data[s * c + tt] = 1.0;
        }
    }
    let u_tri = upload_const(backend, &u_tri_data, &[c, c])?;
    let dg_rev = backend.linear_forward(&dg_local, &u_tri)?;
    drop(dg_local);
    drop(u_tri);
    let dg_c = backend.broadcast_add_forward(&dg_rev, &last_term)?;
    drop(dg_rev);
    drop(last_term);

    // 12. Unpad, permute back to [B, T, H, ...], and differentiate through l2norm.
    let dq_bth = from_chunked_4d(backend, dq_c, b, t, h, tp, dk)?;
    let dq_scaled = backend.scale_forward(&dq_bth, scale)?;
    drop(dq_bth);
    let dq_scaled_2d = dq_scaled.reshape(&[rows, dk])?;
    let grad_q =
        gdn_l2norm_backward(backend, &q_2d, &dq_scaled_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    drop(dq_scaled_2d);
    drop(dq_scaled);

    let dk_bth = from_chunked_4d(backend, dk_c, b, t, h, tp, dk)?;
    let dk_bth_2d = dk_bth.reshape(&[rows, dk])?;
    let grad_k =
        gdn_l2norm_backward(backend, &k_2d, &dk_bth_2d, rows, dk)?.reshape(&[b, t, h, dk])?;
    drop(dk_bth_2d);
    drop(dk_bth);

    let grad_v = from_chunked_4d(backend, dv_c, b, t, h, tp, dv)?;
    let grad_g = from_chunked_3d(backend, dg_c, b, t, h, tp)?;
    let grad_beta = from_chunked_3d(backend, dbeta_c, b, t, h, tp)?;

    Ok(GdnGrad {
        q: grad_q,
        k: grad_k,
        v: grad_v,
        g: grad_g,
        beta: grad_beta,
        initial_state: bwd_state.grad_initial_state,
    })
}
