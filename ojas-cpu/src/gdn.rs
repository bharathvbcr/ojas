//! CPU implementations of the batched GEMM and minimal GDN WY primitives
//! (`gdn_wy_tril_solve`, `gdn_state_recurrence_forward`,
//! `gdn_state_recurrence_backward`) that back `ojas_core::chunked_gdn_forward_wy`
//! and `ojas_core::chunked_gdn_backward_wy`.
//!
//! Every reduction runs in a fixed ascending order per output slice, and
//! parallel tasks split whole batch/chunk/head slices, so thread count never
//! changes a bit. All scratch buffers are charged to [`Budget`] before
//! allocation and every output is scanned for finiteness by [`fill_outs`].

use std::sync::Arc;

use ojas_core::{
    exp_exact, BatchedGemmDims, Budget, GdnStateBwdDims, GdnStateFwdDims, GdnWySolveDims,
    OjasError, GDN_CHECKPOINT_TOKENS,
};

use crate::attn::fill_parts;
use crate::gemm::{self, Mat};
use crate::pool::{Exec, Pool};
use crate::validate::{product, room_for};

const CKPT: usize = GDN_CHECKPOINT_TOKENS;

/// Batched matrix multiplication into `out` (`[batch, m, n]`):
/// `out[b] = op(a[b]) @ op(b[b])`.
pub(crate) fn batched_gemm(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: &BatchedGemmDims,
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
) -> Result<(), OjasError> {
    let a_stride = product(op, &[d.m, d.k])?;
    let b_stride = product(op, &[d.k, d.n])?;
    let c_stride = product(op, &[d.m, d.n])?;
    if d.batch == 1 {
        let scratch = gemm::scratch(op, exec, d.m, d.k, d.n)?;
        let _hold = room_for(op, budget, scratch)?;
        let ma = make_mat(a, d.m, d.k, d.transpose_a);
        let mb = make_mat(b, d.k, d.n, d.transpose_b);
        return gemm::gemm_out(op, exec, &ma, &mb, out);
    }
    let serial_pool = Arc::new(Pool::serial());
    let serial_exec = Exec {
        pool: &serial_pool,
        numerics: exec.numerics,
    };
    let work = d
        .batch
        .saturating_mul(d.m)
        .saturating_mul(d.k)
        .saturating_mul(d.n);
    let inflight = if work >= 2 * (1 << 20) {
        d.batch.min(exec.pool.threads()).max(1)
    } else {
        1
    };
    let per_task = gemm::scratch(op, serial_exec, d.m, d.k, d.n)?;
    let _hold = room_for(op, budget, product(op, &[inflight, per_task])?)?;
    let cancel = exec.pool.cancel_hook();
    let parts: Vec<&mut [f32]> = out.chunks_mut(c_stride).collect();
    fill_parts(exec, work, parts, |bi, dst| {
        cancel()?;
        let sa = &a[bi * a_stride..(bi + 1) * a_stride];
        let sb = &b[bi * b_stride..(bi + 1) * b_stride];
        let ma = make_mat(sa, d.m, d.k, d.transpose_a);
        let mb = make_mat(sb, d.k, d.n, d.transpose_b);
        gemm::gemm_out(op, serial_exec, &ma, &mb, dst)
    })?;
    Ok(())
}

fn make_mat(data: &[f32], rows: usize, cols: usize, transpose: bool) -> Mat<'_> {
    if transpose {
        Mat::row_major(data, cols, rows).t()
    } else {
        Mat::row_major(data, rows, cols)
    }
}

/// Chunk-local lower-triangular `(I + A)^{-1}` solve and decay masking.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wy_tril_solve(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnWySolveDims,
    kk: &[f32],
    qk: &[f32],
    g: &[f32],
    beta: &[f32],
    w: &mut [f32],
    m: &mut [f32],
    g_cum: &mut [f32],
    gamma: &mut [f32],
    e_last: &mut [f32],
    e_tril: Option<&mut [f32]>,
    e_strict_kk: Option<&mut [f32]>,
) -> Result<(), OjasError> {
    let total = d.total_chunks();
    let cc = CKPT * CKPT;
    let work = total.saturating_mul(cc).saturating_mul(CKPT / 2);
    let inflight = if work >= 2 * (1 << 20) {
        total.min(exec.pool.threads()).max(1)
    } else {
        1
    };
    // Per-chunk local A matrix scratch `[CKPT, CKPT]` of `f64` (2 f32 slots each).
    let _hold = room_for(op, budget, product(op, &[inflight, 2 * cc])?)?;
    let cancel = exec.pool.cancel_hook();

    let e_tril_parts: Vec<Option<&mut [f32]>> = match e_tril {
        Some(buf) => buf.chunks_mut(cc).map(Some).collect(),
        None => (0..total).map(|_| None).collect(),
    };
    let e_skk_parts: Vec<Option<&mut [f32]>> = match e_strict_kk {
        Some(buf) => buf.chunks_mut(cc).map(Some).collect(),
        None => (0..total).map(|_| None).collect(),
    };
    let parts: Vec<_> = w
        .chunks_mut(cc)
        .zip(m.chunks_mut(cc))
        .zip(g_cum.chunks_mut(CKPT))
        .zip(gamma.chunks_mut(CKPT))
        .zip(e_last.chunks_mut(CKPT))
        .zip(e_tril_parts)
        .zip(e_skk_parts)
        .map(|((((((w, m), gc), gm), el), et), es)| (w, m, gc, gm, el, et, es))
        .collect();

    fill_parts(
        exec,
        work,
        parts,
        |ch, (wc, mc, gc, gm, el, mut et, mut es)| {
            cancel()?;
            let kkc = &kk[ch * cc..(ch + 1) * cc];
            let qkc = &qk[ch * cc..(ch + 1) * cc];
            let g_in = &g[ch * CKPT..(ch + 1) * CKPT];
            let b_in = &beta[ch * CKPT..(ch + 1) * CKPT];

            // 1. Cumulative log-decay G_t = sum_{s <= t} g_s (in f64 to avoid
            //    cancellation in G_i - G_j across 64 tokens).
            let mut gc64 = [0.0f64; CKPT];
            let mut acc = 0.0f64;
            for i in 0..CKPT {
                acc += f64::from(g_in[i]);
                gc64[i] = acc;
                gc[i] = acc as f32;
                gm[i] = exp_exact(acc as f32);
            }
            let g_last = gc64[CKPT - 1];
            for i in 0..CKPT {
                el[i] = exp_exact((g_last - gc64[i]) as f32);
            }

            // 2. Form M (lower triangular) and strictly lower-triangular A = beta * E * KK^T.
            let mut a_mat = vec![0.0f64; cc];
            for i in 0..CKPT {
                let gi = gc64[i];
                let bi = f64::from(b_in[i]);
                let row = i * CKPT;
                for j in 0..=i {
                    let e = exp_exact((gi - gc64[j]) as f32);
                    let e64 = f64::from(e);
                    mc[row + j] = (e64 * f64::from(qkc[row + j])) as f32;
                    if let Some(et_buf) = et.as_deref_mut() {
                        et_buf[row + j] = e;
                    }
                    if j < i {
                        let ekk = e64 * f64::from(kkc[row + j]);
                        a_mat[row + j] = bi * ekk;
                        if let Some(es_buf) = es.as_deref_mut() {
                            es_buf[row + j] = ekk as f32;
                        }
                    }
                }
            }

            // 3. Unit lower-triangular forward substitution: W = (I + A)^{-1} in f64.
            let mut w64 = [0.0f64; CKPT * CKPT];
            for i in 0..CKPT {
                w64[i * CKPT + i] = 1.0;
                wc[i * CKPT + i] = 1.0;
            }
            for i in 1..CKPT {
                let a_row = &a_mat[i * CKPT..(i + 1) * CKPT];
                for j in 0..i {
                    let mut sum = a_row[j];
                    for p in (j + 1)..i {
                        sum += a_row[p] * w64[p * CKPT + j];
                    }
                    let val = -sum;
                    w64[i * CKPT + j] = val;
                    wc[i * CKPT + j] = val as f32;
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}

/// Inter-chunk state recurrence forward (`S_0 -> S_C`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_recurrence_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnStateFwdDims,
    k_e_last: &[f32],
    u: &[f32],
    w_k: &[f32],
    gamma_last: &[f32],
    s0: Option<&[f32]>,
    checkpoints: &mut [f32],
    final_state: &mut [f32],
    d_buf: &mut [f32],
) -> Result<(), OjasError> {
    let heads = product(op, &[d.batch, d.heads])?;
    let per = product(op, &[d.key_dim, d.value_dim])?;
    let c_dk = product(op, &[d.chunk_size, d.key_dim])?;
    let c_dv = product(op, &[d.chunk_size, d.value_dim])?;
    let serial_pool = Arc::new(Pool::serial());
    let serial_exec = Exec {
        pool: &serial_pool,
        numerics: exec.numerics,
    };
    let work = heads
        .saturating_mul(d.chunks)
        .saturating_mul(d.chunk_size)
        .saturating_mul(per)
        .saturating_mul(2);
    let inflight = if work >= 2 * (1 << 20) {
        heads.min(exec.pool.threads()).max(1)
    } else {
        1
    };
    let g1 = gemm::scratch(op, serial_exec, d.chunk_size, d.key_dim, d.value_dim)?;
    let g2 = gemm::scratch(op, serial_exec, d.key_dim, d.chunk_size, d.value_dim)?;
    let per_task = per
        .saturating_mul(2)
        .saturating_add(c_dv)
        .saturating_add(g1.max(g2));
    let _hold = room_for(op, budget, product(op, &[inflight, per_task])?)?;
    let cancel = exec.pool.cancel_hook();

    let parts: Vec<_> = checkpoints
        .chunks_mut(d.chunks * per)
        .zip(final_state.chunks_mut(per))
        .zip(d_buf.chunks_mut(d.chunks * c_dv))
        .map(|((ck, fin), db)| (ck, fin, db))
        .collect();

    fill_parts(exec, work, parts, |bh, (ck_h, fin_h, db_h)| {
        cancel()?;
        let mut st = match s0 {
            Some(init) => init[bh * per..(bh + 1) * per].to_vec(),
            None => vec![0.0f32; per],
        };
        let mut wks = vec![0.0f32; c_dv];
        let mut kd = vec![0.0f32; per];
        let gl_h = &gamma_last[bh * d.chunks..(bh + 1) * d.chunks];

        for c in 0..d.chunks {
            cancel()?;
            ck_h[c * per..(c + 1) * per].copy_from_slice(&st);
            let chunk_idx = bh * d.chunks + c;
            let wk_c = &w_k[chunk_idx * c_dk..(chunk_idx + 1) * c_dk];
            let u_c = &u[chunk_idx * c_dv..(chunk_idx + 1) * c_dv];
            let ke_c = &k_e_last[chunk_idx * c_dk..(chunk_idx + 1) * c_dk];
            let d_c = &mut db_h[c * c_dv..(c + 1) * c_dv];

            // wks = W_k @ S  ([C, Dk] @ [Dk, Dv])
            let ma = Mat::row_major(wk_c, d.chunk_size, d.key_dim);
            let mb = Mat::row_major(&st, d.key_dim, d.value_dim);
            gemm::gemm_out(op, serial_exec, &ma, &mb, &mut wks)?;
            for i in 0..c_dv {
                d_c[i] = u_c[i] - wks[i];
            }

            // kd = k_e_last^T @ D  ([Dk, C] @ [C, Dv])
            let mk = Mat::row_major(ke_c, d.chunk_size, d.key_dim).t();
            let md = Mat::row_major(d_c, d.chunk_size, d.value_dim);
            gemm::gemm_out(op, serial_exec, &mk, &md, &mut kd)?;

            let gl = gl_h[c];
            for i in 0..per {
                st[i] = gl * st[i] + kd[i];
            }
        }
        fin_h.copy_from_slice(&st);
        Ok(())
    })?;
    Ok(())
}

/// Reverse inter-chunk state recurrence backward (`dS_C -> dS_0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_recurrence_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnStateBwdDims,
    bgk: &[f32],
    q_do: &[f32],
    dr_intra: &[f32],
    w_ke: &[f32],
    gamma_last: &[f32],
    dfin: Option<&[f32]>,
    ds_chunks: &mut [f32],
    ds0: Option<&mut [f32]>,
    dr: &mut [f32],
) -> Result<(), OjasError> {
    let heads = product(op, &[d.batch, d.heads])?;
    let per = product(op, &[d.key_dim, d.value_dim])?;
    let c_dk = product(op, &[d.chunk_size, d.key_dim])?;
    let c_dv = product(op, &[d.chunk_size, d.value_dim])?;
    let serial_pool = Arc::new(Pool::serial());
    let serial_exec = Exec {
        pool: &serial_pool,
        numerics: exec.numerics,
    };
    let work = heads
        .saturating_mul(d.chunks)
        .saturating_mul(d.chunk_size)
        .saturating_mul(per)
        .saturating_mul(2);
    let inflight = if work >= 2 * (1 << 20) {
        heads.min(exec.pool.threads()).max(1)
    } else {
        1
    };
    let g1 = gemm::scratch(op, serial_exec, d.chunk_size, d.key_dim, d.value_dim)?;
    let g2 = gemm::scratch(op, serial_exec, d.key_dim, d.chunk_size, d.value_dim)?;
    let per_task = per
        .saturating_mul(2)
        .saturating_add(c_dv)
        .saturating_add(g1.max(g2));
    let _hold = room_for(op, budget, product(op, &[inflight, per_task])?)?;
    let cancel = exec.pool.cancel_hook();
    let need_ds0 = ds0.is_some();

    let ds0_parts: Vec<Option<&mut [f32]>> = match ds0 {
        Some(buf) => buf.chunks_mut(per).map(Some).collect(),
        None => (0..heads).map(|_| None).collect(),
    };
    let parts: Vec<_> = ds_chunks
        .chunks_mut(d.chunks * per)
        .zip(dr.chunks_mut(d.chunks * c_dv))
        .zip(ds0_parts)
        .map(|((dsc, dr_h), ds0_h)| (dsc, dr_h, ds0_h))
        .collect();

    fill_parts(exec, work, parts, |bh, (dsc_h, dr_h, ds0_h)| {
        cancel()?;
        let mut ds = match dfin {
            Some(df) => df[bh * per..(bh + 1) * per].to_vec(),
            None => vec![0.0f32; per],
        };
        let mut wke_ds = vec![0.0f32; c_dv];
        let mut bgk_dr = vec![0.0f32; per];
        let gl_h = &gamma_last[bh * d.chunks..(bh + 1) * d.chunks];

        for c in (0..d.chunks).rev() {
            cancel()?;
            dsc_h[c * per..(c + 1) * per].copy_from_slice(&ds);
            let chunk_idx = bh * d.chunks + c;
            let wke_c = &w_ke[chunk_idx * c_dk..(chunk_idx + 1) * c_dk];
            let dri_c = &dr_intra[chunk_idx * c_dv..(chunk_idx + 1) * c_dv];
            let dr_c = &mut dr_h[c * c_dv..(c + 1) * c_dv];

            // wke_ds = W_ke @ dS  ([C, Dk] @ [Dk, Dv])
            let ma = Mat::row_major(wke_c, d.chunk_size, d.key_dim);
            let mb = Mat::row_major(&ds, d.key_dim, d.value_dim);
            gemm::gemm_out(op, serial_exec, &ma, &mb, &mut wke_ds)?;
            for i in 0..c_dv {
                dr_c[i] = dri_c[i] + wke_ds[i];
            }

            if c > 0 || need_ds0 {
                let bgk_c = &bgk[chunk_idx * c_dk..(chunk_idx + 1) * c_dk];
                let qdo_c = &q_do[chunk_idx * per..(chunk_idx + 1) * per];
                // bgk_dr = bgk^T @ dR  ([Dk, C] @ [C, Dv])
                let mk = Mat::row_major(bgk_c, d.chunk_size, d.key_dim).t();
                let md = Mat::row_major(dr_c, d.chunk_size, d.value_dim);
                gemm::gemm_out(op, serial_exec, &mk, &md, &mut bgk_dr)?;

                let gl = gl_h[c];
                for i in 0..per {
                    ds[i] = gl * ds[i] + qdo_c[i] - bgk_dr[i];
                }
            }
        }
        if let Some(out) = ds0_h {
            out.copy_from_slice(&ds);
        }
        Ok(())
    })?;
    Ok(())
}
