//! Unified blocked GEMM attention engine for [`ojas_core::Numerics::Fast`].
//!
//! Serves both causal SDPA (`causal_sdpa_forward` / `causal_sdpa_backward`)
//! and general attention (`attention_forward` / `attention_backward` /
//! `bias_backward`) across all sequence lengths, masks (causal, causal window,
//! symmetric radius, per-batch key lengths, dead query rows), decoupled
//! `Tq != Tk`, grouped-query heads, and broadcast additive score biases.
//!
//! Queries are cut into blocks of `bq = adaptive_bq(q_len)` rows (depending
//! only on `q_len`, never on thread count, so bits do not depend on the pool
//! size). Each block computes its tight key span `lo..hi` so one block's
//! scores are a `[nq, hi - lo]` GEMM and each row's softmax is taken over its
//! live window at once (`O(bq * span)` scratch per task, never `T x T`).
//!
//! Backward parallelizes across all `batch * heads * chunks` tasks (scaling
//! GQA backward across all available threads rather than capping at
//! `batch * kv_heads`). Each task writes its `dQ` rows directly and accumulates
//! local `dK` / `dV` partials; after the pool returns, partials are summed in
//! strict ascending `(query_head, chunk)` order for thread-count determinism.

use std::ops::Range;
use std::sync::Arc;

use ojas_core::{Budget, Numerics, OjasError};

use super::general::{Extras, Geom};
use super::{fill_parts, scratch_overflow, SdpaGrads};
use crate::exp::exp2_affine;
use crate::gemm::{fma, gemm, scratch, Mat};
use crate::pool::{scoped, Exec, Pool};
use crate::validate::{nonfinite, room_for, shape};

/// Maximum query rows per block (for long sequences).
const BQ: usize = 256;
/// Most chunks one head's backward is cut into.
const CHUNKS: usize = 4;

/// Adaptive query block size for `q_len`. Depends solely on `q_len` (never on
/// the thread count) so every GEMM shape and reduction order is independent of
/// pool size, while short sequences still expose multiple query blocks for
/// parallel execution.
pub(super) fn adaptive_bq(q_len: usize) -> usize {
    if q_len <= 32 {
        q_len.max(1)
    } else if q_len <= 128 {
        32
    } else if q_len <= 512 {
        64
    } else {
        BQ
    }
}

/// First row and row count of query block `b` with block size `bq`.
fn block(b: usize, q_len: usize, bq: usize) -> (usize, usize) {
    let qb = b * bq;
    (qb, bq.min(q_len - qb))
}

/// A one-thread pool for the products inside a task, polling the backend's
/// cancel hook. The backend's pool must not be re-entered from a worker.
fn inner_pool(exec: Exec<'_>) -> Arc<Pool> {
    let pool = Arc::new(Pool::serial());
    pool.set_cancel(exec.pool.cancel_hook());
    pool
}

fn fast(pool: &Arc<Pool>) -> Exec<'_> {
    Exec {
        pool,
        numerics: Numerics::Fast,
    }
}

fn inflight(exec: Exec<'_>, tasks: usize) -> usize {
    if exec.pool.threads() <= 1 {
        1
    } else {
        tasks.min(exec.pool.threads()).max(1)
    }
}

/// Rows `start..start + rows` of the plane at `base`, as a `[rows, dim]` view.
fn rows_of(data: &[f32], base: usize, start: usize, rows: usize, dim: usize) -> Mat<'_> {
    let at = base + start * dim;
    Mat::row_major(&data[at..at + rows * dim], rows, dim)
}

fn sum(op: &'static str, terms: &[usize]) -> Result<usize, OjasError> {
    terms
        .iter()
        .try_fold(0usize, |acc, &t| acc.checked_add(t))
        .ok_or_else(|| scratch_overflow(op))
}

fn mul(op: &'static str, a: usize, b: usize) -> Result<usize, OjasError> {
    a.checked_mul(b).ok_or_else(|| scratch_overflow(op))
}

/// Unified blocked GEMM forward for `Numerics::Fast`.
pub(super) fn forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v]: [&[f32]; 3],
    extras: Extras<'_>,
    g: Geom,
    [out, lse]: [&mut [f32]; 2],
) -> Result<(), OjasError> {
    let planes = g.batch * g.heads;
    if planes == 0 || g.q_len == 0 || g.dim == 0 || g.kv_len == 0 {
        return Ok(());
    }
    let bq = adaptive_bq(g.q_len);
    let blocks = g.q_len.div_ceil(bq);
    let tasks = planes * blocks;
    let inner = inner_pool(exec);
    let (nq, width, sx) = (bq.min(g.q_len), g.max_block_keys(bq), fast(&inner));
    if width == 0 {
        return Ok(());
    }
    let per_task = sum(
        op,
        &[
            mul(op, nq, g.dim)?,
            mul(op, nq, g.dim)?,
            2 * nq,
            mul(op, nq, width)?,
            scratch(op, sx, nq, g.dim, width)?,
            scratch(op, sx, nq, width, g.dim)?,
        ],
    )?;
    let _hold = room_for(op, budget, mul(op, inflight(exec, tasks), per_task)?)?;
    let cancel = exec.pool.cancel_hook();
    // Late blocks see the most keys under causal masks, so hand them out first.
    let order = |task: usize| (task % planes, blocks - 1 - task / planes);
    let rows: Vec<usize> = (0..tasks)
        .map(|i| block(i % blocks, g.q_len, bq).1)
        .collect();
    let lens: Vec<usize> = rows.iter().map(|r| r * g.dim).collect();
    let mut by_place: Vec<Option<(&mut [f32], &mut [f32])>> = scoped::cut(out, &lens)?
        .into_iter()
        .zip(scoped::cut(lse, &rows)?)
        .map(Some)
        .collect();
    let mut parts = Vec::with_capacity(tasks);
    for task in 0..tasks {
        let (plane, b) = order(task);
        let part = by_place
            .get_mut(plane * blocks + b)
            .and_then(Option::take)
            .ok_or_else(|| shape(op, "flash output parts do not tile the output"))?;
        parts.push(part);
    }
    let (q_stride, kv_stride, dim) = (g.q_plane_len(), g.kv_plane_len(), g.dim);
    fill_parts(exec, g.work(), parts, |task, (part, lse_part)| {
        cancel()?;
        let (plane, b_idx) = order(task);
        let (batch, head) = (plane / g.heads, plane % g.heads);
        let (qb, nq) = block(b_idx, g.q_len, bq);
        let len = g.len_of(extras.key_lens, batch);
        let k_range = g.block_keys(len, qb, nq, extras.cu_seqlens);
        if k_range.is_empty() {
            return Ok(());
        }
        let (lo, hi) = (k_range.start, k_range.end);
        let nk = hi - lo;
        let sx = fast(&inner);
        let kv = g.kv_plane(plane) * kv_stride;
        let span = kv + lo * dim..kv + hi * dim;
        let q_at = plane * q_stride + qb * dim;
        let q_scaled: Vec<f32> = q[q_at..q_at + nq * dim]
            .iter()
            .map(|&val| val * g.scale)
            .collect();
        let qm = Mat::row_major(&q_scaled, nq, dim);
        let km = Mat::row_major(&k[span.clone()], nk, dim);
        let mut s = gemm(op, sx, &qm, &km.t())?;
        let (inv, row_lse) = softmax_rows(op, &mut s, &g, extras, (batch, head), len, qb, nq, lo)?;
        let pm = Mat::row_major(&s, nq, nk);
        let mut o = gemm(op, sx, &pm, &Mat::row_major(&v[span], nk, dim))?;
        scale_rows(&mut o, &inv, dim);
        if o.len() != part.len() || row_lse.len() != lse_part.len() {
            return Err(shape(op, "flash output block does not match its rows"));
        }
        part.copy_from_slice(&o);
        lse_part.copy_from_slice(&row_lse);
        Ok(())
    })?;
    Ok(())
}

/// Block boundaries of at most [`CHUNKS`] chunks of roughly equal work.
/// Causal masks weight block `b` by `b + 1` (sqrt-spaced cuts); bidirectional
/// and banded masks cut blocks evenly.
fn chunk_cuts(blocks: usize, causal: bool) -> Vec<usize> {
    let chunks = CHUNKS.min(blocks).max(1);
    let mut cuts = vec![0usize];
    for c in 1..chunks {
        let cut = if causal {
            ((blocks as f64) * (c as f64 / chunks as f64).sqrt()).round() as usize
        } else {
            c * blocks / chunks
        };
        if cut > *cuts.last().unwrap_or(&0) && cut < blocks {
            cuts.push(cut);
        }
    }
    cuts.push(blocks);
    cuts
}

/// One chunk's dK and dV partials, `[keys, dim]` each, over the keys its
/// query rows see.
type ChunkPartials = (Vec<f32>, Vec<f32>);

/// Key range `[lo, hi)` seen by any query row in chunk `c` for key length `len`.
fn chunk_keys(
    g: &Geom,
    len: usize,
    cuts: &[usize],
    c: usize,
    bq: usize,
    cu_seqlens: Option<&[u32]>,
) -> Range<usize> {
    let row0 = cuts[c] * bq;
    let row_end = (cuts[c + 1] * bq).min(g.q_len);
    g.block_keys(len, row0, row_end - row0, cu_seqlens)
}

/// Unified blocked GEMM backward for `Numerics::Fast`.
///
/// Parallelizes across all `batch * heads * chunks` tasks (scaling GQA across
/// all threads) and sums `dK`/`dV` partials in strict ascending
/// `(query_head, chunk)` order after the pool returns.
pub(super) fn backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, lse, grad_y]: [&[f32]; 5],
    extras: Extras<'_>,
    g: Geom,
    [grad_q, grad_k, grad_v]: SdpaGrads<'_>,
) -> Result<(), OjasError> {
    let planes = g.batch * g.heads;
    if planes == 0 || g.q_len == 0 || g.dim == 0 || g.kv_len == 0 {
        return Ok(());
    }
    let bq = adaptive_bq(g.q_len);
    let blocks = g.q_len.div_ceil(bq);
    let cuts = chunk_cuts(blocks, g.causal);
    let chunks = cuts.len() - 1;
    let tasks = planes * chunks;
    let inner = inner_pool(exec);
    let (nq, width, sx) = (bq.min(g.q_len), g.max_block_keys(bq), fast(&inner));
    if width == 0 {
        return Ok(());
    }
    let dim = g.dim;
    let per_task = sum(
        op,
        &[
            mul(op, nq, dim)?,
            mul(op, nq, dim)?,
            nq,
            mul(op, 2 * nq, width)?,
            mul(op, 2 * width, dim)?,
            mul(op, scratch(op, sx, nq, dim, width)?, 2)?,
            scratch(op, sx, nq, width, dim)?,
            mul(op, scratch(op, sx, width, nq, dim)?, 2)?,
        ],
    )?;
    // Exact partial-buffer rows across all `(plane, chunk)` tasks.
    let mut partial_rows = 0usize;
    for b in 0..g.batch {
        let len = g.len_of(extras.key_lens, b);
        let batch_rows = (0..chunks)
            .map(|c| chunk_keys(&g, len, &cuts, c, bq, extras.cu_seqlens).len())
            .try_fold(0usize, |acc, n| acc.checked_add(n))
            .ok_or_else(|| scratch_overflow(op))?;
        let head_rows = mul(op, g.heads, batch_rows)?;
        partial_rows = partial_rows
            .checked_add(head_rows)
            .ok_or_else(|| scratch_overflow(op))?;
    }
    let partials_words = mul(op, partial_rows, 2 * dim)?;
    let hold = sum(
        op,
        &[partials_words, mul(op, inflight(exec, tasks), per_task)?],
    )?;
    let _hold = room_for(op, budget, hold)?;
    let cancel = exec.pool.cancel_hook();
    let dq_lens: Vec<usize> = (0..tasks)
        .map(|task| {
            let c = task % chunks;
            ((cuts[c + 1] * bq).min(g.q_len) - cuts[c] * bq) * dim
        })
        .collect();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    let partials = fill_parts(
        exec,
        g.work(),
        scoped::cut(grad_q, &dq_lens)?,
        |task, dq| {
            let (plane, c) = (task / chunks, task % chunks);
            let (batch, head) = (plane / g.heads, plane % g.heads);
            let len = g.len_of(extras.key_lens, batch);
            let k_chunk = chunk_keys(&g, len, &cuts, c, bq, extras.cu_seqlens);
            if k_chunk.is_empty() {
                return Ok::<ChunkPartials, OjasError>((Vec::new(), Vec::new()));
            }
            let (first, last) = (cuts[c], cuts[c + 1]);
            let row0 = first * bq;
            let klo = k_chunk.start;
            let base = plane * q_stride;
            let kv = g.kv_plane(plane) * kv_stride;
            let sx = fast(&inner);
            let mut dk = vec![0.0f32; k_chunk.len() * dim];
            let mut dv = vec![0.0f32; k_chunk.len() * dim];
            for b_idx in first..last {
                cancel()?;
                let (qb, nq) = block(b_idx, g.q_len, bq);
                let k_block = g.block_keys(len, qb, nq, extras.cu_seqlens);
                if k_block.is_empty() {
                    continue;
                }
                let (lo, hi) = (k_block.start, k_block.end);
                let nk = hi - lo;
                let span = kv + lo * dim..kv + hi * dim;
                let qm = rows_of(q, base, qb, nq, dim);
                let q_at = base + qb * dim;
                let q_scaled: Vec<f32> = q[q_at..q_at + nq * dim]
                    .iter()
                    .map(|&val| val * g.scale)
                    .collect();
                let qsm = Mat::row_major(&q_scaled, nq, dim);
                let gm = rows_of(grad_y, base, qb, nq, dim);
                let km = Mat::row_major(&k[span.clone()], nk, dim);
                let vm = Mat::row_major(&v[span], nk, dim);
                let rows = plane * g.q_len + qb..plane * g.q_len + qb + nq;
                let mut p = gemm(op, sx, &qsm, &km.t())?;
                probs_from_lse(
                    op,
                    &mut p,
                    &g,
                    extras,
                    (batch, head),
                    len,
                    qb,
                    lo,
                    &lse[rows],
                )?;
                let mut ds = gemm(op, sx, &gm, &vm.t())?;
                score_grads(op, &p, &mut ds, nq, &g, len, qb, lo, extras.cu_seqlens)?;
                let pm = Mat::row_major(&p, nq, nk);
                let dsm = Mat::row_major(&ds, nq, nk);
                let dq_range = (qb - row0) * dim..(qb + nq - row0) * dim;
                let block_dq = gemm(op, sx, &dsm, &km)?;
                dq.get_mut(dq_range)
                    .filter(|r| r.len() == block_dq.len())
                    .ok_or_else(|| shape(op, "flash dQ block does not match its rows"))?
                    .copy_from_slice(&block_dq);
                let at = (lo - klo) * dim..(hi - klo) * dim;
                add_into(&mut dk[at.clone()], &gemm(op, sx, &dsm.t(), &qm)?);
                add_into(&mut dv[at], &gemm(op, sx, &pm.t(), &gm)?);
            }
            Ok((dk, dv))
        },
    )?;
    // Strict ascending `(plane, chunk)` order -> deterministic across thread counts.
    for (task, (dk, dv)) in partials.into_iter().enumerate() {
        if dk.is_empty() {
            continue;
        }
        let (plane, c) = (task / chunks, task % chunks);
        let batch = plane / g.heads;
        let len = g.len_of(extras.key_lens, batch);
        let k_chunk = chunk_keys(&g, len, &cuts, c, bq, extras.cu_seqlens);
        let base = g.kv_plane(plane) * kv_stride + k_chunk.start * dim;
        add_into(&mut grad_k[base..base + dk.len()], &dk);
        add_into(&mut grad_v[base..base + dv.len()], &dv);
    }
    Ok(())
}

/// Unified blocked GEMM bias backward for `Numerics::Fast`.
///
/// Each task owns one `[Bb, Hb]` plane of `grad_bias` and walks the batches
/// and heads that read it in increasing order, using blocked GEMM for `S` and
/// `dP` so the summation order is independent of thread count.
pub(super) fn bias_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, lse, grad_y]: [&[f32]; 5],
    extras: Extras<'_>,
    g: Geom,
    grad_bias: &mut [f32],
) -> Result<(), OjasError> {
    let Some(bias) = g.bias else {
        return Err(shape(op, "attention bias gradient without a bias"));
    };
    let bias_planes = bias.batch * bias.heads;
    if bias_planes == 0 || g.q_len == 0 || g.dim == 0 || g.kv_len == 0 {
        return Ok(());
    }
    let bq = adaptive_bq(g.q_len);
    let blocks = g.q_len.div_ceil(bq);
    let inner = inner_pool(exec);
    let (nq, width, sx) = (bq.min(g.q_len), g.max_block_keys(bq), fast(&inner));
    if width == 0 {
        return Ok(());
    }
    let per_task = sum(
        op,
        &[
            mul(op, nq, g.dim)?,
            mul(op, 2 * nq, width)?,
            mul(op, scratch(op, sx, nq, g.dim, width)?, 2)?,
        ],
    )?;
    let _hold = room_for(op, budget, mul(op, inflight(exec, bias_planes), per_task)?)?;
    let cancel = exec.pool.cancel_hook();
    let plane_len = bias.queries * g.kv_len;
    let parts: Vec<&mut [f32]> = grad_bias.chunks_mut(plane_len).collect();
    let (q_stride, kv_stride, dim) = (g.q_plane_len(), g.kv_plane_len(), g.dim);
    fill_parts(exec, g.work(), parts, |bplane, part| {
        cancel()?;
        let (bb, bh) = (bplane / bias.heads, bplane % bias.heads);
        let batches = if bias.batch == 1 {
            0..g.batch
        } else {
            bb..bb + 1
        };
        let heads = if bias.heads == 1 {
            0..g.heads
        } else {
            bh..bh + 1
        };
        let sx = fast(&inner);
        for batch in batches {
            let len = g.len_of(extras.key_lens, batch);
            for head in heads.clone() {
                let plane = batch * g.heads + head;
                let base = plane * q_stride;
                let kv = g.kv_plane(plane) * kv_stride;
                for b_idx in 0..blocks {
                    cancel()?;
                    let (qb, nq) = block(b_idx, g.q_len, bq);
                    let k_block = g.block_keys(len, qb, nq, extras.cu_seqlens);
                    if k_block.is_empty() {
                        continue;
                    }
                    let (lo, hi) = (k_block.start, k_block.end);
                    let nk = hi - lo;
                    let span = kv + lo * dim..kv + hi * dim;
                    let q_at = base + qb * dim;
                    let q_scaled: Vec<f32> = q[q_at..q_at + nq * dim]
                        .iter()
                        .map(|&val| val * g.scale)
                        .collect();
                    let qsm = Mat::row_major(&q_scaled, nq, dim);
                    let gm = rows_of(grad_y, base, qb, nq, dim);
                    let km = Mat::row_major(&k[span.clone()], nk, dim);
                    let vm = Mat::row_major(&v[span], nk, dim);
                    let rows = plane * g.q_len + qb..plane * g.q_len + qb + nq;
                    let mut p = gemm(op, sx, &qsm, &km.t())?;
                    probs_from_lse(
                        op,
                        &mut p,
                        &g,
                        extras,
                        (batch, head),
                        len,
                        qb,
                        lo,
                        &lse[rows],
                    )?;
                    let dp = gemm(op, sx, &gm, &vm.t())?;
                    for (i, (p_row, dp_row)) in
                        p.chunks_exact(nk).zip(dp.chunks_exact(nk)).enumerate()
                    {
                        let keys = g.keys_for(len, qb + i, extras.cu_seqlens);
                        if keys.is_empty() {
                            continue;
                        }
                        let row_span = keys.start - lo..keys.end - lo;
                        let delta = dot8(&p_row[row_span.clone()], &dp_row[row_span.clone()]);
                        if !delta.is_finite() {
                            return Err(nonfinite(op));
                        }
                        let target = if bias.queries == 1 { 0 } else { qb + i };
                        let dst =
                            &mut part[target * g.kv_len + keys.start..target * g.kv_len + keys.end];
                        for ((slot, &pv), &dpv) in dst
                            .iter_mut()
                            .zip(&p_row[row_span.clone()])
                            .zip(&dp_row[row_span])
                        {
                            *slot += pv * (dpv - delta);
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Masked online-free softmax over each row of `[nq, nk]` raw scores `q·k`,
/// with optional broadcast additive bias and dead/empty row handling.
#[allow(clippy::too_many_arguments)]
fn softmax_rows(
    op: &'static str,
    s: &mut [f32],
    g: &Geom,
    extras: Extras<'_>,
    (batch, head): (usize, usize),
    len: usize,
    qb: usize,
    nq: usize,
    lo: usize,
) -> Result<(Vec<f32>, Vec<f32>), OjasError> {
    let c = std::f32::consts::LOG2_E;
    let width = s.len() / nq.max(1);
    let mut inv = Vec::with_capacity(nq);
    let mut lse = Vec::with_capacity(nq);
    for (i, row) in s.chunks_exact_mut(width).take(nq).enumerate() {
        let keys = g.keys_for(len, qb + i, extras.cu_seqlens);
        if keys.is_empty() {
            row.fill(0.0);
            inv.push(0.0);
            lse.push(0.0);
            continue;
        }
        let span = keys.start - lo..keys.end - lo;
        let brow = g.bias_row(extras.bias, batch, head, qb + i);
        let mrow = g.mask_row(extras.mask, batch, head, qb + i);
        let max = if mrow.is_some() || (brow.is_some() && g.allow_neg_inf_bias) {
            let mut any = false;
            let mut max = f32::NEG_INFINITY;
            for (idx, slot) in row[span.clone()].iter_mut().enumerate() {
                let j = keys.start + idx;
                if mrow.is_some_and(|m| m[j] == 0) {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                let v = if let Some(brow) = brow {
                    let bv = brow[j];
                    if g.allow_neg_inf_bias && bv == f32::NEG_INFINITY {
                        *slot = f32::NEG_INFINITY;
                        continue;
                    }
                    *slot + bv
                } else {
                    *slot
                };
                if !v.is_finite() {
                    return Err(nonfinite(op));
                }
                *slot = v;
                if !any || v > max {
                    max = v;
                    any = true;
                }
            }
            if !any {
                row.fill(0.0);
                inv.push(0.0);
                lse.push(0.0);
                continue;
            }
            max
        } else if let Some(brow) = brow {
            for (slot, &bv) in row[span.clone()].iter_mut().zip(&brow[keys]) {
                *slot += bv;
            }
            max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?
        } else {
            max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?
        };
        let off = -(max * c);
        let total = exp2_affine(&mut row[span.clone()], c, off);
        inv.push(1.0 / total);
        let row_lse = f64::from(max) + f64::from(total).ln();
        lse.push(row_lse as f32);
        row[..span.start].fill(0.0);
        row[span.end..].fill(0.0);
    }
    Ok((inv, lse))
}

/// Rebuilds `P = e^(s + bias - lse)` from pre-scaled scores `s = (scale·q)·k`
/// and forward `lse`, zero outside each row's live key span. Empty/dead rows
/// (and rows where every visible key is `-inf`-masked) produce all-zero
/// probabilities without checking `lse`.
#[allow(clippy::too_many_arguments)]
fn probs_from_lse(
    op: &'static str,
    s: &mut [f32],
    g: &Geom,
    extras: Extras<'_>,
    (batch, head): (usize, usize),
    len: usize,
    qb: usize,
    lo: usize,
    lse: &[f32],
) -> Result<(), OjasError> {
    let c = std::f32::consts::LOG2_E;
    let width = s.len() / lse.len().max(1);
    for (i, (row, &l)) in s.chunks_exact_mut(width).zip(lse).enumerate() {
        let keys = g.keys_for(len, qb + i, extras.cu_seqlens);
        if keys.is_empty() {
            row.fill(0.0);
            continue;
        }
        if !l.is_finite() {
            return Err(nonfinite(op));
        }
        let span = keys.start - lo..keys.end - lo;
        let brow = g.bias_row(extras.bias, batch, head, qb + i);
        let mrow = g.mask_row(extras.mask, batch, head, qb + i);
        let max = if mrow.is_some() || (brow.is_some() && g.allow_neg_inf_bias) {
            let mut any = false;
            let mut max = f32::NEG_INFINITY;
            for (idx, slot) in row[span.clone()].iter_mut().enumerate() {
                let j = keys.start + idx;
                if mrow.is_some_and(|m| m[j] == 0) {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                let v = if let Some(brow) = brow {
                    let bv = brow[j];
                    if g.allow_neg_inf_bias && bv == f32::NEG_INFINITY {
                        *slot = f32::NEG_INFINITY;
                        continue;
                    }
                    *slot + bv
                } else {
                    *slot
                };
                if !v.is_finite() {
                    return Err(nonfinite(op));
                }
                *slot = v;
                if !any || v > max {
                    max = v;
                    any = true;
                }
            }
            if !any {
                row.fill(0.0);
                continue;
            }
            max
        } else if let Some(brow) = brow {
            for (slot, &bv) in row[span.clone()].iter_mut().zip(&brow[keys]) {
                *slot += bv;
            }
            max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?
        } else {
            max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?
        };
        let off = -(max * c);
        exp2_affine(&mut row[span.clone()], c, off);
        let corr = (f64::from(max) - f64::from(l)).exp() as f32;
        for p in &mut row[span.clone()] {
            *p *= corr;
        }
        row[..span.start].fill(0.0);
        row[span.end..].fill(0.0);
    }
    Ok(())
}

/// Converts `dp` in place into `dS = scale·P∘(dP - delta)`, zero outside each
/// row's live key span, with `delta = sum_j P_j·dP_j`.
#[allow(clippy::too_many_arguments)]
fn score_grads(
    op: &'static str,
    p: &[f32],
    dp: &mut [f32],
    nq: usize,
    g: &Geom,
    len: usize,
    qb: usize,
    lo: usize,
    cu_seqlens: Option<&[u32]>,
) -> Result<(), OjasError> {
    let width = (p.len() / nq.max(1)).max(1);
    for (i, (p_row, d_row)) in p
        .chunks_exact(width)
        .zip(dp.chunks_exact_mut(width))
        .enumerate()
    {
        let keys = g.keys_for(len, qb + i, cu_seqlens);
        if keys.is_empty() {
            d_row.fill(0.0);
            continue;
        }
        let span = keys.start - lo..keys.end - lo;
        let delta = dot8(&p_row[span.clone()], &d_row[span.clone()]);
        if !delta.is_finite() {
            return Err(nonfinite(op));
        }
        for (slot, &prob) in d_row[span.clone()].iter_mut().zip(&p_row[span.clone()]) {
            *slot = g.scale * (prob * (*slot - delta));
        }
        d_row[..span.start].fill(0.0);
        d_row[span.end..].fill(0.0);
    }
    Ok(())
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (slot, &value) in dst.iter_mut().zip(src) {
        *slot += value;
    }
}

/// Multiply row `i` of a `[rows, dim]` matrix by `inv[i]`.
fn scale_rows(m: &mut [f32], inv: &[f32], dim: usize) {
    for (row, &inv) in m.chunks_exact_mut(dim).zip(inv) {
        for value in row.iter_mut() {
            *value *= inv;
        }
    }
}

/// Lane count of the fixed-order reductions below; the lanes are combined
/// in index order, then the tail is added.
const LANES: usize = 8;
/// `f32` bits without the sign; at or above this the value is not finite.
const MAGNITUDE: u32 = 0x7fff_ffff;
const NON_FINITE: u32 = 0x7f80_0000;

/// The largest value, or `None` if any value is NaN or infinite.
fn max_finite(x: &[f32]) -> Option<f32> {
    let (chunks, rest) = x.as_chunks::<LANES>();
    let mut top = [f32::NEG_INFINITY; LANES];
    let mut mag = [0u32; LANES];
    for chunk in chunks {
        for lane in 0..LANES {
            top[lane] = top[lane].max(chunk[lane]);
            mag[lane] = mag[lane].max(chunk[lane].to_bits() & MAGNITUDE);
        }
    }
    let mut max = f32::NEG_INFINITY;
    let mut bits = 0u32;
    for (&t, &m) in top.iter().zip(&mag) {
        max = max.max(t);
        bits = bits.max(m);
    }
    for &v in rest {
        max = max.max(v);
        bits = bits.max(v.to_bits() & MAGNITUDE);
    }
    (bits < NON_FINITE).then_some(max)
}

fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in ca.iter().zip(cb) {
        for lane in 0..LANES {
            acc[lane] = fma(x[lane], y[lane], acc[lane]);
        }
    }
    let mut total = acc.iter().fold(0.0f32, |s, &v| s + v);
    for (&x, &y) in ra.iter().zip(rb) {
        total = fma(x, y, total);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_cuts_cover_every_block_once_in_order() {
        for causal in [true, false] {
            for blocks in 1..200 {
                let cuts = chunk_cuts(blocks, causal);
                assert_eq!(cuts[0], 0);
                assert_eq!(*cuts.last().unwrap(), blocks);
                assert!(
                    cuts.windows(2).all(|w| w[0] < w[1]),
                    "causal={causal} blocks={blocks}: {cuts:?}"
                );
                assert!(cuts.len() - 1 <= CHUNKS.min(blocks));
            }
        }
        assert_eq!(chunk_cuts(8, true), vec![0, 4, 6, 7, 8]);
        assert_eq!(chunk_cuts(8, false), vec![0, 2, 4, 6, 8]);
    }

    #[test]
    fn adaptive_bq_covers_short_and_long_sequences() {
        assert_eq!(adaptive_bq(1), 1);
        assert_eq!(adaptive_bq(16), 16);
        assert_eq!(adaptive_bq(32), 32);
        assert_eq!(adaptive_bq(64), 32);
        assert_eq!(adaptive_bq(128), 32);
        assert_eq!(adaptive_bq(256), 64);
        assert_eq!(adaptive_bq(512), 64);
        assert_eq!(adaptive_bq(513), 256);
        assert_eq!(adaptive_bq(2048), 256);
    }

    #[test]
    fn lane_reductions_match_their_definitions() {
        for len in [0usize, 1, 7, 8, 9, 37, 64] {
            let x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 101) as f32 - 50.0).collect();
            let y: Vec<f32> = (0..len).map(|i| ((i * 31) % 17) as f32 * 0.25).collect();
            let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            assert_eq!(max_finite(&x), Some(max), "len {len}");
            // Small integers times quarters: every partial sum is exact.
            let dot: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            assert_eq!(dot8(&x, &y), dot, "len {len}");
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for at in 0..len {
                    let mut z = x.clone();
                    z[at] = bad;
                    assert_eq!(max_finite(&z), None, "len {len} at {at} {bad}");
                }
            }
        }
    }
}
