//! Causal scaled dot-product attention.
//!
//! Layout is `[batch, heads, time, head_dim]`, the same layout
//! `F.scaled_dot_product_attention` uses after nanolab transposes. Scale is
//! `1/sqrt(head_dim)`. Query `t` attends to keys `0..=t` only. This function
//! does not apply the Metal head-dimension cap.
//!
//! Under `Numerics::Exact`, and under `Numerics::Fast` up to 64 positions,
//! the per-row kernels below run: the forward pass splits query heads and
//! query-row blocks, and the backward pass splits query heads and query-row
//! chunks when the work reaches the pool threshold, reducing `grad_k` /
//! `grad_v` partials in fixed ascending `(query_head_in_group, chunk)` order.
//! Query head `h` reads KV head `h / (H / Hkv)`. Under `Numerics::Fast` with
//! more than 64 positions the blocked GEMM kernel in [`flash`] runs instead;
//! it splits query heads and query blocks in both passes and its bits do not
//! depend on the thread count (see that module).
//!
//! Both passes write into the output tensors the caller charged: each task
//! fills its own slice on [`scoped`] threads (on the calling thread when the
//! pass has under two tasks' worth of work), so nothing is joined or copied.

use std::ops::Range;

use ojas_core::backend_contract::sdpa_scale;
use ojas_core::shapes::SdpaDims;
use ojas_core::{exp_exact, log_sum_exp_exact, Budget, Numerics, OjasError};

use crate::exp::exp_sub_store;
use crate::pool::{guarded, scoped, Exec};
use crate::validate::{nonfinite, product, room_for, shape};

mod flash;
pub(crate) mod general;

/// Work units ([`Dims::work`]) per pool task. A pass with fewer than two
/// tasks' worth stays on the calling thread.
pub(crate) const TASK_WORK: usize = 1 << 20;
/// Target task count for per-row backward chunking when work reaches the pool
/// threshold. Fixed by shape alone (never by `exec.pool.threads()`), so
/// `Numerics::Exact` is bit-identical across every thread count.
const BWD_TARGET_TASKS: usize = 16;
/// Maximum query-row chunks per query head in the per-row backward.
const BWD_MAX_CHUNKS: usize = 8;
/// Minimum query rows per backward chunk.
const BWD_MIN_CHUNK_ROWS: usize = 16;

/// `[output, lse]`: `[B, H, T, D]` and `[B, H, T]` zeroed values the caller
/// charged.
type SdpaOut<'a> = [&'a mut [f32]; 2];

/// `dims` is [`Dims::new`] of the validator's result. Writes the output
/// into `out` and each query row's log-sum-exp into `lse` (zeroed values
/// the caller charged), each task its own rows, so there are no per-task
/// results to join.
pub(crate) fn causal_sdpa_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v]: [&[f32]; 3],
    dims: Dims,
    [out, lse]: SdpaOut<'_>,
) -> Result<(), OjasError> {
    let q_len = dims.checked_len(op)?;
    let kv_len = dims.checked_kv_len(op)?;
    let rows_len = dims.checked_rows(op)?;
    if q.len() != q_len
        || out.len() != q_len
        || lse.len() != rows_len
        || k.len() != kv_len
        || v.len() != kv_len
    {
        return Err(shape(
            op,
            format!(
                "sdpa data lengths q {} k {} v {} out {} lse {} != query {q_len} kv {kv_len} rows {rows_len}",
                q.len(),
                k.len(),
                v.len(),
                out.len(),
                lse.len()
            ),
        ));
    }
    if dims.time == 0 || dims.dim == 0 || q_len == 0 {
        return Ok(());
    }
    if exec.numerics == Numerics::Fast {
        let extras = general::Extras {
            bias: None,
            mask: None,
            key_lens: None,
            cu_seqlens: None,
        };
        return flash::forward(
            op,
            budget,
            exec,
            [q, k, v],
            extras,
            general::Geom::from_sdpa(dims),
            [out, lse],
        );
    }
    let heads = dims.batch * dims.heads;
    let work = dims.work();
    // A head's rows are independent in the forward pass, so a few heads can
    // still fill the pool. Cuts follow the causal cost, which grows with `t`.
    let tasks = (work / TASK_WORK).min(exec.pool.threads().saturating_mul(2));
    let blocks = if exec.pool.threads() > 1 && tasks >= 2 {
        tasks.div_ceil(heads).clamp(1, dims.time)
    } else {
        1
    };
    let cuts = causal_cuts(dims.time, blocks);
    let launched = heads.saturating_mul(blocks).max(1);
    let inflight = if exec.pool.threads() <= 1 {
        1
    } else {
        launched.min(exec.pool.threads()).max(1)
    };
    let _hold = room_for(op, budget, forward_scratch(op, &dims, inflight)?)?;
    let cancel = exec.pool.cancel_hook();
    let d = dims;
    // Task `head * blocks + block` writes rows `cuts[block]..cuts[block + 1]`
    // of `head`: in task order the parts tile `out` and `lse` from the start.
    let row_lens: Vec<usize> = (0..launched)
        .map(|task| cuts[task % blocks + 1] - cuts[task % blocks])
        .collect();
    let part_lens: Vec<usize> = row_lens.iter().map(|rows| rows * d.dim).collect();
    let parts: Vec<SdpaOut<'_>> = scoped::cut(out, &part_lens)?
        .into_iter()
        .zip(scoped::cut(lse, &row_lens)?)
        .map(|(o, l)| [o, l])
        .collect();
    fill_parts(exec, work, parts, |task, part| {
        cancel()?;
        let (head, block) = (task / blocks, task % blocks);
        let span = head * d.stride_h()..(head + 1) * d.stride_h();
        let kv = d.kv_plane(head) * d.stride_h();
        let kv_span = kv..kv + d.stride_h();
        let rows = cuts[block]..cuts[block + 1];
        let (qh, kh, vh) = (&q[span], &k[kv_span.clone()], &v[kv_span]);
        forward_rows(op, [qh, kh, vh], rows, &d, cancel.as_ref(), part)
    })?;
    Ok(())
}

/// `task(i, parts[i])` for every part: on [`scoped`] threads when the pass
/// has at least two tasks' worth of `work`, as the pool's `map` decides, and
/// on the calling thread otherwise, so a small pass spawns nothing.
pub(crate) fn fill_parts<P, R, F>(
    exec: Exec<'_>,
    work: usize,
    parts: Vec<P>,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    P: Send,
    R: Send,
    F: Fn(usize, P) -> Result<R, OjasError> + Sync,
{
    if work >= 2 * TASK_WORK {
        scoped::fill_parts(exec, parts, task)
    } else {
        guarded(|| {
            parts
                .into_iter()
                .enumerate()
                .map(|(i, part)| task(i, part))
                .collect()
        })
    }
}

/// Row boundaries for one query head in the per-row backward. Depends only on
/// shape and `work`, never on `exec.pool.threads()`, so reduction order is
/// bit-identical across thread counts.
pub(crate) fn bwd_chunk_cuts(q_len: usize, heads: usize, work: usize, causal: bool) -> Vec<usize> {
    if work < 2 * TASK_WORK || q_len < 2 * BWD_MIN_CHUNK_ROWS || heads == 0 {
        return vec![0, q_len];
    }
    let max_by_rows = (q_len / BWD_MIN_CHUNK_ROWS).clamp(1, BWD_MAX_CHUNKS);
    let chunks = BWD_TARGET_TASKS.div_ceil(heads).clamp(1, max_by_rows);
    if chunks <= 1 {
        return vec![0, q_len];
    }
    let raw = if causal {
        causal_cuts(q_len, chunks)
    } else {
        let mut cuts = Vec::with_capacity(chunks + 1);
        cuts.push(0);
        for c in 1..chunks {
            cuts.push(q_len * c / chunks);
        }
        cuts.push(q_len);
        cuts
    };
    let mut cuts = Vec::with_capacity(raw.len());
    cuts.push(0);
    for &c in &raw[1..] {
        if c > *cuts.last().unwrap_or(&0) {
            cuts.push(c);
        }
    }
    if *cuts.last().unwrap_or(&0) != q_len {
        cuts.push(q_len);
    }
    cuts
}

pub(crate) fn add_into_exact(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// `blocks + 1` row boundaries with about equal causal work `sum (t + 1)`
/// between them. The cut does not change any row's arithmetic.
fn causal_cuts(time: usize, blocks: usize) -> Vec<usize> {
    let mut cuts = Vec::with_capacity(blocks + 1);
    cuts.push(0);
    for b in 1..blocks {
        let frac = b as f64 / blocks as f64;
        let cut = ((time as f64) * frac.sqrt()).round() as usize;
        let prev = cuts.last().copied().unwrap_or(0);
        cuts.push(cut.clamp(prev, time));
    }
    cuts.push(time);
    cuts
}

/// Causal forward for rows `rows` of one `[time, dim]` head, written into
/// `out` (`rows.len() * dim` values) and their log-sum-exp into `lse`
/// (`rows.len()` values).
///
/// Query `t` scores keys [`Dims::keys`] only. Each score sums the head
/// dimension from 0, then the value mix adds those keys in increasing
/// order, one output lane at a time. Eight key columns share that reduction
/// when the span is long enough; the tail uses the same product.
fn forward_rows(
    op: &'static str,
    [q, k, v]: [&[f32]; 3],
    rows: Range<usize>,
    d: &Dims,
    cancel: &dyn Fn() -> Result<(), OjasError>,
    [out, lse]: SdpaOut<'_>,
) -> Result<(), OjasError> {
    let (time, dim) = (d.time, d.dim);
    let width = time.checked_mul(dim).ok_or_else(|| OjasError::OutOfRange {
        op,
        detail: "sdpa head length overflows".to_string(),
    })?;
    if q.len() != width || k.len() != width || v.len() != width || rows.end > time {
        return Err(shape(op, "sdpa head length does not match time*dim"));
    }
    if out.len() != rows.len() * dim || lse.len() != rows.len() {
        return Err(shape(op, "sdpa output part does not match its rows"));
    }
    if rows.is_empty() {
        return Ok(());
    }
    // Scratch is length `time` or `time * dim`, never a `T x T` score matrix.
    let mut scores = vec![0.0f32; time];
    let mut probs = vec![0.0f32; time];
    let mut packed = vec![0.0f32; width];
    pack_keys(k, &mut packed, time, dim);
    for t in rows.clone() {
        cancel()?;
        let keys = d.keys(t);
        score_range(
            op,
            &packed,
            row(q, t, dim),
            &mut scores,
            keys.clone(),
            time,
            d.scale,
        )?;
        let local = t - rows.start;
        lse[local] = softmax_range(op, &scores, &mut probs, keys.clone())?;
        mix_values(
            &mut out[local * dim..(local + 1) * dim],
            v,
            &probs,
            keys,
            dim,
            dim,
        );
    }
    Ok(())
}

/// `[time, dim]` keys become `[dim, time]` so one dimension step has the
/// keys for that lane in a contiguous span.
fn pack_keys(k: &[f32], packed: &mut [f32], time: usize, dim: usize) {
    for d in 0..dim {
        let dest = &mut packed[d * time..(d + 1) * time];
        for j in 0..time {
            dest[j] = k[j * dim + d];
        }
    }
}

/// `scores[j] = scale * q_row · k_j` for `j` in `keys`, from packed
/// `[dim, time]` keys. A non-finite score is refused.
pub(crate) fn score_range(
    op: &'static str,
    packed: &[f32],
    q_row: &[f32],
    scores: &mut [f32],
    keys: Range<usize>,
    time: usize,
    scale: f32,
) -> Result<(), OjasError> {
    let Range {
        start: mut j,
        end: keys,
    } = keys;
    while j + 8 <= keys {
        let mut acc = [0.0f32; 8];
        for (lane, &qv) in packed.chunks_exact(time).zip(q_row) {
            let tile = &lane[j..j + 8];
            acc[0] += qv * tile[0];
            acc[1] += qv * tile[1];
            acc[2] += qv * tile[2];
            acc[3] += qv * tile[3];
            acc[4] += qv * tile[4];
            acc[5] += qv * tile[5];
            acc[6] += qv * tile[6];
            acc[7] += qv * tile[7];
        }
        for lane in 0..8 {
            let score = if acc[lane].is_finite() {
                acc[lane] * scale
            } else {
                let mut dot64 = 0.0f64;
                for (k_lane, &qv) in packed.chunks_exact(time).zip(q_row) {
                    dot64 += f64::from(qv) * f64::from(k_lane[j + lane]);
                }
                (dot64 * f64::from(scale)) as f32
            };
            if !score.is_finite() {
                return Err(nonfinite(op));
            }
            scores[j + lane] = score;
        }
        j += 8;
    }
    while j < keys {
        let mut dot = 0.0f32;
        for (lane, &qv) in packed.chunks_exact(time).zip(q_row) {
            dot += qv * lane[j];
        }
        let score = if dot.is_finite() {
            dot * scale
        } else {
            let mut dot64 = 0.0f64;
            for (lane, &qv) in packed.chunks_exact(time).zip(q_row) {
                dot64 += f64::from(qv) * f64::from(lane[j]);
            }
            (dot64 * f64::from(scale)) as f32
        };
        if !score.is_finite() {
            return Err(nonfinite(op));
        }
        scores[j] = score;
        j += 1;
    }
    Ok(())
}

/// [`score_range`] over keys stored by row: key `j`'s `q_row.len()` values
/// start at `k[j * stride]`. Each score sums the head dimension from 0, as
/// [`score_range`] does, so the two give the same bits; eight keys run at
/// once, each on its own accumulator.
pub(crate) fn score_rows(
    op: &'static str,
    k: &[f32],
    stride: usize,
    q_row: &[f32],
    scores: &mut [f32],
    keys: Range<usize>,
    scale: f32,
) -> Result<(), OjasError> {
    let dim = q_row.len();
    let Range {
        start: mut j,
        end: keys,
    } = keys;
    let mut emit = |j: usize, score: f32| {
        if !score.is_finite() {
            return Err(nonfinite(op));
        }
        scores[j] = score;
        Ok(())
    };
    while j + 8 <= keys {
        let rows: [&[f32]; 8] = std::array::from_fn(|lane| strided_row(k, j + lane, dim, stride));
        let mut acc = [0.0f32; 8];
        for (d, &qv) in q_row.iter().enumerate() {
            for lane in 0..8 {
                acc[lane] += qv * rows[lane][d];
            }
        }
        for (lane, dot) in acc.into_iter().enumerate() {
            let score = if dot.is_finite() {
                dot * scale
            } else {
                (dot_up_f64(q_row, rows[lane]) * f64::from(scale)) as f32
            };
            emit(j + lane, score)?;
        }
        j += 8;
    }
    while j < keys {
        emit(j, scaled_dot(q_row, strided_row(k, j, dim, stride), scale))?;
        j += 1;
    }
    Ok(())
}

/// The CPU softmax row kernel: `dst[i] = e^(row[i] - max) / sum`, the
/// weights summed in increasing `i` (`Fast`: in the fixed lane order of
/// [`exp_sub_store`]) and divided once each. Returns `(max, sum)`, `max`
/// being `NEG_INFINITY` for an empty row.
///
/// `Exact` is the attention softmax, the oracle the Metal parity tests
/// compare against: [`exp_exact`] on `f32` operands. `Fast` is the vector
/// exponential, used only by the encoder `softmax_forward`, which refuses a
/// non-finite operand before a row reaches this function. The kernel does
/// not check; [`softmax_range`] checks the sum it returns. The blocked
/// `exp2` softmax of `flash.rs` is a different algorithm for `Fast`
/// attention, not a copy of this one.
pub(crate) fn softmax_row(numerics: Numerics, row: &[f32], dst: &mut [f32]) -> (f32, f32) {
    // The `f32::max` fold vectorizes; an `if v > max` loop does not (a
    // branchy scalar pass, 1.1-1.6x on `softmax_forward`). Both skip a NaN
    // and give the same maximum; see `row_max_matches_the_comparison_loop`.
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let sum = match numerics {
        Numerics::Exact => {
            let mut sum = 0.0f32;
            for (out, &v) in dst.iter_mut().zip(row) {
                let e = exp_exact(v - max);
                *out = e;
                sum += e;
            }
            sum
        }
        Numerics::Fast => exp_sub_store(row, max, dst),
    };
    for out in dst.iter_mut() {
        *out /= sum;
    }
    (max, sum)
}

/// `probs[j] = softmax(scores)[j]` over `j` in `keys`, summed in increasing
/// `j`. Returns the row's log-sum-exp, `max + ln(sum of e^(s - max))`
/// ([`log_sum_exp_exact`]). A non-finite score, or an empty range, is
/// [`OjasError::NonFinite`]: a NaN or infinite weight makes the sum
/// non-finite, and a finite row always has a weight of 1 at its maximum.
pub(crate) fn softmax_range(
    op: &'static str,
    scores: &[f32],
    probs: &mut [f32],
    keys: Range<usize>,
) -> Result<f32, OjasError> {
    let (max, sum) = softmax_row(Numerics::Exact, &scores[keys.clone()], &mut probs[keys]);
    if !(sum.is_finite() && sum > 0.0) {
        return Err(nonfinite(op));
    }
    Ok(log_sum_exp_exact(max, sum))
}

/// `out[d] += probs[j] * v[j, d]` for `j` in `keys` ascending and `d` from 0.
/// Row `j` of `v` starts at `j * stride` and holds `dim` values.
pub(crate) fn mix_values(
    out_row: &mut [f32],
    v: &[f32],
    probs: &[f32],
    keys: Range<usize>,
    dim: usize,
    stride: usize,
) {
    let Range {
        start: mut j,
        end: keys,
    } = keys;
    while j + 4 <= keys {
        let p0 = probs[j];
        let p1 = probs[j + 1];
        let p2 = probs[j + 2];
        let p3 = probs[j + 3];
        let v0 = strided_row(v, j, dim, stride);
        let v1 = strided_row(v, j + 1, dim, stride);
        let v2 = strided_row(v, j + 2, dim, stride);
        let v3 = strided_row(v, j + 3, dim, stride);
        for d in 0..dim {
            let mut acc = out_row[d];
            acc += p0 * v0[d];
            acc += p1 * v1[d];
            acc += p2 * v2[d];
            acc += p3 * v3[d];
            out_row[d] = acc;
        }
        j += 4;
    }
    while j < keys {
        saxpy_up(out_row, strided_row(v, j, dim, stride), probs[j]);
        j += 1;
    }
}

/// `[grad_q, grad_k, grad_v]`, each `len` zeroed values the caller charged.
type SdpaGrads<'a> = [&'a mut [f32]; 3];

/// `dims` is [`Dims::new`] of the validator's result. `out` and `lse` are
/// the forward's output and log-sum-exp for the same operands. Writes the
/// three gradients into `grads`, each head's rows by the task that computes
/// them.
pub(crate) fn causal_sdpa_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    dims: Dims,
    grads: SdpaGrads<'_>,
) -> Result<(), OjasError> {
    let q_len = dims.checked_len(op)?;
    let kv_len = dims.checked_kv_len(op)?;
    let rows_len = dims.checked_rows(op)?;
    let [gq, gk, gv] = grads;
    if q.len() != q_len
        || out.len() != q_len
        || lse.len() != rows_len
        || grad_y.len() != q_len
        || gq.len() != q_len
        || k.len() != kv_len
        || v.len() != kv_len
        || gk.len() != kv_len
        || gv.len() != kv_len
    {
        return Err(shape(
            op,
            format!(
                "sdpa data lengths q {} k {} v {} out {} lse {} grad {} != query {q_len} kv {kv_len} rows {rows_len}",
                q.len(),
                k.len(),
                v.len(),
                out.len(),
                lse.len(),
                grad_y.len()
            ),
        ));
    }
    if dims.time == 0 || dims.dim == 0 || q_len == 0 {
        return Ok(());
    }
    if exec.numerics == Numerics::Fast {
        let extras = general::Extras {
            bias: None,
            mask: None,
            key_lens: None,
            cu_seqlens: None,
        };
        return flash::backward(
            op,
            budget,
            exec,
            [q, k, v, lse, grad_y],
            extras,
            general::Geom::from_sdpa(dims),
            [gq, gk, gv],
        );
    }
    let d = dims;
    let work = d.work();
    let heads = d.batch * d.heads;
    let rep = d.rep();
    let stride = d.stride_h();
    let cuts = bwd_chunk_cuts(d.time, heads, work, true);
    let chunks = cuts.len() - 1;
    let split = work >= 2 * TASK_WORK && (rep > 1 || chunks > 1);
    let cancel = exec.pool.cancel_hook();
    if !split {
        // Serial pass or already enough single-head groups: one task per KV
        // group writes straight into `gk` and `gv` with no partial buffers.
        let groups = d.batch * d.kv_heads;
        let inflight = if work < 2 * TASK_WORK || exec.pool.threads() <= 1 {
            1
        } else {
            groups.min(exec.pool.threads()).max(1)
        };
        let _hold = room_for(op, budget, backward_scratch(op, &d, inflight)?)?;
        let q_lens = vec![stride * rep; groups];
        let kv_lens = vec![stride; groups];
        let parts: Vec<SdpaGrads<'_>> = scoped::cut(gq, &q_lens)?
            .into_iter()
            .zip(scoped::cut(gk, &kv_lens)?)
            .zip(scoped::cut(gv, &kv_lens)?)
            .map(|((q, k), v)| [q, k, v])
            .collect();
        fill_parts(exec, work, parts, |group, part| {
            cancel()?;
            let [mut gq_rest, gk, gv] = part;
            let kv_span = group * stride..(group + 1) * stride;
            let q0 = group * rep;
            for r in 0..rep {
                let (gq_r, rest) = gq_rest.split_at_mut(stride);
                gq_rest = rest;
                let head = q0 + r;
                let span = head * stride..(head + 1) * stride;
                let heads_in = [
                    &q[span.clone()],
                    &k[kv_span.clone()],
                    &v[kv_span.clone()],
                    &out[span.clone()],
                    &lse[head * d.time..(head + 1) * d.time],
                    &grad_y[span],
                ];
                backward_rows(
                    op,
                    heads_in,
                    0..d.time,
                    0,
                    &d,
                    cancel.as_ref(),
                    [gq_r, &mut gk[..], &mut gv[..]],
                )?;
            }
            Ok(())
        })?;
        return Ok(());
    }
    // Split across query heads and fixed query-row chunks. Each task writes
    // its disjoint `grad_q` slice directly and accumulates its own `dK`/`dV`
    // partials over the keys its chunk sees; after the pool returns, partials
    // are reduced in fixed ascending `(query_head_in_group, chunk)` order.
    let tasks = heads * chunks;
    let key_spans: Vec<(usize, usize)> = (0..chunks)
        .map(|c| (d.first_key(cuts[c]), cuts[c + 1]))
        .collect();
    let partial_rows = key_spans
        .iter()
        .try_fold(0usize, |acc, &(lo, end)| acc.checked_add(end - lo))
        .ok_or_else(|| scratch_overflow(op))?;
    let partial_elems = heads
        .checked_mul(partial_rows)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_mul(d.dim))
        .ok_or_else(|| scratch_overflow(op))?;
    let inflight = if exec.pool.threads() <= 1 {
        1
    } else {
        tasks.min(exec.pool.threads()).max(1)
    };
    let row_scratch = backward_scratch(op, &d, inflight)?;
    let total_scratch = partial_elems
        .checked_add(row_scratch)
        .ok_or_else(|| scratch_overflow(op))?;
    let _hold = room_for(op, budget, total_scratch)?;
    let dq_lens: Vec<usize> = (0..tasks)
        .map(|task| {
            let c = task % chunks;
            (cuts[c + 1] - cuts[c]) * d.dim
        })
        .collect();
    let partials = fill_parts(exec, work, scoped::cut(gq, &dq_lens)?, |task, gq_part| {
        cancel()?;
        let (head, c) = (task / chunks, task % chunks);
        let rows = cuts[c]..cuts[c + 1];
        let (klo, kend) = key_spans[c];
        let span = head * stride..(head + 1) * stride;
        let kv = d.kv_plane(head) * stride;
        let kv_span = kv..kv + stride;
        let heads_in = [
            &q[span.clone()],
            &k[kv_span.clone()],
            &v[kv_span],
            &out[span.clone()],
            &lse[head * d.time..(head + 1) * d.time],
            &grad_y[span],
        ];
        let mut dk = vec![0.0f32; (kend - klo) * d.dim];
        let mut dv = vec![0.0f32; (kend - klo) * d.dim];
        backward_rows(
            op,
            heads_in,
            rows,
            klo,
            &d,
            cancel.as_ref(),
            [gq_part, &mut dk, &mut dv],
        )?;
        Ok::<(Vec<f32>, Vec<f32>), OjasError>((dk, dv))
    })?;
    for (task, (dk, dv)) in partials.into_iter().enumerate() {
        let (head, c) = (task / chunks, task % chunks);
        let (klo, _) = key_spans[c];
        let base = d.kv_plane(head) * stride + klo * d.dim;
        add_into_exact(&mut gk[base..base + dk.len()], &dk);
        add_into_exact(&mut gv[base..base + dv.len()], &dv);
    }
    Ok(())
}

/// Causal backward for query rows `rows` of one `[time, dim]` head, writing
/// `grad_q` (`rows.len() * dim`) and accumulating `grad_k`/`grad_v` for keys
/// starting at `klo`, from the forward's output rows and log-sum-exp.
fn backward_rows(
    op: &'static str,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    rows: Range<usize>,
    klo: usize,
    d: &Dims,
    cancel: &dyn Fn() -> Result<(), OjasError>,
    [grad_q, grad_k, grad_v]: SdpaGrads<'_>,
) -> Result<(), OjasError> {
    let (time, dim, scale) = (d.time, d.dim, d.scale);
    let width = time.checked_mul(dim).ok_or_else(|| OjasError::OutOfRange {
        op,
        detail: "sdpa head length overflows".to_string(),
    })?;
    let lens = [q.len(), k.len(), v.len(), out.len(), grad_y.len()];
    if lens != [width; 5] || lse.len() != time || rows.end > time {
        return Err(shape(op, "sdpa head length does not match time*dim"));
    }
    if grad_q.len() != rows.len() * dim || grad_k.len() != grad_v.len() {
        return Err(shape(op, "sdpa gradient part does not match time*dim"));
    }
    if rows.is_empty() || dim == 0 {
        return Ok(());
    }
    let mut probs = vec![0.0f32; time];
    let mut dprobs = vec![0.0f32; time];
    for t in rows.clone() {
        cancel()?;
        let q_row = row(q, t, dim);
        let gy_row = row(grad_y, t, dim);
        let keys = d.keys(t);
        let row_lse = lse[t];
        let expected = dot_up(gy_row, row(out, t, dim));
        if !(row_lse.is_finite() && expected.is_finite()) {
            return Err(nonfinite(op));
        }
        for j in keys.clone() {
            let score = scaled_dot(q_row, row(k, j, dim), scale);
            if !score.is_finite() {
                return Err(nonfinite(op));
            }
            let p = exp_exact(score - row_lse);
            if !p.is_finite() {
                return Err(nonfinite(op));
            }
            probs[j] = p;
            dprobs[j] = dot_up(gy_row, row(v, j, dim));
        }
        let local_t = t - rows.start;
        for j in keys {
            let p = probs[j];
            let coef = scale * (p * (dprobs[j] - expected));
            let local_j = j - klo;
            saxpy_up(
                &mut grad_q[local_t * dim..(local_t + 1) * dim],
                row(k, j, dim),
                coef,
            );
            saxpy_up(&mut grad_k[local_j * dim..(local_j + 1) * dim], q_row, coef);
            saxpy_up(&mut grad_v[local_j * dim..(local_j + 1) * dim], gy_row, p);
        }
    }
    Ok(())
}

fn row(data: &[f32], t: usize, dim: usize) -> &[f32] {
    strided_row(data, t, dim, dim)
}

/// The `dim` values of row `t` of rows `stride` apart.
fn strided_row(data: &[f32], t: usize, dim: usize, stride: usize) -> &[f32] {
    let start = t * stride;
    &data[start..start + dim]
}

/// Sum `a[d] * b[d]` for `d` from 0 upward.
pub(crate) fn dot_up(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        acc += *x * *y;
    }
    acc
}

/// Sum `f64::from(a[d]) * f64::from(b[d])` for `d` from 0 upward so raw
/// attention dot products do not overflow `f32` before scaling.
fn dot_up_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        acc += f64::from(*x) * f64::from(*y);
    }
    acc
}

/// Compute `(a · b) * scale`, preserving bit-identical `f32` accumulation when
/// the raw dot product stays finite and falling back to `f64` accumulation only
/// when the raw `f32` dot product overflows (so finite scaled scores recover
/// without disturbing `Numerics::Exact` bits on normal inputs).
pub(crate) fn scaled_dot(a: &[f32], b: &[f32], scale: f32) -> f32 {
    let dot = dot_up(a, b);
    if dot.is_finite() {
        dot * scale
    } else {
        (dot_up_f64(a, b) * f64::from(scale)) as f32
    }
}

/// `dst[d] += scale * src[d]` for `d` from 0 upward.
pub(crate) fn saxpy_up(dst: &mut [f32], src: &[f32], scale: f32) {
    for (slot, value) in dst.iter_mut().zip(src) {
        *slot += scale * *value;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Dims {
    batch: usize,
    heads: usize,
    kv_heads: usize,
    time: usize,
    dim: usize,
    scale: f32,
    /// Keys a query sees, counting itself; `None` is every earlier key.
    /// Always below `time` when set ([`Dims::new`] drops a wider one).
    window: Option<usize>,
}

impl Dims {
    /// Query heads that share one KV head. `1` for multi-head, including
    /// the empty `0 == 0` case, so this never divides by zero.
    fn rep(&self) -> usize {
        if self.kv_heads == 0 || self.kv_heads == self.heads {
            1
        } else {
            self.heads / self.kv_heads
        }
    }

    /// KV plane read by query plane `q_plane`. Equal to `q_plane` when
    /// [`Self::rep`] is 1. `heads` is non-zero wherever this is called: a
    /// zero head count makes the tensor length zero and both passes return
    /// before indexing.
    fn kv_plane(&self, q_plane: usize) -> usize {
        let rep = self.rep();
        (q_plane / self.heads) * self.kv_heads + (q_plane % self.heads) / rep
    }

    /// Elements of one `[time, dim]` head. Only called after
    /// [`Dims::checked_len`] proved the whole product fits.
    fn stride_h(&self) -> usize {
        self.time * self.dim
    }

    fn checked_len(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.heads, self.time, self.dim])
    }

    fn checked_kv_len(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.kv_heads, self.time, self.dim])
    }

    /// `B*H*T`: one log-sum-exp per query row.
    fn checked_rows(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.heads, self.time])
    }

    /// The keys query `t` sees: `t - window < j <= t`, or `0..=t`.
    fn keys(&self, t: usize) -> Range<usize> {
        self.first_key(t)..t + 1
    }

    fn first_key(&self, t: usize) -> usize {
        self.window.map_or(0, |w| (t + 1).saturating_sub(w))
    }

    /// Keys per query row at most: `T`, or the window.
    fn span(&self) -> usize {
        self.window.map_or(self.time, |w| w.min(self.time))
    }

    /// `B*H*T*span*D`: the score and value-mix multiply-adds of one forward
    /// pass, about twice what a causal (or windowed) one does.
    fn work(&self) -> usize {
        self.batch
            .saturating_mul(self.heads)
            .saturating_mul(self.time)
            .saturating_mul(self.span())
            .saturating_mul(self.dim)
    }
}

/// Scores, probabilities, and packed keys, once per in-flight head.
fn forward_scratch(op: &'static str, dims: &Dims, inflight: usize) -> Result<usize, OjasError> {
    let per_task = dims
        .time
        .checked_mul(dims.dim)
        .and_then(|n| n.checked_add(dims.time))
        .and_then(|n| n.checked_add(dims.time))
        .ok_or_else(|| scratch_overflow(op))?;
    inflight
        .checked_mul(per_task)
        .ok_or_else(|| scratch_overflow(op))
}

/// The per-row backward keeps two length-`time` buffers per in-flight
/// head; each head writes its gradients straight into the outputs, which
/// the caller charges.
fn backward_scratch(op: &'static str, dims: &Dims, inflight: usize) -> Result<usize, OjasError> {
    let per_task = dims
        .time
        .checked_mul(2)
        .ok_or_else(|| scratch_overflow(op))?;
    inflight
        .checked_mul(per_task)
        .ok_or_else(|| scratch_overflow(op))
}

fn scratch_overflow(op: &'static str) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: "sdpa scratch length overflows".to_string(),
    }
}

impl Dims {
    /// The kernel's dimensions from [`ojas_core::shapes::causal_sdpa_forward_dims`]
    /// or its backward. A head dimension past `u32` is this backend's limit
    /// (shape-contract D15), checked here, after the validator and before
    /// anything is copied or charged. A `window` of 0 is refused; one of at
    /// least `T` is every earlier key and is dropped.
    pub(crate) fn new(
        op: &'static str,
        dims: SdpaDims,
        window: Option<usize>,
    ) -> Result<Self, OjasError> {
        if window == Some(0) {
            return Err(shape(op, "sdpa window must be at least 1"));
        }
        let window = window.filter(|&w| w < dims.seq);
        let dim = dims.head_dim;
        let dim_u32 = u32::try_from(dim).map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("head dim {dim} does not fit in u32"),
        })?;
        if dims.heads != dims.kv_heads {
            let bad = dims.kv_heads == 0
                || dims.heads == 0
                || dims.kv_heads > dims.heads
                || !dims.heads.is_multiple_of(dims.kv_heads);
            if bad {
                return Err(shape(
                    op,
                    format!(
                        "sdpa heads {} kv heads {} differ",
                        dims.heads, dims.kv_heads
                    ),
                ));
            }
        }
        Ok(Dims {
            batch: dims.batch,
            heads: dims.heads,
            kv_heads: dims.kv_heads,
            time: dims.seq,
            dim,
            scale: sdpa_scale(dim_u32)?,
            window,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row maximum `softmax_row` took before the `f32::max` fold: the
    /// first strictly greater value wins, NaN never does.
    fn max_by_comparison(row: &[f32]) -> f32 {
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        max
    }

    fn rows() -> Vec<Vec<f32>> {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let mut rows = vec![
            vec![],
            vec![nan],
            vec![nan, nan, nan],
            vec![-inf],
            vec![-inf, -inf],
            vec![inf],
            vec![1.0, inf, 2.0],
            vec![inf, -inf],
            vec![0.0],
            vec![-0.0],
            vec![0.0, -0.0],
            vec![-0.0, 0.0],
            vec![-0.0, -0.0, -3.0],
            vec![-1.0, -0.0, -2.0, 0.0, -5.0],
            vec![nan, -1.0, nan, -0.0, 0.0, nan],
            vec![-inf, nan, -2.5, nan],
            vec![f32::MIN, f32::MAX, f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
        ];
        // Longer than a vector chunk, with the maximum at every offset of a
        // 37-element row (the tail and the chunked body both).
        for at in 0..37 {
            let mut row: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin() - 2.0).collect();
            row[at] = 1.5;
            rows.push(row.clone());
            row[(at + 5) % 37] = nan;
            rows.push(row);
        }
        rows
    }

    /// The fold and the comparison loop take the same row maximum, up to the
    /// sign of a zero, and the sign of a zero maximum does not reach any
    /// output bit: `v - max` differs only for `v = -0` (`-0` against `+0`),
    /// `e^(+-0)` is `1` either way, and the log-sum-exp adds `ln(sum)` to the
    /// maximum with `sum >= 1`. Checked on the outputs of both numerics.
    #[test]
    fn row_max_matches_the_comparison_loop() {
        for row in rows() {
            let fold = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let cmp = max_by_comparison(&row);
            assert!(fold == cmp || (fold.is_nan() && cmp.is_nan()), "{row:?}");
            // The reference runs with the maximum as the loop found it and,
            // for a zero maximum, with the other zero too.
            let mut maxes = vec![cmp];
            if cmp == 0.0 {
                maxes.push(-cmp);
            }
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let mut got = vec![0.0f32; row.len()];
                let (max, sum) = softmax_row(numerics, &row, &mut got);
                assert_eq!(max, cmp, "{numerics:?} {row:?}");
                for &m in &maxes {
                    let mut want = vec![0.0f32; row.len()];
                    let want_sum = match numerics {
                        Numerics::Exact => {
                            let mut sum = 0.0f32;
                            for (out, &v) in want.iter_mut().zip(&row) {
                                let e = exp_exact(v - m);
                                *out = e;
                                sum += e;
                            }
                            sum
                        }
                        Numerics::Fast => exp_sub_store(&row, m, &mut want),
                    };
                    for out in want.iter_mut() {
                        *out /= want_sum;
                    }
                    assert_eq!(sum.to_bits(), want_sum.to_bits(), "{numerics:?} {row:?}");
                    let got_bits: Vec<u32> = got.iter().map(|p| p.to_bits()).collect();
                    let want_bits: Vec<u32> = want.iter().map(|p| p.to_bits()).collect();
                    assert_eq!(got_bits, want_bits, "{numerics:?} {row:?} max {m:?}");
                    if m.is_finite() && sum.is_finite() && sum > 0.0 {
                        let lse = log_sum_exp_exact(max, sum);
                        let want_lse = log_sum_exp_exact(m, want_sum);
                        assert_eq!(lse.to_bits(), want_lse.to_bits(), "{row:?} max {m:?}");
                    }
                }
            }
        }
    }
}
