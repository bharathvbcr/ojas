//! General scaled dot-product attention: bidirectional or causal, a query
//! length that differs from the key length, an additive score bias and
//! per-batch key lengths ([`ojas_core::AttentionOpts`]).
//!
//! Layout is `[batch, heads, time, head_dim]`; K and V have `kv_heads`
//! heads and `Tk` positions. Scale is `1/sqrt(head_dim)` unless the options
//! carry one ([`ojas_core::backend_contract::attention_scale`]). Every mask these
//! options can express leaves each query a contiguous run of keys
//! ([`Geom::keys`]), so the row kernels of [`super`] (`score_range`,
//! `softmax_range`, `mix_values`) apply unchanged and give the same bits as
//! the causal kernels where the two overlap: with `causal`, `Tq == Tk`, no
//! bias and no key lengths, the output, log-sum-exp and gradients equal
//! [`super::causal_sdpa_forward`]'s and [`super::causal_sdpa_backward`]'s.
//!
//! The row arithmetic is the same under `Numerics::Exact` and
//! `Numerics::Fast`: no pass here splits a reduction, so results do not
//! depend on the thread count. A query that sees no key outputs zeros and
//! stores a log-sum-exp of 0, and has no gradient. That includes a padding
//! row: with key lengths and `Tq == Tk`, query row `i >= key_lens[b]`
//! (`Geom::keys`).
//!
//! The bias gradient is its own pass. A bias that broadcasts over the batch
//! or heads sums the gradient of every `(b, h)` it serves; to keep that sum
//! in one order and one task, each task owns one `[Hb, Bb]` plane of the
//! bias gradient and walks the batches and heads that read it in increasing
//! order.

use std::ops::Range;

use ojas_core::backend_contract::attention_scale;
use ojas_core::shapes::AttentionDims;
use ojas_core::{
    exp_exact, log_sum_exp_exact, AttentionBias, AttentionMask, Budget, Numerics, OjasError,
};

use super::{
    add_into_exact, bwd_chunk_cuts, dot_up, fill_parts, flash, mix_values, pack_keys, row,
    saxpy_up, score_range, softmax_range, Dims, TASK_WORK,
};
use crate::pool::{scoped, Exec};
use crate::validate::{nonfinite, product, room_for, shape};

/// `[output, lse]`: `[B, H, Tq, D]` and `[B, H, Tq]` zeroed values the
/// caller charged.
type Out<'a> = [&'a mut [f32]; 2];

/// `[grad_q, grad_k, grad_v]`, zeroed values the caller charged.
type Grads<'a> = [&'a mut [f32]; 3];

/// The operands of one pass, besides Q, K and V: the bias values, the
/// explicit 4D boolean mask, the key lengths, and packed segment boundaries,
/// each when the options carry one.
#[derive(Clone, Copy)]
pub(crate) struct Extras<'a> {
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) mask: Option<&'a [u8]>,
    pub(crate) key_lens: Option<&'a [u32]>,
    pub(crate) cu_seqlens: Option<&'a [u32]>,
}

/// Segment `[start, end)` containing token `pos` in a validated `cu_seqlens`.
fn segment_bounds(cu: &[u32], pos: usize) -> Range<usize> {
    let idx = cu.partition_point(|&c| (c as usize) <= pos) - 1;
    (cu[idx] as usize)..(cu[idx + 1] as usize)
}

/// Kernel geometry from [`AttentionDims`].
#[derive(Clone, Copy)]
pub(crate) struct Geom {
    pub(super) batch: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) q_len: usize,
    pub(super) kv_len: usize,
    pub(super) dim: usize,
    pub(super) scale: f32,
    pub(super) causal: bool,
    pub(super) window: Option<usize>,
    pub(super) radius: Option<usize>,
    pub(super) bias: Option<AttentionBias>,
    pub(super) mask: Option<AttentionMask>,
    pub(super) allow_neg_inf_bias: bool,
}

impl Geom {
    /// A head dimension past `u32` is this backend's limit (shape-contract
    /// D15), checked after the validator and before anything is charged.
    /// `scale` is [`ojas_core::AttentionOpts::scale`]: `None` is `1/sqrt(D)`.
    pub(crate) fn new(
        op: &'static str,
        dims: AttentionDims,
        scale: Option<f32>,
    ) -> Result<Self, OjasError> {
        let dim = dims.head_dim;
        let dim_u32 = u32::try_from(dim).map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("head dim {dim} does not fit in u32"),
        })?;
        Ok(Geom {
            batch: dims.batch,
            heads: dims.heads,
            kv_heads: dims.kv_heads,
            q_len: dims.q_len,
            kv_len: dims.kv_len,
            dim,
            scale: attention_scale(dim_u32, scale)?,
            causal: dims.causal,
            window: dims.window,
            radius: dims.radius,
            bias: dims.bias,
            mask: dims.mask,
            allow_neg_inf_bias: dims.allow_neg_inf_bias,
        })
    }

    /// Convert causal SDPA [`Dims`] into a unified [`Geom`] for the blocked
    /// `Numerics::Fast` engine.
    pub(super) fn from_sdpa(d: Dims) -> Self {
        Geom {
            batch: d.batch,
            heads: d.heads,
            kv_heads: d.kv_heads,
            q_len: d.time,
            kv_len: d.time,
            dim: d.dim,
            scale: d.scale,
            causal: true,
            window: d.window,
            radius: None,
            bias: None,
            mask: None,
            allow_neg_inf_bias: false,
        }
    }

    /// Query heads that share one KV head.
    pub(super) fn rep(&self) -> usize {
        if self.kv_heads == 0 || self.kv_heads == self.heads {
            1
        } else {
            self.heads / self.kv_heads
        }
    }

    pub(super) fn q_plane_len(&self) -> usize {
        self.q_len * self.dim
    }

    pub(super) fn kv_plane_len(&self) -> usize {
        self.kv_len * self.dim
    }

    pub(super) fn kv_plane(&self, q_plane: usize) -> usize {
        let rep = self.rep();
        (q_plane / self.heads) * self.kv_heads + (q_plane % self.heads) / rep
    }

    /// Tight union `[lo, hi)` of keys visible to any query row in `qb..qb + nq`
    /// for a batch row whose key length is `len`.
    pub(super) fn block_keys(
        &self,
        len: usize,
        qb: usize,
        nq: usize,
        cu_seqlens: Option<&[u32]>,
    ) -> Range<usize> {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for i in qb..qb + nq {
            let r = self.keys_for(len, i, cu_seqlens);
            if !r.is_empty() {
                lo = lo.min(r.start);
                hi = hi.max(r.end);
            }
        }
        if lo < hi {
            lo..hi
        } else {
            0..0
        }
    }

    /// Upper bound on keys spanned by any block of at most `bq` query rows,
    /// used for upfront `Budget` scratch reservation.
    pub(super) fn max_block_keys(&self, bq: usize) -> usize {
        if self.causal {
            self.window
                .map_or(self.kv_len, |w| (bq + w.saturating_sub(1)).min(self.kv_len))
        } else if let Some(r) = self.radius {
            bq.saturating_add(r.saturating_mul(2)).min(self.kv_len)
        } else {
            self.kv_len
        }
    }

    fn checked_q_len(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.heads, self.q_len, self.dim])
    }

    fn checked_kv_len(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.kv_heads, self.kv_len, self.dim])
    }

    fn checked_rows(&self, op: &'static str) -> Result<usize, OjasError> {
        product(op, &[self.batch, self.heads, self.q_len])
    }

    fn checked_bias_len(&self, op: &'static str) -> Result<Option<usize>, OjasError> {
        self.bias
            .map(|b| product(op, &[b.batch, b.heads, b.queries, self.kv_len]))
            .transpose()
    }

    fn checked_mask_len(&self, op: &'static str) -> Result<Option<usize>, OjasError> {
        self.mask
            .map(|m| product(op, &[m.batch, m.heads, m.queries, self.kv_len]))
            .transpose()
    }

    /// Keys query `i` of a batch row whose key length is `len` sees. A
    /// causal query `i` sits at position `i + Tk - Tq`; with a `radius`
    /// (never causal, `Tq == Tk`) it sees `i - radius..=i + radius`. When
    /// `Tq == Tk` the queries sit at the keys' own positions, so a query at
    /// or past the key length is a padding row and sees nothing (zeros, as
    /// tessl's encoder writes it); without key lengths `len` is `Tk` and no
    /// row is padding. Cross-attention (`Tq != Tk`) has no such
    /// correspondence: its queries see every key below `len`.
    pub(super) fn keys(&self, len: usize, i: usize) -> Range<usize> {
        let len = len.min(self.kv_len);
        if self.q_len == self.kv_len && i >= len {
            return 0..0;
        }
        let (lo, hi) = if self.causal {
            // `pos + 1` keys precede and include the query; none when the
            // query sits before the first key.
            let Some(seen) = (i + self.kv_len).checked_sub(self.q_len).map(|p| p + 1) else {
                return 0..0;
            };
            let lo = self.window.map_or(0, |w| seen.saturating_sub(w));
            (lo, seen.min(len))
        } else if let Some(r) = self.radius {
            // The band's far edge is exclusive: `i + r + 1`. Saturating, so a
            // radius near `usize::MAX` cannot wrap (the validator already
            // dropped a radius of at least `Tk - 1`).
            (
                i.saturating_sub(r),
                i.saturating_add(r).saturating_add(1).min(len),
            )
        } else {
            (0, len)
        };
        if lo < hi {
            lo..hi
        } else {
            0..0
        }
    }

    /// Keys query `i` sees, restricted to its packed segment when `cu_seqlens`
    /// is present.
    pub(super) fn keys_for(
        &self,
        len: usize,
        i: usize,
        cu_seqlens: Option<&[u32]>,
    ) -> Range<usize> {
        let Some(cu) = cu_seqlens else {
            return self.keys(len, i);
        };
        let seg = segment_bounds(cu, i);
        let (lo, hi) = if self.causal {
            let seen = i + 1;
            let lo = self
                .window
                .map_or(seg.start, |w| seg.start.max(seen.saturating_sub(w)));
            (lo, seen)
        } else if let Some(r) = self.radius {
            (
                seg.start.max(i.saturating_sub(r)),
                seg.end.min(i.saturating_add(r).saturating_add(1)),
            )
        } else {
            (seg.start, seg.end)
        };
        if lo < hi {
            lo..hi
        } else {
            0..0
        }
    }

    /// The key length of batch row `b`.
    pub(super) fn len_of(&self, lens: Option<&[u32]>, b: usize) -> usize {
        lens.map_or(self.kv_len, |l| (l[b] as usize).min(self.kv_len))
    }

    /// The `Tk` bias values added to query `i` of head `h` of batch `b`.
    pub(super) fn bias_row<'a>(
        &self,
        bias: Option<&'a [f32]>,
        b: usize,
        h: usize,
        i: usize,
    ) -> Option<&'a [f32]> {
        let (data, shape) = (bias?, self.bias?);
        let pick = |extent: usize, at: usize| if extent == 1 { 0 } else { at };
        let plane = pick(shape.batch, b) * shape.heads + pick(shape.heads, h);
        let at = (plane * shape.queries + pick(shape.queries, i)) * self.kv_len;
        Some(&data[at..at + self.kv_len])
    }

    /// The `Tk` boolean mask bytes for query `i` of head `h` of batch `b`.
    pub(super) fn mask_row<'a>(
        &self,
        mask: Option<&'a [u8]>,
        b: usize,
        h: usize,
        i: usize,
    ) -> Option<&'a [u8]> {
        let (data, shape) = (mask?, self.mask?);
        let pick = |extent: usize, at: usize| if extent == 1 { 0 } else { at };
        let plane = pick(shape.batch, b) * shape.heads + pick(shape.heads, h);
        let at = (plane * shape.queries + pick(shape.queries, i)) * self.kv_len;
        Some(&data[at..at + self.kv_len])
    }

    /// Multiply-adds of one pass over every key: `B*H*Tq*Tk*D`.
    pub(super) fn work(&self) -> usize {
        self.batch
            .saturating_mul(self.heads)
            .saturating_mul(self.q_len)
            .saturating_mul(self.kv_len)
            .saturating_mul(self.dim)
    }
}

/// `scores[j] += bias[j]` for `j` in `keys`; a non-finite sum is refused
/// unless `allow_neg_inf` is `true` and `bias[j] == -inf` (in which case
/// `scores[j]` is set to `-inf` so softmax skips key `j`).
fn add_bias(
    op: &'static str,
    scores: &mut [f32],
    bias: Option<&[f32]>,
    keys: Range<usize>,
    allow_neg_inf: bool,
) -> Result<(), OjasError> {
    let Some(bias) = bias else {
        return Ok(());
    };
    for j in keys {
        let b = bias[j];
        if allow_neg_inf && b == f32::NEG_INFINITY {
            scores[j] = f32::NEG_INFINITY;
            continue;
        }
        let s = scores[j] + b;
        if !s.is_finite() {
            return Err(nonfinite(op));
        }
        scores[j] = s;
    }
    Ok(())
}

/// Exact softmax over `keys` skipping entries with `scores[j] == -inf`.
/// Returns `Ok(None)` when every key in `keys` is masked (`-inf`), so the
/// caller leaves `out` zeroed and stores `lse = 0.0`.
fn softmax_range_masked(
    op: &'static str,
    scores: &[f32],
    probs: &mut [f32],
    keys: Range<usize>,
) -> Result<Option<f32>, OjasError> {
    let mut max = f32::NEG_INFINITY;
    let mut any = false;
    for j in keys.clone() {
        let s = scores[j];
        if s == f32::NEG_INFINITY {
            continue;
        }
        if !s.is_finite() {
            return Err(nonfinite(op));
        }
        if !any || s > max {
            max = s;
            any = true;
        }
    }
    if !any {
        return Ok(None);
    }
    let mut sum = 0.0f32;
    for j in keys.clone() {
        let s = scores[j];
        if s == f32::NEG_INFINITY {
            probs[j] = 0.0;
        } else {
            let w = exp_exact(s - max);
            probs[j] = w;
            sum += w;
        }
    }
    if !(sum.is_finite() && sum > 0.0) {
        return Err(nonfinite(op));
    }
    for j in keys {
        if scores[j] != f32::NEG_INFINITY {
            probs[j] /= sum;
        }
    }
    Ok(Some(log_sum_exp_exact(max, sum)))
}

fn scratch_overflow(op: &'static str) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: "attention scratch length overflows".to_string(),
    }
}

/// Tasks that hold scratch at once: one when the pass stays on the calling
/// thread (`fill_parts` runs a pass under `2 * TASK_WORK` serially), else
/// at most one per worker.
fn in_flight(exec: Exec<'_>, work: usize, tasks: usize) -> usize {
    if exec.pool.threads() <= 1 || work < 2 * TASK_WORK {
        1
    } else {
        tasks.min(exec.pool.threads()).max(1)
    }
}

/// `inflight` tasks' scores, probabilities and packed keys.
fn forward_scratch(op: &'static str, g: &Geom, inflight: usize) -> Result<usize, OjasError> {
    let per_task = g
        .kv_len
        .checked_mul(g.dim)
        .and_then(|n| n.checked_add(g.kv_len))
        .and_then(|n| n.checked_add(g.kv_len))
        .ok_or_else(|| scratch_overflow(op))?;
    inflight
        .checked_mul(per_task)
        .ok_or_else(|| scratch_overflow(op))
}

/// Two length-`Tk` buffers per in-flight task.
fn backward_scratch(op: &'static str, g: &Geom, inflight: usize) -> Result<usize, OjasError> {
    g.kv_len
        .checked_mul(2)
        .and_then(|n| n.checked_mul(inflight))
        .ok_or_else(|| scratch_overflow(op))
}

/// `blocks + 1` row boundaries cutting `0..rows` into near-equal runs.
fn even_cuts(rows: usize, blocks: usize) -> Vec<usize> {
    (0..=blocks).map(|b| b * rows / blocks).collect()
}

fn check_extras(
    op: &'static str,
    g: &Geom,
    extras: &Extras<'_>,
    batch_lens: bool,
) -> Result<(), OjasError> {
    let bias_len = g.checked_bias_len(op)?;
    if extras.bias.map(<[f32]>::len) != bias_len {
        return Err(shape(op, "attention bias data does not match its shape"));
    }
    let mask_len = g.checked_mask_len(op)?;
    if extras.mask.map(<[u8]>::len) != mask_len {
        return Err(shape(op, "attention mask data does not match its shape"));
    }
    if batch_lens && extras.key_lens.is_some_and(|l| l.len() != g.batch) {
        return Err(shape(
            op,
            "attention key_lens data does not match the batch",
        ));
    }
    Ok(())
}

/// Writes the output into `out` and each query row's log-sum-exp into `lse`
/// (zeroed values the caller charged), each task its own rows.
pub(crate) fn attention_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v]: [&[f32]; 3],
    extras: Extras<'_>,
    g: Geom,
    [out, lse]: Out<'_>,
) -> Result<(), OjasError> {
    let (q_len, kv_len, rows_len) = (
        g.checked_q_len(op)?,
        g.checked_kv_len(op)?,
        g.checked_rows(op)?,
    );
    if q.len() != q_len
        || out.len() != q_len
        || lse.len() != rows_len
        || k.len() != kv_len
        || v.len() != kv_len
    {
        return Err(shape(
            op,
            format!(
                "attention data lengths q {} k {} v {} out {} lse {} != query {q_len} kv {kv_len} rows {rows_len}",
                q.len(),
                k.len(),
                v.len(),
                out.len(),
                lse.len()
            ),
        ));
    }
    check_extras(op, &g, &extras, true)?;
    if g.q_len == 0 || g.dim == 0 || q_len == 0 {
        return Ok(());
    }
    if exec.numerics == Numerics::Fast {
        return flash::forward(op, budget, exec, [q, k, v], extras, g, [out, lse]);
    }
    let planes = g.batch * g.heads;
    let work = g.work();
    let tasks = (work / TASK_WORK).min(exec.pool.threads().saturating_mul(2));
    let blocks = if exec.pool.threads() > 1 && tasks >= 2 {
        tasks.div_ceil(planes).clamp(1, g.q_len)
    } else {
        1
    };
    let cuts = even_cuts(g.q_len, blocks);
    let launched = planes.saturating_mul(blocks).max(1);
    let inflight = in_flight(exec, work, launched);
    let _hold = room_for(op, budget, forward_scratch(op, &g, inflight)?)?;
    let cancel = exec.pool.cancel_hook();
    // Task `plane * blocks + block` writes rows `cuts[block]..cuts[block + 1]`
    // of `plane`: in task order the parts tile `out` and `lse` from the start.
    let row_lens: Vec<usize> = (0..launched)
        .map(|task| cuts[task % blocks + 1] - cuts[task % blocks])
        .collect();
    let part_lens: Vec<usize> = row_lens.iter().map(|rows| rows * g.dim).collect();
    let parts: Vec<Out<'_>> = scoped::cut(out, &part_lens)?
        .into_iter()
        .zip(scoped::cut(lse, &row_lens)?)
        .map(|(o, l)| [o, l])
        .collect();
    fill_parts(exec, work, parts, |task, part| {
        cancel()?;
        let (plane, block) = (task / blocks, task % blocks);
        let (b, h) = (plane / g.heads, plane % g.heads);
        let kv_plane = b * g.kv_heads + h / g.rep();
        let span = plane * g.q_plane_len()..(plane + 1) * g.q_plane_len();
        let kv_span = kv_plane * g.kv_plane_len()..(kv_plane + 1) * g.kv_plane_len();
        let rows = cuts[block]..cuts[block + 1];
        forward_rows(
            op,
            [&q[span], &k[kv_span.clone()], &v[kv_span]],
            extras,
            (b, h),
            rows,
            &g,
            cancel.as_ref(),
            part,
        )
    })?;
    Ok(())
}

/// Forward for rows `rows` of head `h` of batch `b`, written into `out`
/// (`rows.len() * dim` values) and `lse` (`rows.len()` values).
///
/// Each score sums the head dimension from 0 and adds the bias; the softmax
/// and the value mix walk the visible keys in increasing order.
#[allow(clippy::too_many_arguments)]
fn forward_rows(
    op: &'static str,
    [q, k, v]: [&[f32]; 3],
    extras: Extras<'_>,
    (b, h): (usize, usize),
    rows: Range<usize>,
    g: &Geom,
    cancel: &dyn Fn() -> Result<(), OjasError>,
    [out, lse]: Out<'_>,
) -> Result<(), OjasError> {
    let (kv_len, dim) = (g.kv_len, g.dim);
    if q.len() != g.q_plane_len()
        || k.len() != g.kv_plane_len()
        || v.len() != g.kv_plane_len()
        || rows.end > g.q_len
    {
        return Err(shape(op, "attention head length does not match its shape"));
    }
    if out.len() != rows.len() * dim || lse.len() != rows.len() {
        return Err(shape(op, "attention output part does not match its rows"));
    }
    if rows.is_empty() {
        return Ok(());
    }
    let len = g.len_of(extras.key_lens, b);
    let mut scores = vec![0.0f32; kv_len];
    let mut probs = vec![0.0f32; kv_len];
    let mut packed = vec![0.0f32; k.len()];
    pack_keys(k, &mut packed, kv_len, dim);
    for i in rows.clone() {
        cancel()?;
        let local = i - rows.start;
        let keys = g.keys_for(len, i, extras.cu_seqlens);
        if keys.is_empty() {
            // Zeros out, and 0 for a log-sum-exp that is not finite.
            continue;
        }
        if let Some(mrow) = g.mask_row(extras.mask, b, h, i) {
            let q_row = row(q, i, dim);
            let brow = g.bias_row(extras.bias, b, h, i);
            let mut max_s = f32::NEG_INFINITY;
            let mut any_visible = false;
            for j in keys.clone() {
                if mrow[j] == 0 {
                    continue;
                }
                if let Some(bias) = brow {
                    if g.allow_neg_inf_bias && bias[j] == f32::NEG_INFINITY {
                        scores[j] = f32::NEG_INFINITY;
                        continue;
                    }
                }
                any_visible = true;
                let mut s = super::scaled_dot(q_row, row(k, j, dim), g.scale);
                if let Some(bias) = brow {
                    s += bias[j];
                }
                if !s.is_finite() {
                    return Err(nonfinite(op));
                }
                scores[j] = s;
                max_s = max_s.max(s);
            }
            if !any_visible {
                // Fully masked row: output is 0.0, lse is 0.0.
                continue;
            }
            let mut sum = 0.0f32;
            for j in keys.clone() {
                if mrow[j] == 0
                    || (g.allow_neg_inf_bias && brow.is_some_and(|b| b[j] == f32::NEG_INFINITY))
                {
                    continue;
                }
                let e = exp_exact(scores[j] - max_s);
                probs[j] = e;
                sum += e;
            }
            if !(sum.is_finite() && sum > 0.0) {
                return Err(nonfinite(op));
            }
            lse[local] = log_sum_exp_exact(max_s, sum);
            let out_row = &mut out[local * dim..(local + 1) * dim];
            for j in keys {
                if mrow[j] == 0
                    || (g.allow_neg_inf_bias && brow.is_some_and(|b| b[j] == f32::NEG_INFINITY))
                {
                    continue;
                }
                let p = probs[j] / sum;
                saxpy_up(out_row, row(v, j, dim), p);
            }
            continue;
        }
        score_range(
            op,
            &packed,
            row(q, i, dim),
            &mut scores,
            keys.clone(),
            kv_len,
            g.scale,
        )?;
        add_bias(
            op,
            &mut scores,
            g.bias_row(extras.bias, b, h, i),
            keys.clone(),
            g.allow_neg_inf_bias,
        )?;
        if g.allow_neg_inf_bias && extras.bias.is_some() {
            let Some(row_lse) = softmax_range_masked(op, &scores, &mut probs, keys.clone())? else {
                // Every visible key was masked by `-inf`: leave `out` zeroed and `lse = 0.0`.
                continue;
            };
            lse[local] = row_lse;
            let out_row = &mut out[local * dim..(local + 1) * dim];
            for j in keys {
                if scores[j] == f32::NEG_INFINITY {
                    continue;
                }
                let p = probs[j];
                let vr = row(v, j, dim);
                for d in 0..dim {
                    out_row[d] += p * vr[d];
                }
            }
        } else {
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
    }
    Ok(())
}

/// The three gradients, each KV group's by the task that computes it. The
/// forward's `out` and `lse` are for the same operands.
pub(crate) fn attention_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    extras: Extras<'_>,
    g: Geom,
    grads: Grads<'_>,
) -> Result<(), OjasError> {
    let (q_len, kv_len, rows_len) = (
        g.checked_q_len(op)?,
        g.checked_kv_len(op)?,
        g.checked_rows(op)?,
    );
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
                "attention data lengths q {} k {} v {} out {} lse {} grad {} != query {q_len} kv {kv_len} rows {rows_len}",
                q.len(),
                k.len(),
                v.len(),
                out.len(),
                lse.len(),
                grad_y.len()
            ),
        ));
    }
    check_extras(op, &g, &extras, true)?;
    if g.q_len == 0 || g.dim == 0 || q_len == 0 {
        return Ok(());
    }
    if exec.numerics == Numerics::Fast {
        return flash::backward(
            op,
            budget,
            exec,
            [q, k, v, lse, grad_y],
            extras,
            g,
            [gq, gk, gv],
        );
    }
    let work = g.work();
    let heads = g.batch * g.heads;
    let rep = g.rep();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    let cuts = bwd_chunk_cuts(g.q_len, heads, work, g.causal);
    let chunks = cuts.len() - 1;
    let split = work >= 2 * TASK_WORK && (rep > 1 || chunks > 1);
    let cancel = exec.pool.cancel_hook();
    if !split {
        let groups = g.batch * g.kv_heads;
        let inflight = in_flight(exec, work, groups);
        let _hold = room_for(op, budget, backward_scratch(op, &g, inflight)?)?;
        let q_lens = vec![q_stride * rep; groups];
        let kv_lens = vec![kv_stride; groups];
        let parts: Vec<Grads<'_>> = scoped::cut(gq, &q_lens)?
            .into_iter()
            .zip(scoped::cut(gk, &kv_lens)?)
            .zip(scoped::cut(gv, &kv_lens)?)
            .map(|((q, k), v)| [q, k, v])
            .collect();
        fill_parts(exec, work, parts, |group, part| {
            cancel()?;
            let [mut gq_rest, gk, gv] = part;
            let (b, kv_head) = (group / g.kv_heads, group % g.kv_heads);
            let kv_span = group * kv_stride..(group + 1) * kv_stride;
            for r in 0..rep {
                let (gq_r, rest) = gq_rest.split_at_mut(q_stride);
                gq_rest = rest;
                let h = kv_head * rep + r;
                let plane = b * g.heads + h;
                let span = plane * q_stride..(plane + 1) * q_stride;
                let heads_in = [
                    &q[span.clone()],
                    &k[kv_span.clone()],
                    &v[kv_span.clone()],
                    &out[span.clone()],
                    &lse[plane * g.q_len..(plane + 1) * g.q_len],
                    &grad_y[span],
                ];
                backward_rows(
                    op,
                    heads_in,
                    extras,
                    (b, h),
                    0..g.q_len,
                    0,
                    &g,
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
    // partials over the keys its chunk can see; after the pool returns,
    // partials are reduced in fixed ascending `(query_head_in_group, chunk)`
    // order.
    let tasks = heads * chunks;
    let key_spans: Vec<(usize, usize)> = (0..chunks)
        .map(|c| {
            let mut lo = g.kv_len;
            let mut hi = 0usize;
            for i in cuts[c]..cuts[c + 1] {
                let r = g.keys(g.kv_len, i);
                if !r.is_empty() {
                    lo = lo.min(r.start);
                    hi = hi.max(r.end);
                }
            }
            if lo < hi {
                (lo, hi)
            } else {
                (0, 0)
            }
        })
        .collect();
    let partial_rows = key_spans
        .iter()
        .try_fold(0usize, |acc, &(lo, end)| acc.checked_add(end - lo))
        .ok_or_else(|| scratch_overflow(op))?;
    let partial_elems = heads
        .checked_mul(partial_rows)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_mul(g.dim))
        .ok_or_else(|| scratch_overflow(op))?;
    let inflight = in_flight(exec, work, tasks);
    let row_scratch = backward_scratch(op, &g, inflight)?;
    let total_scratch = partial_elems
        .checked_add(row_scratch)
        .ok_or_else(|| scratch_overflow(op))?;
    let _hold = room_for(op, budget, total_scratch)?;
    let dq_lens: Vec<usize> = (0..tasks)
        .map(|task| {
            let c = task % chunks;
            (cuts[c + 1] - cuts[c]) * g.dim
        })
        .collect();
    let partials = fill_parts(exec, work, scoped::cut(gq, &dq_lens)?, |task, gq_part| {
        cancel()?;
        let (plane, c) = (task / chunks, task % chunks);
        let (b, h) = (plane / g.heads, plane % g.heads);
        let kv_group = b * g.kv_heads + h / rep;
        let rows = cuts[c]..cuts[c + 1];
        let (klo, kend) = key_spans[c];
        let span = plane * q_stride..(plane + 1) * q_stride;
        let kv_span = kv_group * kv_stride..(kv_group + 1) * kv_stride;
        let heads_in = [
            &q[span.clone()],
            &k[kv_span.clone()],
            &v[kv_span],
            &out[span.clone()],
            &lse[plane * g.q_len..(plane + 1) * g.q_len],
            &grad_y[span],
        ];
        let mut dk = vec![0.0f32; (kend - klo) * g.dim];
        let mut dv = vec![0.0f32; (kend - klo) * g.dim];
        backward_rows(
            op,
            heads_in,
            extras,
            (b, h),
            rows,
            klo,
            &g,
            cancel.as_ref(),
            [gq_part, &mut dk, &mut dv],
        )?;
        Ok::<(Vec<f32>, Vec<f32>), OjasError>((dk, dv))
    })?;
    for (task, (dk, dv)) in partials.into_iter().enumerate() {
        let (plane, c) = (task / chunks, task % chunks);
        let (b, h) = (plane / g.heads, plane % g.heads);
        let kv_group = b * g.kv_heads + h / rep;
        let (klo, _) = key_spans[c];
        let base = kv_group * kv_stride + klo * g.dim;
        add_into_exact(&mut gk[base..base + dk.len()], &dk);
        add_into_exact(&mut gv[base..base + dv.len()], &dv);
    }
    Ok(())
}

/// Backward for query rows `rows` of head `h` of batch `b`, writing `grad_q`
/// (`rows.len() * D`) and accumulating `grad_k`/`grad_v` for keys starting at
/// `klo`, from the forward's output rows and log-sum-exp: `P = e^(S - lse)`
/// and `Dr = dO . O`.
#[allow(clippy::too_many_arguments)]
fn backward_rows(
    op: &'static str,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    extras: Extras<'_>,
    (b, h): (usize, usize),
    rows: Range<usize>,
    klo: usize,
    g: &Geom,
    cancel: &dyn Fn() -> Result<(), OjasError>,
    [grad_q, grad_k, grad_v]: Grads<'_>,
) -> Result<(), OjasError> {
    let (dim, scale) = (g.dim, g.scale);
    let (q_w, kv_w) = (g.q_plane_len(), g.kv_plane_len());
    if [q.len(), out.len(), grad_y.len()] != [q_w; 3]
        || [k.len(), v.len()] != [kv_w; 2]
        || lse.len() != g.q_len
        || rows.end > g.q_len
        || grad_q.len() != rows.len() * dim
        || grad_k.len() != grad_v.len()
    {
        return Err(shape(op, "attention head length does not match its shape"));
    }
    if rows.is_empty() || dim == 0 {
        return Ok(());
    }
    let len = g.len_of(extras.key_lens, b);
    let mut probs = vec![0.0f32; g.kv_len];
    let mut dprobs = vec![0.0f32; g.kv_len];
    for i in rows.clone() {
        cancel()?;
        let keys = g.keys_for(len, i, extras.cu_seqlens);
        if keys.is_empty() {
            continue;
        }
        let q_row = row(q, i, dim);
        let gy_row = row(grad_y, i, dim);
        let row_lse = lse[i];
        let expected = dot_up(gy_row, row(out, i, dim));
        if !(row_lse.is_finite() && expected.is_finite()) {
            return Err(nonfinite(op));
        }
        let bias = g.bias_row(extras.bias, b, h, i);
        let mrow = g.mask_row(extras.mask, b, h, i);
        for j in keys.clone() {
            if mrow.is_some_and(|m| m[j] == 0) {
                probs[j] = 0.0;
                dprobs[j] = 0.0;
                continue;
            }
            if let Some(bias) = bias {
                if g.allow_neg_inf_bias && bias[j] == f32::NEG_INFINITY {
                    probs[j] = 0.0;
                    dprobs[j] = 0.0;
                    continue;
                }
            }
            let mut score = super::scaled_dot(q_row, row(k, j, dim), scale);
            if let Some(bias) = bias {
                score += bias[j];
            }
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
        let local_i = i - rows.start;
        for j in keys {
            if mrow.is_some_and(|m| m[j] == 0) {
                continue;
            }
            if let Some(bias) = bias {
                if g.allow_neg_inf_bias && bias[j] == f32::NEG_INFINITY {
                    continue;
                }
            }
            let p = probs[j];
            let coef = scale * (p * (dprobs[j] - expected));
            let local_j = j - klo;
            saxpy_up(
                &mut grad_q[local_i * dim..(local_i + 1) * dim],
                row(k, j, dim),
                coef,
            );
            saxpy_up(&mut grad_k[local_j * dim..(local_j + 1) * dim], q_row, coef);
            saxpy_up(&mut grad_v[local_j * dim..(local_j + 1) * dim], gy_row, p);
        }
    }
    Ok(())
}

/// The bias gradient `dS = P (dP - Dr)`, summed over the extents the bias
/// broadcast across, into `grad_bias` (`[Bb, Hb, Tqb, Tk]`, zeroed values
/// the caller charged). One task per `(Bb, Hb)` plane.
pub(crate) fn bias_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    extras: Extras<'_>,
    g: Geom,
    grad_bias: &mut [f32],
) -> Result<(), OjasError> {
    let Some(bias) = g.bias else {
        return Err(shape(op, "attention bias gradient without a bias"));
    };
    let (q_len, kv_len, rows_len) = (
        g.checked_q_len(op)?,
        g.checked_kv_len(op)?,
        g.checked_rows(op)?,
    );
    if q.len() != q_len
        || out.len() != q_len
        || lse.len() != rows_len
        || grad_y.len() != q_len
        || k.len() != kv_len
        || v.len() != kv_len
        || Some(grad_bias.len()) != g.checked_bias_len(op)?
    {
        return Err(shape(op, "attention bias gradient lengths do not match"));
    }
    check_extras(op, &g, &extras, true)?;
    if g.q_len == 0 || g.dim == 0 || q_len == 0 {
        return Ok(());
    }
    if exec.numerics == Numerics::Fast {
        return flash::bias_backward(
            op,
            budget,
            exec,
            [q, k, v, lse, grad_y],
            extras,
            g,
            grad_bias,
        );
    }
    let planes = bias.batch * bias.heads;
    let inflight = in_flight(exec, g.work(), planes);
    let _hold = room_for(op, budget, backward_scratch(op, &g, inflight)?)?;
    let cancel = exec.pool.cancel_hook();
    let plane_len = bias.queries * g.kv_len;
    let parts: Vec<&mut [f32]> = grad_bias.chunks_mut(plane_len).collect();
    let rep = g.rep();
    fill_parts(exec, g.work(), parts, |plane, part| {
        cancel()?;
        let (bb, bh) = (plane / bias.heads, plane % bias.heads);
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
        let mut probs = vec![0.0f32; g.kv_len];
        let mut dprobs = vec![0.0f32; g.kv_len];
        for b in batches {
            let len = g.len_of(extras.key_lens, b);
            for h in heads.clone() {
                let head = b * g.heads + h;
                let kv_head = b * g.kv_heads + h / rep;
                let (qh, kh, vh) = (
                    &q[head * g.q_plane_len()..(head + 1) * g.q_plane_len()],
                    &k[kv_head * g.kv_plane_len()..(kv_head + 1) * g.kv_plane_len()],
                    &v[kv_head * g.kv_plane_len()..(kv_head + 1) * g.kv_plane_len()],
                );
                for i in 0..g.q_len {
                    cancel()?;
                    let keys = g.keys_for(len, i, extras.cu_seqlens);
                    if keys.is_empty() {
                        continue;
                    }
                    let q_row = row(qh, i, g.dim);
                    let gy_row = row(grad_y, head * g.q_len + i, g.dim);
                    let expected = dot_up(gy_row, row(out, head * g.q_len + i, g.dim));
                    let row_lse = lse[head * g.q_len + i];
                    if !(row_lse.is_finite() && expected.is_finite()) {
                        return Err(nonfinite(op));
                    }
                    let brow = g.bias_row(extras.bias, b, h, i);
                    let mrow = g.mask_row(extras.mask, b, h, i);
                    for j in keys.clone() {
                        if mrow.is_some_and(|m| m[j] == 0) {
                            probs[j] = 0.0;
                            dprobs[j] = 0.0;
                            continue;
                        }
                        if let Some(brow) = brow {
                            if g.allow_neg_inf_bias && brow[j] == f32::NEG_INFINITY {
                                probs[j] = 0.0;
                                dprobs[j] = 0.0;
                                continue;
                            }
                        }
                        let mut score = super::scaled_dot(q_row, row(kh, j, g.dim), g.scale);
                        if let Some(brow) = brow {
                            score += brow[j];
                        }
                        let p = exp_exact(score - row_lse);
                        if !(score.is_finite() && p.is_finite()) {
                            return Err(nonfinite(op));
                        }
                        probs[j] = p;
                        dprobs[j] = dot_up(gy_row, row(vh, j, g.dim));
                    }
                    let target = if bias.queries == 1 { 0 } else { i };
                    for j in keys {
                        if mrow.is_some_and(|m| m[j] == 0) {
                            continue;
                        }
                        if let Some(brow) = brow {
                            if g.allow_neg_inf_bias && brow[j] == f32::NEG_INFINITY {
                                continue;
                            }
                        }
                        part[target * g.kv_len + j] += probs[j] * (dprobs[j] - expected);
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}
