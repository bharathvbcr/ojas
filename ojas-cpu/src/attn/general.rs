//! General scaled dot-product attention: bidirectional or causal, a query
//! length that differs from the key length, an additive score bias and
//! per-batch key lengths ([`ojas_core::AttentionOpts`]).
//!
//! Layout is `[batch, heads, time, head_dim]`; K and V have `kv_heads`
//! heads and `Tk` positions. Scale is `1/sqrt(head_dim)` unless the options
//! carry one ([`ojas_core::attention_scale`]). Every mask these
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

use ojas_core::{
    attention_scale, exp_exact, AttentionBias, AttentionDims, Budget, Numerics, OjasError,
};

use super::{
    dot_up, fill_parts, flash, mix_values, pack_keys, row, saxpy_up, score_range, softmax_range,
    CHUNKED_MAX_GROUPS, FLASH_MIN_HEAD_WORK, FLASH_MIN_LEN, TASK_WORK,
};
use crate::exp::exp2_affine;
use crate::gemm::{gemm, scratch, Mat};
use crate::pool::{scoped, Exec};
use crate::validate::{nonfinite, product, room_for, shape};

/// `[output, lse]`: `[B, H, Tq, D]` and `[B, H, Tq]` zeroed values the
/// caller charged.
type Out<'a> = [&'a mut [f32]; 2];

/// `[grad_q, grad_k, grad_v]`, zeroed values the caller charged.
type Grads<'a> = [&'a mut [f32]; 3];

/// The operands of one pass, besides Q, K and V: the bias values and the
/// key lengths, each when the options carry one.
#[derive(Clone, Copy)]
pub(crate) struct Extras<'a> {
    pub(crate) bias: Option<&'a [f32]>,
    pub(crate) key_lens: Option<&'a [u32]>,
}

/// Kernel geometry from [`AttentionDims`].
#[derive(Clone, Copy)]
pub(crate) struct Geom {
    batch: usize,
    heads: usize,
    kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    dim: usize,
    scale: f32,
    causal: bool,
    window: Option<usize>,
    radius: Option<usize>,
    bias: Option<AttentionBias>,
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
        })
    }

    /// Query heads that share one KV head.
    fn rep(&self) -> usize {
        self.heads / self.kv_heads
    }

    fn q_plane_len(&self) -> usize {
        self.q_len * self.dim
    }

    fn kv_plane_len(&self) -> usize {
        self.kv_len * self.dim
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

    /// Keys query `i` of a batch row whose key length is `len` sees. A
    /// causal query `i` sits at position `i + Tk - Tq`; with a `radius`
    /// (never causal, `Tq == Tk`) it sees `i - radius..=i + radius`. When
    /// `Tq == Tk` the queries sit at the keys' own positions, so a query at
    /// or past the key length is a padding row and sees nothing (zeros, as
    /// tessl's encoder writes it); without key lengths `len` is `Tk` and no
    /// row is padding. Cross-attention (`Tq != Tk`) has no such
    /// correspondence: its queries see every key below `len`.
    fn keys(&self, len: usize, i: usize) -> Range<usize> {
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

    /// The key length of batch row `b`.
    fn len_of(&self, lens: Option<&[u32]>, b: usize) -> usize {
        lens.map_or(self.kv_len, |l| (l[b] as usize).min(self.kv_len))
    }

    /// The `Tk` bias values added to query `i` of head `h` of batch `b`.
    fn bias_row<'a>(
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

    /// Keys per query row at most: `Tk`, the causal window, or `2 * radius + 1`.
    fn span(&self) -> usize {
        if let Some(w) = self.window {
            w.min(self.kv_len)
        } else if let Some(r) = self.radius {
            r.saturating_mul(2).saturating_add(1).min(self.kv_len)
        } else {
            self.kv_len
        }
    }

    /// Multiply-adds of one pass over every key: `B*H*Tq*Tk*D`.
    fn work(&self) -> usize {
        self.batch
            .saturating_mul(self.heads)
            .saturating_mul(self.q_len)
            .saturating_mul(self.kv_len)
            .saturating_mul(self.dim)
    }
}

/// Whether `general::attention_{forward,backward}` under `Numerics::Fast`
/// should run the blocked GEMM path.
fn use_flash_general(g: &Geom) -> bool {
    g.batch > 0
        && g.heads > 0
        && g.dim > 0
        && g.q_len >= FLASH_MIN_LEN
        && g.kv_len >= FLASH_MIN_LEN
        && g.q_len.saturating_mul(g.span()).saturating_mul(g.dim) >= FLASH_MIN_HEAD_WORK
}

/// `scores[j] += bias[j]` for `j` in `keys`; a non-finite sum is refused.
fn add_bias(
    op: &'static str,
    scores: &mut [f32],
    bias: Option<&[f32]>,
    keys: Range<usize>,
) -> Result<(), OjasError> {
    let Some(bias) = bias else {
        return Ok(());
    };
    for j in keys {
        let s = scores[j] + bias[j];
        if !s.is_finite() {
            return Err(nonfinite(op));
        }
        scores[j] = s;
    }
    Ok(())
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
    if exec.numerics == Numerics::Fast && use_flash_general(&g) {
        return fast_forward(op, budget, exec, [q, k, v], extras, g, [out, lse]);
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
        let keys = g.keys(len, i);
        if keys.is_empty() {
            // Zeros out, and 0 for a log-sum-exp that is not finite.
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
        )?;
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
    if exec.numerics == Numerics::Fast && use_flash_general(&g) {
        return fast_backward(
            op,
            budget,
            exec,
            [q, k, v, lse, grad_y],
            extras,
            g,
            [gq, gk, gv],
        );
    }
    let groups = g.batch * g.kv_heads;
    if exec.numerics == Numerics::Fast && groups < CHUNKED_MAX_GROUPS && g.work() >= 2 * TASK_WORK {
        return chunked_backward(
            op,
            budget,
            exec,
            [q, k, v, out, lse, grad_y],
            extras,
            g,
            [gq, gk, gv],
        );
    }
    // One KV group is an independent reduction: its `rep` query heads are
    // contiguous and accumulate into the same grad_k / grad_v in increasing
    // query-head order, so a group is never split.
    let inflight = in_flight(exec, g.work(), groups);
    let _hold = room_for(op, budget, backward_scratch(op, &g, inflight)?)?;
    let cancel = exec.pool.cancel_hook();
    let rep = g.rep();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    let q_lens = vec![q_stride * rep; groups];
    let kv_lens = vec![kv_stride; groups];
    let parts: Vec<Grads<'_>> = scoped::cut(gq, &q_lens)?
        .into_iter()
        .zip(scoped::cut(gk, &kv_lens)?)
        .zip(scoped::cut(gv, &kv_lens)?)
        .map(|((q, k), v)| [q, k, v])
        .collect();
    fill_parts(exec, g.work(), parts, |group, part| {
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
            backward_head(
                op,
                heads_in,
                extras,
                (b, h),
                &g,
                cancel.as_ref(),
                [gq_r, &mut gk[..], &mut gv[..]],
            )?;
        }
        Ok(())
    })?;
    Ok(())
}

/// Backward for head `h` of batch `b`, accumulated into `grads` (zeroed
/// `[Tq, D]`, `[Tk, D]` and `[Tk, D]` slices), from the forward's output rows
/// and log-sum-exp: `P = e^(S - lse)` and `Dr = dO . O`.
fn backward_head(
    op: &'static str,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    extras: Extras<'_>,
    (b, h): (usize, usize),
    g: &Geom,
    cancel: &dyn Fn() -> Result<(), OjasError>,
    [grad_q, grad_k, grad_v]: Grads<'_>,
) -> Result<(), OjasError> {
    let (dim, scale) = (g.dim, g.scale);
    let (q_w, kv_w) = (g.q_plane_len(), g.kv_plane_len());
    if [q.len(), out.len(), grad_y.len(), grad_q.len()] != [q_w; 4]
        || [k.len(), v.len(), grad_k.len(), grad_v.len()] != [kv_w; 4]
        || lse.len() != g.q_len
    {
        return Err(shape(op, "attention head length does not match its shape"));
    }
    let len = g.len_of(extras.key_lens, b);
    let mut probs = vec![0.0f32; g.kv_len];
    let mut dprobs = vec![0.0f32; g.kv_len];
    for i in 0..g.q_len {
        cancel()?;
        let keys = g.keys(len, i);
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
        for j in keys.clone() {
            let mut score = dot_up(q_row, row(k, j, dim)) * scale;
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
        for j in keys {
            let p = probs[j];
            let coef = scale * (p * (dprobs[j] - expected));
            saxpy_up(&mut grad_q[i * dim..(i + 1) * dim], row(k, j, dim), coef);
            saxpy_up(&mut grad_k[j * dim..(j + 1) * dim], q_row, coef);
            saxpy_up(&mut grad_v[j * dim..(j + 1) * dim], gy_row, p);
        }
    }
    Ok(())
}

/// Union of visible key indices across query rows `qb..qb + nq` for a batch
/// row with key length `len`, or `None` when no row in the block sees a key.
fn block_key_range(g: &Geom, len: usize, qb: usize, nq: usize) -> Option<(usize, usize)> {
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for i in qb..qb + nq {
        let keys = g.keys(len, i);
        if !keys.is_empty() {
            lo = lo.min(keys.start);
            hi = hi.max(keys.end);
        }
    }
    (lo < hi).then_some((lo, hi))
}

/// Upper bound on keys any query block of `bq` rows spans.
fn block_max_keys(g: &Geom, bq: usize) -> usize {
    if g.causal {
        match g.window {
            Some(w) => bq.saturating_add(w).saturating_sub(1).min(g.kv_len),
            None => g.kv_len,
        }
    } else if let Some(r) = g.radius {
        bq.saturating_add(r.saturating_mul(2)).min(g.kv_len)
    } else {
        g.kv_len
    }
}

/// Even block cuts of `0..blocks` into at most `flash::CHUNKS` non-empty
/// chunks, depending only on `blocks`.
fn even_block_cuts(blocks: usize) -> Vec<usize> {
    let chunks = flash::CHUNKS.min(blocks).max(1);
    let mut cuts = Vec::with_capacity(chunks + 1);
    cuts.push(0);
    for c in 1..chunks {
        let cut = c * blocks / chunks;
        if cut > *cuts.last().unwrap_or(&0) && cut < blocks {
            cuts.push(cut);
        }
    }
    cuts.push(blocks);
    cuts
}

/// Blocked GEMM forward for `Numerics::Fast` general attention supporting
/// additive bias, key lengths, dead rows, causal windows, and radius bands.
#[allow(clippy::too_many_arguments)]
fn fast_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v]: [&[f32]; 3],
    extras: Extras<'_>,
    g: Geom,
    [out, lse]: Out<'_>,
) -> Result<(), OjasError> {
    let planes = g.batch * g.heads;
    let dim = g.dim;
    let bq = flash::block_rows(g.q_len);
    let blocks = g.q_len.div_ceil(bq);
    let tasks = planes * blocks;
    let inner = flash::inner_pool(exec);
    let (nq, width, sx) = (bq.min(g.q_len), block_max_keys(&g, bq), flash::fast(&inner));
    let per_task = flash::sum(
        op,
        &[
            flash::mul(op, nq, dim)?,
            2 * nq,
            flash::mul(op, nq, width)?,
            scratch(op, sx, nq, dim, width)?,
            scratch(op, sx, nq, width, dim)?,
        ],
    )?;
    let inflight = in_flight(exec, g.work(), tasks);
    let _hold = room_for(op, budget, flash::mul(op, inflight, per_task)?)?;
    let cancel = exec.pool.cancel_hook();
    let rows: Vec<usize> = (0..tasks)
        .map(|i| {
            let b = i % blocks;
            bq.min(g.q_len - b * bq)
        })
        .collect();
    let lens: Vec<usize> = rows.iter().map(|r| r * dim).collect();
    let parts: Vec<(&mut [f32], &mut [f32])> = scoped::cut(out, &lens)?
        .into_iter()
        .zip(scoped::cut(lse, &rows)?)
        .collect();
    let rep = g.rep();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    fill_parts(exec, g.work(), parts, |task, (out_part, lse_part)| {
        cancel()?;
        let (plane, block_idx) = (task / blocks, task % blocks);
        let (b_idx, h_idx) = (plane / g.heads, plane % g.heads);
        let qb = block_idx * bq;
        let nq = bq.min(g.q_len - qb);
        let len = g.len_of(extras.key_lens, b_idx);
        let Some((lo, hi)) = block_key_range(&g, len, qb, nq) else {
            return Ok(());
        };
        let w = hi - lo;
        let sx = flash::fast(&inner);
        let kv_plane = b_idx * g.kv_heads + h_idx / rep;
        let kv_base = kv_plane * kv_stride;
        let span = kv_base + lo * dim..kv_base + hi * dim;
        let qm = flash::rows_of(q, plane * q_stride, qb, nq, dim);
        let km = Mat::row_major(&k[span.clone()], w, dim);
        let mut s = gemm(op, sx, &qm, &km.t())?;
        let (inv, row_lse) =
            fast_softmax_rows(op, &mut s, &g, extras, (b_idx, h_idx), len, qb, nq, lo)?;
        let pm = Mat::row_major(&s, nq, w);
        let vm = Mat::row_major(&v[span], w, dim);
        let mut o = gemm(op, sx, &pm, &vm)?;
        flash::scale_rows(&mut o, &inv, dim);
        if o.len() != out_part.len() || row_lse.len() != lse_part.len() {
            return Err(shape(op, "attention output block does not match its rows"));
        }
        out_part.copy_from_slice(&o);
        lse_part.copy_from_slice(&row_lse);
        Ok(())
    })?;
    Ok(())
}

/// Applies scale, optional bias, mask, and `exp2_affine` softmax over one
/// query block `[nq, hi - lo]`, returning `(inv_sum, lse)` per row.
#[allow(clippy::too_many_arguments)]
fn fast_softmax_rows(
    op: &'static str,
    s: &mut [f32],
    g: &Geom,
    extras: Extras<'_>,
    (b_idx, h_idx): (usize, usize),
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
        let qi = qb + i;
        let keys = g.keys(len, qi);
        if keys.is_empty() {
            row.fill(0.0);
            inv.push(0.0);
            lse.push(0.0);
            continue;
        }
        let span = keys.start - lo..keys.end - lo;
        if let Some(bias_row) = g.bias_row(extras.bias, b_idx, h_idx, qi) {
            for (slot, &bval) in row[span.clone()].iter_mut().zip(&bias_row[keys.clone()]) {
                *slot = *slot * g.scale + bval;
            }
        } else {
            for slot in &mut row[span.clone()] {
                *slot *= g.scale;
            }
        }
        let max = flash::max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?;
        let off = -(max * c);
        let total = exp2_affine(&mut row[span.clone()], c, off);
        inv.push(1.0 / total);
        let row_lse = -f64::from(off) * std::f64::consts::LN_2 + f64::from(total).ln();
        lse.push(row_lse as f32);
        row[..span.start].fill(0.0);
        row[span.end..].fill(0.0);
    }
    Ok((inv, lse))
}

/// Union key range `(klo, khi)` over all blocks in chunk `c` for a batch row
/// with key length `len`, or `None` if no row in the chunk sees a key.
fn chunk_key_range(
    g: &Geom,
    len: usize,
    cuts: &[usize],
    c: usize,
    bq: usize,
) -> Option<(usize, usize)> {
    let row0 = cuts[c] * bq;
    let row1 = (cuts[c + 1] * bq).min(g.q_len);
    block_key_range(g, len, row0, row1 - row0)
}

/// Blocked GEMM backward for `Numerics::Fast` general attention. Splits across
/// `(query_head, query_chunk)` with fixed-order ascending chunk and increasing
/// query-head reduction of `dK` and `dV` partials.
#[allow(clippy::too_many_arguments)]
fn fast_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, lse, grad_y]: [&[f32]; 5],
    extras: Extras<'_>,
    g: Geom,
    [grad_q, grad_k, grad_v]: Grads<'_>,
) -> Result<(), OjasError> {
    let planes = g.batch * g.heads;
    let dim = g.dim;
    let bq = flash::block_rows(g.q_len);
    let blocks = g.q_len.div_ceil(bq);
    let cuts = if g.causal {
        flash::chunk_cuts(blocks)
    } else {
        even_block_cuts(blocks)
    };
    let chunks = cuts.len() - 1;
    let tasks = planes * chunks;
    let inner = flash::inner_pool(exec);
    let (nq, width, sx) = (bq.min(g.q_len), block_max_keys(&g, bq), flash::fast(&inner));
    let per_task = flash::sum(
        op,
        &[
            flash::mul(op, nq, dim)?,
            nq,
            flash::mul(op, 2 * nq, width)?,
            flash::mul(op, 2 * width, dim)?,
            flash::mul(op, scratch(op, sx, nq, dim, width)?, 2)?,
            scratch(op, sx, nq, width, dim)?,
            flash::mul(op, scratch(op, sx, width, nq, dim)?, 2)?,
        ],
    )?;
    let mut partial_rows = 0usize;
    for b_idx in 0..g.batch {
        let len = g.len_of(extras.key_lens, b_idx);
        let mut batch_rows = 0usize;
        for c in 0..chunks {
            if let Some((klo, khi)) = chunk_key_range(&g, len, &cuts, c, bq) {
                batch_rows = batch_rows
                    .checked_add(khi - klo)
                    .ok_or_else(|| scratch_overflow(op))?;
            }
        }
        partial_rows = partial_rows
            .checked_add(flash::mul(op, g.heads, batch_rows)?)
            .ok_or_else(|| scratch_overflow(op))?;
    }
    let partials_words = flash::mul(op, partial_rows, 2 * dim)?;
    let inflight = in_flight(exec, g.work(), tasks);
    let hold = flash::sum(op, &[partials_words, flash::mul(op, inflight, per_task)?])?;
    let _hold = room_for(op, budget, hold)?;
    let cancel = exec.pool.cancel_hook();
    let dq_lens: Vec<usize> = (0..tasks)
        .map(|task| {
            let c = task % chunks;
            ((cuts[c + 1] * bq).min(g.q_len) - cuts[c] * bq) * dim
        })
        .collect();
    let rep = g.rep();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    let partials = fill_parts(
        exec,
        g.work(),
        scoped::cut(grad_q, &dq_lens)?,
        |task, dq| {
            let (plane, c) = (task / chunks, task % chunks);
            let (b_idx, h_idx) = (plane / g.heads, plane % g.heads);
            let len = g.len_of(extras.key_lens, b_idx);
            let Some((klo, khi)) = chunk_key_range(&g, len, &cuts, c, bq) else {
                return Ok::<(usize, Vec<f32>, Vec<f32>), OjasError>((0, Vec::new(), Vec::new()));
            };
            let (first, last) = (cuts[c], cuts[c + 1]);
            let row0 = first * bq;
            let base = plane * q_stride;
            let kv_plane = b_idx * g.kv_heads + h_idx / rep;
            let kv_base = kv_plane * kv_stride;
            let sx = flash::fast(&inner);
            let mut dk = vec![0.0f32; (khi - klo) * dim];
            let mut dv = vec![0.0f32; (khi - klo) * dim];
            for b_blk in first..last {
                cancel()?;
                let qb = b_blk * bq;
                let nq = bq.min(g.q_len - qb);
                let Some((lo, hi)) = block_key_range(&g, len, qb, nq) else {
                    continue;
                };
                let w = hi - lo;
                let span = kv_base + lo * dim..kv_base + hi * dim;
                let qm = flash::rows_of(q, base, qb, nq, dim);
                let gm = flash::rows_of(grad_y, base, qb, nq, dim);
                let km = Mat::row_major(&k[span.clone()], w, dim);
                let vm = Mat::row_major(&v[span], w, dim);
                let lse_rows = plane * g.q_len + qb..plane * g.q_len + qb + nq;
                let mut p = gemm(op, sx, &qm, &km.t())?;
                fast_probs_from_lse(
                    op,
                    &mut p,
                    &g,
                    extras,
                    (b_idx, h_idx),
                    len,
                    qb,
                    lo,
                    &lse[lse_rows],
                )?;
                let mut ds = gemm(op, sx, &gm, &vm.t())?;
                fast_score_grads(op, &p, &mut ds, nq, &g, len, qb, lo)?;
                let pm = Mat::row_major(&p, nq, w);
                let dsm = Mat::row_major(&ds, nq, w);
                let dq_rows = (qb - row0) * dim..(qb + nq - row0) * dim;
                let block_dq = gemm(op, sx, &dsm, &km)?;
                dq.get_mut(dq_rows)
                    .filter(|r| r.len() == block_dq.len())
                    .ok_or_else(|| shape(op, "attention dQ block does not match its rows"))?
                    .copy_from_slice(&block_dq);
                let at = (lo - klo) * dim..(hi - klo) * dim;
                flash::add_into(&mut dk[at.clone()], &gemm(op, sx, &dsm.t(), &qm)?);
                flash::add_into(&mut dv[at], &gemm(op, sx, &pm.t(), &gm)?);
            }
            Ok((klo, dk, dv))
        },
    )?;
    // Fixed-order reduction: task = plane * chunks + c visits query heads in
    // increasing order and chunks in ascending order.
    for (task, (klo, dk, dv)) in partials.into_iter().enumerate() {
        if dk.is_empty() {
            continue;
        }
        let plane = task / chunks;
        let (b_idx, h_idx) = (plane / g.heads, plane % g.heads);
        let kv_plane = b_idx * g.kv_heads + h_idx / rep;
        let base = kv_plane * kv_stride + klo * dim;
        flash::add_into(&mut grad_k[base..base + dk.len()], &dk);
        flash::add_into(&mut grad_v[base..base + dv.len()], &dv);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fast_probs_from_lse(
    op: &'static str,
    s: &mut [f32],
    g: &Geom,
    extras: Extras<'_>,
    (b_idx, h_idx): (usize, usize),
    len: usize,
    qb: usize,
    lo: usize,
    lse: &[f32],
) -> Result<(), OjasError> {
    let c = std::f32::consts::LOG2_E;
    let width = s.len() / lse.len().max(1);
    for (i, (row, &l)) in s.chunks_exact_mut(width).zip(lse).enumerate() {
        let qi = qb + i;
        let keys = g.keys(len, qi);
        if keys.is_empty() {
            row.fill(0.0);
            continue;
        }
        if !l.is_finite() {
            return Err(nonfinite(op));
        }
        let span = keys.start - lo..keys.end - lo;
        if let Some(bias_row) = g.bias_row(extras.bias, b_idx, h_idx, qi) {
            for (slot, &bval) in row[span.clone()].iter_mut().zip(&bias_row[keys.clone()]) {
                *slot = *slot * g.scale + bval;
            }
        } else {
            for slot in &mut row[span.clone()] {
                *slot *= g.scale;
            }
        }
        let max = flash::max_finite(&row[span.clone()]).ok_or_else(|| nonfinite(op))?;
        let off = -(max * c);
        exp2_affine(&mut row[span.clone()], c, off);
        let corr = (-f64::from(l) * std::f64::consts::LOG2_E - f64::from(off)).exp2() as f32;
        for p in &mut row[span.clone()] {
            *p *= corr;
        }
        row[..span.start].fill(0.0);
        row[span.end..].fill(0.0);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fast_score_grads(
    op: &'static str,
    p: &[f32],
    dp: &mut [f32],
    nq: usize,
    g: &Geom,
    len: usize,
    qb: usize,
    lo: usize,
) -> Result<(), OjasError> {
    let width = (p.len() / nq.max(1)).max(1);
    for (i, (p_row, d_row)) in p
        .chunks_exact(width)
        .zip(dp.chunks_exact_mut(width))
        .enumerate()
    {
        let qi = qb + i;
        let keys = g.keys(len, qi);
        if keys.is_empty() {
            d_row.fill(0.0);
            continue;
        }
        let span = keys.start - lo..keys.end - lo;
        let delta = flash::dot8(&p_row[span.clone()], &d_row[span.clone()]);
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

/// Deterministic chunked fallback backward for `Numerics::Fast` general
/// attention when `batch * kv_heads < threads`: splits across query heads and
/// query chunks, charging partial scratch to `Budget` and reducing in fixed
/// ascending chunk and increasing query-head order.
#[allow(clippy::too_many_arguments)]
fn chunked_backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k, v, out, lse, grad_y]: [&[f32]; 6],
    extras: Extras<'_>,
    g: Geom,
    [grad_q, grad_k, grad_v]: Grads<'_>,
) -> Result<(), OjasError> {
    let planes = g.batch * g.heads;
    let dim = g.dim;
    let chunks = flash::CHUNKS.min(g.q_len).max(1);
    let cuts = even_cuts(g.q_len, chunks);
    let active_cuts: Vec<Range<usize>> = cuts
        .windows(2)
        .filter(|w| w[0] < w[1])
        .map(|w| w[0]..w[1])
        .collect();
    let chunks = active_cuts.len();
    let tasks = planes * chunks;
    let inflight = in_flight(exec, g.work(), tasks);
    let per_task = flash::mul(op, g.kv_len, 2)?;
    let mut partial_rows = 0usize;
    for b_idx in 0..g.batch {
        let len = g.len_of(extras.key_lens, b_idx);
        let mut batch_rows = 0usize;
        for rows in &active_cuts {
            if let Some((klo, khi)) = block_key_range(&g, len, rows.start, rows.len()) {
                batch_rows = batch_rows
                    .checked_add(khi - klo)
                    .ok_or_else(|| scratch_overflow(op))?;
            }
        }
        partial_rows = partial_rows
            .checked_add(flash::mul(op, g.heads, batch_rows)?)
            .ok_or_else(|| scratch_overflow(op))?;
    }
    let partials_words = flash::mul(op, partial_rows, 2 * dim)?;
    let hold = flash::sum(op, &[partials_words, flash::mul(op, inflight, per_task)?])?;
    let _hold = room_for(op, budget, hold)?;
    let cancel = exec.pool.cancel_hook();
    let dq_lens: Vec<usize> = (0..tasks)
        .map(|task| active_cuts[task % chunks].len() * dim)
        .collect();
    let rep = g.rep();
    let (q_stride, kv_stride) = (g.q_plane_len(), g.kv_plane_len());
    let partials = fill_parts(
        exec,
        g.work(),
        scoped::cut(grad_q, &dq_lens)?,
        |task, dq| {
            let (plane, c) = (task / chunks, task % chunks);
            let (b_idx, h_idx) = (plane / g.heads, plane % g.heads);
            let rows = active_cuts[c].clone();
            let len = g.len_of(extras.key_lens, b_idx);
            let Some((klo, khi)) = block_key_range(&g, len, rows.start, rows.len()) else {
                return Ok::<(usize, Vec<f32>, Vec<f32>), OjasError>((0, Vec::new(), Vec::new()));
            };
            let span = plane * q_stride..(plane + 1) * q_stride;
            let kv_plane = b_idx * g.kv_heads + h_idx / rep;
            let kv_span = kv_plane * kv_stride..(kv_plane + 1) * kv_stride;
            let mut dk = vec![0.0f32; (khi - klo) * dim];
            let mut dv = vec![0.0f32; (khi - klo) * dim];
            backward_head_rows_general(
                op,
                [
                    &q[span.clone()],
                    &k[kv_span.clone()],
                    &v[kv_span],
                    &out[span.clone()],
                    &lse[plane * g.q_len..(plane + 1) * g.q_len],
                    &grad_y[span],
                ],
                extras,
                (b_idx, h_idx),
                rows,
                klo,
                &g,
                cancel.as_ref(),
                [dq, &mut dk, &mut dv],
            )?;
            Ok((klo, dk, dv))
        },
    )?;
    for (task, (klo, dk, dv)) in partials.into_iter().enumerate() {
        if dk.is_empty() {
            continue;
        }
        let plane = task / chunks;
        let (b_idx, h_idx) = (plane / g.heads, plane % g.heads);
        let kv_plane = b_idx * g.kv_heads + h_idx / rep;
        let base = kv_plane * kv_stride + klo * dim;
        flash::add_into(&mut grad_k[base..base + dk.len()], &dk);
        flash::add_into(&mut grad_v[base..base + dv.len()], &dv);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn backward_head_rows_general(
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
    let len = g.len_of(extras.key_lens, b);
    let mut probs = vec![0.0f32; g.kv_len];
    let mut dprobs = vec![0.0f32; g.kv_len];
    for i in rows.clone() {
        cancel()?;
        let keys = g.keys(len, i);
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
        for j in keys.clone() {
            let mut score = dot_up(q_row, row(k, j, dim)) * scale;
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
        let local = i - rows.start;
        for j in keys {
            let p = probs[j];
            let coef = scale * (p * (dprobs[j] - expected));
            saxpy_up(
                &mut grad_q[local * dim..(local + 1) * dim],
                row(k, j, dim),
                coef,
            );
            let kj = j - klo;
            saxpy_up(&mut grad_k[kj * dim..(kj + 1) * dim], q_row, coef);
            saxpy_up(&mut grad_v[kj * dim..(kj + 1) * dim], gy_row, p);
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
                    let keys = g.keys(len, i);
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
                    for j in keys.clone() {
                        let mut score = dot_up(q_row, row(kh, j, g.dim)) * g.scale;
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
                        part[target * g.kv_len + j] += probs[j] * (dprobs[j] - expected);
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}
