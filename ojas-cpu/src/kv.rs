//! KV-cache attention and cache writes, for decode and for prefill onto a
//! non-empty cache.
//!
//! Caches are time-major `[B, Tcap, Hkv, D]` rings: position `j` is slot
//! `j % Tcap`. Only the slots of positions some query reads are touched:
//! they are checked for NaN and infinity and read in place, and every other
//! slot is never read, so a cache's unused capacity may hold anything.
//! Query `i` of `Tq` sits at position `p = kv_len - Tq + i` and attends to
//! positions [`KvDims::visible`] (`0..=p`, or the last `window` of them),
//! oldest first; head `h` reads KV head `h / (H / Hkv)`.
//!
//! Each query row runs the per-row kernel of `causal_sdpa_forward`
//! ([`score_range`], [`softmax_range`], [`mix_values`]): scores sum the
//! head dimension from 0, the softmax sums keys from 0, and the value mix
//! adds keys from 0. With `kv_len == Tq` and `H == Hkv` the result is
//! therefore `causal_sdpa_forward`'s (under the same window) whenever that
//! op runs its per-row kernel, which is always under `Numerics::Exact`
//! (Fast switches to a blocked kernel above 256 positions; this op does
//! not).

use std::ops::Range;
use std::sync::Arc;

use ojas_core::backend_contract::{sdpa_scale, window_start};
use ojas_core::shapes::{
    cached_attention_dims, cached_attention_masked_dims, cached_attention_with_bias_dims,
    kv_cache_write_dims, paged_attention_dims, paged_kv_cache_write_dims,
    paged_kv_copy_blocks_dims, KvDims,
};
use ojas_core::{
    bf16_to_f32, exp_exact, f32_to_bf16, f32_to_fp8_e4m3, fp8_e4m3_is_finite, fp8_e4m3_to_f32,
    AttentionMask, Budget, DType, OjasError, Tensor,
};

use crate::attn::{mix_values, saxpy_up, scaled_dot, score_rows, softmax_range, TASK_WORK};
use crate::pool::Exec;
use crate::validate::{
    all_finite, bool_values, check_f32, fill_out, nonfinite, product, room_for, shape, Shared,
};

/// The cache slots holding `positions`, as at most two runs of slots
/// (`positions` wraps the ring at most once: it is no longer than
/// `capacity`, which [`cached_attention_dims`] checked).
fn slot_runs(positions: Range<usize>, capacity: usize) -> [Range<usize>; 2] {
    let first = positions.start % capacity;
    let len = positions.len();
    let head = len.min(capacity - first);
    [first..first + head, 0..len - head]
}

/// Floats of cache a [`check_read_slots`] task scans at least; below two
/// of these the scan stays on the calling thread.
const SCAN_PIECE: usize = 1 << 17;

/// Check the slots of every position some query reads, in every batch of
/// both caches, finite in place. The runs are contiguous, so they are cut
/// into pieces of at least [`SCAN_PIECE`] floats and scanned on the pool.
fn check_read_slots(
    op: &'static str,
    exec: Exec<'_>,
    caches: [&Shared; 2],
    dims: &KvDims,
    kv_len: usize,
) -> Result<(), OjasError> {
    let step = product(op, &[dims.kv_heads, dims.head_dim])?;
    let per_batch = product(op, &[dims.capacity, step])?;
    let read = dims.visible(kv_len, 0).start..kv_len;
    let mut runs = Vec::new();
    for (cache, values) in caches.iter().enumerate() {
        let len = values.values()?.len();
        for b in 0..dims.batch {
            for run in slot_runs(read.clone(), dims.capacity) {
                let start = b * per_batch + run.start * step;
                let end = start + run.len() * step;
                if end > len {
                    return Err(OjasError::OutOfRange {
                        op,
                        detail: format!("cache window {len} is shorter than its shape"),
                    });
                }
                runs.push((cache, start..end));
            }
        }
    }
    let total: usize = runs.iter().map(|(_, run)| run.len()).sum();
    let piece = (total / (2 * exec.pool.threads()).max(1)).max(SCAN_PIECE);
    let pieces: Vec<(usize, Range<usize>)> = runs
        .into_iter()
        .flat_map(|(cache, run)| {
            (run.start..run.end)
                .step_by(piece)
                .map(move |at| (cache, at..(at + piece).min(run.end)))
        })
        .collect();
    let caches = [caches[0].clone(), caches[1].clone()];
    let pieces = Arc::new(pieces);
    let count = pieces.len();
    let finite = exec.map(count, total, 2 * SCAN_PIECE, move |i| {
        let (cache, ref run) = pieces[i];
        Ok::<_, OjasError>(all_finite(&caches[cache].values()?[run.clone()]))
    })?;
    for ok in finite {
        if !ok? {
            return Err(nonfinite(op));
        }
    }
    Ok(())
}

/// [`ojas_core::BackendModule::cached_attention_forward`] on the CPU: the
/// `[B, Tq, H, D]` output as a new tensor. Each head's rows are computed on
/// the pool, reading the cache in place (nothing is repacked), then copied
/// once into the output tensor ([`fill_out`]).
pub(crate) fn cached_attention_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k_cache, v_cache]: [&Tensor; 3],
    kv_len: usize,
    window: Option<usize>,
) -> Result<Tensor, OjasError> {
    let dims = cached_attention_dims(q, k_cache, v_cache, kv_len, window)?;
    check_f32(op, q)?;
    if k_cache.dtype() != DType::F32 {
        return cached_attention_low_prec(op, budget, [q, k_cache, v_cache], dims, kv_len);
    }
    let operands = [
        Shared::new(op, q)?,
        Shared::new(op, k_cache)?,
        Shared::new(op, v_cache)?,
    ];
    check_read_slots(op, exec, [&operands[1], &operands[2]], &dims, kv_len)?;
    let KvDims {
        batch,
        new: tq,
        heads,
        head_dim: d,
        ..
    } = dims;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let out_len = product(op, &[batch, tq, heads, d])?;
    let tasks = batch * heads;
    let inflight = if exec.pool.threads() <= 1 {
        1
    } else {
        tasks.min(exec.pool.threads())
    };
    // The per-head output parts (as large as the output, live while it is
    // assembled), and two rows as long as the widest query's keys per
    // running task.
    let keys = dims.visible(kv_len, tq - 1).len();
    let work = out_len
        .checked_add(product(op, &[inflight, 2, keys])?)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "cached attention scratch length overflows".to_string(),
        })?;
    // `q` and the cache prefixes were scanned above; tasks read them in place.
    fill_out(op, budget, exec, q.shape(), |out| {
        if out.len() != out_len {
            return Err(shape(
                op,
                format!("cached attention output {} != {out_len}", out.len()),
            ));
        }
        let _scratch = room_for(op, budget, work)?;
        attend(op, exec, operands, dims, kv_len, scale, out)
    })
}

/// [`ojas_core::BackendModule::cached_attention_masked_forward`] on the CPU.
pub(crate) fn cached_attention_masked_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k_cache, v_cache]: [&Tensor; 3],
    kv_len: usize,
    window: Option<usize>,
    mask: Option<&Tensor>,
) -> Result<Tensor, OjasError> {
    let (dims, mask_dims) =
        cached_attention_masked_dims(q, k_cache, v_cache, kv_len, window, mask)?;
    let Some(mask_t) = mask else {
        return cached_attention_forward(op, budget, exec, [q, k_cache, v_cache], kv_len, window);
    };
    let mask_shape = mask_dims.expect("mask_dims when mask is Some");
    let mask_bytes = bool_values(op, mask_t)?;
    check_f32(op, q)?;
    if k_cache.dtype() != DType::F32 {
        return cached_attention_masked_low_prec(
            op,
            budget,
            [q, k_cache, v_cache],
            dims,
            kv_len,
            mask_bytes,
            mask_shape,
        );
    }
    let operands = [
        Shared::new(op, q)?,
        Shared::new(op, k_cache)?,
        Shared::new(op, v_cache)?,
    ];
    check_read_slots(op, exec, [&operands[1], &operands[2]], &dims, kv_len)?;
    let KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim: d,
        ..
    } = dims;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let out_len = product(op, &[batch, tq, heads, d])?;
    let tasks = batch * heads;
    let inflight = if exec.pool.threads() <= 1 {
        1
    } else {
        tasks.min(exec.pool.threads())
    };
    let widest = dims.visible(kv_len, tq - 1).len();
    let work = out_len
        .checked_add(product(op, &[inflight, 2, widest])?)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "cached attention scratch length overflows".to_string(),
        })?;
    let mask_arc: Arc<[u8]> = Arc::from(mask_bytes);
    fill_out(op, budget, exec, q.shape(), |out| {
        if out.len() != out_len {
            return Err(shape(
                op,
                format!("cached attention output {} != {out_len}", out.len()),
            ));
        }
        let _scratch = room_for(op, budget, work)?;
        let group = heads / kv_heads;
        let stride = kv_heads * d;
        let work_units = tasks
            .saturating_mul(tq)
            .saturating_mul(widest)
            .saturating_mul(d);
        let cancel = exec.pool.cancel_hook();
        let [qv, kv, vv] = operands;
        let parts = exec.map(tasks, work_units, TASK_WORK / 8, {
            let cancel = Arc::clone(&cancel);
            let mask_arc = Arc::clone(&mask_arc);
            move |task| {
                cancel()?;
                let (q_vals, kb, vb) = (qv.values()?, kv.values()?, vv.values()?);
                let (b, h) = (task / heads, task % heads);
                let base = (b * capacity * kv_heads + h / group) * d;
                let span = (capacity - 1) * stride + d;
                let (kh, vh) = (&kb[base..base + span], &vb[base..base + span]);
                let mut scores = vec![0.0f32; widest];
                let mut probs = vec![0.0f32; widest];
                let mut out_head = vec![0.0f32; tq * d];
                let mb = if mask_shape.batch == 1 { 0 } else { b };
                let mh = if mask_shape.heads == 1 { 0 } else { h };
                let mplane = mb * mask_shape.heads + mh;
                for i in 0..tq {
                    cancel()?;
                    let seen = dims.visible(kv_len, i);
                    let qs = ((b * tq + i) * heads + h) * d;
                    let q_row = &q_vals[qs..qs + d];
                    let mq = if mask_shape.queries == 1 { 0 } else { i };
                    let mrow_off = (mplane * mask_shape.queries + mq) * kv_len;
                    let mrow = &mask_arc[mrow_off..mrow_off + kv_len];
                    let mut max_s = f32::NEG_INFINITY;
                    let mut any_visible = false;
                    for (pos_idx, j) in seen.clone().enumerate() {
                        if mrow[j] == 0 {
                            continue;
                        }
                        any_visible = true;
                        let slot = j % capacity;
                        let k_row = &kh[slot * stride..slot * stride + d];
                        let sc = scaled_dot(q_row, k_row, scale);
                        if !sc.is_finite() {
                            return Err(nonfinite(op));
                        }
                        scores[pos_idx] = sc;
                        max_s = max_s.max(sc);
                    }
                    if !any_visible {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    for (pos_idx, j) in seen.clone().enumerate() {
                        if mrow[j] == 0 {
                            continue;
                        }
                        let e = exp_exact(scores[pos_idx] - max_s);
                        probs[pos_idx] = e;
                        sum += e;
                    }
                    if !(sum.is_finite() && sum > 0.0) {
                        return Err(nonfinite(op));
                    }
                    let out_row = &mut out_head[i * d..(i + 1) * d];
                    for (pos_idx, j) in seen.enumerate() {
                        if mrow[j] == 0 {
                            continue;
                        }
                        let slot = j % capacity;
                        let v_row = &vh[slot * stride..slot * stride + d];
                        saxpy_up(out_row, v_row, probs[pos_idx] / sum);
                    }
                }
                Ok::<_, OjasError>(out_head)
            }
        })?;
        for (task, part) in parts.into_iter().enumerate() {
            let part = part?;
            let (b, h) = (task / heads, task % heads);
            for i in 0..tq {
                let dst = ((b * tq + i) * heads + h) * d;
                out[dst..dst + d].copy_from_slice(&part[i * d..(i + 1) * d]);
            }
        }
        Ok(())
    })
}

fn cached_attention_masked_low_prec(
    op: &'static str,
    budget: &Budget,
    [q, k_cache, v_cache]: [&Tensor; 3],
    dims: KvDims,
    kv_len: usize,
    mask_bytes: &[u8],
    mask_shape: AttentionMask,
) -> Result<Tensor, OjasError> {
    let KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim: d,
        ..
    } = dims;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let qv = q.f32_slice()?;
    let kv = KvReadView::from_tensor(op, k_cache)?;
    let vv = KvReadView::from_tensor(op, v_cache)?;
    let group = heads / kv_heads;
    let stride = kv_heads * d;
    let widest = dims.visible(kv_len, tq - 1).len();
    let mut out = Tensor::zeros(q.shape(), DType::F32, budget)?;
    let dst = out.f32_slice_mut()?;
    let mut scores = vec![0.0f32; widest];
    let mut probs = vec![0.0f32; widest];

    for b in 0..batch {
        let mb = if mask_shape.batch == 1 { 0 } else { b };
        for h in 0..heads {
            let kvh = h / group;
            let head_base = (b * capacity * kv_heads + kvh) * d;
            let mh = if mask_shape.heads == 1 { 0 } else { h };
            let mplane = mb * mask_shape.heads + mh;
            for i in 0..tq {
                let seen = dims.visible(kv_len, i);
                let qs = ((b * tq + i) * heads + h) * d;
                let q_row = &qv[qs..qs + d];
                let mq = if mask_shape.queries == 1 { 0 } else { i };
                let mrow = &mask_bytes[(mplane * mask_shape.queries + mq) * kv_len..][..kv_len];
                let mut max_s = f32::NEG_INFINITY;
                let mut any_visible = false;
                for (pos_idx, j) in seen.clone().enumerate() {
                    if mrow[j] == 0 {
                        continue;
                    }
                    any_visible = true;
                    let kb = head_base + (j % capacity) * stride;
                    let mut dot = 0.0f32;
                    for (c, &qc) in q_row.iter().enumerate() {
                        dot += qc * kv.read_checked(op, kb + c)?;
                    }
                    let sc = if dot.is_finite() {
                        dot * scale
                    } else {
                        let mut dot64 = 0.0f64;
                        for (c, &qc) in q_row.iter().enumerate() {
                            dot64 += f64::from(qc) * f64::from(kv.read_checked(op, kb + c)?);
                        }
                        (dot64 * f64::from(scale)) as f32
                    };
                    if !sc.is_finite() {
                        return Err(nonfinite(op));
                    }
                    scores[pos_idx] = sc;
                    max_s = max_s.max(sc);
                }
                if !any_visible {
                    continue;
                }
                let mut sum = 0.0f32;
                for (pos_idx, j) in seen.clone().enumerate() {
                    if mrow[j] == 0 {
                        continue;
                    }
                    let e = exp_exact(scores[pos_idx] - max_s);
                    probs[pos_idx] = e;
                    sum += e;
                }
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(nonfinite(op));
                }
                let out_row = &mut dst[qs..qs + d];
                out_row.fill(0.0);
                for (pos_idx, j) in seen.enumerate() {
                    if mrow[j] == 0 {
                        continue;
                    }
                    let vb = head_base + (j % capacity) * stride;
                    let p = probs[pos_idx] / sum;
                    for (c, out_c) in out_row.iter_mut().enumerate() {
                        *out_c += p * vv.read_checked(op, vb + c)?;
                    }
                }
                if !all_finite(out_row) {
                    return Err(nonfinite(op));
                }
            }
        }
    }
    Ok(out)
}

/// [`ojas_core::BackendModule::cached_attention_forward_with_bias`] on the CPU:
/// prefix-cached attention with an optional 4D additive float bias mask
/// `[Bb, Hb, Tqb, kv_len]` broadcasting to `[B, H, Tq, kv_len]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_forward_with_bias(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k_cache, v_cache]: [&Tensor; 3],
    kv_len: usize,
    window: Option<usize>,
    bias: Option<&Tensor>,
    allow_neg_inf_bias: bool,
) -> Result<Tensor, OjasError> {
    let (dims, bias_dims) =
        cached_attention_with_bias_dims(q, k_cache, v_cache, kv_len, window, bias)?;
    let (Some(bias_tensor), Some(bias_shape)) = (bias, bias_dims) else {
        return cached_attention_forward(op, budget, exec, [q, k_cache, v_cache], kv_len, window);
    };
    check_f32(op, q)?;
    let bias_wide =
        crate::validate::bias_operand(op, exec, budget, bias_tensor, allow_neg_inf_bias)?;
    let bias_vals = bias_wide.values();
    let KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim: d,
        ..
    } = dims;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let qv = q.f32_slice()?;
    let kv = KvReadView::from_tensor(op, k_cache)?;
    let vv = KvReadView::from_tensor(op, v_cache)?;
    let group = heads / kv_heads;
    let stride = kv_heads * d;
    let widest = dims.visible(kv_len, tq - 1).len();
    let mut out = Tensor::zeros(q.shape(), DType::F32, budget)?;
    let dst = out.f32_slice_mut()?;
    let mut scores = vec![0.0f32; widest];
    let mut probs = vec![0.0f32; widest];
    let pick = |extent: usize, at: usize| if extent == 1 { 0 } else { at };

    for b in 0..batch {
        for h in 0..heads {
            let kvh = h / group;
            let head_base = (b * capacity * kv_heads + kvh) * d;
            let bias_plane =
                pick(bias_shape.batch, b) * bias_shape.heads + pick(bias_shape.heads, h);
            for i in 0..tq {
                let seen = dims.visible(kv_len, i);
                let n = seen.len();
                let qs = ((b * tq + i) * heads + h) * d;
                let q_row = &qv[qs..qs + d];
                let brow_off =
                    (bias_plane * bias_shape.queries + pick(bias_shape.queries, i)) * kv_len;
                let brow = &bias_vals[brow_off..brow_off + kv_len];
                let mut max_s = f32::NEG_INFINITY;
                let mut any = false;
                for (pos_idx, j) in seen.clone().enumerate() {
                    let slot = j % capacity;
                    let k_off = head_base + slot * stride;
                    let mut dot = 0.0f32;
                    for (c, &q_val) in q_row.iter().enumerate() {
                        let k_val = kv.read_checked(op, k_off + c)?;
                        dot += q_val * k_val;
                    }
                    let bv = brow[j];
                    if allow_neg_inf_bias && bv == f32::NEG_INFINITY {
                        scores[pos_idx] = f32::NEG_INFINITY;
                        continue;
                    }
                    let s = dot * scale + bv;
                    if !s.is_finite() {
                        return Err(nonfinite(op));
                    }
                    scores[pos_idx] = s;
                    if !any || s > max_s {
                        max_s = s;
                        any = true;
                    }
                }
                if !any {
                    // Check v slots for finiteness on visible positions even if all masked.
                    for j in seen.clone() {
                        let slot = j % capacity;
                        let v_off = head_base + slot * stride;
                        for c in 0..d {
                            let _ = vv.read_checked(op, v_off + c)?;
                        }
                    }
                    continue;
                }
                let mut sum = 0.0f32;
                for pos_idx in 0..n {
                    let s = scores[pos_idx];
                    if s == f32::NEG_INFINITY {
                        probs[pos_idx] = 0.0;
                    } else {
                        let w = exp_exact(s - max_s);
                        probs[pos_idx] = w;
                        sum += w;
                    }
                }
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(nonfinite(op));
                }
                for pos_idx in 0..n {
                    if scores[pos_idx] != f32::NEG_INFINITY {
                        probs[pos_idx] /= sum;
                    }
                }
                let out_row = &mut dst[qs..qs + d];
                for (pos_idx, j) in seen.enumerate() {
                    let slot = j % capacity;
                    let v_off = head_base + slot * stride;
                    if scores[pos_idx] == f32::NEG_INFINITY {
                        for c in 0..d {
                            let _ = vv.read_checked(op, v_off + c)?;
                        }
                        continue;
                    }
                    let p = probs[pos_idx];
                    for (c, out_slot) in out_row.iter_mut().enumerate() {
                        let v_val = vv.read_checked(op, v_off + c)?;
                        *out_slot += p * v_val;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The heads of [`cached_attention_forward`], each copied into its rows of
/// `out` (`[B, Tq, H, D]`), on the pool from `TASK_WORK / 8` units: a decode
/// step's heads past about 170 positions at nanolab's 12 x 64. The tasks
/// are `'static`, so nothing is spawned. Key and value `j` of a head
/// are read where the time-major ring holds them, slot `j % Tcap`, rows
/// `kv_heads * D` apart; a query's keys are scored and mixed oldest first,
/// one run of slots at a time.
fn attend(
    op: &'static str,
    exec: Exec<'_>,
    [qv, kv, vv]: [Shared; 3],
    dims: KvDims,
    kv_len: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<(), OjasError> {
    let KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim: d,
        ..
    } = dims;
    let tasks = batch * heads;
    let group = heads / kv_heads;
    let stride = kv_heads * d;
    let widest = dims.visible(kv_len, tq - 1).len();
    let work_units = tasks
        .saturating_mul(tq)
        .saturating_mul(widest)
        .saturating_mul(d);
    let cancel = exec.pool.cancel_hook();
    let parts = exec.map(tasks, work_units, TASK_WORK / 8, {
        let cancel = Arc::clone(&cancel);
        move |task| {
            cancel()?;
            let (q, kb, vb) = (qv.values()?, kv.values()?, vv.values()?);
            let (b, h) = (task / heads, task % heads);
            // Head `h`'s keys and values: slot 0's row, then every `stride`.
            let base = (b * capacity * kv_heads + h / group) * d;
            let span = (capacity - 1) * stride + d;
            let (kh, vh) = (&kb[base..base + span], &vb[base..base + span]);
            let mut scores = vec![0.0f32; widest];
            let mut probs = vec![0.0f32; widest];
            let mut out = vec![0.0f32; tq * d];
            for i in 0..tq {
                cancel()?;
                let seen = dims.visible(kv_len, i);
                let n = seen.len();
                let qs = ((b * tq + i) * heads + h) * d;
                let runs = slot_runs(seen, capacity);
                let mut at = 0;
                for run in runs.iter().filter(|r| !r.is_empty()) {
                    score_rows(
                        op,
                        &kh[run.start * stride..],
                        stride,
                        &q[qs..qs + d],
                        &mut scores[at..],
                        0..run.len(),
                        scale,
                    )?;
                    at += run.len();
                }
                softmax_range(op, &scores, &mut probs, 0..n)?;
                let mut at = 0;
                for run in runs.iter().filter(|r| !r.is_empty()) {
                    mix_values(
                        &mut out[i * d..(i + 1) * d],
                        &vh[run.start * stride..],
                        &probs[at..],
                        0..run.len(),
                        d,
                        stride,
                    );
                    at += run.len();
                }
            }
            Ok::<_, OjasError>(out)
        }
    })?;
    for (task, part) in parts.into_iter().enumerate() {
        let part = part?;
        let (b, h) = (task / heads, task % heads);
        for i in 0..tq {
            let dst = ((b * tq + i) * heads + h) * d;
            out[dst..dst + d].copy_from_slice(&part[i * d..(i + 1) * d]);
        }
    }
    Ok(())
}

/// [`ojas_core::BackendModule::kv_cache_write`] on the CPU: all-or-nothing.
///
/// Every check (shapes, a finite `src`, a uniquely owned host cache) runs
/// before the cache changes; the copy of `src` into its slots, which cannot
/// fail, is last. Position `at + t` goes to slot `(at + t) % Tcap`, in place:
/// each call moves `O(Tn)` values, not `O(Tcap)`. Every other slot keeps
/// its bits, NaN padding included.
pub(crate) fn kv_cache_write(
    op: &'static str,
    cache: &mut Tensor,
    src: &Tensor,
    at: usize,
) -> Result<(), OjasError> {
    let dims = kv_cache_write_dims(cache, src, at)?;
    let step = product(op, &[dims.kv_heads, dims.head_dim])?;
    let run = product(op, &[dims.new, step])?;
    match cache.dtype() {
        DType::F32 => {
            check_f32(op, src)?;
            let len = cache.num_elements()?;
            cache.ensure_writable_f32(len)?;
            let sv = src.f32_slice()?;
            let next = cache.f32_slice_mut()?;
            for b in 0..dims.batch {
                let mut from = b * run;
                for slots in slot_runs(at..at + dims.new, dims.capacity) {
                    let dst = (b * dims.capacity + slots.start) * step;
                    let n = slots.len() * step;
                    next[dst..dst + n].copy_from_slice(&sv[from..from + n]);
                    from += n;
                }
            }
            Ok(())
        }
        DType::Bf16 => {
            let src_bits: Vec<u16> = read_src_as_bf16(op, src)?;
            let next = cache.bf16_slice_mut()?;
            for b in 0..dims.batch {
                let mut from = b * run;
                for slots in slot_runs(at..at + dims.new, dims.capacity) {
                    let dst = (b * dims.capacity + slots.start) * step;
                    let n = slots.len() * step;
                    next[dst..dst + n].copy_from_slice(&src_bits[from..from + n]);
                    from += n;
                }
            }
            Ok(())
        }
        DType::Fp8E4M3 => {
            let src_bytes: Vec<u8> = read_src_as_fp8(op, src)?;
            let next = cache.fp8_slice_mut()?;
            for b in 0..dims.batch {
                let mut from = b * run;
                for slots in slot_runs(at..at + dims.new, dims.capacity) {
                    let dst = (b * dims.capacity + slots.start) * step;
                    let n = slots.len() * step;
                    next[dst..dst + n].copy_from_slice(&src_bytes[from..from + n]);
                    from += n;
                }
            }
            Ok(())
        }
        other => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: other,
        }),
    }
}

fn bf16_is_finite(bits: u16) -> bool {
    bits & 0x7F80 != 0x7F80
}

fn read_src_as_bf16(op: &'static str, src: &Tensor) -> Result<Vec<u16>, OjasError> {
    match src.dtype() {
        DType::F32 => {
            check_f32(op, src)?;
            Ok(src.f32_slice()?.iter().map(|&v| f32_to_bf16(v)).collect())
        }
        DType::Bf16 => {
            let s = src.bf16_slice()?;
            if s.iter().any(|&b| !bf16_is_finite(b)) {
                return Err(nonfinite(op));
            }
            Ok(s.to_vec())
        }
        got => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got,
        }),
    }
}

fn read_src_as_fp8(op: &'static str, src: &Tensor) -> Result<Vec<u8>, OjasError> {
    match src.dtype() {
        DType::F32 => {
            check_f32(op, src)?;
            Ok(src
                .f32_slice()?
                .iter()
                .map(|&v| f32_to_fp8_e4m3(v))
                .collect())
        }
        DType::Fp8E4M3 => {
            let s = src.fp8_slice()?;
            if s.iter().any(|&b| !fp8_e4m3_is_finite(b)) {
                return Err(nonfinite(op));
            }
            Ok(s.to_vec())
        }
        got => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got,
        }),
    }
}

enum KvReadView<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u16]),
    Fp8(&'a [u8]),
}

impl<'a> KvReadView<'a> {
    fn from_tensor(op: &'static str, t: &'a Tensor) -> Result<Self, OjasError> {
        match t.dtype() {
            DType::F32 => Ok(KvReadView::F32(t.f32_slice()?)),
            DType::Bf16 => Ok(KvReadView::Bf16(t.bf16_slice()?)),
            DType::Fp8E4M3 => Ok(KvReadView::Fp8(t.fp8_slice()?)),
            got => Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got,
            }),
        }
    }

    #[inline]
    fn read_checked(&self, op: &'static str, idx: usize) -> Result<f32, OjasError> {
        let v = match self {
            KvReadView::F32(s) => s[idx],
            KvReadView::Bf16(s) => {
                let b = s[idx];
                if !bf16_is_finite(b) {
                    return Err(nonfinite(op));
                }
                bf16_to_f32(b)
            }
            KvReadView::Fp8(s) => {
                let b = s[idx];
                if !fp8_e4m3_is_finite(b) {
                    return Err(nonfinite(op));
                }
                fp8_e4m3_to_f32(b)
            }
        };
        if !v.is_finite() {
            return Err(nonfinite(op));
        }
        Ok(v)
    }
}

/// Low-precision (`Bf16` or `Fp8E4m3`) cached attention on the CPU.
fn cached_attention_low_prec(
    op: &'static str,
    budget: &Budget,
    [q, k_cache, v_cache]: [&Tensor; 3],
    dims: KvDims,
    kv_len: usize,
) -> Result<Tensor, OjasError> {
    let KvDims {
        batch,
        new: tq,
        capacity,
        heads,
        kv_heads,
        head_dim: d,
        ..
    } = dims;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let qv = q.f32_slice()?;
    let kv = KvReadView::from_tensor(op, k_cache)?;
    let vv = KvReadView::from_tensor(op, v_cache)?;
    let group = heads / kv_heads;
    let stride = kv_heads * d;
    let widest = dims.visible(kv_len, tq - 1).len();
    let mut out = Tensor::zeros(q.shape(), DType::F32, budget)?;
    let dst = out.f32_slice_mut()?;
    let mut scores = vec![0.0f32; widest];
    let mut probs = vec![0.0f32; widest];

    for b in 0..batch {
        for h in 0..heads {
            let kvh = h / group;
            let head_base = (b * capacity * kv_heads + kvh) * d;
            for i in 0..tq {
                let seen = dims.visible(kv_len, i);
                let n = seen.len();
                let qs = ((b * tq + i) * heads + h) * d;
                let q_row = &qv[qs..qs + d];
                for (pos_idx, j) in seen.clone().enumerate() {
                    let kb = head_base + (j % capacity) * stride;
                    let mut dot = 0.0f32;
                    for (c, &qc) in q_row.iter().enumerate() {
                        dot += qc * kv.read_checked(op, kb + c)?;
                    }
                    let sc = if dot.is_finite() {
                        dot * scale
                    } else {
                        let mut dot64 = 0.0f64;
                        for (c, &qc) in q_row.iter().enumerate() {
                            dot64 += f64::from(qc) * f64::from(kv.read_checked(op, kb + c)?);
                        }
                        (dot64 * f64::from(scale)) as f32
                    };
                    if !sc.is_finite() {
                        return Err(nonfinite(op));
                    }
                    scores[pos_idx] = sc;
                }
                softmax_range(op, &scores, &mut probs, 0..n)?;
                let out_row = &mut dst[qs..qs + d];
                out_row.fill(0.0);
                for (pos_idx, j) in seen.enumerate() {
                    let vb = head_base + (j % capacity) * stride;
                    let p = probs[pos_idx];
                    for (c, out_c) in out_row.iter_mut().enumerate() {
                        *out_c += p * vv.read_checked(op, vb + c)?;
                    }
                }
                if !all_finite(out_row) {
                    return Err(nonfinite(op));
                }
            }
        }
    }
    Ok(out)
}

/// [`ojas_core::BackendModule::paged_kv_cache_write`] on the CPU: all-or-nothing.
pub(crate) fn paged_kv_cache_write(
    op: &'static str,
    cache_pool: &mut Tensor,
    src: &Tensor,
    slot_mapping: &Tensor,
) -> Result<(), OjasError> {
    let dims = paged_kv_cache_write_dims(cache_pool, src, slot_mapping)?;
    let total_slots = dims.num_blocks * dims.block_size;
    let slots = slot_mapping.u32_slice()?;
    for (i, &s) in slots.iter().enumerate() {
        if (s as usize) >= total_slots {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("slot_mapping[{i}] = {s} >= total pool slots {total_slots}"),
            });
        }
    }
    let step = product(op, &[dims.kv_heads, dims.head_dim])?;
    match dims.cache_dtype {
        DType::F32 => {
            check_f32(op, src)?;
            let len = cache_pool.num_elements()?;
            cache_pool.ensure_writable_f32(len)?;
            let sv = src.f32_slice()?;
            let dst = cache_pool.f32_slice_mut()?;
            for (t, &slot) in slots.iter().enumerate() {
                let d0 = (slot as usize) * step;
                let s0 = t * step;
                dst[d0..d0 + step].copy_from_slice(&sv[s0..s0 + step]);
            }
            Ok(())
        }
        DType::Bf16 => {
            let sv = read_src_as_bf16(op, src)?;
            let dst = cache_pool.bf16_slice_mut()?;
            for (t, &slot) in slots.iter().enumerate() {
                let d0 = (slot as usize) * step;
                let s0 = t * step;
                dst[d0..d0 + step].copy_from_slice(&sv[s0..s0 + step]);
            }
            Ok(())
        }
        DType::Fp8E4M3 => {
            let sv = read_src_as_fp8(op, src)?;
            let dst = cache_pool.fp8_slice_mut()?;
            for (t, &slot) in slots.iter().enumerate() {
                let d0 = (slot as usize) * step;
                let s0 = t * step;
                dst[d0..d0 + step].copy_from_slice(&sv[s0..s0 + step]);
            }
            Ok(())
        }
        other => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: other,
        }),
    }
}

/// [`ojas_core::BackendModule::paged_kv_copy_blocks`] on the CPU: deterministic and all-or-nothing.
pub(crate) fn paged_kv_copy_blocks(
    op: &'static str,
    cache_pool: &mut Tensor,
    block_mapping: &Tensor,
) -> Result<(), OjasError> {
    let dims = paged_kv_copy_blocks_dims(cache_pool, block_mapping)?;
    let mapping = block_mapping.u32_slice()?;
    let mut dst_seen = std::collections::BTreeSet::new();
    let mut src_seen = std::collections::BTreeSet::new();
    for p in 0..dims.num_pairs {
        let src_blk = mapping[p * 2];
        let dst_blk = mapping[p * 2 + 1];
        if (src_blk as usize) >= dims.num_blocks {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "block_mapping[{p}, 0] = {src_blk} >= num_blocks {}",
                    dims.num_blocks
                ),
            });
        }
        if (dst_blk as usize) >= dims.num_blocks {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "block_mapping[{p}, 1] = {dst_blk} >= num_blocks {}",
                    dims.num_blocks
                ),
            });
        }
        if !dst_seen.insert(dst_blk) {
            return Err(OjasError::Shape {
                op,
                detail: format!("duplicate destination block {dst_blk} in block_mapping"),
            });
        }
        src_seen.insert(src_blk);
    }
    for &dst_blk in &dst_seen {
        if src_seen.contains(&dst_blk) {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "destination block {dst_blk} also appears as a source block in block_mapping"
                ),
            });
        }
    }
    let block_elems = product(op, &[dims.block_size, dims.kv_heads, dims.head_dim])?;
    match dims.cache_dtype {
        DType::F32 => {
            let len = cache_pool.num_elements()?;
            cache_pool.ensure_writable_f32(len)?;
            let data = cache_pool.f32_slice_mut()?;
            for p in 0..dims.num_pairs {
                let s0 = (mapping[p * 2] as usize) * block_elems;
                let d0 = (mapping[p * 2 + 1] as usize) * block_elems;
                data.copy_within(s0..s0 + block_elems, d0);
            }
            Ok(())
        }
        DType::Bf16 => {
            let data = cache_pool.bf16_slice_mut()?;
            for p in 0..dims.num_pairs {
                let s0 = (mapping[p * 2] as usize) * block_elems;
                let d0 = (mapping[p * 2 + 1] as usize) * block_elems;
                data.copy_within(s0..s0 + block_elems, d0);
            }
            Ok(())
        }
        DType::Fp8E4M3 => {
            let data = cache_pool.fp8_slice_mut()?;
            for p in 0..dims.num_pairs {
                let s0 = (mapping[p * 2] as usize) * block_elems;
                let d0 = (mapping[p * 2 + 1] as usize) * block_elems;
                data.copy_within(s0..s0 + block_elems, d0);
            }
            Ok(())
        }
        other => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: other,
        }),
    }
}

/// [`ojas_core::BackendModule::paged_attention_forward`] on the CPU: exact reference oracle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_attention_forward(
    op: &'static str,
    budget: &Budget,
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    query_offsets: &Tensor,
    window: Option<usize>,
) -> Result<Tensor, OjasError> {
    let dims = paged_attention_dims(
        q,
        k_pool,
        v_pool,
        block_tables,
        context_lens,
        query_offsets,
        window,
    )?;
    check_f32(op, q)?;
    let qv = q.f32_slice()?;
    let kv = KvReadView::from_tensor(op, k_pool)?;
    let vv = KvReadView::from_tensor(op, v_pool)?;
    let bt = block_tables.u32_slice()?;
    let cl = context_lens.u32_slice()?;
    let qo = query_offsets.u32_slice()?;

    // Validate query_offsets, context_lens, and block_tables before allocating output.
    if qo[0] != 0 || qo[dims.num_seqs] as usize != dims.total_q {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!(
                "query_offsets must start at 0 and end at total_q {}, got [{}..{}]",
                dims.total_q, qo[0], qo[dims.num_seqs]
            ),
        });
    }
    let mut max_ctx = 0usize;
    for s in 0..dims.num_seqs {
        let q_start = qo[s] as usize;
        let q_end = qo[s + 1] as usize;
        if q_end < q_start {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("query_offsets not monotonic at seq {s}: {q_start} > {q_end}"),
            });
        }
        let tq = q_end - q_start;
        let ctx_len = cl[s] as usize;
        if ctx_len < tq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("seq {s}: context_len {ctx_len} < query count {tq}"),
            });
        }
        let blocks_needed = ctx_len.div_ceil(dims.block_size);
        if blocks_needed > dims.max_blocks_per_seq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "seq {s}: context_len {ctx_len} needs {blocks_needed} blocks > max_blocks_per_seq {}",
                    dims.max_blocks_per_seq
                ),
            });
        }
        for lb in 0..blocks_needed {
            let phys = bt[s * dims.max_blocks_per_seq + lb] as usize;
            if phys >= dims.num_blocks {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!(
                        "seq {s} block {lb}: physical block {phys} >= num_blocks {}",
                        dims.num_blocks
                    ),
                });
            }
        }
        max_ctx = max_ctx.max(ctx_len);
    }

    let d = dims.head_dim;
    let scale = sdpa_scale(u32::try_from(d).map_err(|_| OjasError::OutOfRange {
        op,
        detail: format!("head dim {d} does not fit in u32"),
    })?)?;
    let group = dims.heads / dims.kv_heads;
    let slot_stride = dims.kv_heads * d;
    let block_stride = dims.block_size * slot_stride;
    let mut out = Tensor::zeros(q.shape(), DType::F32, budget)?;
    let dst = out.f32_slice_mut()?;
    let mut scores = vec![0.0f32; max_ctx.max(1)];
    let mut probs = vec![0.0f32; max_ctx.max(1)];

    for s in 0..dims.num_seqs {
        let q_start = qo[s] as usize;
        let q_end = qo[s + 1] as usize;
        let tq = q_end - q_start;
        let ctx_len = cl[s] as usize;
        let bt_row = &bt[s * dims.max_blocks_per_seq..(s + 1) * dims.max_blocks_per_seq];
        for i in 0..tq {
            let q_idx = q_start + i;
            let pos = ctx_len - tq + i;
            let lo = window_start(pos, dims.window);
            let n = pos + 1 - lo;
            for h in 0..dims.heads {
                let kvh = h / group;
                let qs = (q_idx * dims.heads + h) * d;
                let q_row = &qv[qs..qs + d];
                for (k_i, j) in (lo..=pos).enumerate() {
                    let phys_block = bt_row[j / dims.block_size] as usize;
                    let block_off = j % dims.block_size;
                    let kb = phys_block * block_stride + block_off * slot_stride + kvh * d;
                    let mut dot = 0.0f32;
                    for (c, &qc) in q_row.iter().enumerate() {
                        dot += qc * kv.read_checked(op, kb + c)?;
                    }
                    let sc = if dot.is_finite() {
                        dot * scale
                    } else {
                        let mut dot64 = 0.0f64;
                        for (c, &qc) in q_row.iter().enumerate() {
                            dot64 += f64::from(qc) * f64::from(kv.read_checked(op, kb + c)?);
                        }
                        (dot64 * f64::from(scale)) as f32
                    };
                    if !sc.is_finite() {
                        return Err(nonfinite(op));
                    }
                    scores[k_i] = sc;
                }
                softmax_range(op, &scores, &mut probs, 0..n)?;
                let out_row = &mut dst[qs..qs + d];
                out_row.fill(0.0);
                for (k_i, j) in (lo..=pos).enumerate() {
                    let phys_block = bt_row[j / dims.block_size] as usize;
                    let block_off = j % dims.block_size;
                    let vb = phys_block * block_stride + block_off * slot_stride + kvh * d;
                    let p = probs[k_i];
                    for (c, out_c) in out_row.iter_mut().enumerate() {
                        *out_c += p * vv.read_checked(op, vb + c)?;
                    }
                }
                if !all_finite(out_row) {
                    return Err(nonfinite(op));
                }
            }
        }
    }
    Ok(out)
}

/// [`ojas_core::BackendModule::paged_kv_write`] on the CPU: all-or-nothing.
///
/// Supports `F32`, `Bf16`, and `Q8` page pools. Every check (shapes, finite `src`, in-bounds
/// `slot_mapping`, unique writable `cache_pool`) completes before mutating the pool.
pub(crate) fn paged_kv_write(
    op: &'static str,
    cache_pool: &mut Tensor,
    src: &Tensor,
    slot_mapping: &Tensor,
    block_size: usize,
    page_dtype: ojas_core::KvPageDType,
) -> Result<(), OjasError> {
    let dims = ojas_core::shapes::paged_kv_write_dims(
        cache_pool,
        src,
        slot_mapping,
        block_size,
        page_dtype,
    )?;
    check_f32(op, src)?;
    let slots = slot_mapping.u32_slice()?;
    let total_slots = dims
        .num_blocks
        .checked_mul(dims.block_size)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "num_blocks * block_size overflows usize".to_string(),
        })?;
    for (idx, &slot) in slots.iter().enumerate() {
        if (slot as usize) >= total_slots {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("slot_mapping[{idx}] = {slot} >= total_slots {total_slots}"),
            });
        }
    }
    let src_vals = src.f32_slice()?;
    let d = dims.head_dim;
    let hkv = dims.kv_heads;
    let last_dim = page_dtype.last_dim(d);
    let slot_stride = hkv * last_dim;
    let src_token_stride = hkv * d;

    match page_dtype {
        ojas_core::KvPageDType::F32 => {
            let len = cache_pool.num_elements()?;
            cache_pool.ensure_writable_f32(len)?;
            let dst = cache_pool.f32_slice_mut()?;
            for (n, &slot) in slots.iter().enumerate() {
                let dst_base = (slot as usize) * slot_stride;
                let src_base = n * src_token_stride;
                dst[dst_base..dst_base + src_token_stride]
                    .copy_from_slice(&src_vals[src_base..src_base + src_token_stride]);
            }
        }
        ojas_core::KvPageDType::Bf16 => {
            let dst = cache_pool.bf16_slice_mut()?;
            for (n, &slot) in slots.iter().enumerate() {
                let dst_base = (slot as usize) * slot_stride;
                let src_base = n * src_token_stride;
                for i in 0..src_token_stride {
                    dst[dst_base + i] = ojas_core::f32_to_bf16(src_vals[src_base + i]);
                }
            }
        }
        ojas_core::KvPageDType::Q8 => {
            let dst = cache_pool.u32_slice_mut()?;
            for (n, &slot) in slots.iter().enumerate() {
                let slot_base = (slot as usize) * slot_stride;
                let src_tok = n * src_token_stride;
                for h in 0..hkv {
                    let src_head = &src_vals[src_tok + h * d..src_tok + (h + 1) * d];
                    let dst_head =
                        &mut dst[slot_base + h * last_dim..slot_base + (h + 1) * last_dim];
                    ojas_core::pack_q8_head(src_head, dst_head);
                }
            }
        }
    }
    Ok(())
}

/// Deterministic `Numerics::Exact` [`ojas_core::BackendModule::paged_kv_attention_forward`] on CPU.
///
/// For `F32` pages, produces bit-identical output to `cached_attention_forward` because every
/// query scores and mixes keys in ascending chronological order `start..=pos` using the same
/// `softmax_range` and `sdpa_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_kv_attention_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k_pool, v_pool, block_tables, seq_lens]: [&Tensor; 5],
    block_size: usize,
    page_dtype: ojas_core::KvPageDType,
    window: Option<usize>,
) -> Result<Tensor, OjasError> {
    let dims = ojas_core::shapes::paged_kv_attention_dims(
        q,
        k_pool,
        v_pool,
        block_tables,
        seq_lens,
        block_size,
        page_dtype,
        window,
    )?;
    check_f32(op, q)?;
    let q_vals = q.f32_slice()?;
    let bt_vals = block_tables.u32_slice()?;
    let sl_vals = seq_lens.u32_slice()?;

    // Validate seq_lens and referenced physical block indices before allocating output.
    for (b, &sl_u32) in sl_vals.iter().enumerate() {
        let sl = sl_u32 as usize;
        if sl < dims.tq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("seq_lens[{b}] = {sl} < tq {}", dims.tq),
            });
        }
        let blocks_needed = sl.div_ceil(dims.block_size);
        if blocks_needed > dims.max_blocks_per_seq {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "seq_lens[{b}] = {sl} needs {blocks_needed} blocks > max_blocks_per_seq {}",
                    dims.max_blocks_per_seq
                ),
            });
        }
        for lb in 0..blocks_needed {
            let phys = bt_vals[b * dims.max_blocks_per_seq + lb] as usize;
            if phys >= dims.num_blocks {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!(
                        "block_tables[{b}, {lb}] = {phys} >= num_blocks {}",
                        dims.num_blocks
                    ),
                });
            }
        }
    }

    let scale = sdpa_scale(
        u32::try_from(dims.head_dim).map_err(|_| OjasError::OutOfRange {
            op,
            detail: format!("head dim {} does not fit in u32", dims.head_dim),
        })?,
    )?;
    let out_len = product(op, &[dims.batch, dims.tq, dims.heads, dims.head_dim])?;
    let group = dims.heads / dims.kv_heads;
    let d = dims.head_dim;
    let hkv = dims.kv_heads;
    let last_dim = page_dtype.last_dim(d);
    let slot_stride = hkv * last_dim;

    // Helper to read a single (slot, kv_head) vector into `dst[0..d]` and check finiteness.
    let read_head =
        |pool: &Tensor, slot: usize, kv_h: usize, dst: &mut [f32]| -> Result<(), OjasError> {
            let base = slot * slot_stride + kv_h * last_dim;
            match page_dtype {
                ojas_core::KvPageDType::F32 => {
                    let s = pool.f32_slice()?;
                    let row = &s[base..base + d];
                    if !all_finite(row) {
                        return Err(nonfinite(op));
                    }
                    dst.copy_from_slice(row);
                }
                ojas_core::KvPageDType::Bf16 => {
                    let s = pool.bf16_slice()?;
                    for (o, &bits) in dst.iter_mut().zip(&s[base..base + d]) {
                        let v = ojas_core::bf16_to_f32(bits);
                        if !v.is_finite() {
                            return Err(nonfinite(op));
                        }
                        *o = v;
                    }
                }
                ojas_core::KvPageDType::Q8 => {
                    let s = pool.u32_slice()?;
                    let sc = f32::from_bits(s[base]);
                    if !sc.is_finite() {
                        return Err(nonfinite(op));
                    }
                    ojas_core::unpack_q8_head(&s[base..base + last_dim], dst);
                }
            }
            Ok(())
        };

    fill_out(op, budget, exec, q.shape(), |out| {
        if out.len() != out_len {
            return Err(shape(
                op,
                format!("paged attention output {} != {out_len}", out.len()),
            ));
        }
        let mut k_buf = vec![0.0f32; d];
        let mut v_buf = vec![0.0f32; d];
        for b in 0..dims.batch {
            let sl = sl_vals[b] as usize;
            let mut scores = vec![0.0f32; sl];
            let mut probs = vec![0.0f32; sl];
            for h in 0..dims.heads {
                let kv_h = h / group;
                for i in 0..dims.tq {
                    let pos = sl - dims.tq + i;
                    let start = match dims.window {
                        Some(w) if w <= pos => pos + 1 - w,
                        _ => 0,
                    };
                    let n = pos + 1 - start;
                    let q_off = ((b * dims.tq + i) * dims.heads + h) * d;
                    let q_row = &q_vals[q_off..q_off + d];
                    for (idx, j) in (start..=pos).enumerate() {
                        let phys =
                            bt_vals[b * dims.max_blocks_per_seq + j / dims.block_size] as usize;
                        let slot = phys * dims.block_size + (j % dims.block_size);
                        read_head(k_pool, slot, kv_h, &mut k_buf)?;
                        let mut dot = 0.0f32;
                        for k in 0..d {
                            dot += q_row[k] * k_buf[k];
                        }
                        let s = dot * scale;
                        if !s.is_finite() {
                            return Err(nonfinite(op));
                        }
                        scores[idx] = s;
                    }
                    softmax_range(op, &scores, &mut probs, 0..n)?;
                    let out_row = &mut out[q_off..q_off + d];
                    out_row.fill(0.0);
                    for (idx, j) in (start..=pos).enumerate() {
                        let phys =
                            bt_vals[b * dims.max_blocks_per_seq + j / dims.block_size] as usize;
                        let slot = phys * dims.block_size + (j % dims.block_size);
                        read_head(v_pool, slot, kv_h, &mut v_buf)?;
                        let p = probs[idx];
                        for k in 0..d {
                            out_row[k] += p * v_buf[k];
                        }
                    }
                }
            }
        }
        Ok(())
    })
}
