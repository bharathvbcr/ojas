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

use ojas_core::{
    cached_attention_dims, kv_cache_write_dims, sdpa_scale, Budget, KvDims, OjasError, Tensor,
};

use crate::attn::{mix_values, score_rows, softmax_range, TASK_WORK};
use crate::pool::Exec;
use crate::validate::{
    all_finite, check_f32, fill_out, nonfinite, product, room_for, shape, Shared,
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
    check_f32(op, src)?;
    let len = cache.num_elements()?;
    cache.ensure_writable_f32(len)?;
    let step = product(op, &[dims.kv_heads, dims.head_dim])?;
    let run = product(op, &[dims.new, step])?;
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
    let dims =
        ojas_core::paged_kv_write_dims(cache_pool, src, slot_mapping, block_size, page_dtype)?;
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

/// Deterministic `Numerics::Exact` [`ojas_core::BackendModule::paged_attention_forward`] on CPU.
///
/// For `F32` pages, produces bit-identical output to `cached_attention_forward` because every
/// query scores and mixes keys in ascending chronological order `start..=pos` using the same
/// `softmax_range` and `sdpa_scale`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_attention_forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    [q, k_pool, v_pool, block_tables, seq_lens]: [&Tensor; 5],
    block_size: usize,
    page_dtype: ojas_core::KvPageDType,
    window: Option<usize>,
) -> Result<Tensor, OjasError> {
    let dims = ojas_core::paged_attention_dims(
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
