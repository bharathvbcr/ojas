//! Mean cross-entropy of `x · Wᵀ` and the gradients asked for, without the
//! `[N, V]` logits.
//!
//! The rows of `x` are walked in `chunk.rows` blocks and, inside each, the
//! vocabulary in `chunk.cols` blocks; one `[rows, cols]` logit tile exists at
//! a time. Each tile is the [`crate::gemm`] product `x_c · W_cᵀ`, so Fast and
//! Exact numerics apply as they do to `linear_forward`. A row block makes
//! three passes over the vocabulary, recomputing its tiles each time when
//! the vocabulary takes more than one block:
//!
//! 1. the row maximum;
//! 2. `sum exp(l - max)`, and the target logit. Under Exact each term is
//!    [`exp_exact`] and the sum ascends the vocabulary. Under Fast the terms
//!    and their sum are [`crate::exp`]'s `exp_sub_sum`, as the unfused
//!    cross-entropy forms them: 16 lane sums over a tile's consecutive logits,
//!    combined in lane order, and one tile's sum is added to the row's;
//! 3. with a gradient asked for, `G = (softmax - onehot) / n_valid` formed in
//!    the tile in place, then `grad_x[rows] += G · W_c` and/or
//!    `grad_w[cols] += Gᵀ · x_c`, each only when its gradient is asked for
//!    (a frozen tied head takes no `[V, d]` output and no `Gᵀ · x_c`).
//!
//! A row whose target gradient the standard form rounds to exactly 0
//! ([`collapses`]: the target logit is the row maximum and the sum is exactly
//! 1.0) is the one exception. After pass 2 a row block that holds such a row
//! makes one more pass over its tiles (recomputed when the vocabulary takes
//! more than one block) that sums `e^(l - max)` over the other classes of
//! those rows alone, and the row takes the target-excluded form in pass 3
//! (the rule of `pointwise::CeInput::row`). A block with no such row makes no
//! extra pass, and every other row is the standard form, bit for bit.
//!
//! The pass-1/pass-2 split (rather than an online, rescaled sum) keeps every
//! loss term the f32 sequence `cross_entropy_mean_forward` computes, and the
//! gradient tile is the one `cross_entropy_mean_backward` writes (ignored
//! rows are zero rows, not skipped). The gradient products go through
//! [`gemm_acc`], which continues each output's sum from the value already in
//! the zeroed gradient, so `grad_x` summed over vocabulary chunks and
//! `grad_w` summed over row chunks take the steps one GEMM over all of `V`
//! (or `N`) takes. Under [`ojas_core::Numerics::Exact`] the exact GEMM kernel
//! does not depend on the tiling, so the loss and both gradients equal the
//! composed `linear_forward → cross_entropy_mean_forward/backward →
//! linear_backward` bit for bit, for every chunk.
//!
//! Under [`ojas_core::Numerics::Fast`] the exponentials are the unfused
//! path's too (`exp`, not `exp_exact`), in pass 2b and the gradient tile as
//! well. When one tile covers the whole product (`chunk.rows >= N` and
//! `chunk.cols >= V`) the logits, every row's sum and both gradients are the
//! composed Fast path's calls on the same operands, so the loss and both
//! gradients equal it bit for bit. A chunk that splits the rows or the
//! vocabulary agrees to rounding: the row blocks are different GEMM calls
//! (a whole-call product, Accelerate on macOS, picks its own order), and a
//! vocabulary tile's lane sums restart at the tile.
//!
//! When `chunk.cols` covers the vocabulary there is one tile per row block,
//! so it is computed once and the three passes reuse it. When it does not,
//! the rows may instead be walked in strips of `chunk.rows * chunk.cols / V`
//! rows whose tiles, the caller's column tiles, are all kept across the
//! passes, within the same one-tile charge ([`strip_rows`] says when: an
//! `F32` weight, strips of at least [`STRIP_MIN_ROWS`] rows, and only where
//! the row split moves no bit). The per-row work of
//! each pass (maximum, exponential sums, softmax tile) is split by rows
//! across scoped threads, each row on one thread in its own order, so the
//! split changes no bit; the GEMMs use the pool.
//!
//! A `Bf16` weight (the tied table held at 2 bytes) is read in place: each
//! vocabulary block is widened exactly into an `f32` block of `chunk.cols *
//! d` values when its tile is made, charged with the tile scratch, and
//! dropped with the tile. The GEMMs then see the values a bf16-exact `F32`
//! weight holds, so the bits are that weight's, and no `f32` copy of the
//! whole table exists.
//!
//! The valid-row count is global. An all-ignored batch is
//! [`OjasError::NonFinite`], and a target outside the vocabulary that is not
//! `ignore_index` is [`OjasError::OutOfRange`], as in the unfused path.

use std::ops::Range;

use ojas_core::shapes::{linear_ce_dims, LinearCeDims};
use ojas_core::{
    exp_exact, ln_exact, log1p_exact, Budget, CeChunk, CeGrads, DType, LinearCe, Numerics,
    OjasError, Tensor,
};

use crate::exp::{exp, exp_sub_sum};
use crate::gemm::{gemm, gemm_acc, scratch, Mat};
use crate::pointwise::collapses;
use crate::pool::scoped::{self, min_rows};
use crate::pool::Exec;
use crate::validate::{
    all_finite, alloc_f32, check_u32, f32_operands, fill_outs, nonfinite, product, room_for,
    scan_matmul_operand, shape, u32_values, widen_bf16_into, Wide,
};

const OP: &str = "linear_cross_entropy_mean";

/// [`ojas_core::BackendModule::linear_cross_entropy_mean`] on the CPU.
///
/// Every operand is validated before the first charge, then read in place:
/// the input rows and weight blocks of each tile are views, not copies (a
/// `Bf16` weight's block is widened, see the module docs). The gradients
/// are written straight into their output tensors (charged before they are
/// allocated, never copied), and the tile scratch is charged too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_cross_entropy_mean(
    budget: &Budget,
    exec: Exec<'_>,
    input: &Tensor,
    weight: &Tensor,
    targets: &Tensor,
    ignore: Option<u32>,
    chunk: CeChunk,
    grads: CeGrads,
) -> Result<LinearCe, OjasError> {
    let dims = linear_ce_dims(input, weight, targets, chunk)?;
    check_u32(OP, targets)?;
    let [x] = f32_operands(OP, exec, [input])?;
    let w = match weight.dtype() {
        DType::Bf16 => {
            scan_matmul_operand(OP, exec, weight)?;
            Weight::Bf16(weight.bf16_slice()?)
        }
        _ => Weight::F32(f32_operands(OP, exec, [weight])?[0]),
    };
    let t = u32_values(OP, targets)?;
    // The targets are values too: checked before the gradients are charged.
    let targets = Targets {
        ids: t,
        ignore,
        valid: valid_rows(t, dims.vocab, ignore)?,
    };
    let mut loss = 0.0f32;
    let mut run = |gx: Option<&mut [f32]>, gw: Option<&mut [f32]>| -> Result<(), OjasError> {
        loss = fused(budget, exec, x, w, &targets, dims, chunk, [gx, gw])?;
        Ok(())
    };
    let (grad_input, grad_weight) = match (grads.input, grads.weight) {
        (true, true) => {
            let shapes = [input.shape(), weight.shape()];
            let [gx, gw] = fill_outs(OP, budget, exec, shapes, |[gx, gw]| run(Some(gx), Some(gw)))?;
            (Some(gx), Some(gw))
        }
        (true, false) => {
            let [gx] = fill_outs(OP, budget, exec, [input.shape()], |[gx]| {
                run(Some(gx), None)
            })?;
            (Some(gx), None)
        }
        (false, true) => {
            let [gw] = fill_outs(OP, budget, exec, [weight.shape()], |[gw]| {
                run(None, Some(gw))
            })?;
            (None, Some(gw))
        }
        (false, false) => {
            run(None, None)?;
            (None, None)
        }
    };
    let loss = alloc_f32(OP, budget, &[loss], &[])?;
    Ok(LinearCe {
        loss,
        grad_input,
        grad_weight,
    })
}

/// The `[V, d]` weight, read in place: `F32` values, or a `Bf16` weight's
/// bits, widened one vocabulary block at a time ([`logit_tile`]).
#[derive(Clone, Copy)]
enum Weight<'w> {
    F32(&'w [f32]),
    Bf16(&'w [u16]),
}

impl Weight<'_> {
    fn len(&self) -> usize {
        match self {
            Weight::F32(w) => w.len(),
            Weight::Bf16(w) => w.len(),
        }
    }
}

/// Valid rows, after checking every non-ignored target is inside the
/// vocabulary. Zero valid rows is `NonFinite` (the mean has no denominator).
fn valid_rows(targets: &[u32], vocab: usize, ignore: Option<u32>) -> Result<u32, OjasError> {
    let mut valid: u32 = 0;
    for (n, &target) in targets.iter().enumerate() {
        if ignore == Some(target) {
            continue;
        }
        if usize::try_from(target)
            .ok()
            .filter(|id| *id < vocab)
            .is_none()
        {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("target {target} at {n} is outside vocab {vocab}"),
            });
        }
        valid = valid.checked_add(1).ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "valid target count overflows".to_string(),
        })?;
    }
    if valid == 0 {
        return Err(nonfinite(OP));
    }
    Ok(valid)
}

/// Floats live at once besides the inputs and the two gradients: one logit
/// tile, the larger of the two [`gemm_acc`] output snapshots (a split
/// product copies its `[rows, d]` or `[cols, d]` output), three per-row
/// statistics, and the largest [`scratch`] of the GEMMs that run (the logit
/// product always, `G · W_c` for `grads.input`, `Gᵀ · x_c` for
/// `grads.weight`); with a
/// `widened` (`Bf16`) weight, one `[cols, d]` widened vocabulary block. The
/// row block of `x` and an `F32` weight's block are views of the inputs,
/// not copies. Every block is at most `rows x cols`, so the full-size block
/// bounds the partial ones.
fn tile_scratch(
    exec: Exec<'_>,
    rows: usize,
    cols: usize,
    dim: usize,
    grads: CeGrads,
    widened: bool,
) -> Result<usize, OjasError> {
    let tile = product(OP, &[rows, cols])?;
    let block = if widened {
        product(OP, &[cols, dim])?
    } else {
        0
    };
    let stats = product(OP, &[rows, 3])?;
    let mut gemm_work = scratch(OP, exec, rows, dim, cols)?;
    let mut grad_product = 0;
    if grads.input {
        gemm_work = gemm_work.max(scratch(OP, exec, rows, cols, dim)?);
        grad_product = product(OP, &[rows, dim])?;
    }
    if grads.weight {
        gemm_work = gemm_work.max(scratch(OP, exec, cols, rows, dim)?);
        grad_product = grad_product.max(product(OP, &[cols, dim])?);
    }
    [tile, stats, gemm_work, grad_product, block]
        .into_iter()
        .try_fold(0usize, |sum, n| sum.checked_add(n))
        .ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: "fused cross-entropy scratch length overflows".to_string(),
        })
}

/// Rows `c0..c1` of `W` (a view of an `F32` weight, or a `Bf16` weight's
/// rows widened into a new block, which [`tile_scratch`] charged), and the
/// logit tile `x_c · W_cᵀ`. A non-finite logit is `NonFinite`, as
/// `linear_forward` reports it.
fn logit_tile<'w>(
    exec: Exec<'_>,
    x_block: &Mat,
    w: Weight<'w>,
    cols: std::ops::Range<usize>,
    dim: usize,
) -> Result<(Vec<f32>, Wide<'w>), OjasError> {
    let w_block = weight_block(exec, w, cols.clone(), dim)?;
    let w_mat = Mat::row_major(w_block.values(), cols.len(), dim);
    let logits = gemm(OP, exec, x_block, &w_mat.t())?;
    if !all_finite(&logits) {
        return Err(nonfinite(OP));
    }
    Ok((logits, w_block))
}

/// Rows `cols` of `W`: a view of an `F32` weight, or a `Bf16` weight's rows
/// widened into a new block.
fn weight_block<'w>(
    exec: Exec<'_>,
    w: Weight<'w>,
    cols: std::ops::Range<usize>,
    dim: usize,
) -> Result<Wide<'w>, OjasError> {
    let rows = cols.start * dim..cols.end * dim;
    Ok(match w {
        Weight::F32(w) => Wide::Read(&w[rows]),
        Weight::Bf16(bits) => {
            let mut wide = vec![0.0f32; rows.len()];
            widen_bf16_into(exec, &bits[rows], &mut wide)?;
            Wide::Owned(wide)
        }
    })
}

/// Fewest rows a strip may have. Every strip product reads the whole
/// vocabulary block of `W` for its rows, so a short strip trades the two
/// logit products it saves for more passes over `W` than the row block made.
/// At `cols` 8192, V 50304, d 768 on a 4-core x86_64 (4 threads, Fast,
/// after/base forward and backward), strips of 20 rows were 1.89 and 1.70,
/// 41 rows 1.04 and 1.32, 62 rows 0.96 and 1.12, 83 rows 0.76 and 0.76,
/// 125 rows 0.65 and 0.86, and 166 rows (the trainer's 1024 x 8192 chunk)
/// 0.65 and 0.67 (`bench/results/2026-12-24-cpu-linux-ce-strips`).
const STRIP_MIN_ROWS: usize = 80;

/// Rows per strip when [`fused`] can hold every logit tile of a strip across
/// its passes instead of computing each tile three times, or `None`.
///
/// A strip is `rows * cols / v` rows of `x` (at least one) against the whole
/// vocabulary, cut into the caller's column tiles, so its tiles together are
/// no larger than one `rows x cols` tile; the charge stays
/// `tile_scratch(rows, cols)` and the strip's own need is checked against it.
/// Strips are taken only when the bits cannot move:
///
/// - the weight is `F32` (a `Bf16` block would be widened again per strip);
/// - under Exact, the packed kernel's bits do not depend on the row split,
///   and `gemm_acc` continues each chain from the value in `c`, so `gx`
///   still sums vocabulary tiles in order and `gw` sums rows ascending;
/// - under Fast, only with the portable provider (`sgemm_tile`, one FMA
///   chain per output, the same continuation) and only when every product,
///   the strips' and the row blocks' they replace, is a whole call, so no
///   row changes kernels. Vendor BLAS picks its own order by shape.
///
/// Column tiles, and so the exponential lane sums that restart at their
/// edges, are the caller's either way.
#[allow(clippy::too_many_arguments)]
fn strip_rows(
    exec: Exec<'_>,
    n: usize,
    [rows, cols, v, d]: [usize; 4],
    grads: CeGrads,
    w: Weight<'_>,
    charged: usize,
) -> Result<Option<usize>, OjasError> {
    #[cfg(test)]
    if tests::STRIPS_OFF.with(std::cell::Cell::get) {
        return Ok(None);
    }
    if cols >= v || !matches!(w, Weight::F32(_)) {
        return Ok(None);
    }
    let strip = (rows.saturating_mul(cols) / v).max(1);
    if strip >= rows || strip < STRIP_MIN_ROWS {
        return Ok(None);
    }
    let count = n.div_ceil(strip);
    let strip_min = n / count;
    if exec.numerics == Numerics::Fast {
        let portable = matches!(
            ojas_core::GemmProvider::select(exec.numerics, ojas_core::BackendId::Cpu),
            ojas_core::GemmProvider::PortableFast
        );
        let block_min = match n % rows {
            0 => rows,
            rem => rem,
        };
        let cols_min = match v % cols {
            0 => cols,
            rem => rem,
        };
        let row_min = strip_min.min(block_min);
        if !portable || !crate::gemm::whole_call(exec.numerics, row_min, d, cols_min) {
            return Ok(None);
        }
    }
    let one_tile = product(OP, &[strip, cols])?;
    let need = tile_scratch(exec, strip, cols, d, grads, false)?
        .checked_sub(one_tile)
        .and_then(|rest| rest.checked_add(strip.checked_mul(v)?));
    let strip = need.filter(|&need| need <= charged).map(|_| strip);
    #[cfg(test)]
    if strip.is_some() {
        tests::STRIPS_TAKEN.with(|n| n.set(n.get() + 1));
    }
    Ok(strip)
}

/// The `count` row ranges of `0..n`, sizes differing by at most one.
fn even_blocks(n: usize, count: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..count).map(move |i| i * n / count..(i + 1) * n / count)
}

/// The target ids, the ignored id, and the count of the others
/// ([`valid_rows`]).
#[derive(Clone, Copy)]
struct Targets<'a> {
    ids: &'a [u32],
    ignore: Option<u32>,
    valid: u32,
}

/// The scalar loss. Each of `[grad_x, grad_w]` that is present is
/// accumulated into the caller's zeroed output.
#[allow(clippy::too_many_arguments)]
fn fused(
    budget: &Budget,
    exec: Exec<'_>,
    x: &[f32],
    w: Weight<'_>,
    targets: &Targets<'_>,
    dims: LinearCeDims,
    chunk: CeChunk,
    [mut gx, mut gw]: [Option<&mut [f32]>; 2],
) -> Result<f32, OjasError> {
    let Targets {
        ids: targets,
        ignore,
        valid,
    } = *targets;
    let LinearCeDims {
        rows: n,
        model_dim: d,
        vocab: v,
    } = dims;
    if x.len() != product(OP, &[n, d])? || w.len() != product(OP, &[v, d])? || targets.len() != n {
        return Err(shape(
            OP,
            "fused cross-entropy data length does not match shape",
        ));
    }
    if gx.as_ref().is_some_and(|g| g.len() != x.len())
        || gw.as_ref().is_some_and(|g| g.len() != w.len())
    {
        return Err(shape(
            OP,
            "fused cross-entropy gradient length does not match its operand",
        ));
    }
    let grads = CeGrads {
        input: gx.is_some(),
        weight: gw.is_some(),
    };
    let denom = valid as f32;
    let (rows, cols) = (chunk.rows.min(n), chunk.cols.min(v));
    // The tile charge ends when this function returns; the gradients are
    // the caller's.
    let widened = matches!(w, Weight::Bf16(_));
    let scratch = tile_scratch(exec, rows, cols, d, grads, widened)?;
    let _tiles = room_for(OP, budget, scratch)?;
    let vocab_blocks = || (0..v).step_by(cols).map(move |c0| c0..(c0 + cols).min(v));
    let single = cols == v;
    let strip = strip_rows(exec, n, [rows, cols, v, d], grads, w, scratch)?;
    // Row blocks: the caller's, or strips whose tiles are all kept.
    let row_blocks: Vec<std::ops::Range<usize>> = match strip {
        Some(strip) => even_blocks(n, n.div_ceil(strip)).collect(),
        None => (0..n)
            .step_by(rows)
            .map(|r0| r0..(r0 + rows).min(n))
            .collect(),
    };
    let keep = single || strip.is_some();
    let mut total = 0.0f32;
    for block in row_blocks {
        let (r0, r1) = (block.start, block.end);
        let r = r1 - r0;
        let x_block = Mat::row_major(&x[r0 * d..r1 * d], r, d);
        let block_targets = &targets[r0..r1];
        let ignored = |i: usize| ignore == Some(block_targets[i]);
        let mut maxes = vec![f32::NEG_INFINITY; r];
        let mut sums = vec![0.0f32; r];
        let mut picked = vec![0.0f32; r];
        // A tile is the same product in every pass, so with one vocabulary
        // block, or in a strip, each is computed once and kept: same bits,
        // within the one-tile charge. A single block also keeps its weight
        // block (a `Bf16` weight's widened rows); a strip's is an `F32` view.
        let mut kept: Vec<(Vec<f32>, Option<Wide<'_>>)> = Vec::new();

        for range in vocab_blocks() {
            let (logits, w_block) = logit_tile(exec, &x_block, w, range.clone(), d)?;
            row_maxes(exec, &logits, range.len(), &mut maxes)?;
            if keep {
                kept.push((logits, single.then_some(w_block)));
            }
        }

        for (t, range) in vocab_blocks().enumerate() {
            let computed;
            let logits = match kept.get(t) {
                Some((logits, _)) => logits,
                None => {
                    computed = logit_tile(exec, &x_block, w, range.clone(), d)?.0;
                    &computed
                }
            };
            let rows = Rows {
                targets: block_targets,
                ignore,
                maxes: &maxes,
                numerics: exec.numerics,
            };
            exp_sums(exec, logits, range, rows, [&mut sums, &mut picked])?;
        }
        // `others[i]` is the target-excluded sum of a collapsed row that has
        // another class; every other row keeps 0.0 and the standard form.
        let mut others = vec![0.0f32; r];
        let collapsed = |i: usize| !ignored(i) && collapses(picked[i], maxes[i], sums[i]);
        if (0..r).any(collapsed) {
            let flags: Vec<bool> = (0..r).map(collapsed).collect();
            for (t, range) in vocab_blocks().enumerate() {
                let computed;
                let logits = match kept.get(t) {
                    Some((logits, _)) => logits,
                    None => {
                        computed = logit_tile(exec, &x_block, w, range.clone(), d)?.0;
                        &computed
                    }
                };
                let rows = Rows {
                    targets: block_targets,
                    ignore,
                    maxes: &maxes,
                    numerics: exec.numerics,
                };
                exp_others(exec, logits, range, rows, &flags, &mut others)?;
            }
        }
        for i in 0..r {
            if ignored(i) {
                continue;
            }
            let sum = sums[i];
            if !(sum.is_finite() && sum > 0.0) {
                return Err(nonfinite(OP));
            }
            total += if others[i] > 0.0 {
                log1p_exact(others[i])
            } else {
                maxes[i] + ln_exact(sum) - picked[i]
            };
        }

        if !grads.any() {
            continue;
        }
        for (t, range) in vocab_blocks().enumerate() {
            let width = range.len();
            let (mut g, w_block) = match kept.get_mut(t) {
                Some((logits, w_block)) => {
                    let g = std::mem::take(logits);
                    let w_block = match w_block.take() {
                        Some(w_block) => w_block,
                        None => weight_block(exec, w, range.clone(), d)?,
                    };
                    (g, w_block)
                }
                None => logit_tile(exec, &x_block, w, range.clone(), d)?,
            };
            let rows = Rows {
                targets: block_targets,
                ignore,
                maxes: &maxes,
                numerics: exec.numerics,
            };
            softmax_grad(exec, &mut g, range.clone(), rows, (&sums, &others), denom)?;
            let g = Mat::row_major(&g, r, width);
            let w_block = Mat::row_major(w_block.values(), width, d);
            if let Some(gx) = gx.as_deref_mut() {
                gemm_acc(OP, exec, &g, &w_block, &mut gx[r0 * d..r1 * d])?;
            }
            if let Some(gw) = gw.as_deref_mut() {
                gemm_acc(
                    OP,
                    exec,
                    &g.t(),
                    &x_block,
                    &mut gw[range.start * d..range.end * d],
                )?;
            }
        }
    }
    let loss = total / denom;
    if !loss.is_finite() {
        return Err(nonfinite(OP));
    }
    Ok(loss)
}

/// A row block's targets, the ignored id, each row's maximum logit, and the
/// numerics tier its exponentials follow.
#[derive(Clone, Copy)]
struct Rows<'a> {
    targets: &'a [u32],
    ignore: Option<u32>,
    maxes: &'a [f32],
    numerics: Numerics,
}

impl Rows<'_> {
    fn ignored(&self, i: usize) -> bool {
        self.ignore == Some(self.targets[i])
    }

    /// `e^(logit - max)` of row `i`: [`exp_exact`] under Exact, [`exp`] under
    /// Fast, the terms of `pointwise::row_exp_sum` and `other_sum`.
    #[inline(always)]
    fn term(&self, i: usize, logit: f32) -> f32 {
        let x = logit - self.maxes[i];
        match self.numerics {
            Numerics::Exact => exp_exact(x),
            Numerics::Fast => exp(x),
        }
    }
}

/// Pass 1: each row's running maximum over this tile (`width` columns).
/// Rows split across [`scoped`] threads; a row's maximum is the same
/// whichever thread scans it.
fn row_maxes(
    exec: Exec<'_>,
    logits: &[f32],
    width: usize,
    maxes: &mut [f32],
) -> Result<(), OjasError> {
    let r = maxes.len();
    scoped::reduce_into(exec, maxes, r, 1, min_rows(width), |rows, part| {
        let tile = &logits[rows.start * width..rows.end * width];
        for (max, row) in part.iter_mut().zip(tile.chunks_exact(width)) {
            for &value in row {
                if value > *max {
                    *max = value;
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Pass 2: each valid row's `sum exp(l - max)` continued over this tile, and
/// its target logit if the tile holds it. Exact adds [`exp_exact`] terms in
/// ascending vocabulary order; Fast adds the tile's `exp_sub_sum` (the unfused
/// path's lane order) to the row's sum. Rows split across [`scoped`] threads;
/// each row's sum is one thread's sequence, so the bits do not depend on the
/// split.
fn exp_sums(
    exec: Exec<'_>,
    logits: &[f32],
    range: Range<usize>,
    rows: Rows<'_>,
    [sums, picked]: [&mut [f32]; 2],
) -> Result<(), OjasError> {
    let (r, width) = (sums.len(), range.len());
    let outs = [sums, picked];
    scoped::reduce_into_n(
        exec,
        outs,
        r,
        [1, 1],
        min_rows(width),
        |part, [sums, picked]| {
            for (local, i) in part.enumerate() {
                if rows.ignored(i) {
                    continue;
                }
                let row = &logits[i * width..(i + 1) * width];
                match rows.numerics {
                    Numerics::Exact => {
                        for &value in row {
                            let e = exp_exact(value - rows.maxes[i]);
                            if !e.is_finite() {
                                return Err(nonfinite(OP));
                            }
                            sums[local] += e;
                        }
                    }
                    // A term is at most 1 and a non-finite sum is refused
                    // where the sums are read.
                    Numerics::Fast => sums[local] += exp_sub_sum(row, rows.maxes[i]),
                }
                let class = rows.targets[i] as usize;
                if range.contains(&class) {
                    picked[local] = row[class - range.start];
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}

/// Pass 2b, run only for a row block that holds a collapsed row: for each row
/// `flags` marks, `others[i]` continued over this tile with `sum_{j != t}
/// e^(l_j - max)` in ascending vocabulary order, each term the tier's `e^x`
/// (the row's target logit is its maximum). Rows split across [`scoped`]
/// threads; each row's sum is one thread's sequence, so the bits do not depend
/// on the split.
fn exp_others(
    exec: Exec<'_>,
    logits: &[f32],
    range: Range<usize>,
    rows: Rows<'_>,
    flags: &[bool],
    others: &mut [f32],
) -> Result<(), OjasError> {
    let (r, width) = (others.len(), range.len());
    scoped::reduce_into(exec, others, r, 1, min_rows(width), |part, sums| {
        for (local, i) in part.enumerate() {
            if !flags[i] {
                continue;
            }
            let row = &logits[i * width..(i + 1) * width];
            let class = rows.targets[i] as usize;
            for (col, &value) in row.iter().enumerate() {
                if range.start + col != class {
                    sums[local] += rows.term(i, value);
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

/// Pass 3: the logit tile turned in place into `G = (softmax - onehot) /
/// denom`, zero rows for ignored targets. `(sums, others)` are the passes'
/// per-row sums: a row with `others[i] > 0.0` is a collapsed row and takes the
/// target-excluded form, `e / (1 + S) / denom` for each other class and
/// `-(S / (1 + S)) / denom` at the target, `S = others[i]`. Rows split across
/// [`scoped`] threads; every value is computed alone.
fn softmax_grad(
    exec: Exec<'_>,
    g: &mut [f32],
    range: Range<usize>,
    rows: Rows<'_>,
    (sums, others): (&[f32], &[f32]),
    denom: f32,
) -> Result<(), OjasError> {
    let (r, width) = (sums.len(), range.len());
    scoped::chunks_into(exec, g, r, width, min_rows(width), |part, tile| {
        for (i, row) in part.zip(tile.chunks_exact_mut(width)) {
            if rows.ignored(i) {
                row.fill(0.0);
                continue;
            }
            let sum = sums[i];
            let class = rows.targets[i] as usize;
            if others[i] > 0.0 {
                let (s, one_plus) = (others[i], 1.0 + others[i]);
                for value in row.iter_mut() {
                    *value = (rows.term(i, *value) / one_plus) / denom;
                }
                if range.contains(&class) {
                    row[class - range.start] = -(s / one_plus) / denom;
                }
                continue;
            }
            for value in row.iter_mut() {
                let p = rows.term(i, *value) / sum;
                *value = p / denom;
            }
            if range.contains(&class) {
                row[class - range.start] -= 1.0 / denom;
            }
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use ojas_core::{BackendModule, Budget, CeChunk, CeGrads, Numerics, Tensor};

    use crate::CpuBackend;

    thread_local! {
        /// Set: [`super::strip_rows`] answers `None`, the per-pass tiles.
        pub(super) static STRIPS_OFF: Cell<bool> = const { Cell::new(false) };
        /// Strip plans [`super::strip_rows`] returned on this thread.
        pub(super) static STRIPS_TAKEN: Cell<usize> = const { Cell::new(0) };
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Strips change no bit: Exact and portable Fast, one and four threads,
    /// ignored rows and collapsed rows (a target logit hundreds above the
    /// rest), a row count that neither the chunk nor the strip divides. The
    /// chunk gives 128-row strips, above [`super::STRIP_MIN_ROWS`]. Where Fast
    /// is a vendor BLAS (Accelerate on macOS, the `cblas` feature) it must take
    /// no strips.
    #[test]
    fn strips_match_the_per_pass_tiles_bitwise() {
        let (n, d, v) = (300usize, 128usize, 1024usize);
        let chunk = CeChunk {
            rows: 256,
            cols: 512,
        };
        let mut state = 0x05ee_dce5_u64;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut unit = || (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        let w: Vec<f32> = (0..v * d).map(|_| 0.5 * unit()).collect();
        let mut x: Vec<f32> = (0..n * d).map(|_| unit()).collect();
        let ignore = v as u32 + 3;
        let targets: Vec<u32> = (0..n)
            .map(|i| match i % 9 {
                4 => ignore,
                _ => ((i * 7919) % v) as u32,
            })
            .collect();
        for i in (3..n).step_by(7) {
            let t = targets[i] as usize;
            if targets[i] == ignore {
                continue;
            }
            for k in 0..d {
                x[i * d + k] = 40.0 * w[t * d + k];
            }
        }
        let ib = Budget::new(u64::MAX);
        let x = Tensor::from_f32(&x, &[n, d], &ib).unwrap();
        let w = Tensor::from_f32(&w, &[v, d], &ib).unwrap();
        let t = Tensor::from_u32(&targets, &[n], &ib).unwrap();
        for numerics in [Numerics::Exact, Numerics::Fast] {
            let strips = matches!(
                ojas_core::GemmProvider::select(numerics, ojas_core::BackendId::Cpu),
                ojas_core::GemmProvider::CpuReference | ojas_core::GemmProvider::PortableFast
            );
            for threads in [1usize, 4] {
                let be = CpuBackend::with_threads(Budget::new(u64::MAX), threads)
                    .unwrap()
                    .with_numerics(numerics);
                let run = |off: bool| {
                    STRIPS_OFF.with(|s| s.set(off));
                    let before = STRIPS_TAKEN.with(Cell::get);
                    let got = be
                        .linear_cross_entropy_mean(&x, &w, &t, Some(ignore), chunk, CeGrads::BOTH)
                        .unwrap();
                    STRIPS_OFF.with(|s| s.set(false));
                    let took = STRIPS_TAKEN.with(Cell::get) > before;
                    (got, took)
                };
                let (want, took_off) = run(true);
                let (got, took_on) = run(false);
                let what = format!("{numerics:?} t{threads}");
                assert!(
                    !took_off && took_on == strips,
                    "{what}: strips taken {took_off} {took_on}, expected {strips}"
                );
                assert_eq!(bits(&got.loss), bits(&want.loss), "{what} loss");
                assert_eq!(
                    bits(got.grad_input.as_ref().unwrap()),
                    bits(want.grad_input.as_ref().unwrap()),
                    "{what} grad_input"
                );
                assert_eq!(
                    bits(got.grad_weight.as_ref().unwrap()),
                    bits(want.grad_weight.as_ref().unwrap()),
                    "{what} grad_weight"
                );
            }
        }
    }
}
