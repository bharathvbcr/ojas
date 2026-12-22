//! Exact, platform-independent scalar math and boundary validators built strictly
//! on [`ojas_core::exp_f64`], [`ojas_core::ln_f64`], and [`ojas_core::log1p_f64`].

use ojas_core::{exp_f64, ln_f64, log1p_f64, Budget, OjasError, Scratch};

/// Minimum probability clamp used only inside NLL evaluation to prevent `ln(0)`.
pub(crate) const NLL_PROB_EPS: f64 = 1e-15;

/// Block size for deterministic pairwise summation (`PW_BLOCKSIZE = 128`).
const PAIRWISE_BLOCK: usize = 128;

/// Deterministic float64 pairwise summation matching NumPy's `DOUBLE_pairwise_sum`
/// (`PW_BLOCKSIZE = 128`, 8-lane unrolled accumulation).
///
/// For slices shorter than 8 elements, accumulates sequentially from `0.0`.
/// For lengths `8..=128`, accumulates across 8 interleaved lanes combined in a
/// fixed binary tree followed by any trailing elements. Above 128 elements,
/// splits at the largest multiple of 8 not exceeding `len / 2` and recurses.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= PAIRWISE_BLOCK {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        let limit = n - (n % 8);
        while i < limit {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Normalize `-0.0` to `+0.0` for canonical ordering and serialization.
#[inline]
pub(crate) fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))` using [`exp_f64`].
#[inline]
pub(crate) fn sigmoid_exact(x: f64) -> f64 {
    if x >= 0.0 {
        let e = exp_f64(-x);
        1.0 / (1.0 + e)
    } else {
        let e = exp_f64(x);
        e / (1.0 + e)
    }
}

/// Numerically stable `ln(1 + exp(x))` using [`exp_f64`] and [`log1p_f64`].
#[inline]
pub(crate) fn softplus_exact(x: f64) -> f64 {
    if x >= 0.0 {
        x + log1p_f64(exp_f64(-x))
    } else {
        log1p_f64(exp_f64(x))
    }
}

/// Binary negative log-likelihood term `-(y * ln(p) + (1 - y) * ln(1 - p))`
/// evaluated directly from logit `z` as `softplus(z) - y * z`.
#[inline]
pub(crate) fn binary_logit_nll(z: f64, y: f64) -> f64 {
    softplus_exact(z) - y * z
}

/// Binary negative log-likelihood term from a probability `p` in `[0, 1]`.
#[inline]
pub(crate) fn binary_prob_nll(p: f64, y: bool) -> f64 {
    let clamped = p.clamp(NLL_PROB_EPS, 1.0 - NLL_PROB_EPS);
    if y {
        -ln_f64(clamped)
    } else {
        -ln_f64(1.0 - clamped)
    }
}

/// Exact `log(sum_i exp(scale * row[i]))` computed in deterministic index order.
///
/// Caller guarantees `row` is non-empty and all values are finite.
pub(crate) fn scaled_log_sum_exp(row: &[f64], scale: f64) -> (f64, f64) {
    let mut max_val = f64::NEG_INFINITY;
    for &v in row {
        let s = v * scale;
        if s > max_val {
            max_val = s;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in row {
        sum_exp += exp_f64(v * scale - max_val);
    }
    (max_val, max_val + ln_f64(sum_exp))
}

/// Validate that `x` is finite.
#[inline]
pub(crate) fn require_finite_f64(op: &'static str, x: f64) -> Result<f64, OjasError> {
    if !x.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    Ok(x)
}

/// Validate that all entries in `xs` are finite.
pub(crate) fn validate_finite_f64_slice(op: &'static str, xs: &[f64]) -> Result<(), OjasError> {
    for &x in xs {
        if !x.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
    }
    Ok(())
}

/// Validate that all entries in `xs` are finite and widen into a budget-charged
/// `Scratch<f64>`.
pub(crate) fn widen_f32_to_scratch(
    op: &'static str,
    xs: &[f32],
    budget: &Budget,
) -> Result<Scratch<f64>, OjasError> {
    for &x in xs {
        if !x.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
    }
    Scratch::<f64>::try_extend(xs.len(), budget, |dst| {
        for &x in xs {
            dst.push(f64::from(x));
        }
    })
}

/// Validate that a single probability is finite and in `[0.0, 1.0]`.
#[inline]
pub(crate) fn validate_prob_f64(op: &'static str, p: f64) -> Result<f64, OjasError> {
    if !p.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("probability {p} must be in [0.0, 1.0]"),
        });
    }
    Ok(p)
}

/// Validate that all entries in `probs` are finite and in `[0.0, 1.0]`.
pub(crate) fn validate_probs_f64_slice(op: &'static str, probs: &[f64]) -> Result<(), OjasError> {
    for &p in probs {
        validate_prob_f64(op, p)?;
    }
    Ok(())
}

/// Validate multiclass logit/probability flat matrix dimensions and label bounds.
pub(crate) fn validate_multiclass_shape(
    op: &'static str,
    flat_len: usize,
    num_classes: usize,
    labels: &[usize],
) -> Result<(), OjasError> {
    if num_classes < 2 {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("num_classes must be >= 2, got {num_classes}"),
        });
    }
    if labels.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "labels must be non-empty".to_string(),
        });
    }
    let expected = labels
        .len()
        .checked_mul(num_classes)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: format!("{} * {num_classes} overflows usize", labels.len()),
        })?;
    if flat_len != expected {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "expected {expected} values ({} samples * {num_classes} classes), got {flat_len}",
                labels.len()
            ),
        });
    }
    for (idx, &label) in labels.iter().enumerate() {
        if label >= num_classes {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("label[{idx}] = {label} is out of range 0..{num_classes}"),
            });
        }
    }
    Ok(())
}

/// Validate CSR-laid-out ragged multiclass logits and per-row label bounds,
/// returning the maximum row width across all rows.
pub(crate) fn validate_ragged_multiclass_shape(
    op: &'static str,
    flat_len: usize,
    row_offsets: &[usize],
    labels: &[usize],
) -> Result<usize, OjasError> {
    if labels.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "labels must be non-empty".to_string(),
        });
    }
    let expected_offsets = labels.len() + 1;
    if row_offsets.len() != expected_offsets {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "row_offsets length ({}) must equal labels.len() + 1 ({expected_offsets})",
                row_offsets.len()
            ),
        });
    }
    if row_offsets[0] != 0 {
        return Err(OjasError::Shape {
            op,
            detail: format!("row_offsets[0] must be 0, got {}", row_offsets[0]),
        });
    }
    let mut max_width = 0usize;
    for (idx, &label) in labels.iter().enumerate() {
        let start = row_offsets[idx];
        let end = row_offsets[idx + 1];
        if end < start {
            return Err(OjasError::Shape {
                op,
                detail: format!("row_offsets is not monotonic at row {idx}: {start} > {end}"),
            });
        }
        let width = end - start;
        if width < 2 {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("row {idx} width must be >= 2, got {width}"),
            });
        }
        if label >= width {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("label[{idx}] = {label} is out of range 0..{width}"),
            });
        }
        if width > max_width {
            max_width = width;
        }
    }
    let final_offset = row_offsets[labels.len()];
    if final_offset != flat_len {
        return Err(OjasError::Shape {
            op,
            detail: format!("final row_offset ({final_offset}) != logits length ({flat_len})"),
        });
    }
    Ok(max_width)
}

/// Allocate a budget-charged `Vec<f64>` output buffer and copy it out.
///
/// The charge is held while computing/writing into `Scratch<f64>`, ensuring any
/// cap violation fails closed with [`OjasError::CapacityExceeded`].
pub(crate) fn build_f64_output(
    len: usize,
    budget: &Budget,
    write: impl FnOnce(&mut Vec<f64>),
) -> Result<Vec<f64>, OjasError> {
    let scratch = Scratch::<f64>::try_extend(len, budget, write)?;
    Ok(scratch.as_slice().to_vec())
}

/// Allocate a budget-charged `Vec<f32>` output buffer and copy it out.
pub(crate) fn build_f32_output(
    len: usize,
    budget: &Budget,
    write: impl FnOnce(&mut Vec<f32>),
) -> Result<Vec<f32>, OjasError> {
    let scratch = Scratch::<f32>::try_extend(len, budget, write)?;
    Ok(scratch.as_slice().to_vec())
}

/// Validate that an F-beta weight `beta` is finite and strictly positive (`> 0.0`).
#[inline]
pub(crate) fn validate_beta(op: &'static str, beta: f64) -> Result<f64, OjasError> {
    require_finite_f64(op, beta)?;
    if beta <= 0.0 {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("beta must be > 0.0, got {beta}"),
        });
    }
    Ok(beta)
}

/// Compute F-beta score from validated counts and finite `beta > 0.0`, returning
/// `0.0` when the denominator is zero or `tp == 0.0`.
#[inline]
pub(crate) fn compute_f_beta(tp: f64, fp: f64, fn_count: f64, beta: f64) -> f64 {
    if tp == 0.0 {
        return 0.0;
    }
    let b2 = beta * beta;
    let numer = (1.0 + b2) * tp;
    let denom = numer + b2 * fn_count + fp;
    if numer.is_finite() && denom.is_finite() && denom > 0.0 {
        numer / denom
    } else {
        // Limit as beta -> +inf is recall = tp / (tp + fn_count).
        let pos = tp + fn_count;
        if pos == 0.0 {
            0.0
        } else {
            tp / pos
        }
    }
}
