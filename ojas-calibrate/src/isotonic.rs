//! Deterministic isotonic regression calibration using the Pool Adjacent
//! Violators Algorithm (PAVA).
//!
//! Samples are sorted by `(score, original_index)` using [`f64::total_cmp`]
//! inside a [`Scratch`] buffer charged to the caller's [`Budget`]. Samples with
//! identical scores are pooled deterministically before PAVA runs, and
//! adjacent violating blocks are merged in stack order until the sequence is
//! non-decreasing. Inference uses piecewise-linear interpolation over the
//! resulting `(x_knots, y_knots)` with endpoint clamping.

use crate::math::{
    build_f32_output, build_f64_output, canonical_zero, require_finite_f64,
    validate_finite_f64_slice, widen_f32_to_scratch,
};
use ojas_core::{Budget, OjasError, Scratch};

/// Internal sortable sample entry allocated in [`Scratch`].
#[derive(Clone, Copy, Debug, Default)]
struct SampleEntry {
    score: f64,
    label: f64,
    weight: f64,
    index: usize,
}

/// Internal PAVA pooled block allocated in [`Scratch`].
#[derive(Clone, Copy, Debug, Default)]
struct PavaBlock {
    x_min: f64,
    x_max: f64,
    sum_wy: f64,
    sum_w: f64,
}

impl PavaBlock {
    #[inline]
    fn value(&self) -> f64 {
        (self.sum_wy / self.sum_w).clamp(0.0, 1.0)
    }
}

/// Non-parametric monotonic probability calibrator fitted by PAVA.
#[derive(Clone, Debug, PartialEq)]
pub struct IsotonicCalibrator {
    x_knots: Vec<f64>,
    y_knots: Vec<f64>,
}

impl IsotonicCalibrator {
    /// Construct an isotonic calibrator from explicit knot arrays.
    ///
    /// Invariants:
    /// - `x_knots` and `y_knots` are non-empty and have equal length.
    /// - All entries are finite.
    /// - `x_knots` is non-decreasing.
    /// - `y_knots` is non-decreasing and every value is in `[0.0, 1.0]`.
    pub fn new(x_knots: Vec<f64>, y_knots: Vec<f64>) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::new";
        if x_knots.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "knots must be non-empty".to_string(),
            });
        }
        if x_knots.len() != y_knots.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "x_knots length ({}) != y_knots length ({})",
                    x_knots.len(),
                    y_knots.len()
                ),
            });
        }
        for i in 0..x_knots.len() {
            let x = require_finite_f64(OP, x_knots[i])?;
            let y = require_finite_f64(OP, y_knots[i])?;
            if !(0.0..=1.0).contains(&y) {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("y_knots[{i}] = {y} must be in [0.0, 1.0]"),
                });
            }
            if i > 0 {
                if x < x_knots[i - 1] {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "x_knots must be non-decreasing: x_knots[{i}] ({x}) < x_knots[{}] ({})",
                            i - 1,
                            x_knots[i - 1]
                        ),
                    });
                }
                if y < y_knots[i - 1] {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "y_knots must be non-decreasing: y_knots[{i}] ({y}) < y_knots[{}] ({})",
                            i - 1,
                            y_knots[i - 1]
                        ),
                    });
                }
            }
        }
        Ok(Self { x_knots, y_knots })
    }

    /// Return the sorted score knot coordinates.
    #[inline]
    pub fn x_knots(&self) -> &[f64] {
        &self.x_knots
    }

    /// Return the calibrated probability values corresponding to [`Self::x_knots`].
    #[inline]
    pub fn y_knots(&self) -> &[f64] {
        &self.y_knots
    }

    /// Fit an isotonic calibrator on unweighted binary `f64` scores and labels.
    pub fn fit(scores: &[f64], labels: &[bool], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::fit";
        if scores.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "scores must be non-empty".to_string(),
            });
        }
        if scores.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "scores length ({}) != labels length ({})",
                    scores.len(),
                    labels.len()
                ),
            });
        }
        validate_finite_f64_slice(OP, scores)?;
        fit_pava_core(scores, labels, None, budget)
    }

    /// Fit an isotonic calibrator on unweighted binary `f32` scores and labels.
    pub fn fit_f32(scores: &[f32], labels: &[bool], budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::fit_f32";
        if scores.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "scores must be non-empty".to_string(),
            });
        }
        if scores.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "scores length ({}) != labels length ({})",
                    scores.len(),
                    labels.len()
                ),
            });
        }
        let wide = widen_f32_to_scratch(OP, scores, budget)?;
        fit_pava_core(wide.as_slice(), labels, None, budget)
    }

    /// Fit an isotonic calibrator with explicit strictly positive finite sample weights.
    pub fn fit_weighted(
        scores: &[f64],
        labels: &[bool],
        weights: &[f64],
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::fit_weighted";
        if scores.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "scores must be non-empty".to_string(),
            });
        }
        if scores.len() != labels.len() || scores.len() != weights.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "scores ({}), labels ({}), and weights ({}) lengths must match",
                    scores.len(),
                    labels.len(),
                    weights.len()
                ),
            });
        }
        validate_finite_f64_slice(OP, scores)?;
        for (i, &w) in weights.iter().enumerate() {
            require_finite_f64(OP, w)?;
            if w <= 0.0 {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("weights[{i}] = {w} must be > 0.0"),
                });
            }
        }
        fit_pava_core(scores, labels, Some(weights), budget)
    }

    /// Calibrate a single finite score via piecewise-linear interpolation.
    pub fn calibrate_score(&self, score: f64) -> Result<f64, OjasError> {
        const OP: &str = "IsotonicCalibrator::calibrate_score";
        let x = canonical_zero(require_finite_f64(OP, score)?);
        Ok(interpolate_piecewise_linear(
            &self.x_knots,
            &self.y_knots,
            x,
        ))
    }

    /// Calibrate a slice of `f64` scores into probabilities in `[0.0, 1.0]`.
    pub fn calibrate(&self, scores: &[f64], budget: &Budget) -> Result<Vec<f64>, OjasError> {
        const OP: &str = "IsotonicCalibrator::calibrate";
        validate_finite_f64_slice(OP, scores)?;
        build_f64_output(scores.len(), budget, |dst| {
            for &s in scores {
                dst.push(interpolate_piecewise_linear(
                    &self.x_knots,
                    &self.y_knots,
                    canonical_zero(s),
                ));
            }
        })
    }

    /// Calibrate a slice of `f32` scores into `f32` probabilities in `[0.0, 1.0]`.
    pub fn calibrate_f32(&self, scores: &[f32], budget: &Budget) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "IsotonicCalibrator::calibrate_f32";
        for &s in scores {
            if !s.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
        }
        build_f32_output(scores.len(), budget, |dst| {
            for &s in scores {
                let p = interpolate_piecewise_linear(
                    &self.x_knots,
                    &self.y_knots,
                    canonical_zero(f64::from(s)),
                );
                dst.push(p as f32);
            }
        })
    }
}

fn fit_pava_core(
    scores: &[f64],
    labels: &[bool],
    weights: Option<&[f64]>,
    budget: &Budget,
) -> Result<IsotonicCalibrator, OjasError> {
    let n = scores.len();
    let mut entries = Scratch::<SampleEntry>::try_extend(n, budget, |dst| {
        for i in 0..n {
            dst.push(SampleEntry {
                score: canonical_zero(scores[i]),
                label: if labels[i] { 1.0 } else { 0.0 },
                weight: weights.map_or(1.0, |ws| ws[i]),
                index: i,
            });
        }
    })?;

    // Stable deterministic sort by (score, original index).
    entries.as_mut_slice().sort_by(|a, b| {
        a.score
            .total_cmp(&b.score)
            .then_with(|| a.index.cmp(&b.index))
    });

    let mut blocks = Scratch::<PavaBlock>::try_alloc(n, budget)?;
    let block_slice = blocks.as_mut_slice();
    let mut stack_len = 0usize;

    let sorted = entries.as_slice();
    let mut idx = 0usize;
    while idx < n {
        // Pool all samples with the exact same score in deterministic index order.
        let score = sorted[idx].score;
        let mut sum_wy = 0.0f64;
        let mut sum_w = 0.0f64;
        while idx < n && sorted[idx].score == score {
            let e = sorted[idx];
            sum_wy += e.weight * e.label;
            sum_w += e.weight;
            idx += 1;
        }

        block_slice[stack_len] = PavaBlock {
            x_min: score,
            x_max: score,
            sum_wy,
            sum_w,
        };
        stack_len += 1;

        // Pool adjacent violators while top-1 value >= top value.
        while stack_len >= 2 {
            let prev = block_slice[stack_len - 2];
            let curr = block_slice[stack_len - 1];
            if prev.value() >= curr.value() {
                block_slice[stack_len - 2] = PavaBlock {
                    x_min: prev.x_min,
                    x_max: curr.x_max,
                    sum_wy: prev.sum_wy + curr.sum_wy,
                    sum_w: prev.sum_w + curr.sum_w,
                };
                stack_len -= 1;
            } else {
                break;
            }
        }
    }

    // Emit piecewise-linear knot pairs: each flat block emits [x_min, x_max] (or a
    // single knot if x_min == x_max).
    let mut knot_count = 0usize;
    for blk in &block_slice[..stack_len] {
        knot_count += if blk.x_min == blk.x_max { 1 } else { 2 };
    }
    let x_buf = Scratch::<f64>::try_extend(knot_count, budget, |dst| {
        for blk in &block_slice[..stack_len] {
            dst.push(blk.x_min);
            if blk.x_min != blk.x_max {
                dst.push(blk.x_max);
            }
        }
    })?;
    let y_buf = Scratch::<f64>::try_extend(knot_count, budget, |dst| {
        for blk in &block_slice[..stack_len] {
            let v = blk.value();
            dst.push(v);
            if blk.x_min != blk.x_max {
                dst.push(v);
            }
        }
    })?;

    IsotonicCalibrator::new(x_buf.as_slice().to_vec(), y_buf.as_slice().to_vec())
}

#[inline]
fn interpolate_piecewise_linear(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    // Binary search for the largest index `lo` with `xs[lo] <= x`.
    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dx = xs[hi] - xs[lo];
    if dx == 0.0 {
        return ys[lo];
    }
    let frac = (x - xs[lo]) / dx;
    (ys[lo] + frac * (ys[hi] - ys[lo])).clamp(0.0, 1.0)
}
