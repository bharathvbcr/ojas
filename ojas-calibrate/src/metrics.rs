//! Deterministic calibration diagnostics: ECE, MCE, Brier score, NLL, and
//! reliability diagrams (fixed-width or equal-mass bins).

use crate::math::{
    binary_prob_nll, canonical_zero, pairwise_sum, validate_multiclass_shape, validate_prob_f64,
    validate_probs_f64_slice, widen_f32_to_scratch, NLL_PROB_EPS,
};
use ojas_core::{ln_f64, Budget, OjasError, Scratch};

/// Tolerance for multiclass probability row sums (`|sum(p) - 1.0| <= tol`).
const MULTICLASS_SUM_TOL: f64 = 1e-4;

/// Binning strategy used to construct [`ReliabilityBin`]s in a [`CalibrationReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinningStrategy {
    /// Uniform-width left-closed bins partitioning `[0.0, 1.0]` into `num_bins` intervals.
    FixedWidth,
    /// Uniform-width right-closed bins using `i * (1.0 / num_bins)` interior edges,
    /// `partition_point(|edge| *edge < c).min(num_bins - 1)` assignment, and
    /// [`crate::pairwise_sum`] for per-bin mean confidence.
    FixedWidthRightClosed,
    /// Quantile (equal-mass) bins partitioning samples stably sorted by confidence.
    EqualMass,
}

/// Summary statistics for a single reliability diagram bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliabilityBin {
    /// Inclusive lower confidence bound of the bin.
    pub lower: f64,
    /// Upper confidence bound of the bin.
    pub upper: f64,
    /// Number of samples falling into this bin.
    pub count: usize,
    /// Mean predicted probability/confidence in this bin (`0.0` if `count == 0`).
    pub mean_confidence: f64,
    /// Empirical positive rate / top-1 accuracy in this bin (`0.0` if `count == 0`).
    pub empirical_accuracy: f64,
    /// Absolute calibration gap `|empirical_accuracy - mean_confidence|` (`0.0` if `count == 0`).
    pub calibration_gap: f64,
}

/// Full calibration diagnostic report for a validation split.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationReport {
    /// Total number of evaluated samples.
    pub sample_count: usize,
    /// Expected Calibration Error (`sum_b (n_b / N) * |acc_b - conf_b|`).
    pub ece: f64,
    /// Maximum Calibration Error (`max_{b: n_b > 0} |acc_b - conf_b|`).
    pub mce: f64,
    /// Mean Brier score.
    pub brier_score: f64,
    /// Mean negative log-likelihood (probabilities clamped to `[1e-15, 1 - 1e-15]`).
    pub nll: f64,
    /// Reliability diagram bins in ascending confidence order.
    pub bins: Vec<ReliabilityBin>,
}

/// Internal accumulator for fixed-width reliability bins.
#[derive(Clone, Copy, Debug, Default)]
struct BinAccum {
    count: usize,
    sum_conf: f64,
    sum_acc: f64,
}

/// Internal sortable entry for equal-mass reliability bins.
#[derive(Clone, Copy, Debug, Default)]
struct ConfEntry {
    conf: f64,
    acc: f64,
    index: usize,
}

impl CalibrationReport {
    /// Compute binary calibration diagnostics on `f64` probabilities in `[0.0, 1.0]`.
    pub fn binary(
        probs: &[f64],
        labels: &[bool],
        num_bins: usize,
        strategy: BinningStrategy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "CalibrationReport::binary";
        if num_bins == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "num_bins must be >= 1".to_string(),
            });
        }
        if probs.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "probs must be non-empty".to_string(),
            });
        }
        if probs.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "probs length ({}) != labels length ({})",
                    probs.len(),
                    labels.len()
                ),
            });
        }
        validate_probs_f64_slice(OP, probs)?;

        let n = probs.len();
        let inv_n = 1.0 / (n as f64);
        let mut brier_sum = 0.0f64;
        let mut nll_sum = 0.0f64;
        for i in 0..n {
            let p = probs[i];
            let y = if labels[i] { 1.0 } else { 0.0 };
            let diff = p - y;
            brier_sum += diff * diff;
            nll_sum += binary_prob_nll(p, labels[i]);
        }

        let (bins, ece, mce) = compute_bins(
            n,
            num_bins,
            strategy,
            budget,
            |i| probs[i],
            |i| if labels[i] { 1.0 } else { 0.0 },
        )?;

        Ok(Self {
            sample_count: n,
            ece,
            mce,
            brier_score: brier_sum * inv_n,
            nll: nll_sum * inv_n,
            bins,
        })
    }

    /// Compute binary calibration diagnostics on `f32` probabilities in `[0.0, 1.0]`.
    pub fn binary_f32(
        probs: &[f32],
        labels: &[bool],
        num_bins: usize,
        strategy: BinningStrategy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "CalibrationReport::binary_f32";
        if num_bins == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "num_bins must be >= 1".to_string(),
            });
        }
        if probs.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "probs must be non-empty".to_string(),
            });
        }
        if probs.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "probs length ({}) != labels length ({})",
                    probs.len(),
                    labels.len()
                ),
            });
        }
        let wide = widen_f32_to_scratch(OP, probs, budget)?;
        Self::binary(wide.as_slice(), labels, num_bins, strategy, budget)
    }

    /// Compute multiclass calibration diagnostics on row-major `f64` probabilities
    /// (`n * num_classes`) and class indices in `0..num_classes`.
    ///
    /// Reliability bins evaluate top-1 confidence (`max_c p[i, c]`) against top-1
    /// accuracy (`argmax_c p[i, c] == labels[i]`, with deterministic lowest-index
    /// tie-breaking). Brier score is the standard multiclass sum of squared
    /// probability residuals averaged over samples.
    pub fn multiclass(
        probs: &[f64],
        num_classes: usize,
        labels: &[usize],
        num_bins: usize,
        strategy: BinningStrategy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "CalibrationReport::multiclass";
        if num_bins == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "num_bins must be >= 1".to_string(),
            });
        }
        validate_multiclass_shape(OP, probs.len(), num_classes, labels)?;

        let n = labels.len();
        let inv_n = 1.0 / (n as f64);

        let mut top_conf = Scratch::<f64>::try_alloc(n, budget)?;
        let mut top_acc = Scratch::<f64>::try_alloc(n, budget)?;
        let conf_slice = top_conf.as_mut_slice();
        let acc_slice = top_acc.as_mut_slice();

        let mut brier_sum = 0.0f64;
        let mut nll_sum = 0.0f64;

        for (i, &target) in labels.iter().enumerate() {
            let row = &probs[i * num_classes..(i + 1) * num_classes];
            let mut row_sum = 0.0f64;
            let mut best_c = 0usize;
            let mut best_p = -1.0f64;
            for (c, &p_raw) in row.iter().enumerate() {
                let p = validate_prob_f64(OP, p_raw)?;
                row_sum += p;
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
                let y = if c == target { 1.0 } else { 0.0 };
                let diff = p - y;
                brier_sum += diff * diff;
            }
            if (row_sum - 1.0).abs() > MULTICLASS_SUM_TOL {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!(
                        "row {i} probabilities sum to {row_sum}, expected 1.0 +/- {MULTICLASS_SUM_TOL}"
                    ),
                });
            }
            let p_true = row[target].clamp(NLL_PROB_EPS, 1.0 - NLL_PROB_EPS);
            nll_sum += -ln_f64(p_true);
            conf_slice[i] = best_p;
            acc_slice[i] = if best_c == target { 1.0 } else { 0.0 };
        }

        let (bins, ece, mce) = compute_bins(
            n,
            num_bins,
            strategy,
            budget,
            |i| conf_slice[i],
            |i| acc_slice[i],
        )?;

        Ok(Self {
            sample_count: n,
            ece,
            mce,
            brier_score: brier_sum * inv_n,
            nll: nll_sum * inv_n,
            bins,
        })
    }

    /// Compute multiclass calibration diagnostics on row-major `f32` probabilities.
    pub fn multiclass_f32(
        probs: &[f32],
        num_classes: usize,
        labels: &[usize],
        num_bins: usize,
        strategy: BinningStrategy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "CalibrationReport::multiclass_f32";
        if num_bins == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "num_bins must be >= 1".to_string(),
            });
        }
        validate_multiclass_shape(OP, probs.len(), num_classes, labels)?;
        let wide = widen_f32_to_scratch(OP, probs, budget)?;
        Self::multiclass(
            wide.as_slice(),
            num_classes,
            labels,
            num_bins,
            strategy,
            budget,
        )
    }
}

fn compute_bins(
    n: usize,
    num_bins: usize,
    strategy: BinningStrategy,
    budget: &Budget,
    conf_at: impl Fn(usize) -> f64,
    acc_at: impl Fn(usize) -> f64,
) -> Result<(Vec<ReliabilityBin>, f64, f64), OjasError> {
    match strategy {
        BinningStrategy::FixedWidth => {
            let mut accums = Scratch::<BinAccum>::try_alloc(num_bins, budget)?;
            let slice = accums.as_mut_slice();
            let scale = num_bins as f64;
            for i in 0..n {
                let c = conf_at(i);
                let a = acc_at(i);
                let raw_idx = (c * scale).floor() as usize;
                let bin_idx = if raw_idx >= num_bins {
                    num_bins - 1
                } else {
                    raw_idx
                };
                slice[bin_idx].count += 1;
                slice[bin_idx].sum_conf += c;
                slice[bin_idx].sum_acc += a;
            }
            let inv_n = 1.0 / (n as f64);
            let mut bins = Vec::with_capacity(num_bins);
            let mut ece = 0.0f64;
            let mut mce = 0.0f64;
            for (b, acc) in slice.iter().enumerate() {
                let lower = (b as f64) / scale;
                let upper = ((b + 1) as f64) / scale;
                let (mean_conf, emp_acc, gap) = if acc.count > 0 {
                    let inv_c = 1.0 / (acc.count as f64);
                    let mc = acc.sum_conf * inv_c;
                    let ea = acc.sum_acc * inv_c;
                    let g = (ea - mc).abs();
                    ece += (acc.count as f64) * inv_n * g;
                    if g > mce {
                        mce = g;
                    }
                    (mc, ea, g)
                } else {
                    (0.0, 0.0, 0.0)
                };
                bins.push(ReliabilityBin {
                    lower,
                    upper,
                    count: acc.count,
                    mean_confidence: mean_conf,
                    empirical_accuracy: emp_acc,
                    calibration_gap: gap,
                });
            }
            Ok((bins, ece, mce))
        }
        BinningStrategy::FixedWidthRightClosed => {
            let step = 1.0 / (num_bins as f64);
            let interior = Scratch::<f64>::try_extend(num_bins.saturating_sub(1), budget, |dst| {
                for i in 1..num_bins {
                    dst.push((i as f64) * step);
                }
            })?;
            let interior_slice = interior.as_slice();

            let mut counts = Scratch::<usize>::try_alloc(num_bins, budget)?;
            let mut bin_ids = Scratch::<usize>::try_alloc(n, budget)?;
            {
                let counts_mut = counts.as_mut_slice();
                let bin_ids_mut = bin_ids.as_mut_slice();
                for (i, slot) in bin_ids_mut.iter_mut().enumerate() {
                    let c = conf_at(i);
                    let bin_idx = interior_slice
                        .partition_point(|edge| *edge < c)
                        .min(num_bins - 1);
                    *slot = bin_idx;
                    counts_mut[bin_idx] += 1;
                }
            }

            let offsets = Scratch::<usize>::try_extend(num_bins + 1, budget, |dst| {
                let mut acc = 0usize;
                dst.push(0);
                for &cnt in counts.as_slice() {
                    acc += cnt;
                    dst.push(acc);
                }
            })?;
            let mut write_pos =
                Scratch::<usize>::try_from_slice(&offsets.as_slice()[..num_bins], budget)?;
            let mut packed_conf = Scratch::<f64>::try_alloc(n, budget)?;
            let mut sum_acc = Scratch::<f64>::try_alloc(num_bins, budget)?;
            {
                let bin_ids_slice = bin_ids.as_slice();
                let write_pos_mut = write_pos.as_mut_slice();
                let packed_conf_mut = packed_conf.as_mut_slice();
                let sum_acc_mut = sum_acc.as_mut_slice();
                for (i, &bin_idx) in bin_ids_slice.iter().enumerate() {
                    let pos = write_pos_mut[bin_idx];
                    packed_conf_mut[pos] = conf_at(i);
                    write_pos_mut[bin_idx] = pos + 1;
                    sum_acc_mut[bin_idx] += acc_at(i);
                }
            }

            let total = n as f64;
            let offsets_slice = offsets.as_slice();
            let packed_conf_slice = packed_conf.as_slice();
            let sum_acc_slice = sum_acc.as_slice();
            let mut bins = Vec::with_capacity(num_bins);
            let mut ece = 0.0f64;
            let mut mce = 0.0f64;
            for b in 0..num_bins {
                let start = offsets_slice[b];
                let end = offsets_slice[b + 1];
                let count = end - start;
                let lower = if b == 0 { 0.0 } else { (b as f64) * step };
                let upper = if b + 1 == num_bins {
                    1.0
                } else {
                    ((b + 1) as f64) * step
                };
                let (mean_conf, emp_acc, gap) = if count > 0 {
                    let count_f = count as f64;
                    let mc = pairwise_sum(&packed_conf_slice[start..end]) / count_f;
                    let ea = sum_acc_slice[b] / count_f;
                    let g = (ea - mc).abs();
                    ece += (count_f / total) * g;
                    if g > mce {
                        mce = g;
                    }
                    (mc, ea, g)
                } else {
                    (0.0, 0.0, 0.0)
                };
                bins.push(ReliabilityBin {
                    lower,
                    upper,
                    count,
                    mean_confidence: mean_conf,
                    empirical_accuracy: emp_acc,
                    calibration_gap: gap,
                });
            }
            Ok((bins, ece, mce))
        }
        BinningStrategy::EqualMass => {
            let mut entries = Scratch::<ConfEntry>::try_extend(n, budget, |dst| {
                for i in 0..n {
                    dst.push(ConfEntry {
                        conf: canonical_zero(conf_at(i)),
                        acc: acc_at(i),
                        index: i,
                    });
                }
            })?;
            entries.as_mut_slice().sort_by(|a, b| {
                a.conf
                    .total_cmp(&b.conf)
                    .then_with(|| a.index.cmp(&b.index))
            });
            let sorted = entries.as_slice();
            let base = n / num_bins;
            let rem = n % num_bins;
            let inv_n = 1.0 / (n as f64);

            let mut bins = Vec::with_capacity(num_bins);
            let mut ece = 0.0f64;
            let mut mce = 0.0f64;
            let mut start = 0usize;
            for b in 0..num_bins {
                let count = base + usize::from(b < rem);
                let end = start + count;
                if count > 0 {
                    let mut sum_conf = 0.0f64;
                    let mut sum_acc = 0.0f64;
                    for e in &sorted[start..end] {
                        sum_conf += e.conf;
                        sum_acc += e.acc;
                    }
                    let inv_c = 1.0 / (count as f64);
                    let mc = sum_conf * inv_c;
                    let ea = sum_acc * inv_c;
                    let gap = (ea - mc).abs();
                    ece += (count as f64) * inv_n * gap;
                    if gap > mce {
                        mce = gap;
                    }
                    bins.push(ReliabilityBin {
                        lower: sorted[start].conf,
                        upper: sorted[end - 1].conf,
                        count,
                        mean_confidence: mc,
                        empirical_accuracy: ea,
                        calibration_gap: gap,
                    });
                } else {
                    bins.push(ReliabilityBin {
                        lower: 0.0,
                        upper: 0.0,
                        count: 0,
                        mean_confidence: 0.0,
                        empirical_accuracy: 0.0,
                        calibration_gap: 0.0,
                    });
                }
                start = end;
            }
            Ok((bins, ece, mce))
        }
    }
}
