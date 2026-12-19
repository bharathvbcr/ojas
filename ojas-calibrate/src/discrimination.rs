//! Deterministic `f64` binary discrimination metrics and threshold-sweep
//! optimization with [`Budget`] / [`Scratch`] memory accounting.
//!
//! All metric computations and threshold sweeps operate on `f64` scores (or
//! logits) and boolean labels in a canonical, permutation-invariant order:
//!
//! - Input scores are validated to be non-empty, matched in length with labels,
//!   and strictly finite (no `NaN` or `±Inf`).
//! - Scores are normalized (`-0.0 -> +0.0`) and sorted descending using
//!   [`f64::total_cmp`].
//! - All samples sharing an equal score are aggregated atomically as a single
//!   tie group before updating cumulative counts, ensuring bit-identical results
//!   across arbitrary input permutations and thread counts.
//! - All temporary sorting, grouping, curve, and sweep buffers charge
//!   [`ojas_core::Budget`] through [`ojas_core::Scratch`].

use crate::math::{canonical_zero, compute_f_beta, require_finite_f64, validate_beta};
use ojas_core::{Budget, OjasError, Scratch};

/// Binary confusion matrix counts at a fixed decision threshold.
///
/// Predictions are positive when `score >= threshold` and negative otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ConfusionMatrix {
    /// True positives (`score >= threshold` and `label == true`).
    pub tp: u64,
    /// False positives (`score >= threshold` and `label == false`).
    pub fp: u64,
    /// True negatives (`score < threshold` and `label == false`).
    pub tn: u64,
    /// False negatives (`score < threshold` and `label == true`).
    pub fn_count: u64,
}

impl ConfusionMatrix {
    /// Total number of evaluated examples (`tp + fp + tn + fn_count`).
    pub fn total(&self) -> u64 {
        self.tp + self.fp + self.tn + self.fn_count
    }

    /// Total number of actual positive examples (`tp + fn_count`).
    pub fn positives(&self) -> u64 {
        self.tp + self.fn_count
    }

    /// Total number of actual negative examples (`tn + fp`).
    pub fn negatives(&self) -> u64 {
        self.tn + self.fp
    }

    /// Classification accuracy `(tp + tn) / total`. Returns `0.0` if `total == 0`.
    pub fn accuracy(&self) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            (self.tp + self.tn) as f64 / total as f64
        }
    }

    /// Positive predictive value `tp / (tp + fp)`. Returns `0.0` if `tp + fp == 0`.
    pub fn precision(&self) -> f64 {
        let denom = self.tp + self.fp;
        if denom == 0 {
            0.0
        } else {
            self.tp as f64 / denom as f64
        }
    }

    /// True positive rate (sensitivity) `tp / (tp + fn_count)`.
    /// Returns `0.0` if there are no actual positives.
    pub fn recall(&self) -> f64 {
        let denom = self.positives();
        if denom == 0 {
            0.0
        } else {
            self.tp as f64 / denom as f64
        }
    }

    /// Alias for [`Self::recall`] (true positive rate).
    pub fn tpr(&self) -> f64 {
        self.recall()
    }

    /// True negative rate (specificity) `tn / (tn + fp)`.
    /// Returns `0.0` if there are no actual negatives.
    pub fn specificity(&self) -> f64 {
        let denom = self.negatives();
        if denom == 0 {
            0.0
        } else {
            self.tn as f64 / denom as f64
        }
    }

    /// False positive rate `fp / (fp + tn)`.
    /// Returns `0.0` if there are no actual negatives.
    pub fn fpr(&self) -> f64 {
        let denom = self.negatives();
        if denom == 0 {
            0.0
        } else {
            self.fp as f64 / denom as f64
        }
    }

    /// Harmonic mean of precision and recall: `2 * tp / (2 * tp + fp + fn_count)`.
    /// Returns `0.0` when `2 * tp + fp + fn_count == 0`.
    pub fn f1(&self) -> f64 {
        let denom = 2 * self.tp + self.fp + self.fn_count;
        if denom == 0 {
            0.0
        } else {
            (2 * self.tp) as f64 / denom as f64
        }
    }

    /// Weighted harmonic mean of precision and recall for a positive finite `beta`.
    /// Returns `0.0` when the denominator is zero.
    pub fn f_beta(&self, beta: f64) -> Result<f64, OjasError> {
        const OP: &str = "ConfusionMatrix::f_beta";
        let beta = validate_beta(OP, beta)?;
        Ok(compute_f_beta(
            self.tp as f64,
            self.fp as f64,
            self.fn_count as f64,
            beta,
        ))
    }

    /// Youden's J statistic (`tpr - fpr`, equivalently `sensitivity + specificity - 1`).
    /// Returns `0.0` when either class has zero examples.
    pub fn youden_j(&self) -> f64 {
        if self.positives() == 0 || self.negatives() == 0 {
            0.0
        } else {
            self.tpr() - self.fpr()
        }
    }

    /// Matthews correlation coefficient (MCC) in `[-1.0, 1.0]`.
    /// Returns `0.0` when any marginal sum of the confusion matrix is zero.
    pub fn mcc(&self) -> f64 {
        let tp = self.tp as f64;
        let fp = self.fp as f64;
        let tn = self.tn as f64;
        let fn_ = self.fn_count as f64;
        let denom_sq = (tp + fp) * (tp + fn_) * (tn + fp) * (tn + fn_);
        if denom_sq <= 0.0 {
            0.0
        } else {
            (tp * tn - fp * fn_) / denom_sq.sqrt()
        }
    }

    /// Mean expected decision cost `(c_fp * fp + c_fn * fn_count) / total`.
    /// Returns `0.0` if `total == 0`.
    pub fn expected_cost(&self, cost: CostMatrix) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            (cost.false_positive_cost * self.fp as f64
                + cost.false_negative_cost * self.fn_count as f64)
                / total as f64
        }
    }
}

/// Asymmetric binary decision cost weights for false positives and false negatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostMatrix {
    /// Non-negative finite cost incurred per false positive.
    pub false_positive_cost: f64,
    /// Non-negative finite cost incurred per false negative.
    pub false_negative_cost: f64,
}

impl CostMatrix {
    /// Construct and validate an asymmetric cost matrix.
    ///
    /// Both `false_positive_cost` and `false_negative_cost` must be finite and
    /// non-negative (`>= 0.0`).
    pub fn new(false_positive_cost: f64, false_negative_cost: f64) -> Result<Self, OjasError> {
        let matrix = Self {
            false_positive_cost,
            false_negative_cost,
        };
        matrix.validate()?;
        Ok(matrix)
    }

    /// Validate that both cost weights are finite and non-negative.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "CostMatrix::validate";
        require_finite_f64(OP, self.false_positive_cost)?;
        if self.false_positive_cost < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "false_positive_cost ({}) must be >= 0.0",
                    self.false_positive_cost
                ),
            });
        }
        require_finite_f64(OP, self.false_negative_cost)?;
        if self.false_negative_cost < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "false_negative_cost ({}) must be >= 0.0",
                    self.false_negative_cost
                ),
            });
        }
        Ok(())
    }
}

/// A single operating point on a Receiver Operating Characteristic (ROC) curve.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RocPoint {
    /// Decision threshold associated with this operating point.
    pub threshold: f64,
    /// False positive rate at `threshold`.
    pub fpr: f64,
    /// True positive rate at `threshold`.
    pub tpr: f64,
}

/// A single operating point on a Precision-Recall (PR) curve.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PrPoint {
    /// Decision threshold associated with this operating point.
    pub threshold: f64,
    /// Recall (true positive rate) at `threshold`.
    pub recall: f64,
    /// Precision (positive predictive value) at `threshold`.
    pub precision: f64,
}

/// Objective optimized by [`threshold_sweep`] and [`optimize_threshold`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThresholdObjective {
    /// Maximize F1 score.
    F1,
    /// Maximize F-beta score for a positive finite `beta`.
    FBeta(f64),
    /// Maximize Youden's J statistic (`TPR - FPR`).
    YoudenJ,
    /// Maximize Matthews correlation coefficient (MCC).
    Mcc,
    /// Minimize mean expected decision cost under the given [`CostMatrix`].
    ExpectedCost(CostMatrix),
}

impl ThresholdObjective {
    /// Validate objective parameters (finite positive `beta` or valid [`CostMatrix`]).
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "ThresholdObjective::validate";
        match self {
            Self::F1 | Self::YoudenJ | Self::Mcc => Ok(()),
            Self::FBeta(beta) => {
                validate_beta(OP, *beta)?;
                Ok(())
            }
            Self::ExpectedCost(cost) => cost.validate(),
        }
    }

    fn evaluate(&self, cm: &ConfusionMatrix) -> f64 {
        match self {
            Self::F1 => cm.f1(),
            Self::FBeta(beta) => {
                compute_f_beta(cm.tp as f64, cm.fp as f64, cm.fn_count as f64, *beta)
            }
            Self::YoudenJ => cm.youden_j(),
            Self::Mcc => cm.mcc(),
            Self::ExpectedCost(cost) => cm.expected_cost(*cost),
        }
    }

    fn is_strictly_better(&self, candidate: f64, current_best: f64) -> bool {
        match self {
            Self::F1 | Self::FBeta(_) | Self::YoudenJ | Self::Mcc => candidate > current_best,
            Self::ExpectedCost(_) => candidate < current_best,
        }
    }
}

/// One evaluated candidate threshold from [`threshold_sweep`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThresholdSweepPoint {
    /// Candidate decision threshold (`score >= threshold` predicts positive).
    pub threshold: f64,
    /// Confusion matrix at `threshold`.
    pub confusion: ConfusionMatrix,
    /// Objective value at `threshold` (higher is better for F1/F-beta/Youden's J/MCC;
    /// lower is better for [`ThresholdObjective::ExpectedCost`]).
    pub objective_value: f64,
}

/// Optimal threshold and operating-point summary returned by [`optimize_threshold`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThresholdOptimization {
    /// Selected optimal threshold (`score >= threshold` predicts positive).
    pub threshold: f64,
    /// Objective that was optimized.
    pub objective: ThresholdObjective,
    /// Optimal objective value achieved at `threshold`.
    pub objective_value: f64,
    /// Confusion matrix at `threshold`.
    pub confusion: ConfusionMatrix,
}

/// Canonical tie-aggregated score group in descending score order.
#[derive(Clone, Copy, Debug, Default)]
struct ScoreGroup {
    score: f64,
    positives: u64,
    negatives: u64,
}

/// Validate inputs and build canonical tie-aggregated score groups sorted
/// strictly descending by score (`-0.0` normalized to `+0.0`), charging all
/// temporary buffers to `budget` through [`Scratch`].
fn validate_and_group(
    op: &'static str,
    scores: &[f64],
    labels: &[bool],
    budget: &Budget,
) -> Result<(Scratch<ScoreGroup>, u64, u64), OjasError> {
    if scores.is_empty() {
        return Err(OjasError::Shape {
            op,
            detail: "scores must be non-empty".to_string(),
        });
    }
    if scores.len() != labels.len() {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "scores length ({}) != labels length ({})",
                scores.len(),
                labels.len()
            ),
        });
    }
    for &raw_score in scores {
        if !raw_score.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
    }

    let mut total_pos = 0u64;
    let mut total_neg = 0u64;
    let mut pairs = Scratch::<(f64, bool)>::try_extend(scores.len(), budget, |dst| {
        for (&raw_score, &label) in scores.iter().zip(labels.iter()) {
            let score = canonical_zero(raw_score);
            if label {
                total_pos += 1;
            } else {
                total_neg += 1;
            }
            dst.push((score, label));
        }
    })?;

    // Sort descending by canonical total order on finite f64 values.
    pairs
        .as_mut_slice()
        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let sorted = pairs.as_slice();

    // Count distinct score groups so we can charge the exact Scratch size.
    let mut group_count = 0usize;
    for i in 0..sorted.len() {
        if i == 0 || sorted[i].0.to_bits() != sorted[i - 1].0.to_bits() {
            group_count += 1;
        }
    }

    let groups = Scratch::<ScoreGroup>::try_extend(group_count, budget, |dst| {
        for &(score, label) in sorted {
            if let Some(last) = dst.last_mut() {
                if last.score.to_bits() == score.to_bits() {
                    if label {
                        last.positives += 1;
                    } else {
                        last.negatives += 1;
                    }
                    continue;
                }
            }
            dst.push(ScoreGroup {
                score,
                positives: u64::from(label),
                negatives: u64::from(!label),
            });
        }
    })?;

    Ok((groups, total_pos, total_neg))
}

/// Compute the [`ConfusionMatrix`] for `scores` and `labels` at `threshold`.
///
/// An example is predicted positive when `score >= threshold`.
/// Rejects empty inputs, mismatched slice lengths, non-finite scores, and
/// `NaN` thresholds.
pub fn confusion_matrix(
    scores: &[f64],
    labels: &[bool],
    threshold: f64,
) -> Result<ConfusionMatrix, OjasError> {
    const OP: &str = "confusion_matrix";
    if threshold.is_nan() {
        return Err(OjasError::NonFinite { op: OP });
    }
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
    let mut cm = ConfusionMatrix::default();
    for (&score, &label) in scores.iter().zip(labels.iter()) {
        if !score.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let pred_pos = score >= threshold;
        match (pred_pos, label) {
            (true, true) => cm.tp += 1,
            (true, false) => cm.fp += 1,
            (false, false) => cm.tn += 1,
            (false, true) => cm.fn_count += 1,
        }
    }
    Ok(cm)
}

/// Compute precision at `threshold` (`score >= threshold` predicts positive).
pub fn precision(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, OjasError> {
    Ok(confusion_matrix(scores, labels, threshold)?.precision())
}

/// Compute recall (true positive rate) at `threshold`.
pub fn recall(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, OjasError> {
    Ok(confusion_matrix(scores, labels, threshold)?.recall())
}

/// Compute F1 score at `threshold`.
pub fn f1_score(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, OjasError> {
    Ok(confusion_matrix(scores, labels, threshold)?.f1())
}

/// Compute F-beta score at `threshold` for a positive finite `beta`.
pub fn f_beta(
    scores: &[f64],
    labels: &[bool],
    threshold: f64,
    beta: f64,
) -> Result<f64, OjasError> {
    const OP: &str = "f_beta";
    let beta = validate_beta(OP, beta)?;
    confusion_matrix(scores, labels, threshold)?.f_beta(beta)
}

/// Compute Youden's J statistic (`TPR - FPR`) at `threshold`.
pub fn youden_j(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, OjasError> {
    Ok(confusion_matrix(scores, labels, threshold)?.youden_j())
}

/// Compute Matthews correlation coefficient (MCC) at `threshold`.
pub fn mcc(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, OjasError> {
    Ok(confusion_matrix(scores, labels, threshold)?.mcc())
}

/// Compute the deterministic ROC curve starting at `(threshold = +Inf, fpr = 0, tpr = 0)`
/// followed by one point per distinct score in descending order.
///
/// All temporary sorting, grouping, and curve buffers charge `budget` via [`Scratch`].
/// When all labels are positive (`total_neg == 0`), `fpr` is `0.0` at every point.
/// When all labels are negative (`total_pos == 0`), `tpr` is `0.0` at every point.
pub fn roc_curve(
    scores: &[f64],
    labels: &[bool],
    budget: &Budget,
) -> Result<Vec<RocPoint>, OjasError> {
    const OP: &str = "roc_curve";
    let (groups, total_pos, total_neg) = validate_and_group(OP, scores, labels, budget)?;
    let group_slice = groups.as_slice();
    let curve = Scratch::<RocPoint>::try_extend(group_slice.len() + 1, budget, |dst| {
        dst.push(RocPoint {
            threshold: f64::INFINITY,
            fpr: 0.0,
            tpr: 0.0,
        });
        let mut cum_tp = 0u64;
        let mut cum_fp = 0u64;
        for group in group_slice {
            cum_tp += group.positives;
            cum_fp += group.negatives;
            let fpr = if total_neg == 0 {
                0.0
            } else {
                cum_fp as f64 / total_neg as f64
            };
            let tpr = if total_pos == 0 {
                0.0
            } else {
                cum_tp as f64 / total_pos as f64
            };
            dst.push(RocPoint {
                threshold: group.score,
                fpr,
                tpr,
            });
        }
    })?;
    Ok(curve.as_slice().to_vec())
}

/// Compute the Area Under the ROC Curve (ROC-AUC) via sequential `f64`
/// trapezoidal integration over the canonical tie-grouped ROC curve.
///
/// Returns `0.0` on degenerate single-class datasets (all-positive or
/// all-negative) where no cross-class pairs exist.
pub fn roc_auc(scores: &[f64], labels: &[bool], budget: &Budget) -> Result<f64, OjasError> {
    const OP: &str = "roc_auc";
    let (groups, total_pos, total_neg) = validate_and_group(OP, scores, labels, budget)?;
    let mut area = 0.0f64;
    let mut prev_fpr = 0.0f64;
    let mut prev_tpr = 0.0f64;
    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;
    for group in groups.as_slice() {
        cum_tp += group.positives;
        cum_fp += group.negatives;
        let fpr = if total_neg == 0 {
            0.0
        } else {
            cum_fp as f64 / total_neg as f64
        };
        let tpr = if total_pos == 0 {
            0.0
        } else {
            cum_tp as f64 / total_pos as f64
        };
        let dfpr = fpr - prev_fpr;
        area += dfpr * (prev_tpr + tpr) * 0.5;
        prev_fpr = fpr;
        prev_tpr = tpr;
    }
    Ok(area)
}

/// Compute the deterministic Precision-Recall (PR) curve starting at
/// `(threshold = +Inf, recall = 0, precision = 1)` followed by one point per
/// distinct score in descending order.
///
/// All temporary sorting, grouping, and curve buffers charge `budget` via [`Scratch`].
pub fn pr_curve(
    scores: &[f64],
    labels: &[bool],
    budget: &Budget,
) -> Result<Vec<PrPoint>, OjasError> {
    const OP: &str = "pr_curve";
    let (groups, total_pos, _total_neg) = validate_and_group(OP, scores, labels, budget)?;
    let group_slice = groups.as_slice();
    let curve = Scratch::<PrPoint>::try_extend(group_slice.len() + 1, budget, |dst| {
        dst.push(PrPoint {
            threshold: f64::INFINITY,
            recall: 0.0,
            precision: 1.0,
        });
        let mut cum_tp = 0u64;
        let mut cum_fp = 0u64;
        for group in group_slice {
            cum_tp += group.positives;
            cum_fp += group.negatives;
            let recall = if total_pos == 0 {
                0.0
            } else {
                cum_tp as f64 / total_pos as f64
            };
            let precision = cum_tp as f64 / (cum_tp + cum_fp) as f64;
            dst.push(PrPoint {
                threshold: group.score,
                recall,
                precision,
            });
        }
    })?;
    Ok(curve.as_slice().to_vec())
}

/// Compute the Area Under the Precision-Recall Curve (PR-AUC / Average Precision)
/// via sequential `f64` step integration `sum((recall[i] - recall[i-1]) * precision[i])`.
///
/// Returns `0.0` when there are no positive labels and `1.0` when all labels
/// are positive.
pub fn pr_auc(scores: &[f64], labels: &[bool], budget: &Budget) -> Result<f64, OjasError> {
    const OP: &str = "pr_auc";
    let (groups, total_pos, _total_neg) = validate_and_group(OP, scores, labels, budget)?;
    let mut area = 0.0f64;
    let mut prev_recall = 0.0f64;
    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;
    for group in groups.as_slice() {
        cum_tp += group.positives;
        cum_fp += group.negatives;
        let recall = if total_pos == 0 {
            0.0
        } else {
            cum_tp as f64 / total_pos as f64
        };
        let precision = cum_tp as f64 / (cum_tp + cum_fp) as f64;
        let drecall = recall - prev_recall;
        area += drecall * precision;
        prev_recall = recall;
    }
    Ok(area)
}

/// Evaluate `objective` across all canonical candidate thresholds in strictly
/// descending order.
///
/// The first point uses `threshold = f64::INFINITY` (predicting all negative),
/// followed by each distinct score in descending order (the final point uses
/// the minimum score, predicting all positive). All temporary buffers charge
/// `budget` via [`Scratch`].
pub fn threshold_sweep(
    scores: &[f64],
    labels: &[bool],
    objective: ThresholdObjective,
    budget: &Budget,
) -> Result<Vec<ThresholdSweepPoint>, OjasError> {
    const OP: &str = "threshold_sweep";
    objective.validate()?;
    let (groups, total_pos, total_neg) = validate_and_group(OP, scores, labels, budget)?;
    let group_slice = groups.as_slice();
    let points =
        Scratch::<ThresholdSweepPoint>::try_extend(group_slice.len() + 1, budget, |dst| {
            let init_cm = ConfusionMatrix {
                tp: 0,
                fp: 0,
                tn: total_neg,
                fn_count: total_pos,
            };
            dst.push(ThresholdSweepPoint {
                threshold: f64::INFINITY,
                confusion: init_cm,
                objective_value: objective.evaluate(&init_cm),
            });

            let mut cum_tp = 0u64;
            let mut cum_fp = 0u64;
            for group in group_slice {
                cum_tp += group.positives;
                cum_fp += group.negatives;
                let cm = ConfusionMatrix {
                    tp: cum_tp,
                    fp: cum_fp,
                    tn: total_neg - cum_fp,
                    fn_count: total_pos - cum_tp,
                };
                dst.push(ThresholdSweepPoint {
                    threshold: group.score,
                    confusion: cm,
                    objective_value: objective.evaluate(&cm),
                });
            }
        })?;
    Ok(points.as_slice().to_vec())
}

/// Select the deterministic optimal decision threshold for `objective`.
///
/// Evaluates candidate thresholds in strictly descending order and updates the
/// best operating point only on strict improvement, so exact ties
/// deterministically select the highest threshold.
pub fn optimize_threshold(
    scores: &[f64],
    labels: &[bool],
    objective: ThresholdObjective,
    budget: &Budget,
) -> Result<ThresholdOptimization, OjasError> {
    const OP: &str = "optimize_threshold";
    objective.validate()?;
    let (groups, total_pos, total_neg) = validate_and_group(OP, scores, labels, budget)?;

    let init_cm = ConfusionMatrix {
        tp: 0,
        fp: 0,
        tn: total_neg,
        fn_count: total_pos,
    };
    let mut best = ThresholdSweepPoint {
        threshold: f64::INFINITY,
        confusion: init_cm,
        objective_value: objective.evaluate(&init_cm),
    };

    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;
    for group in groups.as_slice() {
        cum_tp += group.positives;
        cum_fp += group.negatives;
        let cm = ConfusionMatrix {
            tp: cum_tp,
            fp: cum_fp,
            tn: total_neg - cum_fp,
            fn_count: total_pos - cum_tp,
        };
        let obj_val = objective.evaluate(&cm);
        if objective.is_strictly_better(obj_val, best.objective_value) {
            best = ThresholdSweepPoint {
                threshold: group.score,
                confusion: cm,
                objective_value: obj_val,
            };
        }
    }

    Ok(ThresholdOptimization {
        threshold: best.threshold,
        objective,
        objective_value: best.objective_value,
        confusion: best.confusion,
    })
}
