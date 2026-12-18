//! Deterministic `f64` binary classification metrics and threshold-sweep
//! optimization.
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
//! - Curves and areas are accumulated sequentially in `f64`.
//!
//! # Example
//!
//! ```
//! use ojas_train::metrics::{
//!     optimize_threshold, pr_auc, roc_auc, CostMatrix, ThresholdObjective,
//! };
//!
//! let scores = [0.9, 0.7, 0.4, 0.1];
//! let labels = [true, true, false, false];
//!
//! assert!((roc_auc(&scores, &labels)? - 1.0).abs() < 1e-12);
//! assert!((pr_auc(&scores, &labels)? - 1.0).abs() < 1e-12);
//!
//! let cost = CostMatrix::new(5.0, 1.0)?;
//! let opt = optimize_threshold(&scores, &labels, ThresholdObjective::ExpectedCost(cost))?;
//! assert_eq!(opt.confusion.fp, 0);
//! assert_eq!(opt.confusion.fn_count, 0);
//! # Ok::<(), ojas_train::metrics::MetricsError>(())
//! ```

use std::fmt;

/// Errors returned by binary classification metric and threshold-sweep functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetricsError {
    /// Input score or label slices were empty.
    EmptyInput,
    /// Score and label slices had different lengths.
    LengthMismatch {
        /// Number of elements in the scores slice.
        scores: usize,
        /// Number of elements in the labels slice.
        labels: usize,
    },
    /// A score or logit was `NaN` or infinite (`±Inf`).
    NonFiniteScore {
        /// Zero-based index of the first non-finite score.
        index: usize,
    },
    /// A threshold argument was `NaN`.
    InvalidThreshold,
    /// A cost matrix contained negative or non-finite cost weights.
    InvalidCostMatrix {
        /// Description of the invalid cost weight.
        detail: String,
    },
}

impl fmt::Display for MetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("binary metrics require non-empty scores and labels"),
            Self::LengthMismatch { scores, labels } => write!(
                f,
                "score and label slice lengths differ: scores={scores}, labels={labels}"
            ),
            Self::NonFiniteScore { index } => {
                write!(f, "non-finite score at index {index}")
            }
            Self::InvalidThreshold => f.write_str("threshold must not be NaN"),
            Self::InvalidCostMatrix { detail } => write!(f, "invalid cost matrix: {detail}"),
        }
    }
}

impl std::error::Error for MetricsError {}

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
    pub fn new(false_positive_cost: f64, false_negative_cost: f64) -> Result<Self, MetricsError> {
        let matrix = Self {
            false_positive_cost,
            false_negative_cost,
        };
        matrix.validate()?;
        Ok(matrix)
    }

    /// Validate that both cost weights are finite and non-negative.
    pub fn validate(&self) -> Result<(), MetricsError> {
        if !self.false_positive_cost.is_finite() || self.false_positive_cost < 0.0 {
            return Err(MetricsError::InvalidCostMatrix {
                detail: format!(
                    "false_positive_cost ({}) must be finite and >= 0",
                    self.false_positive_cost
                ),
            });
        }
        if !self.false_negative_cost.is_finite() || self.false_negative_cost < 0.0 {
            return Err(MetricsError::InvalidCostMatrix {
                detail: format!(
                    "false_negative_cost ({}) must be finite and >= 0",
                    self.false_negative_cost
                ),
            });
        }
        Ok(())
    }
}

/// A single operating point on a Receiver Operating Characteristic (ROC) curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocPoint {
    /// Decision threshold associated with this operating point.
    pub threshold: f64,
    /// False positive rate at `threshold`.
    pub fpr: f64,
    /// True positive rate at `threshold`.
    pub tpr: f64,
}

/// A single operating point on a Precision-Recall (PR) curve.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// Maximize Youden's J statistic (`TPR - FPR`).
    YoudenJ,
    /// Maximize Matthews correlation coefficient (MCC).
    Mcc,
    /// Minimize mean expected decision cost under the given [`CostMatrix`].
    ExpectedCost(CostMatrix),
}

impl ThresholdObjective {
    fn validate(&self) -> Result<(), MetricsError> {
        if let Self::ExpectedCost(cost) = self {
            cost.validate()?;
        }
        Ok(())
    }

    fn evaluate(&self, cm: &ConfusionMatrix) -> f64 {
        match self {
            Self::F1 => cm.f1(),
            Self::YoudenJ => cm.youden_j(),
            Self::Mcc => cm.mcc(),
            Self::ExpectedCost(cost) => cm.expected_cost(*cost),
        }
    }

    fn is_strictly_better(&self, candidate: f64, current_best: f64) -> bool {
        match self {
            Self::F1 | Self::YoudenJ | Self::Mcc => candidate > current_best,
            Self::ExpectedCost(_) => candidate < current_best,
        }
    }
}

/// One evaluated candidate threshold from [`threshold_sweep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThresholdSweepPoint {
    /// Candidate decision threshold (`score >= threshold` predicts positive).
    pub threshold: f64,
    /// Confusion matrix at `threshold`.
    pub confusion: ConfusionMatrix,
    /// Objective value at `threshold` (higher is better for F1/Youden's J/MCC;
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
struct ScoreGroup {
    score: f64,
    positives: u64,
    negatives: u64,
}

/// Validate inputs and build canonical tie-aggregated score groups sorted
/// strictly descending by score (`-0.0` normalized to `+0.0`).
fn validate_and_group(
    scores: &[f64],
    labels: &[bool],
) -> Result<(Vec<ScoreGroup>, u64, u64), MetricsError> {
    if scores.is_empty() && labels.is_empty() {
        return Err(MetricsError::EmptyInput);
    }
    if scores.len() != labels.len() {
        return Err(MetricsError::LengthMismatch {
            scores: scores.len(),
            labels: labels.len(),
        });
    }
    let mut pairs: Vec<(f64, bool)> = Vec::with_capacity(scores.len());
    let mut total_pos = 0u64;
    let mut total_neg = 0u64;
    for (index, (&raw_score, &label)) in scores.iter().zip(labels.iter()).enumerate() {
        if !raw_score.is_finite() {
            return Err(MetricsError::NonFiniteScore { index });
        }
        // Normalize -0.0 to +0.0 so both belong to the same canonical tie group.
        let score = if raw_score == 0.0 { 0.0 } else { raw_score };
        if label {
            total_pos += 1;
        } else {
            total_neg += 1;
        }
        pairs.push((score, label));
    }

    // Sort descending by canonical total order on finite f64 values.
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut groups: Vec<ScoreGroup> = Vec::new();
    for (score, label) in pairs {
        if let Some(last) = groups.last_mut() {
            if last.score.to_bits() == score.to_bits() {
                if label {
                    last.positives += 1;
                } else {
                    last.negatives += 1;
                }
                continue;
            }
        }
        groups.push(ScoreGroup {
            score,
            positives: u64::from(label),
            negatives: u64::from(!label),
        });
    }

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
) -> Result<ConfusionMatrix, MetricsError> {
    if threshold.is_nan() {
        return Err(MetricsError::InvalidThreshold);
    }
    if scores.is_empty() && labels.is_empty() {
        return Err(MetricsError::EmptyInput);
    }
    if scores.len() != labels.len() {
        return Err(MetricsError::LengthMismatch {
            scores: scores.len(),
            labels: labels.len(),
        });
    }
    let mut cm = ConfusionMatrix::default();
    for (index, (&score, &label)) in scores.iter().zip(labels.iter()).enumerate() {
        if !score.is_finite() {
            return Err(MetricsError::NonFiniteScore { index });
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
pub fn precision(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, MetricsError> {
    Ok(confusion_matrix(scores, labels, threshold)?.precision())
}

/// Compute recall (true positive rate) at `threshold`.
pub fn recall(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, MetricsError> {
    Ok(confusion_matrix(scores, labels, threshold)?.recall())
}

/// Compute F1 score at `threshold`.
pub fn f1_score(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, MetricsError> {
    Ok(confusion_matrix(scores, labels, threshold)?.f1())
}

/// Compute Youden's J statistic (`TPR - FPR`) at `threshold`.
pub fn youden_j(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, MetricsError> {
    Ok(confusion_matrix(scores, labels, threshold)?.youden_j())
}

/// Compute Matthews correlation coefficient (MCC) at `threshold`.
pub fn mcc(scores: &[f64], labels: &[bool], threshold: f64) -> Result<f64, MetricsError> {
    Ok(confusion_matrix(scores, labels, threshold)?.mcc())
}

/// Compute the deterministic ROC curve starting at `(threshold = +Inf, fpr = 0, tpr = 0)`
/// followed by one point per distinct score in descending order.
///
/// When all labels are positive (`total_neg == 0`), `fpr` is `0.0` at every point.
/// When all labels are negative (`total_pos == 0`), `tpr` is `0.0` at every point.
pub fn roc_curve(scores: &[f64], labels: &[bool]) -> Result<Vec<RocPoint>, MetricsError> {
    let (groups, total_pos, total_neg) = validate_and_group(scores, labels)?;
    let mut curve = Vec::with_capacity(groups.len() + 1);
    curve.push(RocPoint {
        threshold: f64::INFINITY,
        fpr: 0.0,
        tpr: 0.0,
    });
    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;
    for group in groups {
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
        curve.push(RocPoint {
            threshold: group.score,
            fpr,
            tpr,
        });
    }
    Ok(curve)
}

/// Compute the Area Under the ROC Curve (ROC-AUC) via sequential `f64`
/// trapezoidal integration over [`roc_curve`].
///
/// Returns `0.0` on degenerate single-class datasets (all-positive or
/// all-negative) where no cross-class pairs exist.
pub fn roc_auc(scores: &[f64], labels: &[bool]) -> Result<f64, MetricsError> {
    let curve = roc_curve(scores, labels)?;
    let mut area = 0.0f64;
    for window in curve.windows(2) {
        let dfpr = window[1].fpr - window[0].fpr;
        area += dfpr * (window[0].tpr + window[1].tpr) * 0.5;
    }
    Ok(area)
}

/// Compute the deterministic Precision-Recall (PR) curve starting at
/// `(threshold = +Inf, recall = 0, precision = 1)` followed by one point per
/// distinct score in descending order.
pub fn pr_curve(scores: &[f64], labels: &[bool]) -> Result<Vec<PrPoint>, MetricsError> {
    let (groups, total_pos, _total_neg) = validate_and_group(scores, labels)?;
    let mut curve = Vec::with_capacity(groups.len() + 1);
    curve.push(PrPoint {
        threshold: f64::INFINITY,
        recall: 0.0,
        precision: 1.0,
    });
    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;
    for group in groups {
        cum_tp += group.positives;
        cum_fp += group.negatives;
        let recall = if total_pos == 0 {
            0.0
        } else {
            cum_tp as f64 / total_pos as f64
        };
        let precision = cum_tp as f64 / (cum_tp + cum_fp) as f64;
        curve.push(PrPoint {
            threshold: group.score,
            recall,
            precision,
        });
    }
    Ok(curve)
}

/// Compute the Area Under the Precision-Recall Curve (PR-AUC / Average Precision)
/// via sequential `f64` step integration `sum((recall[i] - recall[i-1]) * precision[i])`.
///
/// Returns `0.0` when there are no positive labels and `1.0` when all labels
/// are positive.
pub fn pr_auc(scores: &[f64], labels: &[bool]) -> Result<f64, MetricsError> {
    let curve = pr_curve(scores, labels)?;
    let mut area = 0.0f64;
    for window in curve.windows(2) {
        let drecall = window[1].recall - window[0].recall;
        area += drecall * window[1].precision;
    }
    Ok(area)
}

/// Evaluate `objective` across all canonical candidate thresholds in strictly
/// descending order.
///
/// The first point uses `threshold = f64::INFINITY` (predicting all negative),
/// followed by each distinct score in descending order (the final point uses
/// the minimum score, predicting all positive). Because tied scores are grouped
/// atomically, the returned sweep is bit-identical across input permutations.
pub fn threshold_sweep(
    scores: &[f64],
    labels: &[bool],
    objective: ThresholdObjective,
) -> Result<Vec<ThresholdSweepPoint>, MetricsError> {
    objective.validate()?;
    let (groups, total_pos, total_neg) = validate_and_group(scores, labels)?;
    let mut points = Vec::with_capacity(groups.len() + 1);

    let mut cum_tp = 0u64;
    let mut cum_fp = 0u64;

    // All-negative operating point (threshold = +Inf).
    let init_cm = ConfusionMatrix {
        tp: 0,
        fp: 0,
        tn: total_neg,
        fn_count: total_pos,
    };
    points.push(ThresholdSweepPoint {
        threshold: f64::INFINITY,
        confusion: init_cm,
        objective_value: objective.evaluate(&init_cm),
    });

    for group in groups {
        cum_tp += group.positives;
        cum_fp += group.negatives;
        let cm = ConfusionMatrix {
            tp: cum_tp,
            fp: cum_fp,
            tn: total_neg - cum_fp,
            fn_count: total_pos - cum_tp,
        };
        points.push(ThresholdSweepPoint {
            threshold: group.score,
            confusion: cm,
            objective_value: objective.evaluate(&cm),
        });
    }

    Ok(points)
}

/// Select the deterministic optimal decision threshold for `objective`.
///
/// Evaluates [`threshold_sweep`] in strictly descending threshold order and
/// updates the best operating point only on strict improvement, so exact ties
/// deterministically select the highest threshold.
pub fn optimize_threshold(
    scores: &[f64],
    labels: &[bool],
    objective: ThresholdObjective,
) -> Result<ThresholdOptimization, MetricsError> {
    let sweep = threshold_sweep(scores, labels, objective)?;
    let mut best = sweep[0];
    for point in sweep.into_iter().skip(1) {
        if objective.is_strictly_better(point.objective_value, best.objective_value) {
            best = point;
        }
    }
    Ok(ThresholdOptimization {
        threshold: best.threshold,
        objective,
        objective_value: best.objective_value,
        confusion: best.confusion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn perfect_ranking_analytical_metrics() {
        let scores = [3.0, 2.0, -1.0, -2.0];
        let labels = [true, true, false, false];

        assert_eq!(roc_auc(&scores, &labels).unwrap(), 1.0);
        assert_eq!(pr_auc(&scores, &labels).unwrap(), 1.0);

        let cm = confusion_matrix(&scores, &labels, 0.0).unwrap();
        assert_eq!(
            cm,
            ConfusionMatrix {
                tp: 2,
                fp: 0,
                tn: 2,
                fn_count: 0,
            }
        );
        assert_eq!(precision(&scores, &labels, 0.0).unwrap(), 1.0);
        assert_eq!(recall(&scores, &labels, 0.0).unwrap(), 1.0);
        assert_eq!(f1_score(&scores, &labels, 0.0).unwrap(), 1.0);
        assert_eq!(youden_j(&scores, &labels, 0.0).unwrap(), 1.0);
        assert_eq!(mcc(&scores, &labels, 0.0).unwrap(), 1.0);

        for obj in [
            ThresholdObjective::F1,
            ThresholdObjective::YoudenJ,
            ThresholdObjective::Mcc,
        ] {
            let opt = optimize_threshold(&scores, &labels, obj).unwrap();
            assert_eq!(opt.threshold, 2.0);
            assert_eq!(opt.objective_value, 1.0);
            assert_eq!(opt.confusion, cm);
        }
    }

    #[test]
    fn inverted_ranking_analytical_metrics() {
        let scores = [-2.0, -1.0, 1.0, 2.0];
        let labels = [true, true, false, false];

        assert_eq!(roc_auc(&scores, &labels).unwrap(), 0.0);
        // PR curve points: (+Inf, 0, 1), (2, 0, 0), (1, 0, 0), (-1, 0.5, 1/3), (-2, 1.0, 2/4)
        // AP = 0.5 * (1/3) + 0.5 * (1/2) = 1/6 + 1/4 = 5/12
        let expected_ap = 5.0 / 12.0;
        assert!(approx_eq(
            pr_auc(&scores, &labels).unwrap(),
            expected_ap,
            1e-15
        ));
    }

    #[test]
    fn tied_scores_analytical_metrics_and_neg_zero_normalization() {
        let scores = [0.0, -0.0, 0.0, -0.0];
        let labels = [true, false, true, false];

        let roc = roc_curve(&scores, &labels).unwrap();
        assert_eq!(roc.len(), 2);
        assert_eq!(roc[0].fpr, 0.0);
        assert_eq!(roc[0].tpr, 0.0);
        assert_eq!(roc[1].threshold.to_bits(), 0.0f64.to_bits());
        assert_eq!(roc[1].fpr, 1.0);
        assert_eq!(roc[1].tpr, 1.0);
        assert_eq!(roc_auc(&scores, &labels).unwrap(), 0.5);
        assert_eq!(pr_auc(&scores, &labels).unwrap(), 0.5);
    }

    #[test]
    fn all_positive_and_all_negative_datasets() {
        let scores = [1.5, 0.5, -0.5];
        let all_pos = [true, true, true];
        let all_neg = [false, false, false];

        assert_eq!(roc_auc(&scores, &all_pos).unwrap(), 0.0);
        assert_eq!(pr_auc(&scores, &all_pos).unwrap(), 1.0);
        assert_eq!(youden_j(&scores, &all_pos, 0.0).unwrap(), 0.0);
        assert_eq!(mcc(&scores, &all_pos, 0.0).unwrap(), 0.0);
        assert!(approx_eq(
            f1_score(&scores, &all_pos, 0.0).unwrap(),
            0.8,
            1e-15
        ));

        assert_eq!(roc_auc(&scores, &all_neg).unwrap(), 0.0);
        assert_eq!(pr_auc(&scores, &all_neg).unwrap(), 0.0);
        assert_eq!(precision(&scores, &all_neg, 0.0).unwrap(), 0.0);
        assert_eq!(recall(&scores, &all_neg, 0.0).unwrap(), 0.0);
        assert_eq!(f1_score(&scores, &all_neg, 0.0).unwrap(), 0.0);
        assert_eq!(youden_j(&scores, &all_neg, 0.0).unwrap(), 0.0);
        assert_eq!(mcc(&scores, &all_neg, 0.0).unwrap(), 0.0);
    }

    #[test]
    fn asymmetric_cost_matrix_shifts_optimal_threshold() {
        // Scores with an overlapping middle region:
        // 0.9 (+), 0.7 (-), 0.6 (+), 0.3 (-), 0.1 (-)
        let scores = [0.9, 0.7, 0.6, 0.3, 0.1];
        let labels = [true, false, true, false, false];

        // High false-positive cost favors a strict threshold (0.9: 0 FP, 1 FN).
        let strict_cost = CostMatrix::new(10.0, 1.0).unwrap();
        let strict_opt = optimize_threshold(
            &scores,
            &labels,
            ThresholdObjective::ExpectedCost(strict_cost),
        )
        .unwrap();
        assert_eq!(strict_opt.threshold, 0.9);
        assert_eq!(strict_opt.confusion.fp, 0);
        assert_eq!(strict_opt.confusion.fn_count, 1);
        assert!(approx_eq(strict_opt.objective_value, 1.0 / 5.0, 1e-15));

        // High false-negative cost favors a permissive threshold (0.6: 1 FP, 0 FN).
        let recall_cost = CostMatrix::new(1.0, 10.0).unwrap();
        let recall_opt = optimize_threshold(
            &scores,
            &labels,
            ThresholdObjective::ExpectedCost(recall_cost),
        )
        .unwrap();
        assert_eq!(recall_opt.threshold, 0.6);
        assert_eq!(recall_opt.confusion.fp, 1);
        assert_eq!(recall_opt.confusion.fn_count, 0);
        assert!(approx_eq(recall_opt.objective_value, 1.0 / 5.0, 1e-15));

        // Extreme FP cost when the top score is negative selects +Inf (all negative).
        let neg_top_scores = [0.95, 0.5, 0.1];
        let neg_top_labels = [false, true, false];
        let extreme_fp = CostMatrix::new(100.0, 1.0).unwrap();
        let all_neg_opt = optimize_threshold(
            &neg_top_scores,
            &neg_top_labels,
            ThresholdObjective::ExpectedCost(extreme_fp),
        )
        .unwrap();
        assert!(all_neg_opt.threshold.is_infinite() && all_neg_opt.threshold.is_sign_positive());
        assert_eq!(
            confusion_matrix(&neg_top_scores, &neg_top_labels, all_neg_opt.threshold).unwrap(),
            all_neg_opt.confusion
        );
    }

    #[test]
    fn bit_identical_across_permutations_and_threads() {
        let base_scores = [0.9, 0.5, 0.5, 0.2, 0.8, 0.5, -0.1, 0.2, 0.9, -0.4];
        let base_labels = [
            true, true, false, false, true, false, false, true, false, false,
        ];
        let cost = CostMatrix::new(3.5, 1.25).unwrap();

        let ref_roc_auc = roc_auc(&base_scores, &base_labels).unwrap().to_bits();
        let ref_pr_auc = pr_auc(&base_scores, &base_labels).unwrap().to_bits();
        let ref_f1 =
            optimize_threshold(&base_scores, &base_labels, ThresholdObjective::F1).unwrap();
        let ref_j =
            optimize_threshold(&base_scores, &base_labels, ThresholdObjective::YoudenJ).unwrap();
        let ref_mcc =
            optimize_threshold(&base_scores, &base_labels, ThresholdObjective::Mcc).unwrap();
        let ref_cost = optimize_threshold(
            &base_scores,
            &base_labels,
            ThresholdObjective::ExpectedCost(cost),
        )
        .unwrap();

        let perms: [[usize; 10]; 4] = [
            [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
            [2, 5, 0, 9, 1, 8, 3, 7, 4, 6],
            [4, 1, 6, 2, 0, 7, 9, 3, 5, 8],
            [5, 2, 1, 7, 3, 8, 0, 4, 9, 6],
        ];

        std::thread::scope(|s| {
            for perm in &perms {
                s.spawn(move || {
                    let p_scores: Vec<f64> = perm.iter().map(|&i| base_scores[i]).collect();
                    let p_labels: Vec<bool> = perm.iter().map(|&i| base_labels[i]).collect();

                    assert_eq!(
                        roc_auc(&p_scores, &p_labels).unwrap().to_bits(),
                        ref_roc_auc
                    );
                    assert_eq!(pr_auc(&p_scores, &p_labels).unwrap().to_bits(), ref_pr_auc);

                    let opt_f1 =
                        optimize_threshold(&p_scores, &p_labels, ThresholdObjective::F1).unwrap();
                    assert_eq!(opt_f1.threshold.to_bits(), ref_f1.threshold.to_bits());
                    assert_eq!(
                        opt_f1.objective_value.to_bits(),
                        ref_f1.objective_value.to_bits()
                    );
                    assert_eq!(opt_f1.confusion, ref_f1.confusion);

                    let opt_j =
                        optimize_threshold(&p_scores, &p_labels, ThresholdObjective::YoudenJ)
                            .unwrap();
                    assert_eq!(opt_j.threshold.to_bits(), ref_j.threshold.to_bits());
                    assert_eq!(
                        opt_j.objective_value.to_bits(),
                        ref_j.objective_value.to_bits()
                    );

                    let opt_mcc =
                        optimize_threshold(&p_scores, &p_labels, ThresholdObjective::Mcc).unwrap();
                    assert_eq!(opt_mcc.threshold.to_bits(), ref_mcc.threshold.to_bits());
                    assert_eq!(
                        opt_mcc.objective_value.to_bits(),
                        ref_mcc.objective_value.to_bits()
                    );

                    let opt_cost = optimize_threshold(
                        &p_scores,
                        &p_labels,
                        ThresholdObjective::ExpectedCost(cost),
                    )
                    .unwrap();
                    assert_eq!(opt_cost.threshold.to_bits(), ref_cost.threshold.to_bits());
                    assert_eq!(
                        opt_cost.objective_value.to_bits(),
                        ref_cost.objective_value.to_bits()
                    );
                });
            }
        });
    }

    #[test]
    fn malformed_inputs_fail_closed() {
        assert_eq!(roc_auc(&[], &[]), Err(MetricsError::EmptyInput));
        assert_eq!(pr_auc(&[], &[]), Err(MetricsError::EmptyInput));
        assert_eq!(
            confusion_matrix(&[], &[], 0.0),
            Err(MetricsError::EmptyInput)
        );
        assert_eq!(
            threshold_sweep(&[], &[], ThresholdObjective::F1),
            Err(MetricsError::EmptyInput)
        );

        assert_eq!(
            roc_auc(&[0.5, 0.2], &[true]),
            Err(MetricsError::LengthMismatch {
                scores: 2,
                labels: 1,
            })
        );
        assert_eq!(
            confusion_matrix(&[0.5], &[true, false], 0.0),
            Err(MetricsError::LengthMismatch {
                scores: 1,
                labels: 2,
            })
        );

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                roc_auc(&[0.1, bad], &[true, false]),
                Err(MetricsError::NonFiniteScore { index: 1 })
            );
            assert_eq!(
                confusion_matrix(&[bad, 0.1], &[true, false], 0.0),
                Err(MetricsError::NonFiniteScore { index: 0 })
            );
        }

        assert_eq!(
            confusion_matrix(&[0.5], &[true], f64::NAN),
            Err(MetricsError::InvalidThreshold)
        );

        assert!(matches!(
            CostMatrix::new(-0.1, 1.0),
            Err(MetricsError::InvalidCostMatrix { .. })
        ));
        assert!(matches!(
            CostMatrix::new(1.0, -1.0),
            Err(MetricsError::InvalidCostMatrix { .. })
        ));
        assert!(matches!(
            CostMatrix::new(f64::NAN, 1.0),
            Err(MetricsError::InvalidCostMatrix { .. })
        ));
        assert!(matches!(
            CostMatrix::new(1.0, f64::INFINITY),
            Err(MetricsError::InvalidCostMatrix { .. })
        ));

        // Direct struct construction with negative cost must also fail closed in sweep.
        let bad_cost = CostMatrix {
            false_positive_cost: -1.0,
            false_negative_cost: 1.0,
        };
        assert!(matches!(
            optimize_threshold(
                &[0.5, 0.2],
                &[true, false],
                ThresholdObjective::ExpectedCost(bad_cost)
            ),
            Err(MetricsError::InvalidCostMatrix { .. })
        ));
    }
}
