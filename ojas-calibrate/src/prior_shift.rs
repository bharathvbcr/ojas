//! Class-prior shift diagnostics via Bayes prior-odds reweighting.
//!
//! Under label shift (where class-conditional score distributions `P(x | y)` are
//! invariant while the positive base rate shifts from `source_prior` `pi_s` to
//! `target_prior` `pi_t`), calibrated probabilities `p` transform via:
//!
//! ```text
//! p' = (p * pi_t * (1 - pi_s)) / (p * pi_t * (1 - pi_s) + (1 - p) * (1 - pi_t) * pi_s)
//! ```
//!
//! [`PriorShiftReport::evaluate`] applies this Bayes adjustment under
//! [`ojas_core::Budget`] accounting and estimates shifted selective coverage,
//! abstention rate, selective risk, selective precision, selective recall, and
//! selective FPR using importance weights `w_pos = pi_t / pi_s` and
//! `w_neg = (1 - pi_t) / (1 - pi_s)`.

use crate::math::{
    build_f64_output, canonical_zero, require_finite_f64, validate_prob_f64,
    validate_probs_f64_slice,
};
use crate::threshold::{DecisionOutcome, DualThresholdPolicy, RiskCoveragePoint};
use ojas_core::{Budget, OjasError, Scratch};

/// Validate that a class prior is finite and strictly inside `(0.0, 1.0)`.
#[inline]
fn validate_prior(op: &'static str, name: &str, prior: f64) -> Result<f64, OjasError> {
    require_finite_f64(op, prior)?;
    if prior <= 0.0 || prior >= 1.0 {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("{name} must be strictly in (0.0, 1.0), got {prior}"),
        });
    }
    Ok(prior)
}

#[inline]
fn adjust_prior_prob_unchecked(p: f64, source_prior: f64, target_prior: f64) -> f64 {
    if source_prior == target_prior {
        return canonical_zero(p);
    }
    let num = p * target_prior * (1.0 - source_prior);
    let den = num + (1.0 - p) * (1.0 - target_prior) * source_prior;
    canonical_zero((num / den).clamp(0.0, 1.0))
}

/// Adjust a single calibrated probability from `source_prior` to `target_prior`
/// via Bayes prior-odds reweighting.
///
/// Rejects non-finite inputs, `prob` outside `[0.0, 1.0]`, and priors outside
/// `(0.0, 1.0)`.
pub fn adjust_prior_prob(
    prob: f64,
    source_prior: f64,
    target_prior: f64,
) -> Result<f64, OjasError> {
    const OP: &str = "adjust_prior_prob";
    let p = validate_prob_f64(OP, prob)?;
    let pi_s = validate_prior(OP, "source_prior", source_prior)?;
    let pi_t = validate_prior(OP, "target_prior", target_prior)?;
    Ok(adjust_prior_prob_unchecked(p, pi_s, pi_t))
}

/// Adjust a slice of calibrated probabilities from `source_prior` to
/// `target_prior` via Bayes prior-odds reweighting, charging the output scratch
/// buffer to `budget`.
///
/// Rejects empty slices, non-finite values, probabilities outside `[0.0, 1.0]`,
/// and priors outside `(0.0, 1.0)`.
pub fn adjust_prior_probs(
    probs: &[f64],
    source_prior: f64,
    target_prior: f64,
    budget: &Budget,
) -> Result<Vec<f64>, OjasError> {
    const OP: &str = "adjust_prior_probs";
    if probs.is_empty() {
        return Err(OjasError::Shape {
            op: OP,
            detail: "probs must be non-empty".to_string(),
        });
    }
    let pi_s = validate_prior(OP, "source_prior", source_prior)?;
    let pi_t = validate_prior(OP, "target_prior", target_prior)?;
    validate_probs_f64_slice(OP, probs)?;
    build_f64_output(probs.len(), budget, |dst| {
        for &p in probs {
            dst.push(adjust_prior_prob_unchecked(p, pi_s, pi_t));
        }
    })
}

/// Diagnostic summary of a [`DualThresholdPolicy`] evaluated under class-prior
/// shift from `source_prior` to `target_prior`.
#[derive(Clone, Debug, PartialEq)]
pub struct PriorShiftReport {
    /// Positive base rate in the source (validation) distribution.
    pub source_prior: f64,
    /// Positive base rate in the target (deployment) distribution.
    pub target_prior: f64,
    /// Bayes-adjusted probabilities under `target_prior`.
    pub shifted_probs: Vec<f64>,
    /// Importance-weighted mean shifted probability under `target_prior`.
    pub mean_shifted_prob: f64,
    /// Importance-weighted coverage under `target_prior`.
    pub shifted_coverage: f64,
    /// Importance-weighted abstention rate under `target_prior`.
    pub shifted_abstention_rate: f64,
    /// Importance-weighted selective risk among accepted samples (`0.0` if none accepted).
    pub shifted_selective_risk: f64,
    /// Importance-weighted selective precision among accepted positive predictions (`0.0` if none).
    pub shifted_selective_precision: f64,
    /// Importance-weighted selective recall among accepted samples (`0.0` if none).
    pub shifted_selective_recall: f64,
    /// Importance-weighted selective false positive rate among accepted samples (`0.0` if none).
    pub shifted_selective_fpr: f64,
    /// Unweighted operating point of `policy` evaluated directly on `(shifted_probs, labels)`.
    pub unweighted_point: RiskCoveragePoint,
}

impl PriorShiftReport {
    /// Evaluate `policy` under a class-prior shift from `source_prior` to
    /// `target_prior`, charging temporary buffers to `budget` via [`Scratch`].
    pub fn evaluate(
        probs: &[f64],
        labels: &[bool],
        source_prior: f64,
        target_prior: f64,
        policy: &DualThresholdPolicy,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "PriorShiftReport::evaluate";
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
        let pi_s = validate_prior(OP, "source_prior", source_prior)?;
        let pi_t = validate_prior(OP, "target_prior", target_prior)?;
        validate_probs_f64_slice(OP, probs)?;

        let shifted = Scratch::<f64>::try_extend(probs.len(), budget, |dst| {
            for &p in probs {
                dst.push(adjust_prior_prob_unchecked(p, pi_s, pi_t));
            }
        })?;
        let shifted_slice = shifted.as_slice();
        let unweighted_point = policy.evaluate(shifted_slice, labels)?;

        let w_pos = pi_t / pi_s;
        let w_neg = (1.0 - pi_t) / (1.0 - pi_s);

        let mut w_tp = 0.0f64;
        let mut w_tn = 0.0f64;
        let mut w_fp = 0.0f64;
        let mut w_fn = 0.0f64;
        let mut w_abstain = 0.0f64;
        let mut w_prob_sum = 0.0f64;

        for (&p_shifted, &label) in shifted_slice.iter().zip(labels.iter()) {
            let w = if label { w_pos } else { w_neg };
            w_prob_sum += w * p_shifted;
            match policy.decide(p_shifted)? {
                DecisionOutcome::Positive => {
                    if label {
                        w_tp += w;
                    } else {
                        w_fp += w;
                    }
                }
                DecisionOutcome::Negative => {
                    if label {
                        w_fn += w;
                    } else {
                        w_tn += w;
                    }
                }
                DecisionOutcome::Abstain => {
                    w_abstain += w;
                }
            }
        }

        let w_accepted = w_tp + w_tn + w_fp + w_fn;
        let w_total = w_accepted + w_abstain;
        let mean_shifted_prob = if w_total > 0.0 {
            w_prob_sum / w_total
        } else {
            0.0
        };
        let shifted_coverage = if w_total > 0.0 {
            w_accepted / w_total
        } else {
            0.0
        };
        let shifted_abstention_rate = if w_total > 0.0 {
            w_abstain / w_total
        } else {
            0.0
        };
        let shifted_selective_risk = if w_accepted > 0.0 {
            (w_fp + w_fn) / w_accepted
        } else {
            0.0
        };
        let shifted_selective_precision = if w_tp + w_fp > 0.0 {
            w_tp / (w_tp + w_fp)
        } else {
            0.0
        };
        let shifted_selective_recall = if w_tp + w_fn > 0.0 {
            w_tp / (w_tp + w_fn)
        } else {
            0.0
        };
        let shifted_selective_fpr = if w_fp + w_tn > 0.0 {
            w_fp / (w_fp + w_tn)
        } else {
            0.0
        };

        Ok(Self {
            source_prior: pi_s,
            target_prior: pi_t,
            shifted_probs: shifted_slice.to_vec(),
            mean_shifted_prob,
            shifted_coverage,
            shifted_abstention_rate,
            shifted_selective_risk,
            shifted_selective_precision,
            shifted_selective_recall,
            shifted_selective_fpr,
            unweighted_point,
        })
    }
}
