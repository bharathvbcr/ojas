//! Dual-threshold selective classification policy and deterministic risk-coverage
//! solver.
//!
//! A [`DualThresholdPolicy`] partitions calibrated binary probabilities `p` in
//! `[0.0, 1.0]` using thresholds `0.0 <= t_low <= t_high <= 1.0`:
//! - `p < t_low` -> [`DecisionOutcome::Negative`]
//! - `p >= t_high` -> [`DecisionOutcome::Positive`]
//! - `t_low <= p < t_high` -> [`DecisionOutcome::Abstain`]
//!
//! When `t_low == t_high`, every sample is classified with zero abstention.

use crate::math::{
    canonical_zero, require_finite_f64, validate_prob_f64, validate_probs_f64_slice,
    widen_f32_to_scratch,
};
use ojas_core::{Budget, OjasError, Scratch};

/// Selective classification outcome for a single calibrated probability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DecisionOutcome {
    /// Predicted negative (`p < t_low`).
    Negative,
    /// Abstained (`t_low <= p < t_high`).
    #[default]
    Abstain,
    /// Predicted positive (`p >= t_high`).
    Positive,
}

/// Dual-threshold selective classification policy with `0.0 <= t_low <= t_high <= 1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualThresholdPolicy {
    t_low: f64,
    t_high: f64,
}

impl DualThresholdPolicy {
    /// Construct a validated dual-threshold policy.
    pub fn new(t_low: f64, t_high: f64) -> Result<Self, OjasError> {
        const OP: &str = "DualThresholdPolicy::new";
        let lo = canonical_zero(validate_prob_f64(OP, t_low)?);
        let hi = canonical_zero(validate_prob_f64(OP, t_high)?);
        if lo > hi {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("t_low ({lo}) must be <= t_high ({hi})"),
            });
        }
        Ok(Self {
            t_low: lo,
            t_high: hi,
        })
    }

    /// Lower threshold `t_low` (`p < t_low` -> `Negative`).
    #[inline]
    pub fn t_low(&self) -> f64 {
        self.t_low
    }

    /// Upper threshold `t_high` (`p >= t_high` -> `Positive`).
    #[inline]
    pub fn t_high(&self) -> f64 {
        self.t_high
    }

    /// Classify a single calibrated probability in `[0.0, 1.0]`.
    pub fn decide(&self, prob: f64) -> Result<DecisionOutcome, OjasError> {
        const OP: &str = "DualThresholdPolicy::decide";
        let p = validate_prob_f64(OP, prob)?;
        Ok(self.decide_unchecked(p))
    }

    #[inline]
    fn decide_unchecked(&self, p: f64) -> DecisionOutcome {
        if p < self.t_low {
            DecisionOutcome::Negative
        } else if p >= self.t_high {
            DecisionOutcome::Positive
        } else {
            DecisionOutcome::Abstain
        }
    }

    /// Classify a batch of `f64` probabilities using a budget-charged scratch buffer.
    pub fn decide_batch(
        &self,
        probs: &[f64],
        budget: &Budget,
    ) -> Result<Vec<DecisionOutcome>, OjasError> {
        const OP: &str = "DualThresholdPolicy::decide_batch";
        validate_probs_f64_slice(OP, probs)?;
        let out = Scratch::<DecisionOutcome>::try_extend(probs.len(), budget, |dst| {
            for &p in probs {
                dst.push(self.decide_unchecked(p));
            }
        })?;
        Ok(out.as_slice().to_vec())
    }

    /// Classify a batch of `f32` probabilities using a budget-charged scratch buffer.
    pub fn decide_batch_f32(
        &self,
        probs: &[f32],
        budget: &Budget,
    ) -> Result<Vec<DecisionOutcome>, OjasError> {
        const OP: &str = "DualThresholdPolicy::decide_batch_f32";
        let wide = widen_f32_to_scratch(OP, probs, budget)?;
        self.decide_batch(wide.as_slice(), budget)
    }

    /// Evaluate coverage, selective risk, and error counts on a labeled split
    /// using symmetric unit error costs and zero abstain cost.
    pub fn evaluate(&self, probs: &[f64], labels: &[bool]) -> Result<RiskCoveragePoint, OjasError> {
        self.evaluate_with_costs(probs, labels, 1.0, 1.0, 0.0)
    }

    /// Evaluate coverage, selective risk, and asymmetric weighted cost on a labeled split.
    pub fn evaluate_with_costs(
        &self,
        probs: &[f64],
        labels: &[bool],
        false_positive_cost: f64,
        false_negative_cost: f64,
        abstain_cost: f64,
    ) -> Result<RiskCoveragePoint, OjasError> {
        const OP: &str = "DualThresholdPolicy::evaluate_with_costs";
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
        validate_non_negative_cost(OP, "false_positive_cost", false_positive_cost)?;
        validate_non_negative_cost(OP, "false_negative_cost", false_negative_cost)?;
        validate_non_negative_cost(OP, "abstain_cost", abstain_cost)?;

        let mut fp = 0usize;
        let mut fn_count = 0usize;
        let mut accepted = 0usize;
        let mut abstained = 0usize;
        for i in 0..probs.len() {
            match self.decide_unchecked(probs[i]) {
                DecisionOutcome::Negative => {
                    accepted += 1;
                    if labels[i] {
                        fn_count += 1;
                    }
                }
                DecisionOutcome::Positive => {
                    accepted += 1;
                    if !labels[i] {
                        fp += 1;
                    }
                }
                DecisionOutcome::Abstain => {
                    abstained += 1;
                }
            }
        }
        Ok(build_point(
            self.t_low,
            self.t_high,
            probs.len(),
            accepted,
            abstained,
            fp,
            fn_count,
            false_positive_cost,
            false_negative_cost,
            abstain_cost,
        ))
    }
}

/// Operating point on the risk-coverage tradeoff curve for a `(t_low, t_high)` band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiskCoveragePoint {
    /// Lower threshold `t_low`.
    pub t_low: f64,
    /// Upper threshold `t_high`.
    pub t_high: f64,
    /// Fraction of samples accepted (`accepted_count / total`).
    pub coverage: f64,
    /// Fraction of samples abstained (`abstained_count / total`).
    pub abstention_rate: f64,
    /// Error rate among accepted samples (`(fp + fn) / accepted_count`, or `0.0` if `accepted_count == 0`).
    pub selective_risk: f64,
    /// Mean weighted decision cost across all samples.
    pub weighted_cost: f64,
    /// Number of accepted (classified) samples.
    pub accepted_count: usize,
    /// Number of abstained samples.
    pub abstained_count: usize,
    /// False positives among accepted samples.
    pub false_positives: usize,
    /// False negatives among accepted samples.
    pub false_negatives: usize,
}

/// Caller-supplied constraints and asymmetric cost weights for [`DualThresholdSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualThresholdObjective {
    /// Optional upper bound on selective risk (`[0.0, 1.0]`).
    pub max_selective_risk: Option<f64>,
    /// Optional lower bound on coverage (`[0.0, 1.0]`).
    pub min_coverage: Option<f64>,
    /// Cost weight of a false positive (`>= 0.0`).
    pub false_positive_cost: f64,
    /// Cost weight of a false negative (`>= 0.0`).
    pub false_negative_cost: f64,
    /// Cost weight of abstaining (`>= 0.0`).
    pub abstain_cost: f64,
    /// Maximum number of candidate threshold grid points (`>= 2`, default `256`).
    pub max_candidates: usize,
}

impl Default for DualThresholdObjective {
    fn default() -> Self {
        Self {
            max_selective_risk: None,
            min_coverage: None,
            false_positive_cost: 1.0,
            false_negative_cost: 1.0,
            abstain_cost: 0.0,
            max_candidates: 256,
        }
    }
}

impl DualThresholdObjective {
    /// Validate objective constraints and cost weights.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "DualThresholdObjective::validate";
        if let Some(r) = self.max_selective_risk {
            validate_prob_f64(OP, r)?;
        }
        if let Some(c) = self.min_coverage {
            validate_prob_f64(OP, c)?;
        }
        validate_non_negative_cost(OP, "false_positive_cost", self.false_positive_cost)?;
        validate_non_negative_cost(OP, "false_negative_cost", self.false_negative_cost)?;
        validate_non_negative_cost(OP, "abstain_cost", self.abstain_cost)?;
        if self.max_candidates < 2 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("max_candidates must be >= 2, got {}", self.max_candidates),
            });
        }
        Ok(())
    }
}

/// Output of [`DualThresholdSolver::solve`], containing the selected policy,
/// its operating metrics, and the deterministic risk-coverage Pareto frontier.
#[derive(Clone, Debug, PartialEq)]
pub struct DualThresholdSolution {
    /// Optimal `(t_low, t_high)` policy meeting the objective.
    pub policy: DualThresholdPolicy,
    /// Operating metrics of `policy` on the validation split.
    pub selected: RiskCoveragePoint,
    /// Risk-coverage Pareto frontier in ascending `coverage` order.
    pub pareto_frontier: Vec<RiskCoveragePoint>,
}

/// Deterministic solver for dual-threshold selective classification bands.
#[derive(Clone, Copy, Debug, Default)]
pub struct DualThresholdSolver;

#[derive(Clone, Copy, Debug, Default)]
struct ScoreEntry {
    prob: f64,
    label: bool,
    index: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrontierBucket {
    populated: bool,
    point: RiskCoveragePoint,
}

impl Default for RiskCoveragePoint {
    fn default() -> Self {
        Self {
            t_low: 0.0,
            t_high: 0.0,
            coverage: 0.0,
            abstention_rate: 1.0,
            selective_risk: 0.0,
            weighted_cost: 0.0,
            accepted_count: 0,
            abstained_count: 0,
            false_positives: 0,
            false_negatives: 0,
        }
    }
}

impl DualThresholdSolver {
    /// Solve for the optimal `(t_low, t_high)` policy and risk-coverage Pareto
    /// frontier on calibrated `f64` probabilities in `[0.0, 1.0]`.
    pub fn solve(
        probs: &[f64],
        labels: &[bool],
        objective: &DualThresholdObjective,
        budget: &Budget,
    ) -> Result<DualThresholdSolution, OjasError> {
        const OP: &str = "DualThresholdSolver::solve";
        objective.validate()?;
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
        let mut entries = Scratch::<ScoreEntry>::try_extend(n, budget, |dst| {
            for i in 0..n {
                dst.push(ScoreEntry {
                    prob: canonical_zero(probs[i]),
                    label: labels[i],
                    index: i,
                });
            }
        })?;
        entries.as_mut_slice().sort_by(|a, b| {
            a.prob
                .total_cmp(&b.prob)
                .then_with(|| a.index.cmp(&b.index))
        });
        let sorted = entries.as_slice();

        // Prefix counts of positive and negative labels in sorted order.
        let mut pref_pos = Scratch::<usize>::try_alloc(n + 1, budget)?;
        let mut pref_neg = Scratch::<usize>::try_alloc(n + 1, budget)?;
        let pp = pref_pos.as_mut_slice();
        let pn = pref_neg.as_mut_slice();
        for i in 0..n {
            pp[i + 1] = pp[i] + usize::from(sorted[i].label);
            pn[i + 1] = pn[i] + usize::from(!sorted[i].label);
        }
        let total_neg = pn[n];

        // Collect unique sorted probabilities into Scratch, then build candidate grid.
        let mut unique_count = 0usize;
        for i in 0..n {
            if i == 0 || sorted[i].prob != sorted[i - 1].prob {
                unique_count += 1;
            }
        }
        let unique = Scratch::<f64>::try_extend(unique_count, budget, |dst| {
            for i in 0..n {
                if i == 0 || sorted[i].prob != sorted[i - 1].prob {
                    dst.push(sorted[i].prob);
                }
            }
        })?;
        let uniq = unique.as_slice();

        let candidates = build_candidates(uniq, objective.max_candidates, budget)?;
        let cands = candidates.as_slice();
        let m = cands.len();

        // Precompute split indices in `sorted` for each candidate threshold `t`:
        // `split[k]` = count of samples with `prob < cands[k]`.
        let splits = Scratch::<usize>::try_extend(m, budget, |dst| {
            let mut ptr = 0usize;
            for &t in cands {
                while ptr < n && sorted[ptr].prob < t {
                    ptr += 1;
                }
                dst.push(ptr);
            }
        })?;
        let split_idx = splits.as_slice();

        // One Pareto bucket per integer accepted_count in 0..=n.
        let mut buckets = Scratch::<FrontierBucket>::try_alloc(n + 1, budget)?;
        let bucket_slice = buckets.as_mut_slice();

        let prioritize_coverage =
            objective.max_selective_risk.is_some() && objective.abstain_cost == 0.0;

        let mut best_feasible: Option<RiskCoveragePoint> = None;

        for i in 0..m {
            let t_low = cands[i];
            let neg_end = split_idx[i];
            let fn_count = pp[neg_end];
            for j in i..m {
                let t_high = cands[j];
                let pos_start = split_idx[j];
                let fp_count = total_neg - pn[pos_start];
                let accepted = neg_end + (n - pos_start);
                let abstained = n - accepted;

                let pt = build_point(
                    t_low,
                    t_high,
                    n,
                    accepted,
                    abstained,
                    fp_count,
                    fn_count,
                    objective.false_positive_cost,
                    objective.false_negative_cost,
                    objective.abstain_cost,
                );

                // Update Pareto bucket for this exact coverage level.
                let bucket = &mut bucket_slice[accepted];
                if !bucket.populated || is_better_for_pareto(&pt, &bucket.point) {
                    bucket.populated = true;
                    bucket.point = pt;
                }

                // Check feasibility against caller constraints.
                let risk_ok = objective
                    .max_selective_risk
                    .is_none_or(|max_r| pt.selective_risk <= max_r);
                let cov_ok = objective
                    .min_coverage
                    .is_none_or(|min_c| pt.coverage >= min_c);
                if risk_ok && cov_ok {
                    let replace = match best_feasible {
                        None => true,
                        Some(ref cur) => is_better_selected(&pt, cur, prioritize_coverage),
                    };
                    if replace {
                        best_feasible = Some(pt);
                    }
                }
            }
        }

        let selected = best_feasible.ok_or_else(|| OjasError::OutOfRange {
            op: OP,
            detail: format!(
                "no (t_low, t_high) band satisfies max_selective_risk={:?}, min_coverage={:?}",
                objective.max_selective_risk, objective.min_coverage
            ),
        })?;

        // Extract strictly Pareto-optimal frontier by sweeping coverage from highest
        // (`n`) down to lowest (`0`): a lower-coverage point is Pareto-optimal iff it
        // achieves strictly lower selective risk than every higher-coverage point.
        let mut frontier_rev: Vec<RiskCoveragePoint> = Vec::new();
        let mut best_risk_so_far = f64::INFINITY;
        for accepted in (0..=n).rev() {
            let bucket = bucket_slice[accepted];
            if bucket.populated && bucket.point.selective_risk < best_risk_so_far {
                best_risk_so_far = bucket.point.selective_risk;
                frontier_rev.push(bucket.point);
            }
        }
        frontier_rev.reverse();

        let policy = DualThresholdPolicy::new(selected.t_low, selected.t_high)?;
        Ok(DualThresholdSolution {
            policy,
            selected,
            pareto_frontier: frontier_rev,
        })
    }

    /// Solve for the optimal `(t_low, t_high)` policy on calibrated `f32` probabilities.
    pub fn solve_f32(
        probs: &[f32],
        labels: &[bool],
        objective: &DualThresholdObjective,
        budget: &Budget,
    ) -> Result<DualThresholdSolution, OjasError> {
        const OP: &str = "DualThresholdSolver::solve_f32";
        objective.validate()?;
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
        Self::solve(wide.as_slice(), labels, objective, budget)
    }
}

fn validate_non_negative_cost(op: &'static str, name: &str, value: f64) -> Result<(), OjasError> {
    require_finite_f64(op, value)?;
    if value < 0.0 {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("{name} must be >= 0.0, got {value}"),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_point(
    t_low: f64,
    t_high: f64,
    total: usize,
    accepted: usize,
    abstained: usize,
    fp: usize,
    fn_count: usize,
    fp_cost: f64,
    fn_cost: f64,
    abstain_cost: f64,
) -> RiskCoveragePoint {
    let inv_n = 1.0 / (total as f64);
    let coverage = (accepted as f64) * inv_n;
    let abstention_rate = (abstained as f64) * inv_n;
    let selective_risk = if accepted > 0 {
        ((fp + fn_count) as f64) / (accepted as f64)
    } else {
        0.0
    };
    let weighted_cost =
        (fp_cost * (fp as f64) + fn_cost * (fn_count as f64) + abstain_cost * (abstained as f64))
            * inv_n;
    RiskCoveragePoint {
        t_low,
        t_high,
        coverage,
        abstention_rate,
        selective_risk,
        weighted_cost,
        accepted_count: accepted,
        abstained_count: abstained,
        false_positives: fp,
        false_negatives: fn_count,
    }
}

/// Build sorted, deduplicated candidate thresholds in `[0.0, 1.0]` inside `Scratch`.
fn build_candidates(
    unique_sorted: &[f64],
    max_candidates: usize,
    budget: &Budget,
) -> Result<Scratch<f64>, OjasError> {
    // Always include 0.0 and 1.0, plus interior unique scores (subsampled evenly
    // if there are more than `max_candidates - 2`).
    let interior_limit = max_candidates.saturating_sub(2);
    let mut count = 2usize;
    if unique_sorted.len() <= interior_limit {
        for &p in unique_sorted {
            if p > 0.0 && p < 1.0 {
                count += 1;
            }
        }
    } else if interior_limit > 0 {
        let u_len = unique_sorted.len();
        let mut prev = 0.0f64;
        for k in 0..interior_limit {
            let idx = (k * (u_len - 1)) / interior_limit;
            let p = unique_sorted[idx];
            if p > 0.0 && p < 1.0 && p != prev {
                count += 1;
                prev = p;
            }
        }
    }

    Scratch::<f64>::try_extend(count, budget, |dst| {
        dst.push(0.0f64);
        if unique_sorted.len() <= interior_limit {
            for &p in unique_sorted {
                if p > 0.0 && p < 1.0 {
                    dst.push(p);
                }
            }
        } else if interior_limit > 0 {
            let u_len = unique_sorted.len();
            let mut prev = 0.0f64;
            for k in 0..interior_limit {
                let idx = (k * (u_len - 1)) / interior_limit;
                let p = unique_sorted[idx];
                if p > 0.0 && p < 1.0 && p != prev {
                    dst.push(p);
                    prev = p;
                }
            }
        }
        dst.push(1.0f64);
    })
}

fn is_better_for_pareto(cand: &RiskCoveragePoint, cur: &RiskCoveragePoint) -> bool {
    let cmp = cand
        .selective_risk
        .total_cmp(&cur.selective_risk)
        .then_with(|| cand.weighted_cost.total_cmp(&cur.weighted_cost))
        .then_with(|| (cand.t_high - cand.t_low).total_cmp(&(cur.t_high - cur.t_low)))
        .then_with(|| cand.t_low.total_cmp(&cur.t_low))
        .then_with(|| cand.t_high.total_cmp(&cur.t_high));
    cmp.is_lt()
}

fn is_better_selected(
    cand: &RiskCoveragePoint,
    cur: &RiskCoveragePoint,
    prioritize_coverage: bool,
) -> bool {
    let cmp = if prioritize_coverage {
        // Higher coverage first, then lower weighted cost, lower selective risk, tighter band.
        cur.coverage
            .total_cmp(&cand.coverage)
            .then_with(|| cand.weighted_cost.total_cmp(&cur.weighted_cost))
            .then_with(|| cand.selective_risk.total_cmp(&cur.selective_risk))
            .then_with(|| (cand.t_high - cand.t_low).total_cmp(&(cur.t_high - cur.t_low)))
            .then_with(|| cand.t_low.total_cmp(&cur.t_low))
            .then_with(|| cand.t_high.total_cmp(&cur.t_high))
    } else {
        // Lower weighted cost first, then higher coverage, lower selective risk, tighter band.
        cand.weighted_cost
            .total_cmp(&cur.weighted_cost)
            .then_with(|| cur.coverage.total_cmp(&cand.coverage))
            .then_with(|| cand.selective_risk.total_cmp(&cur.selective_risk))
            .then_with(|| (cand.t_high - cand.t_low).total_cmp(&(cur.t_high - cur.t_low)))
            .then_with(|| cand.t_low.total_cmp(&cur.t_low))
            .then_with(|| cand.t_high.total_cmp(&cur.t_high))
    };
    cmp.is_lt()
}
