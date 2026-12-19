//! Post-hoc probability calibration and dual-threshold selective classification
//! opcodes backed by [`ojas_calibrate`].
//!
//! - `OP_CALIBRATE_FIT`: fits [`TemperatureScaler`], [`PlattScaler`], or
//!   [`IsotonicCalibrator`] and returns the strict versioned [`Calibrator`] JSON.
//! - `OP_CALIBRATE_APPLY`: parses [`Calibrator`] JSON and calibrates `f32`
//!   logits/scores to `f32` probabilities.
//! - `OP_CALIBRATE_REPORT`: computes [`CalibrationReport`] (ECE, MCE, Brier,
//!   NLL, and reliability bins).
//! - `OP_THRESHOLD_SOLVE`: runs [`DualThresholdSolver::solve`] and returns the
//!   optimal `(t_low, t_high)` policy, selected [`RiskCoveragePoint`], and
//!   Pareto frontier.
//! - `OP_THRESHOLD_EVAL`: applies [`DualThresholdPolicy`] to probabilities and
//!   optionally evaluates weighted risk/coverage metrics when labels are given.

use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolver, IsotonicCalibrator, PlattConfig, PlattScaler,
    RiskCoveragePoint, TemperatureConfig, TemperatureScaler,
};

use crate::gate::Check;
use crate::load::DEFAULT_BUDGET_BYTES;
use crate::session;
use crate::wire::{required, tag, Fields, Kind, Reader};

/// Calibrator kind: binary temperature scaling (`logits / T`).
pub const CALIBRATOR_TEMPERATURE: u32 = 0;
/// Calibrator kind: binary Platt logistic scaling (`sigmoid(a * z + b)`).
pub const CALIBRATOR_PLATT: u32 = 1;
/// Calibrator kind: non-parametric isotonic regression (PAVA).
pub const CALIBRATOR_ISOTONIC: u32 = 2;

/// Reliability diagram binning strategy: fixed-width bins over `[0, 1]`.
pub const BINNING_FIXED_WIDTH: u32 = 0;
/// Reliability diagram binning strategy: equal-mass quantile bins.
pub const BINNING_EQUAL_MASS: u32 = 1;

const FIT_FIELDS: [(u32, &str, Kind); 12] = [
    (tag::CALIBRATOR_KIND, "calibrator_kind", Kind::U32),
    (tag::LOGITS, "logits", Kind::F32s),
    (tag::LABELS_U32, "labels_u32", Kind::U32s),
    (tag::BUDGET, "budget", Kind::U64),
    (tag::MAX_ITERS, "max_iters", Kind::U32),
    (tag::TOL, "tol", Kind::F64),
    (tag::MIN_TEMP, "min_temp", Kind::F64),
    (tag::MAX_TEMP, "max_temp", Kind::F64),
    (tag::DAMPING, "damping", Kind::F64),
    (tag::L2_REG, "l2_reg", Kind::F64),
    (tag::TARGET_SMOOTHING, "target_smoothing", Kind::U32),
    (tag::SAMPLE_WEIGHTS, "sample_weights", Kind::F32s),
];

const APPLY_FIELDS: [(u32, &str, Kind); 3] = [
    (tag::CALIBRATOR_JSON, "calibrator_json", Kind::LongStr),
    (tag::LOGITS, "logits", Kind::F32s),
    (tag::BUDGET, "budget", Kind::U64),
];

const REPORT_FIELDS: [(u32, &str, Kind); 5] = [
    (tag::PROBS, "probs", Kind::F32s),
    (tag::LABELS_U32, "labels_u32", Kind::U32s),
    (tag::NUM_BINS, "num_bins", Kind::U32),
    (tag::BINNING, "binning", Kind::U32),
    (tag::BUDGET, "budget", Kind::U64),
];

const SOLVE_FIELDS: [(u32, &str, Kind); 9] = [
    (tag::PROBS, "probs", Kind::F32s),
    (tag::LABELS_U32, "labels_u32", Kind::U32s),
    (tag::MAX_SELECTIVE_RISK, "max_selective_risk", Kind::F64),
    (tag::MIN_COVERAGE, "min_coverage", Kind::F64),
    (tag::FP_COST, "fp_cost", Kind::F64),
    (tag::FN_COST, "fn_cost", Kind::F64),
    (tag::ABSTAIN_COST, "abstain_cost", Kind::F64),
    (tag::MAX_CANDIDATES, "max_candidates", Kind::U32),
    (tag::BUDGET, "budget", Kind::U64),
];

const EVAL_FIELDS: [(u32, &str, Kind); 8] = [
    (tag::T_LOW, "t_low", Kind::F64),
    (tag::T_HIGH, "t_high", Kind::F64),
    (tag::PROBS, "probs", Kind::F32s),
    (tag::LABELS_U32, "labels_u32", Kind::U32s),
    (tag::FP_COST, "fp_cost", Kind::F64),
    (tag::FN_COST, "fn_cost", Kind::F64),
    (tag::ABSTAIN_COST, "abstain_cost", Kind::F64),
    (tag::BUDGET, "budget", Kind::U64),
];

fn op_budget(f: &Fields<'_>, ctx: &str) -> Result<(ojas_core::Budget, session::Lease), String> {
    let bytes = f.u64(tag::BUDGET).unwrap_or(DEFAULT_BUDGET_BYTES);
    if bytes == 0 {
        return Err(format!("{ctx}: budget is 0 bytes"));
    }
    session::session_budget(bytes)
}

fn decode_bool_labels(raw: &[u32], ctx: &str) -> Result<Vec<bool>, String> {
    let mut out = Vec::with_capacity(raw.len());
    for (i, &v) in raw.iter().enumerate() {
        match v {
            0 => out.push(false),
            1 => out.push(true),
            other => return Err(format!("{ctx}: label[{i}] must be 0 or 1, got {other}")),
        }
    }
    Ok(out)
}

fn decode_bool_flag(v: u32, name: &str, ctx: &str) -> Result<bool, String> {
    match v {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(format!("{ctx}: {name} must be 0 or 1, got {other}")),
    }
}

fn encode_point(out: &mut Vec<u8>, pt: &RiskCoveragePoint) {
    out.extend_from_slice(&pt.t_low.to_le_bytes());
    out.extend_from_slice(&pt.t_high.to_le_bytes());
    out.extend_from_slice(&pt.coverage.to_le_bytes());
    out.extend_from_slice(&pt.abstention_rate.to_le_bytes());
    out.extend_from_slice(&pt.selective_risk.to_le_bytes());
    out.extend_from_slice(&pt.weighted_cost.to_le_bytes());
    out.extend_from_slice(&(pt.accepted_count as u64).to_le_bytes());
    out.extend_from_slice(&(pt.abstained_count as u64).to_le_bytes());
    out.extend_from_slice(&(pt.false_positives as u64).to_le_bytes());
    out.extend_from_slice(&(pt.false_negatives as u64).to_le_bytes());
}

/// `OP_CALIBRATE_FIT`: fit a binary post-hoc calibrator and return its
/// strict versioned JSON encoding.
pub fn fit_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &FIT_FIELDS)?;
    r.finish()?;

    let kind = required(f.u32(tag::CALIBRATOR_KIND), tag::CALIBRATOR_KIND)?;
    let logits_f32 = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    let labels_u32 = required(f.u32s(tag::LABELS_U32), tag::LABELS_U32)?;
    let labels = decode_bool_labels(&labels_u32, "calibrate_fit")?;
    let (budget, _lease) = op_budget(&f, "calibrate_fit")?;
    let logits: Vec<f64> = logits_f32.iter().map(|&v| f64::from(v)).collect();

    check()?;
    let cal = match kind {
        CALIBRATOR_TEMPERATURE => {
            if f.f64(tag::L2_REG).is_some()
                || f.u32(tag::TARGET_SMOOTHING).is_some()
                || f.f32s(tag::SAMPLE_WEIGHTS).is_some()
            {
                return Err(
                    "calibrate_fit: temperature scaler does not accept l2_reg, target_smoothing, or sample_weights"
                        .to_string(),
                );
            }
            let mut cfg = TemperatureConfig::default();
            if let Some(v) = f.u32(tag::MAX_ITERS) {
                cfg.max_iters = v as usize;
            }
            if let Some(v) = f.f64(tag::TOL) {
                cfg.tol = v;
            }
            if let Some(v) = f.f64(tag::MIN_TEMP) {
                cfg.min_temperature = v;
            }
            if let Some(v) = f.f64(tag::MAX_TEMP) {
                cfg.max_temperature = v;
            }
            if let Some(v) = f.f64(tag::DAMPING) {
                cfg.damping = v;
            }
            let scaler = TemperatureScaler::fit_binary(&logits, &labels, &cfg, &budget)
                .map_err(|e| crate::ojas_error("calibrate_fit", &e))?;
            Calibrator::Temperature(scaler)
        }
        CALIBRATOR_PLATT => {
            if f.f64(tag::MIN_TEMP).is_some()
                || f.f64(tag::MAX_TEMP).is_some()
                || f.f32s(tag::SAMPLE_WEIGHTS).is_some()
            {
                return Err(
                    "calibrate_fit: platt scaler does not accept min_temp, max_temp, or sample_weights"
                        .to_string(),
                );
            }
            let mut cfg = PlattConfig::default();
            if let Some(v) = f.u32(tag::MAX_ITERS) {
                cfg.max_iters = v as usize;
            }
            if let Some(v) = f.f64(tag::TOL) {
                cfg.tol = v;
            }
            if let Some(v) = f.f64(tag::L2_REG) {
                cfg.l2_reg = v;
            }
            if let Some(v) = f.u32(tag::TARGET_SMOOTHING) {
                cfg.use_target_smoothing =
                    decode_bool_flag(v, "target_smoothing", "calibrate_fit")?;
            }
            if let Some(v) = f.f64(tag::DAMPING) {
                cfg.damping = v;
            }
            let scaler = PlattScaler::fit(&logits, &labels, &cfg, &budget)
                .map_err(|e| crate::ojas_error("calibrate_fit", &e))?;
            Calibrator::Platt(scaler)
        }
        CALIBRATOR_ISOTONIC => {
            if f.u32(tag::MAX_ITERS).is_some()
                || f.f64(tag::TOL).is_some()
                || f.f64(tag::MIN_TEMP).is_some()
                || f.f64(tag::MAX_TEMP).is_some()
                || f.f64(tag::DAMPING).is_some()
                || f.f64(tag::L2_REG).is_some()
                || f.u32(tag::TARGET_SMOOTHING).is_some()
            {
                return Err(
                    "calibrate_fit: isotonic calibrator does not accept parametric optimizer fields"
                        .to_string(),
                );
            }
            let iso = if let Some(w_f32) = f.f32s(tag::SAMPLE_WEIGHTS) {
                let weights: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
                IsotonicCalibrator::fit_weighted(&logits, &labels, &weights, &budget)
                    .map_err(|e| crate::ojas_error("calibrate_fit", &e))?
            } else {
                IsotonicCalibrator::fit(&logits, &labels, &budget)
                    .map_err(|e| crate::ojas_error("calibrate_fit", &e))?
            };
            Calibrator::Isotonic(iso)
        }
        other => return Err(format!("calibrate_fit: unknown calibrator_kind {other}")),
    };

    check()?;
    Ok(cal.to_json().into_bytes())
}

/// `OP_CALIBRATE_APPLY`: deserialize a [`Calibrator`] from JSON and apply it
/// to `f32` logits/scores, returning `[f32; n]` calibrated probabilities.
pub fn apply_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &APPLY_FIELDS)?;
    r.finish()?;

    let json = required(f.str(tag::CALIBRATOR_JSON), tag::CALIBRATOR_JSON)?;
    let logits = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    let (budget, _lease) = op_budget(&f, "calibrate_apply")?;

    check()?;
    let cal = Calibrator::from_json(json).map_err(|e| crate::ojas_error("calibrate_apply", &e))?;
    let probs = cal
        .calibrate_binary_f32(&logits, &budget)
        .map_err(|e| crate::ojas_error("calibrate_apply", &e))?;
    let mut out = Vec::with_capacity(probs.len() * 4);
    for p in probs {
        out.extend_from_slice(&p.to_le_bytes());
    }
    Ok(out)
}

/// `OP_CALIBRATE_REPORT`: compute binary [`CalibrationReport`] diagnostics.
///
/// Output layout: `sample_count: u64, ece: f64, mce: f64, brier_score: f64,
/// nll: f64, bin_count: u32`, followed by `bin_count` bins of `(lower: f64,
/// upper: f64, count: u64, mean_confidence: f64, empirical_accuracy: f64,
/// calibration_gap: f64)`.
pub fn report_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &REPORT_FIELDS)?;
    r.finish()?;

    let probs_f32 = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let labels_u32 = required(f.u32s(tag::LABELS_U32), tag::LABELS_U32)?;
    let labels = decode_bool_labels(&labels_u32, "calibrate_report")?;
    let num_bins = f.u32(tag::NUM_BINS).unwrap_or(10) as usize;
    let strategy = match f.u32(tag::BINNING).unwrap_or(BINNING_FIXED_WIDTH) {
        BINNING_FIXED_WIDTH => BinningStrategy::FixedWidth,
        BINNING_EQUAL_MASS => BinningStrategy::EqualMass,
        other => return Err(format!("calibrate_report: unknown binning {other}")),
    };
    let (budget, _lease) = op_budget(&f, "calibrate_report")?;
    let probs: Vec<f64> = probs_f32.iter().map(|&v| f64::from(v)).collect();

    check()?;
    let rep = CalibrationReport::binary(&probs, &labels, num_bins, strategy, &budget)
        .map_err(|e| crate::ojas_error("calibrate_report", &e))?;
    let bin_count = u32::try_from(rep.bins.len())
        .map_err(|_| "calibrate_report: bin count exceeds u32".to_string())?;
    let mut out = Vec::with_capacity(44 + rep.bins.len() * 48);
    out.extend_from_slice(&(rep.sample_count as u64).to_le_bytes());
    out.extend_from_slice(&rep.ece.to_le_bytes());
    out.extend_from_slice(&rep.mce.to_le_bytes());
    out.extend_from_slice(&rep.brier_score.to_le_bytes());
    out.extend_from_slice(&rep.nll.to_le_bytes());
    out.extend_from_slice(&bin_count.to_le_bytes());
    for b in &rep.bins {
        out.extend_from_slice(&b.lower.to_le_bytes());
        out.extend_from_slice(&b.upper.to_le_bytes());
        out.extend_from_slice(&(b.count as u64).to_le_bytes());
        out.extend_from_slice(&b.mean_confidence.to_le_bytes());
        out.extend_from_slice(&b.empirical_accuracy.to_le_bytes());
        out.extend_from_slice(&b.calibration_gap.to_le_bytes());
    }
    Ok(out)
}

/// `OP_THRESHOLD_SOLVE`: solve for the optimal `(t_low, t_high)` selective
/// classification policy and risk-coverage Pareto frontier.
///
/// Output layout: `t_low: f64, t_high: f64`, `selected: RiskCoveragePoint`
/// (80 bytes), `frontier_len: u32`, `frontier: [RiskCoveragePoint; frontier_len]`.
pub fn threshold_solve_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &SOLVE_FIELDS)?;
    r.finish()?;

    let probs_f32 = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let labels_u32 = required(f.u32s(tag::LABELS_U32), tag::LABELS_U32)?;
    let labels = decode_bool_labels(&labels_u32, "threshold_solve")?;
    let (budget, _lease) = op_budget(&f, "threshold_solve")?;

    let mut obj = DualThresholdObjective::default();
    if let Some(v) = f.f64(tag::MAX_SELECTIVE_RISK) {
        obj.max_selective_risk = Some(v);
    }
    if let Some(v) = f.f64(tag::MIN_COVERAGE) {
        obj.min_coverage = Some(v);
    }
    if let Some(v) = f.f64(tag::FP_COST) {
        obj.false_positive_cost = v;
    }
    if let Some(v) = f.f64(tag::FN_COST) {
        obj.false_negative_cost = v;
    }
    if let Some(v) = f.f64(tag::ABSTAIN_COST) {
        obj.abstain_cost = v;
    }
    if let Some(v) = f.u32(tag::MAX_CANDIDATES) {
        obj.max_candidates = v as usize;
    }

    let probs: Vec<f64> = probs_f32.iter().map(|&v| f64::from(v)).collect();
    check()?;
    let sol = DualThresholdSolver::solve(&probs, &labels, &obj, &budget)
        .map_err(|e| crate::ojas_error("threshold_solve", &e))?;

    let frontier_len = u32::try_from(sol.pareto_frontier.len())
        .map_err(|_| "threshold_solve: frontier length exceeds u32".to_string())?;
    let mut out = Vec::with_capacity(16 + 80 + 4 + sol.pareto_frontier.len() * 80);
    out.extend_from_slice(&sol.policy.t_low().to_le_bytes());
    out.extend_from_slice(&sol.policy.t_high().to_le_bytes());
    encode_point(&mut out, &sol.selected);
    out.extend_from_slice(&frontier_len.to_le_bytes());
    for pt in &sol.pareto_frontier {
        encode_point(&mut out, pt);
    }
    Ok(out)
}

/// `OP_THRESHOLD_EVAL`: classify probabilities with a [`DualThresholdPolicy`]
/// and optionally evaluate metrics when `labels_u32` is provided.
///
/// Output layout: `has_point: u8`, (if 1: `RiskCoveragePoint` 80 bytes),
/// `n: u32`, `outcomes: [u8; n]` (`0=Negative, 1=Abstain, 2=Positive`).
pub fn threshold_eval_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let f = Fields::read(&mut r, &EVAL_FIELDS)?;
    r.finish()?;

    let t_low = required(f.f64(tag::T_LOW), tag::T_LOW)?;
    let t_high = required(f.f64(tag::T_HIGH), tag::T_HIGH)?;
    let probs_f32 = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let fp_cost = f.f64(tag::FP_COST).unwrap_or(1.0);
    let fn_cost = f.f64(tag::FN_COST).unwrap_or(1.0);
    let abstain_cost = f.f64(tag::ABSTAIN_COST).unwrap_or(0.0);
    let (budget, _lease) = op_budget(&f, "threshold_eval")?;

    let policy = DualThresholdPolicy::new(t_low, t_high)
        .map_err(|e| crate::ojas_error("threshold_eval", &e))?;
    let probs: Vec<f64> = probs_f32.iter().map(|&v| f64::from(v)).collect();

    check()?;
    let outcomes = policy
        .decide_batch(&probs, &budget)
        .map_err(|e| crate::ojas_error("threshold_eval", &e))?;
    let point = if let Some(labels_u32) = f.u32s(tag::LABELS_U32) {
        let labels = decode_bool_labels(&labels_u32, "threshold_eval")?;
        let pt = policy
            .evaluate_with_costs(&probs, &labels, fp_cost, fn_cost, abstain_cost)
            .map_err(|e| crate::ojas_error("threshold_eval", &e))?;
        Some(pt)
    } else {
        None
    };

    let n = u32::try_from(outcomes.len())
        .map_err(|_| "threshold_eval: outcome count exceeds u32".to_string())?;
    let mut out = Vec::with_capacity(1 + usize::from(point.is_some()) * 80 + 4 + outcomes.len());
    if let Some(pt) = point {
        out.push(1);
        encode_point(&mut out, &pt);
    } else {
        out.push(0);
    }
    out.extend_from_slice(&n.to_le_bytes());
    for o in outcomes {
        out.push(match o {
            DecisionOutcome::Negative => 0,
            DecisionOutcome::Abstain => 1,
            DecisionOutcome::Positive => 2,
        });
    }
    Ok(out)
}
