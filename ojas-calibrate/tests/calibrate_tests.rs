use ojas_calibrate::{
    adjust_prior_prob, adjust_prior_probs, confusion_matrix, f1_score, f_beta, mcc,
    optimize_threshold, pairwise_sum, pr_auc, pr_curve, precision, recall, roc_auc, roc_curve,
    threshold_sweep, youden_j, BinningStrategy, CalibrationReport, Calibrator, ConfusionMatrix,
    CostMatrix, DecisionOutcome, DualThresholdMode, DualThresholdObjective, DualThresholdPolicy,
    DualThresholdSolver, IsotonicCalibrator, PlattConfig, PlattScaler, PriorShiftReport,
    RiskCoveragePoint, TemperatureConfig, TemperatureScaler, ThresholdObjective, SCHEMA_VERSION,
};
use ojas_core::{Budget, OjasError};
use std::sync::Arc;
use std::thread;

fn assert_bits_eq_f64(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "f64 bit mismatch at index {i}: {x:?} vs {y:?}"
        );
    }
}

fn assert_bits_eq_f32(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "f32 bit mismatch at index {i}: {x:?} vs {y:?}"
        );
    }
}

#[test]
fn temperature_scaling_binary_reduces_nll_on_overconfident_logits() {
    let budget = Budget::new(1 << 20);
    // Overconfident logits: high magnitudes with ~20% label flips.
    let logits = [
        -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
    ];
    let labels = [
        false, true, false, false, true, false, true, false, true, true, false, true,
    ];

    let raw_scaler = TemperatureScaler::new(1.0).unwrap();
    let raw_probs = raw_scaler.calibrate_binary(&logits, &budget).unwrap();
    let before =
        CalibrationReport::binary(&raw_probs, &labels, 4, BinningStrategy::FixedWidth, &budget)
            .unwrap();

    let fitted =
        TemperatureScaler::fit_binary(&logits, &labels, &TemperatureConfig::default(), &budget)
            .unwrap();
    assert!(
        fitted.temperature() > 1.0,
        "expected T > 1 for overconfident logits, got {}",
        fitted.temperature()
    );

    let cal_probs = fitted.calibrate_binary(&logits, &budget).unwrap();
    let after =
        CalibrationReport::binary(&cal_probs, &labels, 4, BinningStrategy::FixedWidth, &budget)
            .unwrap();
    assert!(
        after.nll < before.nll,
        "expected NLL to decrease: before={}, after={}",
        before.nll,
        after.nll
    );
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn temperature_scaling_multiclass_reduces_nll_and_preserves_simplex() {
    let budget = Budget::new(1 << 20);
    // 6 samples, 3 classes, overconfident logits with occasional errors.
    let logits = [
        5.0, -2.0, -3.0, // label 0
        4.0, -1.0, -2.0, // label 1 (misclassified with high confidence)
        -2.0, 5.0, -3.0, // label 1
        -1.0, 4.0, -2.0, // label 2 (misclassified)
        -3.0, -2.0, 5.0, // label 2
        -2.0, -1.0, 4.0, // label 2
    ];
    let labels = [0, 1, 1, 2, 2, 2];

    let raw = TemperatureScaler::new(1.0).unwrap();
    let raw_probs = raw.calibrate_multiclass(&logits, 3, &budget).unwrap();
    let before = CalibrationReport::multiclass(
        &raw_probs,
        3,
        &labels,
        5,
        BinningStrategy::FixedWidth,
        &budget,
    )
    .unwrap();

    let fitted = TemperatureScaler::fit_multiclass(
        &logits,
        3,
        &labels,
        &TemperatureConfig::default(),
        &budget,
    )
    .unwrap();
    assert!(fitted.temperature() > 1.0);

    let cal_probs = fitted.calibrate_multiclass(&logits, 3, &budget).unwrap();
    for row in cal_probs.as_chunks::<3>().0 {
        let sum: f64 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "row sum {sum} != 1.0");
    }
    let after = CalibrationReport::multiclass(
        &cal_probs,
        3,
        &labels,
        5,
        BinningStrategy::FixedWidth,
        &budget,
    )
    .unwrap();
    assert!(after.nll < before.nll);

    // f32 path produces consistent finite probabilities.
    let logits_f32: Vec<f32> = logits.iter().map(|&v| v as f32).collect();
    let fitted_f32 = TemperatureScaler::fit_multiclass_f32(
        &logits_f32,
        3,
        &labels,
        &TemperatureConfig::default(),
        &budget,
    )
    .unwrap();
    assert_eq!(
        fitted.temperature().to_bits(),
        fitted_f32.temperature().to_bits()
    );
    let cal_f32 = fitted_f32
        .calibrate_multiclass_f32(&logits_f32, 3, &budget)
        .unwrap();
    assert_eq!(cal_f32.len(), logits_f32.len());
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn platt_scaling_corrects_bias_and_handles_separable_splits() {
    let budget = Budget::new(1 << 20);
    // Shifted logits where uncalibrated sigmoid(z) is badly biased.
    let logits = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
    let labels = [
        false, false, false, false, false, false, false, true, true, true, true, true,
    ];

    let raw_probs = TemperatureScaler::new(1.0)
        .unwrap()
        .calibrate_binary(&logits, &budget)
        .unwrap();
    let before =
        CalibrationReport::binary(&raw_probs, &labels, 4, BinningStrategy::FixedWidth, &budget)
            .unwrap();

    let platt = PlattScaler::fit(&logits, &labels, &PlattConfig::default(), &budget).unwrap();
    assert!(platt.slope().is_finite() && platt.slope() > 0.0);
    assert!(platt.intercept().is_finite() && platt.intercept() < 0.0);

    let cal_probs = platt.calibrate(&logits, &budget).unwrap();
    let after =
        CalibrationReport::binary(&cal_probs, &labels, 4, BinningStrategy::FixedWidth, &budget)
            .unwrap();
    assert!(after.nll < before.nll);
    assert!(after.brier_score < before.brier_score);

    // Strictly separable split with target smoothing disabled still stays finite via L2.
    let sep_cfg = PlattConfig {
        use_target_smoothing: false,
        l2_reg: 1e-4,
        ..PlattConfig::default()
    };
    let sep_platt = PlattScaler::fit(&logits, &labels, &sep_cfg, &budget).unwrap();
    assert!(sep_platt.slope().is_finite());
    assert!(sep_platt.intercept().is_finite());

    // Single-class split stays finite.
    let all_true = [true; 12];
    let single = PlattScaler::fit(&logits, &all_true, &PlattConfig::default(), &budget).unwrap();
    assert!(single.slope().is_finite());
    assert!(single.intercept().is_finite());
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn isotonic_pava_pools_violators_interpolates_and_breaks_ties_deterministically() {
    let budget = Budget::new(1 << 20);
    // Unsorted input with a violation at (0.2 -> true, 0.3 -> false).
    let scores = [0.4, 0.2, 0.1, 0.3];
    let labels = [true, true, false, false];

    let iso = IsotonicCalibrator::fit(&scores, &labels, &budget).unwrap();
    assert_eq!(iso.x_knots(), &[0.1, 0.2, 0.3, 0.4]);
    assert_eq!(iso.y_knots(), &[0.0, 0.5, 0.5, 1.0]);

    // Endpoint clamping, flat pooled block, and linear interpolation between blocks.
    assert_eq!(iso.calibrate_score(-5.0).unwrap(), 0.0);
    assert!((iso.calibrate_score(0.15).unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(iso.calibrate_score(0.25).unwrap(), 0.5);
    assert!((iso.calibrate_score(0.35).unwrap() - 0.75).abs() < 1e-12);
    assert_eq!(iso.calibrate_score(10.0).unwrap(), 1.0);

    // Tied scores (including -0.0 and +0.0) pool identically regardless of order.
    let tied_a =
        IsotonicCalibrator::fit(&[-0.0, 0.0, 0.0, 1.0], &[true, false, true, true], &budget)
            .unwrap();
    let tied_b =
        IsotonicCalibrator::fit(&[1.0, 0.0, -0.0, 0.0], &[true, true, false, true], &budget)
            .unwrap();
    assert_bits_eq_f64(tied_a.x_knots(), tied_b.x_knots());
    assert_bits_eq_f64(tied_a.y_knots(), tied_b.y_knots());
    assert!((tied_a.calibrate_score(0.0).unwrap() - 2.0 / 3.0).abs() < 1e-12);

    // Weighted PAVA shifts pooled block value.
    let weighted = IsotonicCalibrator::fit_weighted(
        &[0.1, 0.2, 0.3],
        &[false, true, false],
        &[1.0, 3.0, 1.0],
        &budget,
    )
    .unwrap();
    assert!((weighted.calibrate_score(0.25).unwrap() - 0.75).abs() < 1e-12);
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn calibration_metrics_exact_values_for_fixed_width_and_equal_mass() {
    let budget = Budget::new(1 << 20);
    // Two bins in [0, 0.5) and [0.5, 1.0]:
    // Bin 0: p = [0.1, 0.3], y = [0, 0] -> conf = 0.2, acc = 0.0, gap = 0.2
    // Bin 1: p = [0.7, 0.9], y = [1, 1] -> conf = 0.8, acc = 1.0, gap = 0.2
    // ECE = 0.2, MCE = 0.2, Brier = (0.01 + 0.09 + 0.09 + 0.01) / 4 = 0.05.
    let probs = [0.1, 0.3, 0.7, 0.9];
    let labels = [false, false, true, true];

    let fixed = CalibrationReport::binary(&probs, &labels, 2, BinningStrategy::FixedWidth, &budget)
        .unwrap();
    assert_eq!(fixed.sample_count, 4);
    assert!((fixed.ece - 0.2).abs() < 1e-12);
    assert!((fixed.mce - 0.2).abs() < 1e-12);
    assert!((fixed.brier_score - 0.05).abs() < 1e-12);
    assert!(fixed.nll.is_finite() && fixed.nll > 0.0);
    assert_eq!(fixed.bins.len(), 2);
    assert_eq!(fixed.bins[0].count, 2);
    assert_eq!(fixed.bins[1].count, 2);

    let equal =
        CalibrationReport::binary(&probs, &labels, 2, BinningStrategy::EqualMass, &budget).unwrap();
    assert!((equal.ece - 0.2).abs() < 1e-12);
    assert!((equal.mce - 0.2).abs() < 1e-12);
    assert_eq!(equal.bins[0].lower, 0.1);
    assert_eq!(equal.bins[0].upper, 0.3);
    assert_eq!(equal.bins[1].lower, 0.7);
    assert_eq!(equal.bins[1].upper, 0.9);
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn dual_threshold_solver_constraints_asymmetric_costs_and_pareto_frontier() {
    let budget = Budget::new(1 << 20);
    // Clean extremes, noisy middle [0.4, 0.6].
    let probs = [0.05, 0.1, 0.2, 0.4, 0.45, 0.55, 0.6, 0.8, 0.9, 0.95];
    let labels = [
        false, false, false, true, false, true, false, true, true, true,
    ];

    // Zero-risk constraint must abstain on the noisy middle and achieve 60% coverage.
    let risk_obj = DualThresholdObjective {
        max_selective_risk: Some(0.0),
        min_coverage: None,
        ..DualThresholdObjective::default()
    };
    let sol = DualThresholdSolver::solve(&probs, &labels, &risk_obj, &budget).unwrap();
    assert_eq!(sol.selected.selective_risk, 0.0);
    assert!((sol.selected.coverage - 0.6).abs() < 1e-12);
    assert_eq!(sol.selected.accepted_count, 6);
    assert_eq!(sol.selected.abstained_count, 4);

    // Policy evaluation matches solver point bit-for-bit.
    let eval_pt = sol.policy.evaluate(&probs, &labels).unwrap();
    assert_eq!(eval_pt, sol.selected);

    // Decision boundaries: low -> Negative, mid -> Abstain, high -> Positive.
    assert_eq!(sol.policy.decide(0.05).unwrap(), DecisionOutcome::Negative);
    assert_eq!(sol.policy.decide(0.50).unwrap(), DecisionOutcome::Abstain);
    assert_eq!(sol.policy.decide(0.95).unwrap(), DecisionOutcome::Positive);

    // Pareto frontier: ascending coverage, strictly non-decreasing risk, each point verified.
    assert!(!sol.pareto_frontier.is_empty());
    for win in sol.pareto_frontier.windows(2) {
        assert!(win[0].coverage < win[1].coverage);
        assert!(win[0].selective_risk < win[1].selective_risk);
    }
    for pt in &sol.pareto_frontier {
        let p = DualThresholdPolicy::new(pt.t_low, pt.t_high).unwrap();
        let check = p.evaluate(&probs, &labels).unwrap();
        assert_eq!(check.coverage.to_bits(), pt.coverage.to_bits());
        assert_eq!(check.selective_risk.to_bits(), pt.selective_risk.to_bits());
    }

    // Asymmetric cost: expensive false positives push t_high up.
    let asym_obj = DualThresholdObjective {
        false_positive_cost: 20.0,
        false_negative_cost: 1.0,
        abstain_cost: 0.5,
        ..DualThresholdObjective::default()
    };
    let asym_sol = DualThresholdSolver::solve(&probs, &labels, &asym_obj, &budget).unwrap();
    assert_eq!(asym_sol.selected.false_positives, 0);

    // Infeasible constraints fail closed with OutOfRange.
    let impossible = DualThresholdObjective {
        max_selective_risk: Some(0.0),
        min_coverage: Some(1.0),
        ..DualThresholdObjective::default()
    };
    let err = DualThresholdSolver::solve(&probs, &labels, &impossible, &budget).unwrap_err();
    assert!(matches!(err, OjasError::OutOfRange { .. }));
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn cross_thread_determinism_is_bit_identical_for_f64_and_f32() {
    let logits_f64: Arc<[f64]> = Arc::from([
        -4.2, -3.1, -2.5, -1.7, -0.8, -0.2, 0.0, -0.0, 0.3, 0.9, 1.4, 2.2, 3.0, 4.5,
    ]);
    let logits_f32: Arc<[f32]> =
        Arc::from(logits_f64.iter().map(|&v| v as f32).collect::<Vec<f32>>());
    let labels: Arc<[bool]> = Arc::from([
        false, false, true, false, false, true, false, true, false, true, true, false, true, true,
    ]);
    let mc_logits_f64: Arc<[f64]> = Arc::from([
        3.2, -1.1, 0.4, -0.5, 2.8, 0.1, 0.2, -0.4, 2.9, 1.8, 1.9, -2.0, -1.2, 0.5, 3.1, 2.4, -0.8,
        0.2,
    ]);
    let mc_logits_f32: Arc<[f32]> = Arc::from(
        mc_logits_f64
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<f32>>(),
    );
    let mc_labels: Arc<[usize]> = Arc::from([0, 1, 2, 0, 2, 1]);

    let run_once = move || {
        let budget = Budget::new(1 << 20);
        let temp = TemperatureScaler::fit_binary(
            &logits_f64,
            &labels,
            &TemperatureConfig::default(),
            &budget,
        )
        .unwrap();
        let temp_p64 = temp.calibrate_binary(&logits_f64, &budget).unwrap();
        let temp_p32 = temp.calibrate_binary_f32(&logits_f32, &budget).unwrap();

        let mc_temp = TemperatureScaler::fit_multiclass(
            &mc_logits_f64,
            3,
            &mc_labels,
            &TemperatureConfig::default(),
            &budget,
        )
        .unwrap();
        let mc_p64 = mc_temp
            .calibrate_multiclass(&mc_logits_f64, 3, &budget)
            .unwrap();
        let mc_p32 = mc_temp
            .calibrate_multiclass_f32(&mc_logits_f32, 3, &budget)
            .unwrap();

        let platt =
            PlattScaler::fit(&logits_f64, &labels, &PlattConfig::default(), &budget).unwrap();
        let platt_p64 = platt.calibrate(&logits_f64, &budget).unwrap();
        let platt_p32 = platt.calibrate_f32(&logits_f32, &budget).unwrap();

        let iso = IsotonicCalibrator::fit(&logits_f64, &labels, &budget).unwrap();
        let iso_p64 = iso.calibrate(&logits_f64, &budget).unwrap();
        let iso_p32 = iso.calibrate_f32(&logits_f32, &budget).unwrap();

        let report_fw =
            CalibrationReport::binary(&platt_p64, &labels, 5, BinningStrategy::FixedWidth, &budget)
                .unwrap();
        let report_em =
            CalibrationReport::binary(&platt_p64, &labels, 5, BinningStrategy::EqualMass, &budget)
                .unwrap();

        let obj = DualThresholdObjective {
            max_selective_risk: Some(0.25),
            ..DualThresholdObjective::default()
        };
        let sol = DualThresholdSolver::solve(&platt_p64, &labels, &obj, &budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 0);
        (
            temp.temperature().to_bits(),
            temp_p64,
            temp_p32,
            mc_temp.temperature().to_bits(),
            mc_p64,
            mc_p32,
            platt.slope().to_bits(),
            platt.intercept().to_bits(),
            platt_p64,
            platt_p32,
            iso.x_knots().to_vec(),
            iso.y_knots().to_vec(),
            iso_p64,
            iso_p32,
            report_fw.ece.to_bits(),
            report_fw.mce.to_bits(),
            report_fw.brier_score.to_bits(),
            report_fw.nll.to_bits(),
            report_em.ece.to_bits(),
            sol.policy.t_low().to_bits(),
            sol.policy.t_high().to_bits(),
            sol.pareto_frontier.len(),
        )
    };

    let baseline = run_once();
    let mut handles = Vec::new();
    for _ in 0..8 {
        let f = run_once.clone();
        handles.push(thread::spawn(f));
    }
    for h in handles {
        let res = h.join().unwrap();
        assert_eq!(res.0, baseline.0);
        assert_bits_eq_f64(&res.1, &baseline.1);
        assert_bits_eq_f32(&res.2, &baseline.2);
        assert_eq!(res.3, baseline.3);
        assert_bits_eq_f64(&res.4, &baseline.4);
        assert_bits_eq_f32(&res.5, &baseline.5);
        assert_eq!(res.6, baseline.6);
        assert_eq!(res.7, baseline.7);
        assert_bits_eq_f64(&res.8, &baseline.8);
        assert_bits_eq_f32(&res.9, &baseline.9);
        assert_bits_eq_f64(&res.10, &baseline.10);
        assert_bits_eq_f64(&res.11, &baseline.11);
        assert_bits_eq_f64(&res.12, &baseline.12);
        assert_bits_eq_f32(&res.13, &baseline.13);
        assert_eq!(res.14, baseline.14);
        assert_eq!(res.15, baseline.15);
        assert_eq!(res.16, baseline.16);
        assert_eq!(res.17, baseline.17);
        assert_eq!(res.18, baseline.18);
        assert_eq!(res.19, baseline.19);
        assert_eq!(res.20, baseline.20);
        assert_eq!(res.21, baseline.21);
    }
}

#[test]
fn boundary_errors_fail_closed_with_expected_variants() {
    let budget = Budget::new(1 << 20);

    // NonFinite
    assert!(matches!(
        TemperatureScaler::fit_binary(
            &[0.1, f64::NAN],
            &[false, true],
            &TemperatureConfig::default(),
            &budget
        ),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        PlattScaler::fit(
            &[f64::INFINITY, 0.2],
            &[false, true],
            &PlattConfig::default(),
            &budget
        ),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        IsotonicCalibrator::fit(&[f64::NEG_INFINITY], &[true], &budget),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        CalibrationReport::binary(
            &[f64::NAN],
            &[true],
            2,
            BinningStrategy::FixedWidth,
            &budget
        ),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        DualThresholdSolver::solve(
            &[0.5, f64::INFINITY],
            &[false, true],
            &DualThresholdObjective::default(),
            &budget
        ),
        Err(OjasError::NonFinite { .. })
    ));

    // Shape mismatches and empty inputs
    assert!(matches!(
        TemperatureScaler::fit_binary(&[], &[], &TemperatureConfig::default(), &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        PlattScaler::fit(&[1.0, 2.0], &[true], &PlattConfig::default(), &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        IsotonicCalibrator::fit(&[1.0], &[true, false], &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_multiclass(
            &[1.0, 2.0, 3.0],
            2,
            &[0, 1],
            &TemperatureConfig::default(),
            &budget
        ),
        Err(OjasError::Shape { .. })
    ));

    // OutOfRange
    assert!(matches!(
        TemperatureScaler::new(0.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        TemperatureScaler::new(-1.5),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        CalibrationReport::binary(&[1.2], &[true], 2, BinningStrategy::FixedWidth, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        CalibrationReport::binary(&[0.5], &[true], 0, BinningStrategy::FixedWidth, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        CalibrationReport::multiclass(
            &[0.5, 0.2],
            2,
            &[0],
            2,
            BinningStrategy::FixedWidth,
            &budget
        ),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_multiclass(
            &[0.1, 0.2],
            2,
            &[2],
            &TemperatureConfig::default(),
            &budget
        ),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        DualThresholdPolicy::new(0.7, 0.3),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        IsotonicCalibrator::fit_weighted(&[0.1, 0.2], &[false, true], &[1.0, 0.0], &budget),
        Err(OjasError::OutOfRange { .. })
    ));

    // CapacityExceeded under tight budget caps, with zero leaked bytes
    let tiny = Budget::new(8);
    let data = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let labels = [false, false, false, true, true, true];
    assert!(matches!(
        TemperatureScaler::fit_binary(&data, &labels, &TemperatureConfig::default(), &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        PlattScaler::fit(&data, &labels, &PlattConfig::default(), &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        IsotonicCalibrator::fit(&data, &labels, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        CalibrationReport::binary(&data, &labels, 4, BinningStrategy::EqualMass, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        DualThresholdSolver::solve(&data, &labels, &DualThresholdObjective::default(), &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(tiny.live_bytes().unwrap(), 0);
}

#[test]
fn json_round_trip_is_lossless_and_rejects_invalid_artifacts() {
    let budget = Budget::new(1 << 20);
    let logits = [-2.5, -1.0, -0.1, 0.2, 1.3, 2.8];
    let labels = [false, false, true, false, true, true];

    let temp =
        TemperatureScaler::fit_binary(&logits, &labels, &TemperatureConfig::default(), &budget)
            .unwrap();
    let temp_json = temp.to_json();
    let temp_rt = TemperatureScaler::from_json(&temp_json).unwrap();
    assert_eq!(
        temp.temperature().to_bits(),
        temp_rt.temperature().to_bits()
    );
    assert_eq!(
        Calibrator::from_json(&temp_json).unwrap(),
        Calibrator::Temperature(temp)
    );

    let platt = PlattScaler::fit(&logits, &labels, &PlattConfig::default(), &budget).unwrap();
    let platt_json = platt.to_json();
    let platt_rt = PlattScaler::from_json(&platt_json).unwrap();
    assert_eq!(platt.slope().to_bits(), platt_rt.slope().to_bits());
    assert_eq!(platt.intercept().to_bits(), platt_rt.intercept().to_bits());
    assert_eq!(
        Calibrator::from_json(&platt_json).unwrap(),
        Calibrator::Platt(platt)
    );

    let iso = IsotonicCalibrator::fit(&logits, &labels, &budget).unwrap();
    let iso_json = iso.to_json();
    let iso_rt = IsotonicCalibrator::from_json(&iso_json).unwrap();
    assert_bits_eq_f64(iso.x_knots(), iso_rt.x_knots());
    assert_bits_eq_f64(iso.y_knots(), iso_rt.y_knots());
    assert_eq!(
        Calibrator::from_json(&iso_json).unwrap(),
        Calibrator::Isotonic(iso)
    );

    let policy = DualThresholdPolicy::new(0.25, 0.75).unwrap();
    let policy_json = policy.to_json();
    let policy_rt = DualThresholdPolicy::from_json(&policy_json).unwrap();
    assert_eq!(policy.t_low().to_bits(), policy_rt.t_low().to_bits());
    assert_eq!(policy.t_high().to_bits(), policy_rt.t_high().to_bits());

    // Reject unknown schema version
    let bad_ver = format!(
        r#"{{"schema_version":{},"kind":"temperature","temperature":1.5}}"#,
        SCHEMA_VERSION + 1
    );
    assert!(matches!(
        TemperatureScaler::from_json(&bad_ver),
        Err(OjasError::OutOfRange { .. })
    ));

    // Reject missing field
    assert!(matches!(
        PlattScaler::from_json(r#"{"schema_version":1,"kind":"platt","slope":1.0}"#),
        Err(OjasError::OutOfRange { .. })
    ));

    // Reject unknown extra key
    assert!(matches!(
        DualThresholdPolicy::from_json(
            r#"{"schema_version":1,"kind":"dual_threshold_policy","t_low":0.2,"t_high":0.8,"extra":true}"#
        ),
        Err(OjasError::OutOfRange { .. })
    ));

    // Reject wrong kind
    assert!(matches!(
        TemperatureScaler::from_json(&platt_json),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        Calibrator::from_json(&policy_json),
        Err(OjasError::OutOfRange { .. })
    ));

    // Reject invalid parameter invariants in JSON
    assert!(matches!(
        TemperatureScaler::from_json(
            r#"{"schema_version":1,"kind":"temperature","temperature":-2.0}"#
        ),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        DualThresholdPolicy::from_json(
            r#"{"schema_version":1,"kind":"dual_threshold_policy","t_low":0.9,"t_high":0.1}"#
        ),
        Err(OjasError::OutOfRange { .. })
    ));
}

#[test]
fn risk_coverage_point_counts_and_derived_selective_metrics() {
    let budget = Budget::new(1 << 20);
    // 10 samples:
    // p < 0.3 -> Negative: (0.05, F->TN), (0.10, F->TN), (0.20, T->FN)
    // 0.3 <= p < 0.7 -> Abstain: (0.40, F), (0.50, T), (0.60, F)
    // p >= 0.7 -> Positive: (0.75, F->FP), (0.80, T->TP), (0.90, T->TP), (0.95, T->TP)
    let probs = [0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.75, 0.80, 0.90, 0.95];
    let labels = [
        false, false, true, false, true, false, false, true, true, true,
    ];
    let policy = DualThresholdPolicy::new(0.3, 0.7).unwrap();
    let pt = policy.evaluate(&probs, &labels).unwrap();

    assert_eq!(pt.true_positives, 3);
    assert_eq!(pt.true_negatives, 2);
    assert_eq!(pt.false_positives, 1);
    assert_eq!(pt.false_negatives, 1);
    assert_eq!(pt.accepted_count, 7);
    assert_eq!(pt.abstained_count, 3);
    assert_eq!(
        pt.true_positives + pt.true_negatives + pt.false_positives + pt.false_negatives,
        pt.accepted_count
    );

    assert!((pt.selective_precision() - 0.75).abs() < 1e-12);
    assert!((pt.selective_recall() - 0.75).abs() < 1e-12);
    assert!((pt.selective_f1() - 0.75).abs() < 1e-12);
    assert!((pt.selective_f_beta(1.0).unwrap() - 0.75).abs() < 1e-12);
    // F_0.5 = (1.25 * 3) / (1.25 * 3 + 0.25 * 1 + 1) = 3.75 / 5.0 = 0.75
    assert!((pt.selective_f_beta(0.5).unwrap() - 0.75).abs() < 1e-12);
    assert!((pt.selective_fpr() - (1.0 / 3.0)).abs() < 1e-12);

    // Zero-denominator fallbacks on an empty/all-abstained point.
    let empty_pt = RiskCoveragePoint::default();
    assert_eq!(empty_pt.selective_precision(), 0.0);
    assert_eq!(empty_pt.selective_recall(), 0.0);
    assert_eq!(empty_pt.selective_f1(), 0.0);
    assert_eq!(empty_pt.selective_f_beta(2.0).unwrap(), 0.0);
    assert_eq!(empty_pt.selective_fpr(), 0.0);

    // Invalid beta fails closed.
    assert!(matches!(
        pt.selective_f_beta(0.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        pt.selective_f_beta(-1.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        pt.selective_f_beta(f64::NAN),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        pt.selective_f_beta(f64::INFINITY),
        Err(OjasError::NonFinite { .. })
    ));

    // Solver also maintains the exact count invariant on every Pareto point.
    let sol =
        DualThresholdSolver::solve(&probs, &labels, &DualThresholdObjective::default(), &budget)
            .unwrap();
    assert_eq!(
        sol.selected.true_positives
            + sol.selected.true_negatives
            + sol.selected.false_positives
            + sol.selected.false_negatives,
        sol.selected.accepted_count
    );
    for p in &sol.pareto_frontier {
        assert_eq!(
            p.true_positives + p.true_negatives + p.false_positives + p.false_negatives,
            p.accepted_count
        );
    }
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn dual_threshold_solver_precision_at_coverage_recall_at_fpr_and_f_beta() {
    let budget = Budget::new(1 << 20);
    let probs = [0.05, 0.10, 0.20, 0.35, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95];
    let labels = [
        false, false, false, false, true, false, true, true, true, true,
    ];

    // Precision-at-coverage >= 0.6: achieves 1.0 selective precision.
    let prec_obj = DualThresholdObjective::precision_at_coverage(0.6);
    let prec_sol = DualThresholdSolver::solve(&probs, &labels, &prec_obj, &budget).unwrap();
    assert!(prec_sol.selected.coverage >= 0.6);
    assert!((prec_sol.selected.selective_precision() - 1.0).abs() < 1e-12);
    assert_eq!(
        prec_sol.policy.evaluate(&probs, &labels).unwrap(),
        prec_sol.selected
    );

    // Recall-at-FPR <= 0.0: achieves zero false positives and positive recall.
    let rec_obj = DualThresholdObjective::recall_at_fpr(0.0);
    let rec_sol = DualThresholdSolver::solve(&probs, &labels, &rec_obj, &budget).unwrap();
    assert_eq!(rec_sol.selected.selective_fpr(), 0.0);
    assert!(rec_sol.selected.selective_recall() > 0.0);
    assert_eq!(
        rec_sol.policy.evaluate(&probs, &labels).unwrap(),
        rec_sol.selected
    );

    // F-beta optimization with full coverage: beta = 0.5 vs beta = 2.0.
    let mut f05_obj = DualThresholdObjective::f_beta(0.5);
    f05_obj.min_coverage = Some(1.0);
    let f05_sol = DualThresholdSolver::solve(&probs, &labels, &f05_obj, &budget).unwrap();
    assert_eq!(f05_sol.selected.coverage, 1.0);
    assert!(f05_sol.selected.selective_f_beta(0.5).unwrap() > 0.0);

    let mut f2_obj = DualThresholdObjective::f_beta(2.0);
    f2_obj.min_coverage = Some(1.0);
    let f2_sol = DualThresholdSolver::solve(&probs, &labels, &f2_obj, &budget).unwrap();
    assert_eq!(f2_sol.selected.coverage, 1.0);
    assert!(f2_sol.selected.selective_recall() >= f05_sol.selected.selective_recall());

    // Permutation invariance for new modes.
    let perm = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4];
    let p_probs: Vec<f64> = perm.iter().map(|&i| probs[i]).collect();
    let p_labels: Vec<bool> = perm.iter().map(|&i| labels[i]).collect();
    let prec_perm = DualThresholdSolver::solve(&p_probs, &p_labels, &prec_obj, &budget).unwrap();
    assert_eq!(
        prec_sol.policy.t_low().to_bits(),
        prec_perm.policy.t_low().to_bits()
    );
    assert_eq!(
        prec_sol.policy.t_high().to_bits(),
        prec_perm.policy.t_high().to_bits()
    );

    // Infeasible precision-at-coverage fails closed with OutOfRange.
    let infeasible_prec = DualThresholdObjective {
        min_coverage: Some(1.0),
        min_selective_precision: Some(1.0),
        ..DualThresholdObjective::default()
    };
    assert!(matches!(
        DualThresholdSolver::solve(
            &[0.2, 0.5, 0.8],
            &[true, false, false],
            &infeasible_prec,
            &budget
        ),
        Err(OjasError::OutOfRange { .. })
    ));

    // Invalid mode/constraint values fail closed.
    let bad_beta = DualThresholdObjective {
        mode: DualThresholdMode::MaximizeFBeta(0.0),
        ..DualThresholdObjective::default()
    };
    assert!(matches!(
        DualThresholdSolver::solve(&probs, &labels, &bad_beta, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    let nan_beta = DualThresholdObjective::f_beta(f64::NAN);
    assert!(matches!(
        DualThresholdSolver::solve(&probs, &labels, &nan_beta, &budget),
        Err(OjasError::NonFinite { .. })
    ));
    let bad_fpr = DualThresholdObjective::recall_at_fpr(1.5);
    assert!(matches!(
        DualThresholdSolver::solve(&probs, &labels, &bad_fpr, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn binary_discrimination_metrics_analytical_and_permutation_invariant() {
    let budget = Budget::new(1 << 20);

    // Perfect ranking.
    let scores = [3.0, 2.0, -1.0, -2.0];
    let labels = [true, true, false, false];
    assert_eq!(roc_auc(&scores, &labels, &budget).unwrap(), 1.0);
    assert_eq!(pr_auc(&scores, &labels, &budget).unwrap(), 1.0);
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
    assert_eq!(f_beta(&scores, &labels, 0.0, 2.0).unwrap(), 1.0);
    assert_eq!(youden_j(&scores, &labels, 0.0).unwrap(), 1.0);
    assert_eq!(mcc(&scores, &labels, 0.0).unwrap(), 1.0);

    // Inverted ranking.
    let inv_scores = [-2.0, -1.0, 1.0, 2.0];
    assert_eq!(roc_auc(&inv_scores, &labels, &budget).unwrap(), 0.0);
    assert!((pr_auc(&inv_scores, &labels, &budget).unwrap() - 5.0 / 12.0).abs() < 1e-15);

    // Tied scores with -0.0 normalization.
    let tied_scores = [0.0, -0.0, 0.0, -0.0];
    let tied_labels = [true, false, true, false];
    let roc = roc_curve(&tied_scores, &tied_labels, &budget).unwrap();
    assert_eq!(roc.len(), 2);
    assert_eq!(roc[1].threshold.to_bits(), 0.0f64.to_bits());
    assert_eq!(roc_auc(&tied_scores, &tied_labels, &budget).unwrap(), 0.5);
    assert_eq!(pr_auc(&tied_scores, &tied_labels, &budget).unwrap(), 0.5);

    // Single-class datasets.
    let sc_scores = [1.5, 0.5, -0.5];
    let all_pos = [true, true, true];
    let all_neg = [false, false, false];
    assert_eq!(roc_auc(&sc_scores, &all_pos, &budget).unwrap(), 0.0);
    assert_eq!(pr_auc(&sc_scores, &all_pos, &budget).unwrap(), 1.0);
    assert_eq!(roc_auc(&sc_scores, &all_neg, &budget).unwrap(), 0.0);
    assert_eq!(pr_auc(&sc_scores, &all_neg, &budget).unwrap(), 0.0);
    assert_eq!(youden_j(&sc_scores, &all_pos, 0.0).unwrap(), 0.0);
    assert_eq!(mcc(&sc_scores, &all_neg, 0.0).unwrap(), 0.0);

    // F-beta threshold optimization prefers precision when beta < 1 and recall when beta > 1.
    let ov_scores = [0.9, 0.7, 0.6, 0.3, 0.1];
    let ov_labels = [true, false, true, false, false];
    let opt_f05 = optimize_threshold(
        &ov_scores,
        &ov_labels,
        ThresholdObjective::FBeta(0.5),
        &budget,
    )
    .unwrap();
    let opt_f2 = optimize_threshold(
        &ov_scores,
        &ov_labels,
        ThresholdObjective::FBeta(2.0),
        &budget,
    )
    .unwrap();
    assert_eq!(opt_f05.threshold, 0.9);
    assert_eq!(opt_f2.threshold, 0.6);

    // Permutation invariance across threads.
    let base_scores = [0.9, 0.5, 0.5, 0.2, 0.8, 0.5, -0.1, 0.2, 0.9, -0.4];
    let base_labels = [
        true, true, false, false, true, false, false, true, false, false,
    ];
    let cost = CostMatrix::new(3.5, 1.25).unwrap();
    let ref_roc = roc_auc(&base_scores, &base_labels, &budget)
        .unwrap()
        .to_bits();
    let ref_pr = pr_auc(&base_scores, &base_labels, &budget)
        .unwrap()
        .to_bits();
    let ref_opt = optimize_threshold(
        &base_scores,
        &base_labels,
        ThresholdObjective::ExpectedCost(cost),
        &budget,
    )
    .unwrap();
    let perms = [
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [2, 5, 0, 9, 1, 8, 3, 7, 4, 6],
        [4, 1, 6, 2, 0, 7, 9, 3, 5, 8],
    ];
    thread::scope(|s| {
        for perm in &perms {
            let b = budget.clone();
            s.spawn(move || {
                let ps: Vec<f64> = perm.iter().map(|&i| base_scores[i]).collect();
                let pl: Vec<bool> = perm.iter().map(|&i| base_labels[i]).collect();
                assert_eq!(roc_auc(&ps, &pl, &b).unwrap().to_bits(), ref_roc);
                assert_eq!(pr_auc(&ps, &pl, &b).unwrap().to_bits(), ref_pr);
                let opt = optimize_threshold(&ps, &pl, ThresholdObjective::ExpectedCost(cost), &b)
                    .unwrap();
                assert_eq!(opt.threshold.to_bits(), ref_opt.threshold.to_bits());
                assert_eq!(
                    opt.objective_value.to_bits(),
                    ref_opt.objective_value.to_bits()
                );
            });
        }
    });

    // Fail-closed validation.
    assert!(matches!(
        roc_auc(&[], &[], &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        pr_curve(&[0.5, 0.2], &[true], &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        roc_auc(&[0.5, f64::NAN], &[true, false], &budget),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        f_beta(&scores, &labels, 0.0, 0.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        threshold_sweep(&scores, &labels, ThresholdObjective::FBeta(-0.5), &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        CostMatrix::new(-1.0, 1.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn prior_shift_diagnostics_bayes_exact_and_fail_closed() {
    let budget = Budget::new(1 << 20);

    // Analytical Bayes prior-odds checks:
    // p = 0.5, pi_s = 0.5, pi_t = 0.1 -> p' = 0.1
    assert!((adjust_prior_prob(0.5, 0.5, 0.1).unwrap() - 0.1).abs() < 1e-15);
    // p = 0.8, pi_s = 0.5, pi_t = 0.2 -> num = 0.08, den = 0.08 + 0.08 = 0.16 -> p' = 0.5
    assert!((adjust_prior_prob(0.8, 0.5, 0.2).unwrap() - 0.5).abs() < 1e-15);
    // Endpoints stay exact.
    assert_eq!(adjust_prior_prob(0.0, 0.5, 0.1).unwrap(), 0.0);
    assert_eq!(adjust_prior_prob(1.0, 0.5, 0.1).unwrap(), 1.0);
    // Identity when source_prior == target_prior.
    assert_eq!(
        adjust_prior_prob(0.37, 0.4, 0.4).unwrap().to_bits(),
        0.37f64.to_bits()
    );

    // Balanced synthetic calibrated split (pi_s = 0.5):
    // 4 negatives at p = 0.2, 1 positive at p = 0.2 (emp = 0.2)
    // 1 negative at p = 0.8, 4 positives at p = 0.8 (emp = 0.8)
    let probs = [0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8];
    let labels = [
        false, false, false, false, true, false, true, true, true, true,
    ];
    let policy = DualThresholdPolicy::new(0.3, 0.7).unwrap();

    // No shift: report matches policy.evaluate exactly.
    let same = PriorShiftReport::evaluate(&probs, &labels, 0.5, 0.5, &policy, &budget).unwrap();
    let base = policy.evaluate(&probs, &labels).unwrap();
    assert_bits_eq_f64(&same.shifted_probs, &probs);
    assert!((same.shifted_coverage - base.coverage).abs() < 1e-15);
    assert!((same.shifted_abstention_rate - base.abstention_rate).abs() < 1e-15);
    assert!((same.shifted_selective_risk - base.selective_risk).abs() < 1e-15);
    assert!((same.shifted_selective_precision - base.selective_precision()).abs() < 1e-15);
    assert!((same.mean_shifted_prob - 0.5).abs() < 1e-12);

    // Shift to lower target prior pi_t = 0.2:
    // p = 0.8 shifts to 0.5 -> falls inside abstain band [0.3, 0.7), raising abstention rate!
    // Importance-weighted mean shifted prob equals target_prior (0.2) on a calibrated split!
    let shifted = PriorShiftReport::evaluate(&probs, &labels, 0.5, 0.2, &policy, &budget).unwrap();
    assert!((shifted.mean_shifted_prob - 0.2).abs() < 1e-12);
    assert!(shifted.shifted_abstention_rate > same.shifted_abstention_rate);
    assert!((shifted.shifted_probs[5] - 0.5).abs() < 1e-15);

    // With a lower upper threshold (0.45), positives are still accepted at p' = 0.5,
    // and importance-weighted precision drops from 0.8 to 0.5 under pi_t = 0.2.
    let tight_policy = DualThresholdPolicy::new(0.3, 0.45).unwrap();
    let shifted_prec =
        PriorShiftReport::evaluate(&probs, &labels, 0.5, 0.2, &tight_policy, &budget).unwrap();
    assert!((shifted_prec.shifted_selective_precision - 0.5).abs() < 1e-12);

    // Invalid priors fail closed.
    for bad in [0.0, 1.0, -0.1, 1.1] {
        assert!(matches!(
            adjust_prior_prob(0.5, bad, 0.5),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            adjust_prior_prob(0.5, 0.5, bad),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(matches!(
            PriorShiftReport::evaluate(&probs, &labels, bad, 0.5, &policy, &budget),
            Err(OjasError::OutOfRange { .. })
        ));
    }
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            adjust_prior_prob(0.5, non_finite, 0.5),
            Err(OjasError::NonFinite { .. })
        ));
        assert!(matches!(
            adjust_prior_probs(&probs, 0.5, non_finite, &budget),
            Err(OjasError::NonFinite { .. })
        ));
    }
    assert!(matches!(
        adjust_prior_probs(&[], 0.5, 0.2, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        PriorShiftReport::evaluate(&probs[..2], &labels, 0.5, 0.2, &policy, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn tight_budget_fails_closed_for_discrimination_and_prior_shift() {
    let tiny = Budget::new(8);
    let probs = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9];
    let labels = [false, false, false, true, true, true];
    let policy = DualThresholdPolicy::new(0.3, 0.7).unwrap();

    assert!(matches!(
        roc_curve(&probs, &labels, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        roc_auc(&probs, &labels, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        pr_curve(&probs, &labels, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        pr_auc(&probs, &labels, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        threshold_sweep(&probs, &labels, ThresholdObjective::F1, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        optimize_threshold(&probs, &labels, ThresholdObjective::YoudenJ, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        adjust_prior_probs(&probs, 0.5, 0.2, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        PriorShiftReport::evaluate(&probs, &labels, 0.5, 0.2, &policy, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(tiny.live_bytes().unwrap(), 0);
}

#[test]
fn temperature_scaling_bracketed_fallback_handles_flat_separable_and_boundary_optima() {
    let budget = Budget::new(1 << 20);
    let cfg = TemperatureConfig {
        min_temperature: 0.05,
        max_temperature: 20.0,
        ..TemperatureConfig::default()
    };

    // Separable / single-class multiclass objective where all rows are always right:
    // NLL decreases monotonically toward the lower bound and goes flat (hess <= damping).
    let always_right = [
        6.0, 0.0, 0.0, // gold 0
        6.5, -0.5, 0.2, // gold 0
        5.8, 0.1, -0.3, // gold 0
        7.0, -0.2, 0.0, // gold 0
    ];
    let gold_zero = [0usize; 4];
    let fit_low =
        TemperatureScaler::fit_multiclass(&always_right, 3, &gold_zero, &cfg, &budget).unwrap();
    assert!(
        fit_low.temperature() >= cfg.min_temperature
            && fit_low.temperature() <= cfg.max_temperature,
        "fitted temperature {} out of bounds",
        fit_low.temperature()
    );
    // Verify NLL at the fitted temperature is at most 1e-12 (converged into the optimum,
    // not stalled at T ~ 0.15 with large NLL).
    let probs_low = fit_low
        .calibrate_multiclass(&always_right, 3, &budget)
        .unwrap();
    let rep_low = CalibrationReport::multiclass(
        &probs_low,
        3,
        &gold_zero,
        5,
        BinningStrategy::FixedWidth,
        &budget,
    )
    .unwrap();
    assert!(
        rep_low.nll < 1e-12,
        "expected near-zero NLL on separable split, got {} at T={}",
        rep_low.nll,
        fit_low.temperature()
    );

    // Always-wrong multiclass objective: optimum lies at max_temperature.
    let always_wrong = [
        5.0, 0.0, 0.0, // gold 1 (wrong)
        0.0, 4.0, 1.0, // gold 2 (wrong)
    ];
    let wrong_labels = [1usize, 2usize];
    let fit_high =
        TemperatureScaler::fit_multiclass(&always_wrong, 3, &wrong_labels, &cfg, &budget).unwrap();
    assert!(
        (fit_high.temperature() - cfg.max_temperature).abs() < 1e-9,
        "expected upper boundary optimum {}, got {}",
        cfg.max_temperature,
        fit_high.temperature()
    );

    // Degenerate bounds: min_temperature == max_temperature returns that exact temperature.
    let pinned_cfg = TemperatureConfig {
        min_temperature: 2.5,
        max_temperature: 2.5,
        ..TemperatureConfig::default()
    };
    let fit_pinned =
        TemperatureScaler::fit_multiclass(&always_right, 3, &gold_zero, &pinned_cfg, &budget)
            .unwrap();
    assert_eq!(fit_pinned.temperature(), 2.5);

    // Low max_iters forces fallback even on a curved interior objective and still finds the optimum.
    let curved_logits = [
        5.0, -2.0, -3.0, 4.0, -1.0, -2.0, -2.0, 5.0, -3.0, -1.0, 4.0, -2.0, -3.0, -2.0, 5.0, -2.0,
        -1.0, 4.0,
    ];
    let curved_labels = [0, 1, 1, 2, 2, 2];
    let full = TemperatureScaler::fit_multiclass(&curved_logits, 3, &curved_labels, &cfg, &budget)
        .unwrap();
    let one_iter_cfg = TemperatureConfig {
        max_iters: 1,
        ..cfg
    };
    let via_fallback = TemperatureScaler::fit_multiclass(
        &curved_logits,
        3,
        &curved_labels,
        &one_iter_cfg,
        &budget,
    )
    .unwrap();
    assert!(
        (full.temperature() - via_fallback.temperature()).abs() < 1e-6,
        "Newton {} vs fallback {}",
        full.temperature(),
        via_fallback.temperature()
    );
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn temperature_scaling_ragged_multiclass_matches_uniform_and_fits_span_rows() {
    let budget = Budget::new(1 << 20);
    let cfg = TemperatureConfig {
        min_temperature: 0.05,
        max_temperature: 20.0,
        ..TemperatureConfig::default()
    };

    // Uniform 3-class rows via ragged API must match fit_multiclass bit-for-bit.
    let uniform_logits = [
        5.0, -2.0, -3.0, 4.0, -1.0, -2.0, -2.0, 5.0, -3.0, -1.0, 4.0, -2.0,
    ];
    let uniform_offsets = [0, 3, 6, 9, 12];
    let uniform_labels = [0, 1, 1, 2];
    let fit_u =
        TemperatureScaler::fit_multiclass(&uniform_logits, 3, &uniform_labels, &cfg, &budget)
            .unwrap();
    let fit_r = TemperatureScaler::fit_ragged_multiclass(
        &uniform_logits,
        &uniform_offsets,
        &uniform_labels,
        &cfg,
        &budget,
    )
    .unwrap();
    assert_eq!(fit_u.temperature().to_bits(), fit_r.temperature().to_bits());

    // Variable-width span pointer rows (widths 2, 4, 3, 5) with f32 widening parity.
    let ragged_logits: Vec<f64> = vec![
        4.0, -1.0, // row 0 (width 2), gold 0
        -2.0, 5.0, -1.0, 0.5, // row 1 (width 4), gold 2 (misclassified)
        0.0, -1.0, 3.5, // row 2 (width 3), gold 2
        -1.0, 2.0, 4.5, -2.0, 0.0, // row 3 (width 5), gold 1 (misclassified)
    ];
    let ragged_offsets = [0, 2, 6, 9, 14];
    let ragged_labels = [0, 2, 2, 1];
    let fit_span = TemperatureScaler::fit_ragged_multiclass(
        &ragged_logits,
        &ragged_offsets,
        &ragged_labels,
        &cfg,
        &budget,
    )
    .unwrap();
    assert!(fit_span.temperature() > 1.0 && fit_span.temperature() < cfg.max_temperature);

    let ragged_f32: Vec<f32> = ragged_logits.iter().map(|&v| v as f32).collect();
    let fit_span_f32 = TemperatureScaler::fit_ragged_multiclass_f32(
        &ragged_f32,
        &ragged_offsets,
        &ragged_labels,
        &cfg,
        &budget,
    )
    .unwrap();
    assert_eq!(
        fit_span.temperature().to_bits(),
        fit_span_f32.temperature().to_bits()
    );

    // Malformed CSR inputs fail closed with expected error variants.
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[], &[0], &[], &cfg, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0, 2.0], &[0], &[0], &cfg, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0, 2.0], &[1, 3], &[0], &cfg, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(
            &[1.0, 2.0, 3.0, 4.0],
            &[0, 3, 2],
            &[0, 0],
            &cfg,
            &budget
        ),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0, 2.0, 3.0], &[0, 2], &[0], &cfg, &budget),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0], &[0, 1], &[0], &cfg, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0, 2.0], &[0, 2], &[2], &cfg, &budget),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(&[1.0, f64::NAN], &[0, 2], &[0], &cfg, &budget),
        Err(OjasError::NonFinite { .. })
    ));
    let tiny = Budget::new(8);
    assert!(matches!(
        TemperatureScaler::fit_ragged_multiclass(
            &ragged_logits,
            &ragged_offsets,
            &ragged_labels,
            &cfg,
            &tiny
        ),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(tiny.live_bytes().unwrap(), 0);
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn pairwise_sum_and_fixed_width_right_closed_ece_match_interior_edges() {
    let budget = Budget::new(1 << 20);

    // Pairwise sum: sequential below 8, 8-lane unrolled up to 128, split at multiple of 8 above 128.
    assert_eq!(pairwise_sum(&[]), 0.0);
    assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
    let mut big = vec![1e16];
    big.extend(std::iter::repeat_n(1.0, 15));
    assert_eq!(pairwise_sum(&big), 1e16 + 14.0);
    let long: Vec<f64> = (0..300).map(|i| 1.0 / (1.0 + i as f64)).collect();
    assert_eq!(
        pairwise_sum(&long).to_bits(),
        (pairwise_sum(&long[..144]) + pairwise_sum(&long[144..])).to_bits()
    );

    // Test all 14 interior edges of 15-bin FixedWidthRightClosed:
    // Each edge `i * (1.0 / 15.0)` for i = 1..=14 must land in bin `i - 1` (right-closed),
    // whereas FixedWidth (left-closed) places them in bin `i` (or differs on rounding).
    let num_bins = 15usize;
    let step = 1.0 / (num_bins as f64);
    for i in 1..num_bins {
        let edge = (i as f64) * step;
        let report = CalibrationReport::binary(
            &[edge],
            &[true],
            num_bins,
            BinningStrategy::FixedWidthRightClosed,
            &budget,
        )
        .unwrap();
        assert_eq!(
            report.bins[i - 1].count,
            1,
            "edge {i}/15 ({edge}) should land in right-closed bin {}",
            i - 1
        );
        assert_eq!(
            report.bins[i].count, 0,
            "edge {i}/15 ({edge}) must not land in bin {i}"
        );
    }

    // Endpoints 0.0 and 1.0 clamp into bin 0 and bin num_bins - 1 respectively.
    let endpoints = CalibrationReport::binary(
        &[0.0, 1.0],
        &[false, true],
        num_bins,
        BinningStrategy::FixedWidthRightClosed,
        &budget,
    )
    .unwrap();
    assert_eq!(endpoints.bins[0].count, 1);
    assert_eq!(endpoints.bins[num_bins - 1].count, 1);
    assert_eq!(endpoints.ece, 0.0);

    // Single-bin edge case works cleanly.
    let one_bin = CalibrationReport::binary(
        &[0.0, 0.5, 1.0],
        &[false, true, true],
        1,
        BinningStrategy::FixedWidthRightClosed,
        &budget,
    )
    .unwrap();
    assert_eq!(one_bin.bins.len(), 1);
    assert_eq!(one_bin.bins[0].count, 3);
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

/// Logits that carry no information (every class equal, or every binary logit
/// zero) leave the loss independent of the temperature. The fit keeps the
/// identity `T = 1` instead of drifting to a bound of the search interval.
#[test]
fn uninformative_logits_keep_the_identity_temperature() {
    let budget = Budget::new(1 << 20);
    let cfg = TemperatureConfig::default();
    let flat = [0.3f64; 9];
    let labels = [0usize, 1, 2];
    let uniform = TemperatureScaler::fit_multiclass(&flat, 3, &labels, &cfg, &budget).unwrap();
    assert_eq!(uniform.temperature(), 1.0);
    let ragged =
        TemperatureScaler::fit_ragged_multiclass(&flat, &[0, 2, 5, 9], &labels, &cfg, &budget)
            .unwrap();
    assert_eq!(ragged.temperature(), 1.0);
    let binary =
        TemperatureScaler::fit_binary(&[0.0; 4], &[true, false, true, true], &cfg, &budget)
            .unwrap();
    assert_eq!(binary.temperature(), 1.0);
}
