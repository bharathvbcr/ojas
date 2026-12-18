use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolver, IsotonicCalibrator, PlattConfig, PlattScaler,
    TemperatureConfig, TemperatureScaler, SCHEMA_VERSION,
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
