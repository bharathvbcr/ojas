//! Unit and integration tests for extended LR schedules (`Decay::Exponential`,
//! `Decay::OneCycle`) and metric-driven `ReduceOnPlateau`.

use ojas_train::lappi::schedule::{
    Decay, DecayJson, LrSchedule, LrScheduleJson, PlateauMode, ReduceOnPlateau,
    ReduceOnPlateauConfig, ScheduleError, ThresholdMode,
};

#[test]
fn exponential_decay_matches_formula_and_roundtrips_json() {
    let peak = 1e-2;
    let min_lr = 1e-4;
    let gamma = 0.9;
    let sched = LrSchedule::with_decay(peak, 20, 4, min_lr, Decay::Exponential { gamma }).unwrap();

    // Warmup: steps 0..4
    for step in 0..4 {
        let expected = peak * (step + 1) as f64 / 4.0;
        assert!((sched.lr_at(step).unwrap() - expected).abs() < 1e-15);
    }

    // Exponential decay: steps 4..20
    let mut prev = peak + 1.0;
    for step in 4..20 {
        let k = (step - 4) as i32;
        let expected = min_lr + (peak - min_lr) * gamma.powi(k);
        let got = sched.lr_at(step).unwrap();
        assert!(
            (got - expected).abs() < 1e-15,
            "step {step}: got {got}, expected {expected}"
        );
        assert!(got < prev, "must strictly decrease at step {step}");
        assert!(got >= min_lr);
        prev = got;
    }

    assert!(matches!(
        sched.lr_at(20),
        Err(ScheduleError::PastEnd {
            step: 20,
            total: 20
        })
    ));

    // JSON round-trip
    let json = sched.to_json().unwrap();
    let decoded = Decay::from_json(&json).unwrap();
    assert_eq!(decoded, Decay::Exponential { gamma });
}

#[test]
fn exponential_decay_validation_refuses_bad_gamma() {
    for bad in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
        assert!(
            LrSchedule::with_decay(1e-3, 10, 0, 0.0, Decay::Exponential { gamma: bad }).is_err(),
            "gamma={bad} should be refused"
        );
    }
    assert!(LrSchedule::with_decay(1e-3, 10, 0, 0.0, Decay::Exponential { gamma: 1.0 }).is_ok());
}

#[test]
fn one_cycle_rises_to_peak_then_anneals_to_final_lr() {
    let peak = 1e-2;
    let total = 100;
    let pct_start = 0.3;
    let div_factor = 25.0;
    let final_div_factor = 1e4;

    let sched =
        LrSchedule::one_cycle(peak, total, pct_start, div_factor, final_div_factor).unwrap();
    let initial_lr = peak / div_factor;
    let final_lr = initial_lr / final_div_factor;
    let up_end = ((total as f64) * pct_start).floor() as u64; // 30

    let lr0 = sched.lr_at(0).unwrap();
    let lr_peak = sched.lr_at(up_end).unwrap();
    let lr_last = sched.lr_at(total - 1).unwrap();

    assert!(
        (lr0 - initial_lr).abs() < 1e-15,
        "lr0={lr0}, initial={initial_lr}"
    );
    assert!(
        (lr_peak - peak).abs() < 1e-15,
        "lr_peak={lr_peak}, peak={peak}"
    );
    assert!(
        (lr_last - final_lr).abs() < 1e-15,
        "lr_last={lr_last}, final={final_lr}"
    );

    // Monotonically rising on [0, up_end]
    for s in 1..=up_end {
        assert!(
            sched.lr_at(s).unwrap() > sched.lr_at(s - 1).unwrap(),
            "not rising at step {s}"
        );
    }
    // Monotonically falling on [up_end, total - 1]
    for s in (up_end + 1)..total {
        assert!(
            sched.lr_at(s).unwrap() < sched.lr_at(s - 1).unwrap(),
            "not falling at step {s}"
        );
    }

    // JSON round-trip
    let json = sched.to_json().unwrap();
    let decoded = Decay::from_json(&json).unwrap();
    assert_eq!(
        decoded,
        Decay::OneCycle {
            pct_start,
            div_factor,
            final_div_factor,
        }
    );
}

#[test]
fn one_cycle_validation_refuses_invalid_params() {
    assert!(LrSchedule::one_cycle(1e-2, 100, 0.0, 25.0, 1e4).is_err());
    assert!(LrSchedule::one_cycle(1e-2, 100, 1.0, 25.0, 1e4).is_err());
    assert!(LrSchedule::one_cycle(1e-2, 100, f64::NAN, 25.0, 1e4).is_err());
    assert!(LrSchedule::one_cycle(1e-2, 100, 0.3, 0.5, 1e4).is_err());
    assert!(LrSchedule::one_cycle(1e-2, 100, 0.3, 25.0, 0.9).is_err());
}

#[test]
fn reduce_on_plateau_min_mode_with_patience_cooldown_and_min_lr() {
    let cfg = ReduceOnPlateauConfig::new(1e-2)
        .with_mode(PlateauMode::Min)
        .with_factor(0.5)
        .with_patience(2)
        .with_threshold(1e-3)
        .with_threshold_mode(ThresholdMode::Rel)
        .with_cooldown(1)
        .with_min_lr(2.5e-3);
    let mut sched = ReduceOnPlateau::new(cfg).unwrap();

    // First observation sets best = 10.0, bad = 0
    assert!((sched.step(10.0).unwrap() - 1e-2).abs() < 1e-15);
    assert_eq!(sched.best(), Some(10.0));
    assert_eq!(sched.num_bad_epochs(), 0);

    // Improvement: 9.0 < 10.0 * 0.999
    assert!((sched.step(9.0).unwrap() - 1e-2).abs() < 1e-15);
    assert_eq!(sched.best(), Some(9.0));

    // 2 bad epochs (within patience = 2) -> no reduction yet
    assert!((sched.step(9.0).unwrap() - 1e-2).abs() < 1e-15);
    assert_eq!(sched.num_bad_epochs(), 1);
    assert!((sched.step(9.1).unwrap() - 1e-2).abs() < 1e-15);
    assert_eq!(sched.num_bad_epochs(), 2);

    // 3rd bad epoch (> patience) -> reduce by 0.5 -> 5e-3, cooldown = 1
    assert!((sched.step(9.2).unwrap() - 5e-3).abs() < 1e-15);
    assert_eq!(sched.cooldown_counter(), 1);
    assert_eq!(sched.num_bad_epochs(), 0);

    // Cooldown step absorbs bad epoch without incrementing num_bad_epochs
    assert!((sched.step(9.5).unwrap() - 5e-3).abs() < 1e-15);
    assert_eq!(sched.cooldown_counter(), 0);
    assert_eq!(sched.num_bad_epochs(), 0);

    // 3 more bad epochs -> reduce to min_lr = 2.5e-3
    assert!((sched.step(9.5).unwrap() - 5e-3).abs() < 1e-15);
    assert!((sched.step(9.5).unwrap() - 5e-3).abs() < 1e-15);
    assert!((sched.step(9.5).unwrap() - 2.5e-3).abs() < 1e-15);

    // Further bad epochs cannot go below min_lr
    for _ in 0..5 {
        assert!((sched.step(9.5).unwrap() - 2.5e-3).abs() < 1e-15);
    }
}

#[test]
fn reduce_on_plateau_max_abs_mode_and_non_finite_refusal() {
    let cfg = ReduceOnPlateauConfig::new(1e-1)
        .with_mode(PlateauMode::Max)
        .with_threshold_mode(ThresholdMode::Abs)
        .with_threshold(0.05)
        .with_patience(1)
        .with_factor(0.2);
    let mut sched = ReduceOnPlateau::new(cfg).unwrap();

    assert!((sched.step(0.50).unwrap() - 1e-1).abs() < 1e-15);
    // +0.04 is <= threshold 0.05 -> bad = 1
    assert!((sched.step(0.54).unwrap() - 1e-1).abs() < 1e-15);
    assert_eq!(sched.num_bad_epochs(), 1);
    // +0.06 > 0.05 -> improvement, resets bad = 0
    assert!((sched.step(0.56).unwrap() - 1e-1).abs() < 1e-15);
    assert_eq!(sched.best(), Some(0.56));
    assert_eq!(sched.num_bad_epochs(), 0);

    // Non-finite metric refused without mutating state
    assert!(sched.step(f64::NAN).is_err());
    assert!(sched.step(f64::INFINITY).is_err());
    assert_eq!(sched.best(), Some(0.56));
    assert_eq!(sched.num_bad_epochs(), 0);
    assert!((sched.current_lr() - 1e-1).abs() < 1e-15);

    // 2 bad epochs -> reduce to 0.02
    assert!((sched.step(0.56).unwrap() - 1e-1).abs() < 1e-15);
    assert!((sched.step(0.56).unwrap() - 0.02).abs() < 1e-15);
}
