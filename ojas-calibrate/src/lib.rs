//! Deterministic, fail-closed post-hoc probability calibration and dual-threshold
//! selective classification for `ojas`.
//!
//! This crate provides:
//! - Parametric calibrators: [`TemperatureScaler`] (binary and multiclass) and
//!   [`PlattScaler`] (binary with L2 and target-smoothing guardrails).
//! - Non-parametric monotonic calibration: [`IsotonicCalibrator`] via the Pool
//!   Adjacent Violators Algorithm (PAVA) with stable index tie-breaking and
//!   piecewise-linear interpolation.
//! - Calibration diagnostics: [`CalibrationReport`] and [`ReliabilityBin`]
//!   computing Expected Calibration Error (ECE), Maximum Calibration Error
//!   (MCE), Brier score, negative log-likelihood, and fixed-width or equal-mass
//!   reliability bins.
//! - Selective classification: [`DualThresholdPolicy`], [`DecisionOutcome`],
//!   [`DualThresholdSolver`], and [`RiskCoveragePoint`] for finding optimal
//!   `(t_low, t_high)` abstain bands and the deterministic risk-coverage Pareto
//!   frontier.
//! - Strict versioned JSON serialization via [`ojas_io::json`] for every
//!   calibrator and [`DualThresholdPolicy`].
//!
//! All transcendental math uses [`ojas_core::exp_f64`], [`ojas_core::ln_f64`],
//! and [`ojas_core::log1p_f64`], all reductions accumulate in deterministic
//! index order in `f64`, and all working buffers charge [`ojas_core::Budget`]
//! through [`ojas_core::Scratch`].
//!
//! # Example
//!
//! ```
//! use ojas_calibrate::{
//!     BinningStrategy, CalibrationReport, DualThresholdObjective, DualThresholdSolver,
//!     TemperatureConfig, TemperatureScaler,
//! };
//! use ojas_core::Budget;
//!
//! let budget = Budget::new(1 << 20);
//! let logits = [-3.0, -1.5, -0.4, 0.4, 1.5, 3.0];
//! let labels = [false, false, false, true, true, true];
//!
//! let scaler = TemperatureScaler::fit_binary(
//!     &logits,
//!     &labels,
//!     &TemperatureConfig::default(),
//!     &budget,
//! )?;
//! let probs = scaler.calibrate_binary(&logits, &budget)?;
//! let report = CalibrationReport::binary(
//!     &probs,
//!     &labels,
//!     4,
//!     BinningStrategy::FixedWidth,
//!     &budget,
//! )?;
//! assert!(report.ece.is_finite());
//!
//! let solution = DualThresholdSolver::solve(
//!     &probs,
//!     &labels,
//!     &DualThresholdObjective::default(),
//!     &budget,
//! )?;
//! assert!(solution.policy.t_low() <= solution.policy.t_high());
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod isotonic;
mod json;
mod math;
mod metrics;
mod platt;
mod temperature;
mod threshold;

pub use isotonic::IsotonicCalibrator;
pub use json::{Calibrator, SCHEMA_VERSION};
pub use metrics::{BinningStrategy, CalibrationReport, ReliabilityBin};
pub use platt::{PlattConfig, PlattScaler};
pub use temperature::{TemperatureConfig, TemperatureScaler};
pub use threshold::{
    DecisionOutcome, DualThresholdObjective, DualThresholdPolicy, DualThresholdSolution,
    DualThresholdSolver, RiskCoveragePoint,
};

/// Curated calibration and selective classification prelude.
pub mod prelude {
    pub use crate::{
        BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
        DualThresholdPolicy, DualThresholdSolution, DualThresholdSolver, IsotonicCalibrator,
        PlattConfig, PlattScaler, ReliabilityBin, RiskCoveragePoint, TemperatureConfig,
        TemperatureScaler, SCHEMA_VERSION,
    };
}
