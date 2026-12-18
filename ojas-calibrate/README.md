# ojas-calibrate

`ojas-calibrate` provides deterministic, fail-closed post-hoc probability calibration, reliability diagnostics, and dual-threshold selective classification for `ojas` (re-exported as `ojas::calibrate`).

## Guarantees

- **Safe Rust (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`)** with zero external dependencies beyond [`ojas-core`](../ojas-core/README.md) and [`ojas-io`](../ojas-io/README.md).
- **Exact deterministic math:** All transcendental operations (`exp`, `ln`, `log1p`) route through `ojas_core::{exp_f64, ln_f64, log1p_f64}`, all reductions accumulate in deterministic index order in `f64`, and sorting uses `f64::total_cmp` with original-index tie-breaking.
- **Budget governance:** All working buffers charge [`ojas_core::Budget`](../ojas-core/README.md) via `ojas_core::Scratch`, failing closed with `OjasError::CapacityExceeded` when over budget.
- **Fail-closed boundary validation:** Non-finite inputs (`OjasError::NonFinite`), shape/length mismatches (`OjasError::Shape`), and out-of-range parameters, probabilities, or constraints (`OjasError::OutOfRange`) are rejected before allocation or mutation.

## Public Surface

- **Parametric calibrators:** `TemperatureScaler` (binary and multiclass `f64`/`f32` via damped Newton on exact NLL with Armijo backtracking) and `PlattScaler` (binary `f64`/`f32` via damped 2D Newton with L2 regularization and optional Platt target-smoothing guardrails).
- **Non-parametric calibration:** `IsotonicCalibrator` via the Pool Adjacent Violators Algorithm (PAVA) with stable `(score, index)` tie-breaking, optional sample weights, and piecewise-linear interpolation.
- **Calibration diagnostics:** `CalibrationReport`, `ReliabilityBin`, and `BinningStrategy::{FixedWidth, EqualMass}` computing ECE, MCE, Brier score, and negative log-likelihood for binary and multiclass probabilities.
- **Selective classification:** `DualThresholdPolicy`, `DecisionOutcome::{Negative, Abstain, Positive}`, `DualThresholdObjective`, `DualThresholdSolver`, `DualThresholdSolution`, and `RiskCoveragePoint` for optimal `(t_low, t_high)` abstain bands and the deterministic risk-coverage Pareto frontier.
- **Versioned JSON serialization:** Lossless round-trip encoding and decoding (`SCHEMA_VERSION = 1`, `deny_unknown_keys`) via [`ojas-io`](../ojas-io/README.md) for every calibrator (`Calibrator`) and `DualThresholdPolicy`.

## Example

```rust
use ojas_calibrate::{
    BinningStrategy, CalibrationReport, DualThresholdObjective, DualThresholdSolver,
    TemperatureConfig, TemperatureScaler,
};
use ojas_core::Budget;

let budget = Budget::new(1 << 20);
let logits = [-3.0, -1.5, -0.4, 0.4, 1.5, 3.0];
let labels = [false, false, false, true, true, true];

let scaler = TemperatureScaler::fit_binary(
    &logits,
    &labels,
    &TemperatureConfig::default(),
    &budget,
)?;
let probs = scaler.calibrate_binary(&logits, &budget)?;
let report = CalibrationReport::binary(
    &probs,
    &labels,
    4,
    BinningStrategy::FixedWidth,
    &budget,
)?;
let solution = DualThresholdSolver::solve(
    &probs,
    &labels,
    &DualThresholdObjective::default(),
    &budget,
)?;
assert!(report.ece.is_finite());
assert!(solution.policy.t_low() <= solution.policy.t_high());
```

## Tests

```bash
cargo test -p ojas-calibrate --release
cargo test -p ojas-calibrate --doc
```
