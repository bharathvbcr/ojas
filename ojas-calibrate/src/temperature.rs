//! Deterministic temperature scaling for binary and multiclass logits.
//!
//! Fits a single positive scalar temperature `T > 0` by minimizing exact
//! negative log-likelihood in inverse temperature `beta = 1 / T` using damped
//! Newton steps with Armijo backtracking line search. Because NLL is convex in
//! `beta` and every reduction accumulates in fixed index order in `f64` using
//! [`ojas_core::exp_f64`], [`ojas_core::ln_f64`], and [`ojas_core::log1p_f64`],
//! results are bit-identical across runs and threads.

use crate::math::{
    binary_logit_nll, build_f32_output, build_f64_output, require_finite_f64, scaled_log_sum_exp,
    sigmoid_exact, validate_finite_f64_slice, validate_multiclass_shape, widen_f32_to_scratch,
};
use ojas_core::{exp_f64, Budget, OjasError, Scratch};

/// Configuration for [`TemperatureScaler`] fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemperatureConfig {
    /// Maximum number of damped Newton iterations.
    pub max_iters: usize,
    /// Gradient convergence tolerance.
    pub tol: f64,
    /// Lower bound on fitted temperature `T` (must be strictly positive).
    pub min_temperature: f64,
    /// Upper bound on fitted temperature `T` (must be `>= min_temperature`).
    pub max_temperature: f64,
    /// Diagonal Hessian damping added to each Newton step (`>= 0.0`).
    pub damping: f64,
}

impl Default for TemperatureConfig {
    fn default() -> Self {
        Self {
            max_iters: 64,
            tol: 1e-12,
            min_temperature: 1e-4,
            max_temperature: 1e4,
            damping: 1e-8,
        }
    }
}

impl TemperatureConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "TemperatureConfig::validate";
        if self.max_iters == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "max_iters must be >= 1".to_string(),
            });
        }
        require_finite_f64(OP, self.tol)?;
        require_finite_f64(OP, self.min_temperature)?;
        require_finite_f64(OP, self.max_temperature)?;
        require_finite_f64(OP, self.damping)?;
        if self.tol < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("tol must be >= 0.0, got {}", self.tol),
            });
        }
        if self.min_temperature <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "min_temperature must be > 0.0, got {}",
                    self.min_temperature
                ),
            });
        }
        if self.max_temperature < self.min_temperature {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "max_temperature ({}) must be >= min_temperature ({})",
                    self.max_temperature, self.min_temperature
                ),
            });
        }
        if self.damping < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("damping must be >= 0.0, got {}", self.damping),
            });
        }
        Ok(())
    }
}

/// Post-hoc temperature scaling calibrator (`logits / temperature`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemperatureScaler {
    temperature: f64,
}

impl TemperatureScaler {
    /// Construct a temperature scaler from an explicit positive finite temperature.
    pub fn new(temperature: f64) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::new";
        require_finite_f64(OP, temperature)?;
        if temperature <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("temperature must be > 0.0, got {temperature}"),
            });
        }
        Ok(Self { temperature })
    }

    /// Return the fitted temperature `T > 0`.
    #[inline]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Fit temperature scaling on binary `f64` logits and boolean labels.
    pub fn fit_binary(
        logits: &[f64],
        labels: &[bool],
        config: &TemperatureConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::fit_binary";
        config.validate()?;
        if logits.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "logits must be non-empty".to_string(),
            });
        }
        if logits.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "logits length ({}) != labels length ({})",
                    logits.len(),
                    labels.len()
                ),
            });
        }
        validate_finite_f64_slice(OP, logits)?;

        // Charge working copy of logits to the caller's Budget.
        let work = Scratch::<f64>::try_from_slice(logits, budget)?;
        let z = work.as_slice();
        let inv_n = 1.0 / (z.len() as f64);

        let beta = optimize_beta_1d(config, |beta| {
            let mut nll = 0.0f64;
            let mut grad = 0.0f64;
            let mut hess = 0.0f64;
            for i in 0..z.len() {
                let zi = z[i];
                let yi = if labels[i] { 1.0 } else { 0.0 };
                let u = beta * zi;
                let p = sigmoid_exact(u);
                nll += binary_logit_nll(u, yi);
                grad += (p - yi) * zi;
                hess += p * (1.0 - p) * zi * zi;
            }
            (nll * inv_n, grad * inv_n, hess * inv_n)
        })?;
        Self::new(1.0 / beta)
    }

    /// Fit temperature scaling on binary `f32` logits and boolean labels.
    pub fn fit_binary_f32(
        logits: &[f32],
        labels: &[bool],
        config: &TemperatureConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::fit_binary_f32";
        config.validate()?;
        if logits.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "logits must be non-empty".to_string(),
            });
        }
        if logits.len() != labels.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "logits length ({}) != labels length ({})",
                    logits.len(),
                    labels.len()
                ),
            });
        }
        let wide = widen_f32_to_scratch(OP, logits, budget)?;
        Self::fit_binary(wide.as_slice(), labels, config, budget)
    }

    /// Fit temperature scaling on multiclass row-major `f64` logits (`n * num_classes`)
    /// and class indices in `0..num_classes`.
    pub fn fit_multiclass(
        logits: &[f64],
        num_classes: usize,
        labels: &[usize],
        config: &TemperatureConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::fit_multiclass";
        config.validate()?;
        validate_multiclass_shape(OP, logits.len(), num_classes, labels)?;
        validate_finite_f64_slice(OP, logits)?;

        let mut probs_buf = Scratch::<f64>::try_alloc(num_classes, budget)?;
        let n = labels.len();
        let inv_n = 1.0 / (n as f64);

        let beta = optimize_beta_1d(config, |beta| {
            let mut nll = 0.0f64;
            let mut grad = 0.0f64;
            let mut hess = 0.0f64;
            let probs = probs_buf.as_mut_slice();
            for (i, &target) in labels.iter().enumerate() {
                let row = &logits[i * num_classes..(i + 1) * num_classes];
                let (max_val, lse) = scaled_log_sum_exp(row, beta);
                nll += lse - beta * row[target];
                let mut sum_exp = 0.0f64;
                for c in 0..num_classes {
                    let e = exp_f64(beta * row[c] - max_val);
                    probs[c] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let mut mean_z = 0.0f64;
                for c in 0..num_classes {
                    let pc = probs[c] * inv_sum;
                    probs[c] = pc;
                    mean_z += pc * row[c];
                }
                grad += mean_z - row[target];
                let mut var_z = 0.0f64;
                for c in 0..num_classes {
                    let diff = row[c] - mean_z;
                    var_z += probs[c] * diff * diff;
                }
                hess += var_z;
            }
            (nll * inv_n, grad * inv_n, hess * inv_n)
        })?;
        Self::new(1.0 / beta)
    }

    /// Fit temperature scaling on multiclass row-major `f32` logits (`n * num_classes`)
    /// and class indices in `0..num_classes`.
    pub fn fit_multiclass_f32(
        logits: &[f32],
        num_classes: usize,
        labels: &[usize],
        config: &TemperatureConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::fit_multiclass_f32";
        config.validate()?;
        validate_multiclass_shape(OP, logits.len(), num_classes, labels)?;
        let wide = widen_f32_to_scratch(OP, logits, budget)?;
        Self::fit_multiclass(wide.as_slice(), num_classes, labels, config, budget)
    }

    /// Calibrate a single binary logit into a probability in `[0.0, 1.0]`.
    pub fn calibrate_binary_logit(&self, logit: f64) -> Result<f64, OjasError> {
        const OP: &str = "TemperatureScaler::calibrate_binary_logit";
        require_finite_f64(OP, logit)?;
        Ok(sigmoid_exact(logit / self.temperature))
    }

    /// Calibrate a slice of binary `f64` logits into probabilities in `[0.0, 1.0]`.
    pub fn calibrate_binary(&self, logits: &[f64], budget: &Budget) -> Result<Vec<f64>, OjasError> {
        const OP: &str = "TemperatureScaler::calibrate_binary";
        validate_finite_f64_slice(OP, logits)?;
        let inv_t = 1.0 / self.temperature;
        build_f64_output(logits.len(), budget, |dst| {
            for &z in logits {
                dst.push(sigmoid_exact(z * inv_t));
            }
        })
    }

    /// Calibrate a slice of binary `f32` logits into `f32` probabilities in `[0.0, 1.0]`.
    pub fn calibrate_binary_f32(
        &self,
        logits: &[f32],
        budget: &Budget,
    ) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "TemperatureScaler::calibrate_binary_f32";
        for &z in logits {
            if !z.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
        }
        let inv_t = 1.0 / self.temperature;
        build_f32_output(logits.len(), budget, |dst| {
            for &z in logits {
                dst.push(sigmoid_exact(f64::from(z) * inv_t) as f32);
            }
        })
    }

    /// Calibrate row-major multiclass `f64` logits (`n * num_classes`) into
    /// row-major calibrated probabilities.
    pub fn calibrate_multiclass(
        &self,
        logits: &[f64],
        num_classes: usize,
        budget: &Budget,
    ) -> Result<Vec<f64>, OjasError> {
        const OP: &str = "TemperatureScaler::calibrate_multiclass";
        if num_classes < 2 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("num_classes must be >= 2, got {num_classes}"),
            });
        }
        if !logits.len().is_multiple_of(num_classes) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "logits length ({}) is not a multiple of num_classes ({num_classes})",
                    logits.len()
                ),
            });
        }
        validate_finite_f64_slice(OP, logits)?;
        let inv_t = 1.0 / self.temperature;
        let rows = logits.len() / num_classes;
        build_f64_output(logits.len(), budget, |dst| {
            for i in 0..rows {
                let row = &logits[i * num_classes..(i + 1) * num_classes];
                let (max_val, _) = scaled_log_sum_exp(row, inv_t);
                let start = dst.len();
                let mut sum = 0.0f64;
                for &z in row {
                    let e = exp_f64(z * inv_t - max_val);
                    dst.push(e);
                    sum += e;
                }
                let inv_sum = 1.0 / sum;
                for p in &mut dst[start..] {
                    *p *= inv_sum;
                }
            }
        })
    }

    /// Calibrate row-major multiclass `f32` logits (`n * num_classes`) into
    /// row-major `f32` calibrated probabilities.
    pub fn calibrate_multiclass_f32(
        &self,
        logits: &[f32],
        num_classes: usize,
        budget: &Budget,
    ) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "TemperatureScaler::calibrate_multiclass_f32";
        if num_classes < 2 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("num_classes must be >= 2, got {num_classes}"),
            });
        }
        if !logits.len().is_multiple_of(num_classes) {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "logits length ({}) is not a multiple of num_classes ({num_classes})",
                    logits.len()
                ),
            });
        }
        let wide = widen_f32_to_scratch(OP, logits, budget)?;
        let inv_t = 1.0 / self.temperature;
        let rows = logits.len() / num_classes;
        let mut row_probs = Scratch::<f64>::try_alloc(num_classes, budget)?;
        build_f32_output(logits.len(), budget, |dst| {
            let wide_slice = wide.as_slice();
            let probs = row_probs.as_mut_slice();
            for i in 0..rows {
                let row = &wide_slice[i * num_classes..(i + 1) * num_classes];
                let (max_val, _) = scaled_log_sum_exp(row, inv_t);
                let mut sum = 0.0f64;
                for c in 0..num_classes {
                    let e = exp_f64(row[c] * inv_t - max_val);
                    probs[c] = e;
                    sum += e;
                }
                let inv_sum = 1.0 / sum;
                for &e in probs.iter() {
                    dst.push((e * inv_sum) as f32);
                }
            }
        })
    }
}

/// Damped 1D Newton solver on convex NLL over `beta = 1 / T` in
/// `[1 / max_temperature, 1 / min_temperature]`.
fn optimize_beta_1d(
    config: &TemperatureConfig,
    mut eval: impl FnMut(f64) -> (f64, f64, f64),
) -> Result<f64, OjasError> {
    const OP: &str = "TemperatureScaler::optimize";
    const MAX_BACKTRACK: usize = 32;
    const ARMIJO_C: f64 = 1e-4;

    let beta_min = 1.0 / config.max_temperature;
    let beta_max = 1.0 / config.min_temperature;
    let mut beta = 1.0f64.clamp(beta_min, beta_max);
    let (mut loss, mut grad, mut hess) = eval(beta);
    if !loss.is_finite() || !grad.is_finite() || !hess.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }

    for _ in 0..config.max_iters {
        // Check projected gradient optimality at box constraints.
        if grad.abs() <= config.tol
            || (beta <= beta_min && grad >= 0.0)
            || (beta >= beta_max && grad <= 0.0)
        {
            break;
        }
        let denom = hess + config.damping;
        if denom <= 0.0 || !denom.is_finite() {
            break;
        }
        let raw_step = -grad / denom;
        if !raw_step.is_finite() || raw_step == 0.0 {
            break;
        }

        let mut alpha = 1.0f64;
        let mut accepted = false;
        for _ in 0..MAX_BACKTRACK {
            let cand = (beta + alpha * raw_step).clamp(beta_min, beta_max);
            let actual_step = cand - beta;
            if actual_step == 0.0 {
                break;
            }
            let (cand_loss, cand_grad, cand_hess) = eval(cand);
            if cand_loss.is_finite()
                && cand_grad.is_finite()
                && cand_hess.is_finite()
                && cand_loss <= loss + ARMIJO_C * grad * actual_step
            {
                beta = cand;
                loss = cand_loss;
                grad = cand_grad;
                hess = cand_hess;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    if !beta.is_finite() || beta <= 0.0 {
        return Err(OjasError::NonFinite { op: OP });
    }
    Ok(beta)
}
