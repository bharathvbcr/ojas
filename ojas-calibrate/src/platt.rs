//! Deterministic Platt logistic scaling for binary logits.
//!
//! Fits `p(z) = sigmoid(slope * z + intercept)` by minimizing L2-regularized
//! binary negative log-likelihood via damped 2D Newton optimization with Armijo
//! backtracking line search. Optional Platt target smoothing and L2
//! regularization act as guardrails against divergence on linearly separable
//! validation splits.

use crate::math::{
    binary_logit_nll, build_f32_output, build_f64_output, require_finite_f64, sigmoid_exact,
    validate_finite_f64_slice, widen_f32_to_scratch,
};
use ojas_core::{Budget, OjasError, Scratch};

/// Configuration for [`PlattScaler`] fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlattConfig {
    /// Maximum number of damped 2D Newton iterations.
    pub max_iters: usize,
    /// Gradient infinity-norm convergence tolerance.
    pub tol: f64,
    /// Non-negative L2 regularization weight `lambda` on `(slope, intercept)`.
    ///
    /// A small positive value (default `1e-6`) ensures strict convexity and
    /// finite parameters even on linearly separable or single-class splits.
    pub l2_reg: f64,
    /// Whether to apply Platt's Bayesian target smoothing:
    /// `t_+ = (N_+ + 1) / (N_+ + 2)` and `t_- = 1 / (N_- + 2)`.
    pub use_target_smoothing: bool,
    /// Base Levenberg-Marquardt diagonal damping added to the 2x2 Hessian.
    pub damping: f64,
}

impl Default for PlattConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            tol: 1e-12,
            l2_reg: 1e-6,
            use_target_smoothing: true,
            damping: 1e-8,
        }
    }
}

impl PlattConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "PlattConfig::validate";
        if self.max_iters == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "max_iters must be >= 1".to_string(),
            });
        }
        require_finite_f64(OP, self.tol)?;
        require_finite_f64(OP, self.l2_reg)?;
        require_finite_f64(OP, self.damping)?;
        if self.tol < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("tol must be >= 0.0, got {}", self.tol),
            });
        }
        if self.l2_reg < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("l2_reg must be >= 0.0, got {}", self.l2_reg),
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

/// Post-hoc Platt logistic calibrator (`sigmoid(slope * logit + intercept)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlattScaler {
    slope: f64,
    intercept: f64,
}

impl PlattScaler {
    /// Construct a Platt scaler from explicit finite `slope` and `intercept`.
    pub fn new(slope: f64, intercept: f64) -> Result<Self, OjasError> {
        const OP: &str = "PlattScaler::new";
        require_finite_f64(OP, slope)?;
        require_finite_f64(OP, intercept)?;
        Ok(Self { slope, intercept })
    }

    /// Return the fitted slope `a` in `sigmoid(a * z + b)`.
    #[inline]
    pub fn slope(&self) -> f64 {
        self.slope
    }

    /// Return the fitted intercept `b` in `sigmoid(a * z + b)`.
    #[inline]
    pub fn intercept(&self) -> f64 {
        self.intercept
    }

    /// Fit Platt logistic scaling on binary `f64` logits and boolean labels.
    pub fn fit(
        logits: &[f64],
        labels: &[bool],
        config: &PlattConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "PlattScaler::fit";
        const MAX_BACKTRACK: usize = 32;
        const ARMIJO_C: f64 = 1e-4;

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

        let work = Scratch::<f64>::try_from_slice(logits, budget)?;
        let z = work.as_slice();
        let n = z.len();
        let inv_n = 1.0 / (n as f64);

        let mut n_pos = 0usize;
        for &y in labels {
            if y {
                n_pos += 1;
            }
        }
        let n_neg = n - n_pos;

        let (t_pos, t_neg) = if config.use_target_smoothing {
            (
                (n_pos as f64 + 1.0) / (n_pos as f64 + 2.0),
                1.0 / (n_neg as f64 + 2.0),
            )
        } else {
            (1.0, 0.0)
        };

        let targets = Scratch::<f64>::try_extend(n, budget, |dst| {
            for &y in labels {
                dst.push(if y { t_pos } else { t_neg });
            }
        })?;
        let t = targets.as_slice();

        let eval = |a: f64, b: f64| -> (f64, f64, f64, f64, f64, f64) {
            let mut nll = 0.0f64;
            let mut ga = 0.0f64;
            let mut gb = 0.0f64;
            let mut haa = 0.0f64;
            let mut hab = 0.0f64;
            let mut hbb = 0.0f64;
            for i in 0..n {
                let zi = z[i];
                let ti = t[i];
                let u = a * zi + b;
                let p = sigmoid_exact(u);
                let diff = p - ti;
                let w = p * (1.0 - p);
                nll += binary_logit_nll(u, ti);
                ga += diff * zi;
                gb += diff;
                haa += w * zi * zi;
                hab += w * zi;
                hbb += w;
            }
            let reg = config.l2_reg;
            let loss = nll * inv_n + 0.5 * reg * (a * a + b * b);
            let grad_a = ga * inv_n + reg * a;
            let grad_b = gb * inv_n + reg * b;
            let h_aa = haa * inv_n + reg;
            let h_ab = hab * inv_n;
            let h_bb = hbb * inv_n + reg;
            (loss, grad_a, grad_b, h_aa, h_ab, h_bb)
        };

        let mut a = 1.0f64;
        let mut b = 0.0f64;
        let (mut loss, mut ga, mut gb, mut haa, mut hab, mut hbb) = eval(a, b);
        if !loss.is_finite() || !ga.is_finite() || !gb.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }

        for _ in 0..config.max_iters {
            if ga.abs().max(gb.abs()) <= config.tol {
                break;
            }

            // Solve (H + damp * I) * delta = -g, increasing damping if nearly singular.
            let mut damp = config.damping;
            let mut step = None;
            for _ in 0..16 {
                let d_aa = haa + damp;
                let d_bb = hbb + damp;
                let det = d_aa * d_bb - hab * hab;
                if det > 1e-18 && det.is_finite() {
                    let da = -(d_bb * ga - hab * gb) / det;
                    let db = -(-hab * ga + d_aa * gb) / det;
                    if da.is_finite() && db.is_finite() {
                        step = Some((da, db));
                        break;
                    }
                }
                damp = if damp == 0.0 { 1e-8 } else { damp * 10.0 };
            }
            let Some((da, db)) = step else {
                break;
            };
            let dir_deriv = ga * da + gb * db;
            if dir_deriv >= 0.0 {
                break;
            }

            let mut alpha = 1.0f64;
            let mut accepted = false;
            for _ in 0..MAX_BACKTRACK {
                let ca = a + alpha * da;
                let cb = b + alpha * db;
                let (closs, cga, cgb, chaa, chab, chbb) = eval(ca, cb);
                if closs.is_finite()
                    && cga.is_finite()
                    && cgb.is_finite()
                    && closs <= loss + ARMIJO_C * alpha * dir_deriv
                {
                    a = ca;
                    b = cb;
                    loss = closs;
                    ga = cga;
                    gb = cgb;
                    haa = chaa;
                    hab = chab;
                    hbb = chbb;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        Self::new(a, b)
    }

    /// Fit Platt logistic scaling on binary `f32` logits and boolean labels.
    pub fn fit_f32(
        logits: &[f32],
        labels: &[bool],
        config: &PlattConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "PlattScaler::fit_f32";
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
        Self::fit(wide.as_slice(), labels, config, budget)
    }

    /// Calibrate a single binary logit into a probability in `[0.0, 1.0]`.
    pub fn calibrate_logit(&self, logit: f64) -> Result<f64, OjasError> {
        const OP: &str = "PlattScaler::calibrate_logit";
        require_finite_f64(OP, logit)?;
        Ok(sigmoid_exact(self.slope * logit + self.intercept))
    }

    /// Calibrate a slice of binary `f64` logits into probabilities in `[0.0, 1.0]`.
    pub fn calibrate(&self, logits: &[f64], budget: &Budget) -> Result<Vec<f64>, OjasError> {
        const OP: &str = "PlattScaler::calibrate";
        validate_finite_f64_slice(OP, logits)?;
        let a = self.slope;
        let b = self.intercept;
        build_f64_output(logits.len(), budget, |dst| {
            for &z in logits {
                dst.push(sigmoid_exact(a * z + b));
            }
        })
    }

    /// Calibrate a slice of binary `f32` logits into `f32` probabilities in `[0.0, 1.0]`.
    pub fn calibrate_f32(&self, logits: &[f32], budget: &Budget) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "PlattScaler::calibrate_f32";
        for &z in logits {
            if !z.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
        }
        let a = self.slope;
        let b = self.intercept;
        build_f32_output(logits.len(), budget, |dst| {
            for &z in logits {
                dst.push(sigmoid_exact(a * f64::from(z) + b) as f32);
            }
        })
    }
}
