//! Reusable binary decision readout head and composable binary classification
//! loss builders over [`Executor`].
//!
//! All components in this module are domain-generic and compose solely over
//! existing [`Executor`] operations, executing identically on both
//! [`ojas_autograd::Tape`] (training) and [`crate::Eval`] (inference) without
//! adding new `Backend` methods.

use ojas_core::{stream_key, BackendCore, Budget, OjasError, Tensor};

use crate::exec::Executor;
use crate::layers::{Dropout, Linear};
use crate::module::Module;
use crate::param::ParamStore;

/// Probability clamp epsilon used by [`binary_focal_loss_with_logits`] to keep
/// `log(p_t)` and `(1 - p_t)^gamma` finite and smoothly differentiable.
const FOCAL_PROB_EPS: f32 = 1e-7;

/// Reusable binary classification readout head (`[..., in_features] -> [..., 1]`).
///
/// Applies optional pre-projection [`Dropout`] during training followed by a
/// single-output [`Linear`] projection producing binary logits. All parameter
/// buffers are registered in [`ParamStore`] and charged to the caller's
/// [`Budget`].
///
/// # Example
///
/// ```
/// use ojas_autograd::Tape;
/// use ojas_core::{Budget, Tensor};
/// use ojas_cpu::CpuBackend;
/// use ojas_nn::{BinaryDecisionHead, Eval, Module, ParamStore};
///
/// let budget = Budget::new(4 * 1024 * 1024);
/// let backend = CpuBackend::new(budget.clone());
/// let mut store = ParamStore::new();
/// let head = BinaryDecisionHead::new("decision", 8, true, None, 42, &budget, &mut store)?;
///
/// let x = Tensor::randn_seeded(&[3, 8], 7, 0, &budget)?;
/// let mut eval = Eval::new(backend.clone());
/// let eval_logits = head.forward(&mut eval, x.clone())?;
///
/// let mut tape = Tape::new(backend);
/// let x_var = tape.frozen_leaf(x)?;
/// let tape_var = head.forward(&mut tape, x_var)?;
/// assert_eq!(eval_logits.shape(), &[3, 1]);
/// assert_eq!(
///     eval_logits.to_f32_vec()?,
///     tape.value(tape_var)?.to_f32_vec()?
/// );
/// # Ok::<(), ojas_core::OjasError>(())
/// ```
#[derive(Debug)]
pub struct BinaryDecisionHead {
    /// Optional pre-projection dropout applied in training mode.
    pub dropout: Option<Dropout>,
    /// Linear projection `[1, in_features]` producing scalar binary logits `[..., 1]`.
    pub projection: Linear,
}

impl BinaryDecisionHead {
    /// Construct a `BinaryDecisionHead(in_features -> 1)` registered in `store`
    /// under `prefix`, charging all parameter allocations to `budget`.
    ///
    /// - `use_bias`: whether to allocate a trainable `[1]` bias vector.
    /// - `dropout_p`: optional dropout probability in `[0.0, 1.0)`.
    /// - `seed`: explicit deterministic PRNG seed for weight initialization and
    ///   optional dropout.
    pub fn new(
        prefix: &str,
        in_features: usize,
        use_bias: bool,
        dropout_p: Option<f32>,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        if in_features == 0 {
            return Err(OjasError::Shape {
                op: "BinaryDecisionHead::new",
                detail: "in_features must be > 0".to_string(),
            });
        }
        let dropout = match dropout_p {
            Some(p) => {
                let drop_stream = stream_key(&format!("{prefix}.dropout"));
                Some(Dropout::new(p, seed, drop_stream)?)
            }
            None => None,
        };
        let projection = Linear::new(prefix, in_features, 1, use_bias, seed, budget, store)?;
        Ok(Self {
            dropout,
            projection,
        })
    }

    /// Input feature dimension expected on the last axis of the input tensor.
    pub fn in_features(&self) -> usize {
        self.projection.weight.shape()[1]
    }

    /// Whether this head's optional dropout layer is in training mode.
    /// Returns `true` when dropout is absent or enabled for training.
    pub fn is_training(&self) -> bool {
        self.dropout.as_ref().is_none_or(Dropout::is_training)
    }
}

impl Module for BinaryDecisionHead {
    fn set_training(&self, training: bool) {
        if let Some(ref drop) = self.dropout {
            drop.set_training(training);
        }
    }

    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let h = if let Some(ref drop) = self.dropout {
            drop.forward(exec, input)?
        } else {
            input
        };
        self.projection.forward(exec, h)
    }
}

/// Configuration for [`binary_focal_loss_with_logits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocalLossConfig {
    /// Optional positive-class balancing factor `alpha` in `[0.0, 1.0]`.
    /// When `Some(a)`, positive targets are weighted by `a` and negative
    /// targets by `1.0 - a`. When `None`, no class-balance factor is applied.
    pub alpha: Option<f32>,
    /// Focusing parameter `gamma >= 0.0`. `gamma == 0.0` recovers (optionally
    /// alpha-weighted) binary cross-entropy.
    pub gamma: f32,
}

impl FocalLossConfig {
    /// Construct and validate a [`FocalLossConfig`].
    ///
    /// Rejects non-finite values, negative `gamma`, and `alpha` outside `[0.0, 1.0]`.
    pub fn new(alpha: Option<f32>, gamma: f32) -> Result<Self, OjasError> {
        let cfg = Self { alpha, gamma };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate `alpha` and `gamma` hyperparameters.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "binary_focal_loss_with_logits";
        if !self.gamma.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        if self.gamma < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("focal gamma ({}) must be >= 0.0", self.gamma),
            });
        }
        if let Some(alpha) = self.alpha {
            if !alpha.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            if !(0.0..=1.0).contains(&alpha) {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("focal alpha ({alpha}) must be in [0.0, 1.0]"),
                });
            }
        }
        Ok(())
    }
}

impl Default for FocalLossConfig {
    fn default() -> Self {
        Self {
            alpha: Some(0.25),
            gamma: 2.0,
        }
    }
}

/// Configuration for [`binary_margin_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarginLossConfig {
    /// Positive decision margin `m > 0.0`.
    pub margin: f32,
    /// When `false`, computes linear hinge loss `max(0, m - t * z)`.
    /// When `true`, computes squared hinge loss `max(0, m - t * z)^2`.
    pub squared: bool,
}

impl MarginLossConfig {
    /// Construct and validate a [`MarginLossConfig`].
    ///
    /// Rejects non-finite or non-positive (`<= 0.0`) margin values.
    pub fn new(margin: f32, squared: bool) -> Result<Self, OjasError> {
        let cfg = Self { margin, squared };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate `margin` hyperparameter.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "binary_margin_loss";
        if !self.margin.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        if self.margin <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("margin ({}) must be > 0.0", self.margin),
            });
        }
        Ok(())
    }
}

impl Default for MarginLossConfig {
    fn default() -> Self {
        Self {
            margin: 1.0,
            squared: false,
        }
    }
}

/// Validate that `logits` and `targets` share an identical, non-empty shape and
/// return the total element count.
fn validate_binary_loss_shapes<E: Executor>(
    op: &'static str,
    exec: &E,
    logits: &E::Value,
    targets: &E::Value,
) -> Result<usize, OjasError> {
    let logits_shape = exec.shape_of(logits)?;
    let targets_shape = exec.shape_of(targets)?;
    if logits_shape != targets_shape {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "logits shape {logits_shape:?} does not match targets shape {targets_shape:?}"
            ),
        });
    }
    if logits_shape.is_empty() || logits_shape.contains(&0) {
        return Err(OjasError::Shape {
            op,
            detail: format!("logits and targets must be non-empty, got shape {logits_shape:?}"),
        });
    }
    logits_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "element count overflows usize".to_string(),
        })
}

/// Compute mean binary focal loss from raw `logits` and binary `targets`
/// (`0.0` or `1.0`) over any [`Executor`] (`Tape` or `Eval`), returning a
/// scalar `[1]` tensor.
///
/// For each element with probability `p = sigmoid(logit)` and
/// `p_t = y * p + (1 - y) * (1 - p)` (clamped to `[1e-7, 1 - 1e-7]` for
/// numerical stability):
///
/// `loss_i = alpha_t * (1 - p_t)^gamma * (-ln(p_t))`
///
/// When `gamma == 0.0` and `alpha.is_none()`, this delegates directly to
/// [`Executor::bce_with_logits`].
pub fn binary_focal_loss_with_logits<E: Executor>(
    exec: &mut E,
    logits: &E::Value,
    targets: &E::Value,
    config: FocalLossConfig,
) -> Result<E::Value, OjasError> {
    const OP: &str = "binary_focal_loss_with_logits";
    config.validate()?;
    let numel = validate_binary_loss_shapes(OP, exec, logits, targets)?;

    if config.gamma == 0.0 && config.alpha.is_none() {
        return exec.bce_with_logits(logits, targets);
    }

    let budget = exec.backend().budget().clone();
    let one = exec.constant(Tensor::from_f32(&[1.0], &[1], &budget)?)?;

    let p = exec.sigmoid(logits)?;
    let one_minus_y = exec.broadcast_sub(&one, targets)?;
    let one_minus_p = exec.broadcast_sub(&one, &p)?;

    let pos_prob = exec.mul(targets, &p)?;
    let neg_prob = exec.mul(&one_minus_y, &one_minus_p)?;
    let pt_raw = exec.add(&pos_prob, &neg_prob)?;
    let pt = exec.clamp(&pt_raw, FOCAL_PROB_EPS, 1.0 - FOCAL_PROB_EPS)?;

    let log_pt = exec.log(&pt)?;
    let bce = exec.neg(&log_pt)?;

    let mut per_elem = if config.gamma > 0.0 {
        let one_minus_pt = exec.broadcast_sub(&one, &pt)?;
        let modulating = exec.pow(&one_minus_pt, config.gamma)?;
        exec.mul(&modulating, &bce)?
    } else {
        bce
    };

    if let Some(alpha) = config.alpha {
        let alpha_pos = exec.scale(targets, alpha)?;
        let alpha_neg = exec.scale(&one_minus_y, 1.0 - alpha)?;
        let alpha_t = exec.add(&alpha_pos, &alpha_neg)?;
        per_elem = exec.mul(&alpha_t, &per_elem)?;
    }

    let flat = exec.reshape(&per_elem, &[numel])?;
    let mean = exec.reduce_mean(&flat, 0)?;
    exec.reshape(&mean, &[1])
}

/// Compute mean binary hinge (or squared-hinge) margin loss from raw `logits`
/// and binary `targets` (`0.0` or `1.0`) over any [`Executor`] (`Tape` or
/// `Eval`), returning a scalar `[1]` tensor.
///
/// Targets `y` in `{0, 1}` are mapped to signed targets `t = 2 * y - 1` in
/// `{-1, +1}`, and each element contributes:
///
/// - Linear (`squared == false`): `max(0, margin - t * logit)`
/// - Squared (`squared == true`): `max(0, margin - t * logit)^2`
pub fn binary_margin_loss<E: Executor>(
    exec: &mut E,
    logits: &E::Value,
    targets: &E::Value,
    config: MarginLossConfig,
) -> Result<E::Value, OjasError> {
    const OP: &str = "binary_margin_loss";
    config.validate()?;
    let numel = validate_binary_loss_shapes(OP, exec, logits, targets)?;

    let budget = exec.backend().budget().clone();
    let one = exec.constant(Tensor::from_f32(&[1.0], &[1], &budget)?)?;
    let margin = exec.constant(Tensor::from_f32(&[config.margin], &[1], &budget)?)?;

    let two_y = exec.scale(targets, 2.0)?;
    let signed_y = exec.broadcast_sub(&two_y, &one)?;
    let signed_margin = exec.mul(&signed_y, logits)?;
    let violation = exec.broadcast_sub(&margin, &signed_margin)?;
    let hinge = exec.relu(&violation)?;

    let per_elem = if config.squared {
        exec.mul(&hinge, &hinge)?
    } else {
        hinge
    };

    let flat = exec.reshape(&per_elem, &[numel])?;
    let mean = exec.reduce_mean(&flat, 0)?;
    exec.reshape(&mean, &[1])
}
