//! Binary decision training, logit scoring, post-hoc calibration, and
//! dual-threshold solving over the Gusset TLV boundary.
//!
//! Separated from `crate::train` (which targets nanolab GPT `TrainConfig::nanolab`
//! and `TokenBin`), this module manages MLP/linear binary decision sessions on
//! any `Gated<B>` backend (`Cpu`, `Metal`, `Wgpu`, or `External`/CUDA), enforces
//! CPU-only `Numerics::Exact` via `crate::load::placement`, protects optimizer
//! and calibrator commits from mid-commit cancellation, and persists decision
//! checkpoints under the configured model root.

use std::path::Path;
use std::sync::Arc;

use ojas_core::{
    AdamConfig, AdamWConfig, Backend, BackendCore, Budget, DType, OjasError, SgdConfig, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_infer::SplitMix64;
use ojas_io::{
    encode_safetensors, open_nofollow, replace_dir_with_if, IoError, SafeTensors, StDtype,
    TensorOut,
};

use crate::gate::{CancelSlot, Check, Gated};
use crate::load::{self, confirm_open_identity, PLACEMENT_FIELDS};
use crate::model::{self, Opened, Placement};
use crate::session::{self, Lease};
use crate::wire::{field, required, tag, Fields, Kind, Reader};

/// Activation code: ReLU.
pub const ACTIVATION_RELU: u32 = 0;
/// Activation code: exact erf GELU.
pub const ACTIVATION_GELU: u32 = 1;
/// Activation code: hyperbolic tangent.
pub const ACTIVATION_TANH: u32 = 2;

/// Optimizer code: decoupled AdamW.
pub const OPTIMIZER_ADAMW: u32 = 0;
/// Optimizer code: coupled Adam.
pub const OPTIMIZER_ADAM: u32 = 1;
/// Optimizer code: SGD (with optional momentum).
pub const OPTIMIZER_SGD: u32 = 2;

/// Calibration method code: single-parameter temperature scaling.
pub const CAL_TEMPERATURE: u32 = 0;
/// Calibration method code: affine Platt scaling (`sigmoid(a * z + b)`).
pub const CAL_PLATT: u32 = 1;
/// Calibration method code: monotone isotonic regression (PAVA).
pub const CAL_ISOTONIC: u32 = 2;

/// Bytes of a `DECISION_TRAIN_STEP` reply (`loss: f32, grad_norm: f32, lr: f64, step: u64, samples: u64`).
pub const DECISION_STEP_RESULT_BYTES: usize = 32;

/// Bytes of a `THRESHOLD_SOLVE` reply (8 `f32` + 5 `u64`).
pub const DUAL_THRESHOLD_RESULT_BYTES: usize = 72;

const DECISION_CKPT_FILE: &str = "decision.safetensors";
const DECISION_META_KEY: &str = "ojas.decision";
const MAX_INPUT_DIM: usize = 65_536;
const MAX_HIDDEN_LAYERS: usize = 16;
const MAX_HIDDEN_DIM: usize = 65_536;

/// Hidden-layer activation for a binary decision model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionActivation {
    /// Rectified linear unit.
    Relu,
    /// Error-function GELU.
    Gelu,
    /// Hyperbolic tangent.
    Tanh,
}

impl DecisionActivation {
    fn from_code(code: u32) -> Result<Self, String> {
        match code {
            ACTIVATION_RELU => Ok(Self::Relu),
            ACTIVATION_GELU => Ok(Self::Gelu),
            ACTIVATION_TANH => Ok(Self::Tanh),
            other => Err(format!("decision: unknown activation {other}")),
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Relu => ACTIVATION_RELU,
            Self::Gelu => ACTIVATION_GELU,
            Self::Tanh => ACTIVATION_TANH,
        }
    }
}

/// Optimizer kind for binary decision training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionOptimizer {
    /// Decoupled AdamW (`BackendModule::adamw_step`).
    AdamW,
    /// Coupled Adam (`BackendModule::adam_step`).
    Adam,
    /// SGD (`BackendModule::sgd_step`).
    Sgd,
}

impl DecisionOptimizer {
    fn from_code(code: u32) -> Result<Self, String> {
        match code {
            OPTIMIZER_ADAMW => Ok(Self::AdamW),
            OPTIMIZER_ADAM => Ok(Self::Adam),
            OPTIMIZER_SGD => Ok(Self::Sgd),
            other => Err(format!("decision: unknown optimizer {other}")),
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::AdamW => OPTIMIZER_ADAMW,
            Self::Adam => OPTIMIZER_ADAM,
            Self::Sgd => OPTIMIZER_SGD,
        }
    }
}

/// Architecture specification for a binary decision MLP / linear model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionSpec {
    /// Number of input features per sample.
    pub input_dim: usize,
    /// Hidden layer widths (empty = linear logistic model `[input_dim -> 1]`).
    pub hidden_dims: Vec<usize>,
    /// Activation applied after each hidden layer.
    pub activation: DecisionActivation,
    /// Whether to apply LayerNorm before activation on each hidden layer.
    pub use_layer_norm: bool,
}

impl DecisionSpec {
    fn validate(&self) -> Result<(), String> {
        if self.input_dim == 0 || self.input_dim > MAX_INPUT_DIM {
            return Err(format!(
                "decision: input_dim {} must be in 1..={MAX_INPUT_DIM}",
                self.input_dim
            ));
        }
        if self.hidden_dims.len() > MAX_HIDDEN_LAYERS {
            return Err(format!(
                "decision: hidden layer count {} exceeds {MAX_HIDDEN_LAYERS}",
                self.hidden_dims.len()
            ));
        }
        for (idx, &h) in self.hidden_dims.iter().enumerate() {
            if h == 0 || h > MAX_HIDDEN_DIM {
                return Err(format!(
                    "decision: hidden_dims[{idx}] = {h} must be in 1..={MAX_HIDDEN_DIM}"
                ));
            }
        }
        let _ = self.param_bytes()?;
        Ok(())
    }

    fn layer_shapes(&self) -> Vec<(usize, usize, bool)> {
        let mut shapes = Vec::with_capacity(self.hidden_dims.len() + 1);
        let mut prev = self.input_dim;
        for &h in &self.hidden_dims {
            shapes.push((prev, h, true));
            prev = h;
        }
        shapes.push((prev, 1, false));
        shapes
    }

    fn tensor_count(&self) -> Result<u32, String> {
        let mut count = 0usize;
        for (_, _, is_hidden) in self.layer_shapes() {
            count += 2; // weight + bias
            if is_hidden && self.use_layer_norm {
                count += 2; // ln_weight + ln_bias
            }
        }
        u32::try_from(count).map_err(|_| "decision: parameter tensor count overflows u32".into())
    }

    fn param_bytes(&self) -> Result<u64, String> {
        let mut elems = 0u64;
        for (in_d, out_d, is_hidden) in self.layer_shapes() {
            let w = (out_d as u64)
                .checked_mul(in_d as u64)
                .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            elems = elems
                .checked_add(w)
                .and_then(|e| e.checked_add(out_d as u64))
                .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            if is_hidden && self.use_layer_norm {
                elems = elems
                    .checked_add(2u64.saturating_mul(out_d as u64))
                    .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            }
        }
        elems
            .checked_mul(4)
            .ok_or_else(|| "decision: parameter byte count overflows".to_string())
    }
}

/// Binary training hyperparameters for a decision session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionTrainConfig {
    /// Optimizer algorithm.
    pub optimizer: DecisionOptimizer,
    /// Learning rate.
    pub lr: f64,
    /// Weight decay coefficient.
    pub weight_decay: f64,
    /// First moment decay (Adam / AdamW).
    pub beta1: f64,
    /// Second moment decay (Adam / AdamW).
    pub beta2: f64,
    /// Numerical epsilon (Adam / AdamW).
    pub eps: f64,
    /// Momentum factor (SGD).
    pub momentum: f64,
    /// Global gradient norm clipping threshold (> 0).
    pub grad_clip: f32,
    /// Positive-class loss weight (> 0).
    pub pos_weight: f32,
    /// Non-finite policy (`0` = Abort, `1` = SkipBatch).
    pub on_nonfinite: u32,
}

impl DecisionTrainConfig {
    fn validate(&self) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err("decision train: lr must be finite and >= 0".into());
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err("decision train: weight_decay must be finite and >= 0".into());
        }
        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err("decision train: beta1 must be in [0, 1)".into());
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err("decision train: beta2 must be in [0, 1)".into());
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err("decision train: eps must be finite and > 0".into());
        }
        if !self.momentum.is_finite() || !(0.0..1.0).contains(&self.momentum) {
            return Err("decision train: momentum must be in [0, 1)".into());
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err("decision train: grad_clip must be finite and > 0".into());
        }
        if !self.pos_weight.is_finite() || self.pos_weight <= 0.0 {
            return Err("decision train: pos_weight must be finite and > 0".into());
        }
        if self.on_nonfinite > 1 {
            return Err(format!(
                "decision train: unknown on_nonfinite {}",
                self.on_nonfinite
            ));
        }
        Ok(())
    }
}

/// Fitted post-hoc probability calibrator.
#[derive(Clone, Debug, PartialEq)]
pub enum Calibrator {
    /// Temperature scaling: `sigmoid(logit / temperature)`.
    Temperature {
        /// Positive temperature scalar.
        temperature: f32,
    },
    /// Platt scaling: `sigmoid(scale * logit + bias)`.
    Platt {
        /// Slope parameter.
        scale: f32,
        /// Intercept parameter.
        bias: f32,
    },
    /// Monotone isotonic regression with piecewise-linear interpolation.
    Isotonic {
        /// Monotone non-decreasing x (logit) knot coordinates.
        x_knots: Vec<f32>,
        /// Monotone non-decreasing y (probability in `[0, 1]`) knot values.
        y_knots: Vec<f32>,
    },
}

impl Calibrator {
    fn method_code(&self) -> u32 {
        match self {
            Self::Temperature { .. } => CAL_TEMPERATURE,
            Self::Platt { .. } => CAL_PLATT,
            Self::Isotonic { .. } => CAL_ISOTONIC,
        }
    }

    fn to_params(&self) -> Vec<f32> {
        match self {
            Self::Temperature { temperature } => vec![*temperature],
            Self::Platt { scale, bias } => vec![*scale, *bias],
            Self::Isotonic { x_knots, y_knots } => {
                let mut out = Vec::with_capacity(x_knots.len() + y_knots.len());
                out.extend_from_slice(x_knots);
                out.extend_from_slice(y_knots);
                out
            }
        }
    }

    fn from_params(method: u32, params: &[f32]) -> Result<Self, String> {
        for &v in params {
            if !v.is_finite() {
                return Err(crate::kinded(
                    crate::ErrorKind::NonFinite,
                    "calibrate: non-finite calibrator parameter",
                ));
            }
        }
        match method {
            CAL_TEMPERATURE => {
                if params.len() != 1 || params[0] <= 0.0 {
                    return Err(
                        "calibrate: temperature calibrator requires 1 positive finite parameter"
                            .into(),
                    );
                }
                Ok(Self::Temperature {
                    temperature: params[0],
                })
            }
            CAL_PLATT => {
                if params.len() != 2 {
                    return Err(
                        "calibrate: platt calibrator requires 2 parameters [scale, bias]".into(),
                    );
                }
                Ok(Self::Platt {
                    scale: params[0],
                    bias: params[1],
                })
            }
            CAL_ISOTONIC => {
                if params.is_empty() || !params.len().is_multiple_of(2) {
                    return Err(
                        "calibrate: isotonic calibrator requires non-empty even [x_knots..., y_knots...]"
                            .into(),
                    );
                }
                let k = params.len() / 2;
                let x = &params[..k];
                let y = &params[k..];
                for i in 1..k {
                    if x[i] < x[i - 1] {
                        return Err("calibrate: isotonic x_knots must be non-decreasing".into());
                    }
                    if y[i] < y[i - 1] {
                        return Err("calibrate: isotonic y_knots must be non-decreasing".into());
                    }
                }
                for &yv in y {
                    if !(0.0..=1.0).contains(&yv) {
                        return Err("calibrate: isotonic y_knots must lie in [0, 1]".into());
                    }
                }
                Ok(Self::Isotonic {
                    x_knots: x.to_vec(),
                    y_knots: y.to_vec(),
                })
            }
            other => Err(format!("calibrate: unknown method {other}")),
        }
    }

    fn score_one(&self, logit: f32) -> f32 {
        match self {
            Self::Temperature { temperature } => {
                sigmoid_f64(f64::from(logit) / f64::from(*temperature)) as f32
            }
            Self::Platt { scale, bias } => {
                sigmoid_f64(f64::from(*scale) * f64::from(logit) + f64::from(*bias)) as f32
            }
            Self::Isotonic { x_knots, y_knots } => {
                let k = x_knots.len();
                if k == 0 {
                    return 0.5;
                }
                if logit <= x_knots[0] {
                    return y_knots[0];
                }
                if logit >= x_knots[k - 1] {
                    return y_knots[k - 1];
                }
                let idx = x_knots.partition_point(|&x| x < logit);
                if idx == 0 {
                    return y_knots[0];
                }
                let x0 = f64::from(x_knots[idx - 1]);
                let x1 = f64::from(x_knots[idx]);
                let y0 = f64::from(y_knots[idx - 1]);
                let y1 = f64::from(y_knots[idx]);
                if (x1 - x0).abs() <= f64::EPSILON {
                    return y1 as f32;
                }
                let t = (f64::from(logit) - x0) / (x1 - x0);
                (y0 + t * (y1 - y0)).clamp(0.0, 1.0) as f32
            }
        }
    }
}

struct DecisionLayer {
    weight: Tensor,
    bias: Tensor,
    ln_weight: Option<Tensor>,
    ln_bias: Option<Tensor>,
}

struct DecisionTrainerState {
    cfg: DecisionTrainConfig,
    step: u64,
    samples_seen: u64,
    poisoned: bool,
    moment1: Vec<Tensor>,
    moment2: Vec<Tensor>,
}

/// Device-resident binary decision model and optional trainer + calibrator.
pub struct DecisionModel<B: Backend> {
    backend: B,
    spec: DecisionSpec,
    layers: Vec<DecisionLayer>,
    trainer: Option<DecisionTrainerState>,
    calibrator: Option<Calibrator>,
}

/// Backend-erased decision engine held inside [`DecisionState`].
pub enum DecisionEngine {
    /// CPU backend session.
    Cpu(DecisionModel<Gated<CpuBackend>>),
    /// Apple Metal backend session (macOS only).
    #[cfg(target_os = "macos")]
    Metal(DecisionModel<Gated<ojas_metal::MetalBackend>>),
    /// Portable wgpu backend session.
    Wgpu(DecisionModel<Gated<Arc<ojas_wgpu::WgpuBackend>>>),
    /// External / CUDA backend session.
    External(DecisionModel<Gated<Arc<dyn Backend + Send + Sync>>>),
}

macro_rules! on_decision {
    ($engine:expr, $m:ident => $body:expr) => {
        match $engine {
            DecisionEngine::Cpu($m) => $body,
            #[cfg(target_os = "macos")]
            DecisionEngine::Metal($m) => $body,
            DecisionEngine::Wgpu($m) => $body,
            DecisionEngine::External($m) => $body,
        }
    };
}

/// Session state for a binary decision model.
pub struct DecisionState {
    /// Device-resident decision model.
    pub engine: DecisionEngine,
    /// Per-session cancel slot shared with the backend's [`Gated`] wrapper.
    pub slot: Arc<CancelSlot>,
    /// Declared last so it drops after `engine` releases its budget charges.
    pub lease: Lease,
}

/// Result of one binary decision training step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionStepOut {
    /// Batch BCE-with-logits loss.
    pub loss: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
    /// Learning rate applied for this step.
    pub lr: f64,
    /// Completed step count after this step.
    pub step: u64,
    /// Number of samples in this batch.
    pub samples: u64,
}

impl DecisionStepOut {
    /// Serialize to 32 little-endian bytes.
    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(DECISION_STEP_RESULT_BYTES);
        out.extend_from_slice(&self.loss.to_le_bytes());
        out.extend_from_slice(&self.grad_norm.to_le_bytes());
        out.extend_from_slice(&self.lr.to_le_bytes());
        out.extend_from_slice(&self.step.to_le_bytes());
        out.extend_from_slice(&self.samples.to_le_bytes());
        out
    }
}

/// Result of fitting a post-hoc probability calibrator.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrateFitOut {
    /// Fitted calibrator.
    pub calibrator: Calibrator,
    /// Weighted negative log-likelihood before calibration.
    pub nll_before: f32,
    /// Weighted negative log-likelihood after calibration.
    pub nll_after: f32,
    /// Weighted Brier score after calibration.
    pub brier_after: f32,
    /// Expected calibration error (10 bins) after calibration.
    pub ece_after: f32,
    /// Number of optimization iterations performed.
    pub iterations: u32,
    /// Whether the optimizer converged within tolerance.
    pub converged: bool,
}

impl CalibrateFitOut {
    /// Serialize to little-endian wire bytes:
    /// `method: u32, iterations: u32, converged: u8, nll_before: f32, nll_after: f32, brier_after: f32, ece_after: f32, n_params: u32, params: [f32; n_params]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let params = self.calibrator.to_params();
        let mut out = Vec::with_capacity(29 + 4 * params.len());
        out.extend_from_slice(&self.calibrator.method_code().to_le_bytes());
        out.extend_from_slice(&self.iterations.to_le_bytes());
        out.push(u8::from(self.converged));
        out.extend_from_slice(&self.nll_before.to_le_bytes());
        out.extend_from_slice(&self.nll_after.to_le_bytes());
        out.extend_from_slice(&self.brier_after.to_le_bytes());
        out.extend_from_slice(&self.ece_after.to_le_bytes());
        out.extend_from_slice(&(params.len() as u32).to_le_bytes());
        for p in params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
}

/// Result of solving dual abstain thresholds `[low_threshold, high_threshold]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualThresholdOut {
    /// Upper bound for negative prediction (`p <= low_threshold`).
    pub low_threshold: f32,
    /// Lower bound for positive prediction (`p >= high_threshold`).
    pub high_threshold: f32,
    /// Weighted expected decision cost per sample.
    pub expected_cost: f32,
    /// Fraction of weight covered (non-abstained).
    pub coverage: f32,
    /// Fraction of weight abstained (`1 - coverage`).
    pub abstain_rate: f32,
    /// Precision on positive predictions.
    pub precision: f32,
    /// Recall on positive labels (counting abstained positives as missed).
    pub recall: f32,
    /// Accuracy among covered (non-abstained) samples.
    pub accuracy_covered: f32,
    /// Unweighted true positives.
    pub tp: u64,
    /// Unweighted false positives.
    pub fp: u64,
    /// Unweighted true negatives.
    pub tn: u64,
    /// Unweighted false negatives.
    pub fn_count: u64,
    /// Unweighted abstained samples.
    pub abstained: u64,
}

impl DualThresholdOut {
    /// Serialize to 72 little-endian bytes.
    pub fn to_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(DUAL_THRESHOLD_RESULT_BYTES);
        out.extend_from_slice(&self.low_threshold.to_le_bytes());
        out.extend_from_slice(&self.high_threshold.to_le_bytes());
        out.extend_from_slice(&self.expected_cost.to_le_bytes());
        out.extend_from_slice(&self.coverage.to_le_bytes());
        out.extend_from_slice(&self.abstain_rate.to_le_bytes());
        out.extend_from_slice(&self.precision.to_le_bytes());
        out.extend_from_slice(&self.recall.to_le_bytes());
        out.extend_from_slice(&self.accuracy_covered.to_le_bytes());
        out.extend_from_slice(&self.tp.to_le_bytes());
        out.extend_from_slice(&self.fp.to_le_bytes());
        out.extend_from_slice(&self.tn.to_le_bytes());
        out.extend_from_slice(&self.fn_count.to_le_bytes());
        out.extend_from_slice(&self.abstained.to_le_bytes());
        out
    }
}

impl<B: Backend + Clone> DecisionModel<B> {
    fn init_fresh(backend: B, spec: DecisionSpec, seed: u64) -> Result<Self, OjasError> {
        let mut rng = SplitMix64::new(seed);
        let budget = backend.budget();
        let mut layers = Vec::new();
        for (in_d, out_d, is_hidden) in spec.layer_shapes() {
            let scale = (2.0f64 / (in_d + out_d) as f64).sqrt();
            let mut w_data = Vec::with_capacity(out_d * in_d);
            for _ in 0..(out_d * in_d) {
                // Deterministic uniform in [-sqrt(3)*scale, +sqrt(3)*scale] via SplitMix64.
                let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let val = ((2.0 * u - 1.0) * 3.0f64.sqrt() * scale) as f32;
                w_data.push(val);
            }
            let b_data = vec![0.0f32; out_d];
            let weight = backend.upload(&Tensor::from_f32(&w_data, &[out_d, in_d], budget)?)?;
            let bias = backend.upload(&Tensor::from_f32(&b_data, &[out_d], budget)?)?;
            let (ln_weight, ln_bias) = if is_hidden && spec.use_layer_norm {
                let lw =
                    backend.upload(&Tensor::from_f32(&vec![1.0f32; out_d], &[out_d], budget)?)?;
                let lb =
                    backend.upload(&Tensor::from_f32(&vec![0.0f32; out_d], &[out_d], budget)?)?;
                (Some(lw), Some(lb))
            } else {
                (None, None)
            };
            layers.push(DecisionLayer {
                weight,
                bias,
                ln_weight,
                ln_bias,
            });
        }
        Ok(Self {
            backend,
            spec,
            layers,
            trainer: None,
            calibrator: None,
        })
    }

    fn finished<T>(&self, context: &str, result: Result<T, String>) -> Result<T, String> {
        let closed = crate::settled(context, &self.backend, result);
        match closed {
            Err(msg) if self.trainer.as_ref().is_some_and(|t| t.poisoned) => {
                Err(crate::poisoned_message(msg))
            }
            other => other,
        }
    }

    fn open_trainer(&mut self, cfg: DecisionTrainConfig) -> Result<(), OjasError> {
        if self.trainer.is_some() {
            return Err(OjasError::Unsupported {
                op: "decision_train_open",
                detail: "this decision model already has a trainer".into(),
            });
        }
        let budget = self.backend.budget();
        let mut moment1 = Vec::new();
        let mut moment2 = Vec::new();
        for layer in &self.layers {
            for p in layer_params(layer) {
                let zeros = Tensor::zeros(p.shape(), DType::F32, budget)?;
                moment1.push(self.backend.upload(&zeros)?);
                if matches!(
                    cfg.optimizer,
                    DecisionOptimizer::AdamW | DecisionOptimizer::Adam
                ) {
                    let zeros2 = Tensor::zeros(p.shape(), DType::F32, budget)?;
                    moment2.push(self.backend.upload(&zeros2)?);
                }
            }
        }
        self.trainer = Some(DecisionTrainerState {
            cfg,
            step: 0,
            samples_seen: 0,
            poisoned: false,
            moment1,
            moment2,
        });
        Ok(())
    }

    fn score_logits(&self, features: &[f32], samples: usize) -> Result<Vec<f32>, OjasError> {
        if self.trainer.as_ref().is_some_and(|t| t.poisoned) {
            return Err(OjasError::Poisoned);
        }
        check_all_finite("decision_score", features)?;
        let budget = self.backend.budget();
        let mut h = self.backend.upload(&Tensor::from_f32(
            features,
            &[samples, self.spec.input_dim],
            budget,
        )?)?;
        let last_idx = self.layers.len() - 1;
        for (i, layer) in self.layers.iter().enumerate() {
            h = self
                .backend
                .linear_bias_forward(&h, &layer.weight, &layer.bias)?;
            if i < last_idx {
                if let (Some(lw), Some(lb)) = (&layer.ln_weight, &layer.ln_bias) {
                    h = self.backend.layer_norm_forward(&h, lw, lb, 1e-5)?;
                }
                h = apply_activation_forward(&self.backend, self.spec.activation, &h)?;
            }
        }
        let host = self.backend.download(&h)?;
        let logits = host.to_f32_vec()?;
        check_all_finite("decision_score", &logits)?;
        Ok(logits)
    }

    fn train_step(
        &mut self,
        features: &[f32],
        labels: &[f32],
        sample_weights: Option<&[f32]>,
        samples: usize,
    ) -> Result<DecisionStepOut, OjasError> {
        let cfg = match self.trainer.as_ref() {
            None => {
                return Err(OjasError::Unsupported {
                    op: "decision_train_step",
                    detail: "no trainer is open on this decision model; call OpenDecisionTrainer"
                        .into(),
                })
            }
            Some(t) if t.poisoned => return Err(OjasError::Poisoned),
            Some(t) => t.cfg,
        };

        check_all_finite("decision_train_step", features)?;
        check_all_finite("decision_train_step", labels)?;
        if let Some(w) = sample_weights {
            check_all_finite("decision_train_step", w)?;
        }

        // --- Pre-commit phase (all backend ops poll cancellation) ---
        let budget = self.backend.budget();
        let mut h = self.backend.upload(&Tensor::from_f32(
            features,
            &[samples, self.spec.input_dim],
            budget,
        )?)?;

        struct LayerCache {
            lin_in: Tensor,
            ln_in: Option<Tensor>,
            act_in: Option<Tensor>,
        }

        let last_idx = self.layers.len() - 1;
        let mut caches = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let lin_in = h;
            let mut cur = self
                .backend
                .linear_bias_forward(&lin_in, &layer.weight, &layer.bias)?;
            let mut ln_in = None;
            let mut act_in = None;
            if i < last_idx {
                if let (Some(lw), Some(lb)) = (&layer.ln_weight, &layer.ln_bias) {
                    ln_in = Some(cur);
                    cur = self
                        .backend
                        .layer_norm_forward(ln_in.as_ref().unwrap(), lw, lb, 1e-5)?;
                }
                act_in = Some(cur);
                cur = apply_activation_forward(
                    &self.backend,
                    self.spec.activation,
                    act_in.as_ref().unwrap(),
                )?;
            }
            caches.push(LayerCache {
                lin_in,
                ln_in,
                act_in,
            });
            h = cur;
        }

        // Compute loss and dL/dlogits.
        let (loss, mut grad) = if sample_weights.is_none() && (cfg.pos_weight - 1.0).abs() == 0.0 {
            let y = self
                .backend
                .upload(&Tensor::from_f32(labels, &[samples, 1], budget)?)?;
            let loss_t = self.backend.bce_with_logits_forward(&h, &y)?;
            let loss_host = self.backend.download(&loss_t)?;
            let loss = loss_host.to_f32_vec()?[0];
            if !loss.is_finite() {
                return Err(OjasError::NonFinite {
                    op: "bce_with_logits_forward",
                });
            }
            let grad = self.backend.bce_with_logits_backward(&h, &y)?;
            (loss, grad)
        } else {
            let logits_host = self.backend.download(&h)?.to_f32_vec()?;
            let (loss, grad_host) =
                weighted_bce_with_logits(&logits_host, labels, sample_weights, cfg.pos_weight)?;
            let grad =
                self.backend
                    .upload(&Tensor::from_f32(&grad_host, &[samples, 1], budget)?)?;
            (loss, grad)
        };

        // Backward pass in reverse layer order.
        let mut layer_grads: Vec<Vec<Tensor>> = Vec::with_capacity(self.layers.len());
        for i in (0..self.layers.len()).rev() {
            let layer = &self.layers[i];
            let cache = &caches[i];
            let mut g_layer = Vec::new();
            let mut ln_grads = None;
            if i < last_idx {
                if let Some(act_in) = &cache.act_in {
                    grad = apply_activation_backward(
                        &self.backend,
                        self.spec.activation,
                        act_in,
                        &grad,
                    )?;
                }
                if let (Some(ln_in), Some(lw), Some(lb)) =
                    (&cache.ln_in, &layer.ln_weight, &layer.ln_bias)
                {
                    let ag = self
                        .backend
                        .layer_norm_backward(ln_in, lw, lb, &grad, 1e-5)?;
                    grad = ag.input;
                    ln_grads = Some((ag.weight, ag.bias));
                }
            }
            let ag = self.backend.linear_bias_backward(
                &cache.lin_in,
                &layer.weight,
                &layer.bias,
                &grad,
            )?;
            grad = ag.input;
            g_layer.push(ag.weight);
            g_layer.push(ag.bias);
            if let Some((glw, glb)) = ln_grads {
                g_layer.push(glw);
                g_layer.push(glb);
            }
            layer_grads.push(g_layer);
        }
        layer_grads.reverse();
        let mut flat_grads: Vec<Tensor> = layer_grads.into_iter().flatten().collect();

        // Clip global gradient norm (polling op; validates finiteness).
        let grad_norm = self
            .backend
            .clip_grad_norm(&mut flat_grads, cfg.grad_clip)?;
        if !grad_norm.is_finite() {
            return Err(OjasError::NonFinite {
                op: "clip_grad_norm",
            });
        }

        // --- Commit phase (optimizer ops are in COMMIT_OPS; never cancelled mid-commit) ---
        let trainer = self.trainer.as_mut().expect("trainer checked above");
        let step_before = trainer.step;
        let next_step = step_before
            .checked_add(1)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "decision_train_step",
                detail: "step counter overflow".into(),
            })?;

        let mut p_idx = 0usize;
        let commit_res: Result<(), OjasError> = (|| {
            for layer in &mut self.layers {
                let mut step_param = |param: &mut Tensor| -> Result<(), OjasError> {
                    let g = &flat_grads[p_idx];
                    match cfg.optimizer {
                        DecisionOptimizer::AdamW => {
                            let m1 = &mut trainer.moment1[p_idx];
                            let m2 = &mut trainer.moment2[p_idx];
                            self.backend.adamw_step(
                                param,
                                g,
                                m1,
                                m2,
                                step_before,
                                AdamWConfig {
                                    lr: cfg.lr,
                                    beta1: cfg.beta1,
                                    beta2: cfg.beta2,
                                    eps: cfg.eps,
                                    weight_decay: cfg.weight_decay,
                                    grad_scale: 1.0,
                                },
                            )?;
                        }
                        DecisionOptimizer::Adam => {
                            let m1 = &mut trainer.moment1[p_idx];
                            let m2 = &mut trainer.moment2[p_idx];
                            self.backend.adam_step(
                                param,
                                g,
                                m1,
                                m2,
                                step_before,
                                AdamConfig {
                                    lr: cfg.lr,
                                    beta1: cfg.beta1,
                                    beta2: cfg.beta2,
                                    eps: cfg.eps,
                                    weight_decay: cfg.weight_decay,
                                },
                            )?;
                        }
                        DecisionOptimizer::Sgd => {
                            let mom = if cfg.momentum > 0.0 {
                                Some(&mut trainer.moment1[p_idx])
                            } else {
                                None
                            };
                            self.backend.sgd_step(
                                param,
                                g,
                                mom,
                                step_before,
                                SgdConfig {
                                    lr: cfg.lr,
                                    momentum: cfg.momentum,
                                    dampening: 0.0,
                                    weight_decay: cfg.weight_decay,
                                    nesterov: false,
                                },
                            )?;
                        }
                    }
                    p_idx += 1;
                    Ok(())
                };
                step_param(&mut layer.weight)?;
                step_param(&mut layer.bias)?;
                if let Some(lw) = &mut layer.ln_weight {
                    step_param(lw)?;
                }
                if let Some(lb) = &mut layer.ln_bias {
                    step_param(lb)?;
                }
            }
            self.backend.sync()?;
            Ok(())
        })();

        if let Err(err) = commit_res {
            trainer.poisoned = true;
            return Err(err);
        }

        trainer.step = next_step;
        trainer.samples_seen = trainer.samples_seen.saturating_add(samples as u64);

        Ok(DecisionStepOut {
            loss,
            grad_norm,
            lr: cfg.lr,
            step: trainer.step,
            samples: samples as u64,
        })
    }

    fn save_polled(
        &self,
        dir: &Path,
        poll: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        if self.trainer.as_ref().is_some_and(|t| t.poisoned) {
            return Err(crate::kinded(
                crate::ErrorKind::Poisoned,
                "decision_save: trainer is poisoned",
            ));
        }
        poll()?;
        // Collect all weight tensors (and optimizer moments if open) to host bytes.
        let mut names: Vec<String> = Vec::new();
        let mut shapes: Vec<Vec<u64>> = Vec::new();
        let mut buffers: Vec<Vec<u8>> = Vec::new();

        for (i, layer) in self.layers.iter().enumerate() {
            let mut push_tensor = |name: String, t: &Tensor| -> Result<(), String> {
                poll()?;
                let host = self
                    .backend
                    .download(t)
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                let vals = host
                    .to_f32_vec()
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                let shape: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                names.push(name);
                shapes.push(shape);
                buffers.push(bytes);
                Ok(())
            };
            push_tensor(format!("layer.{i}.weight"), &layer.weight)?;
            push_tensor(format!("layer.{i}.bias"), &layer.bias)?;
            if let Some(lw) = &layer.ln_weight {
                push_tensor(format!("layer.{i}.ln_weight"), lw)?;
            }
            if let Some(lb) = &layer.ln_bias {
                push_tensor(format!("layer.{i}.ln_bias"), lb)?;
            }
        }

        if let Some(trainer) = &self.trainer {
            for (idx, m1) in trainer.moment1.iter().enumerate() {
                poll()?;
                let host = self
                    .backend
                    .download(m1)
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                let vals = host
                    .to_f32_vec()
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                names.push(format!("opt.m1.{idx}"));
                shapes.push(m1.shape().iter().map(|&d| d as u64).collect());
                buffers.push(vals.iter().flat_map(|v| v.to_le_bytes()).collect());
            }
            for (idx, m2) in trainer.moment2.iter().enumerate() {
                poll()?;
                let host = self
                    .backend
                    .download(m2)
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                let vals = host
                    .to_f32_vec()
                    .map_err(|e| crate::ojas_error("decision_save", &e))?;
                names.push(format!("opt.m2.{idx}"));
                shapes.push(m2.shape().iter().map(|&d| d as u64).collect());
                buffers.push(vals.iter().flat_map(|v| v.to_le_bytes()).collect());
            }
        }

        let meta =
            encode_decision_meta(&self.spec, self.trainer.as_ref(), self.calibrator.as_ref());
        let items: Vec<TensorOut<'_>> = names
            .iter()
            .zip(&shapes)
            .zip(&buffers)
            .map(|((name, shape), data)| TensorOut {
                name,
                dtype: StDtype::F32,
                shape,
                data,
            })
            .collect();
        let encoded = encode_safetensors(&items, &[(DECISION_META_KEY, &meta)])
            .map_err(|e| format!("decision_save: encode safetensors: {}", e.detail()))?;

        poll()?;

        let mut cancel_err: Option<String> = None;
        let mut target_refused: Option<String> = None;
        let res = replace_dir_with_if(
            dir,
            |existing| {
                let mut entries = std::fs::read_dir(existing)
                    .map_err(|e| IoError::new(format!("read target dir: {e}")))?;
                let mut has_any = false;
                let mut has_ckpt = false;
                while let Some(entry) = entries
                    .next()
                    .transpose()
                    .map_err(|e| IoError::new(format!("read target dir entry: {e}")))?
                {
                    has_any = true;
                    if entry.file_name() == DECISION_CKPT_FILE {
                        has_ckpt = true;
                    }
                }
                if has_any && !has_ckpt {
                    target_refused = Some(format!(
                        "target directory {} is neither empty nor a decision checkpoint",
                        existing.display()
                    ));
                    return Err(IoError::new("target refused"));
                }
                Ok(())
            },
            |stage| {
                if let Err(msg) = poll() {
                    cancel_err = Some(msg);
                    return Err(IoError::new("cancelled"));
                }
                std::fs::write(stage.join(DECISION_CKPT_FILE), &encoded)
                    .map_err(|e| IoError::new(format!("write decision checkpoint: {e}")))?;
                if let Err(msg) = poll() {
                    cancel_err = Some(msg);
                    return Err(IoError::new("cancelled"));
                }
                Ok(())
            },
        );
        if let Some(msg) = cancel_err {
            return Err(msg);
        }
        if let Some(detail) = target_refused {
            return Err(crate::kinded(
                crate::ErrorKind::Target,
                format!("decision_save: {detail}"),
            ));
        }
        res.map_err(|e| format!("decision_save: {}", e.detail()))
    }
}

fn layer_params(layer: &DecisionLayer) -> Vec<&Tensor> {
    let mut out = vec![&layer.weight, &layer.bias];
    if let Some(lw) = &layer.ln_weight {
        out.push(lw);
    }
    if let Some(lb) = &layer.ln_bias {
        out.push(lb);
    }
    out
}

fn apply_activation_forward<B: Backend>(
    backend: &B,
    act: DecisionActivation,
    x: &Tensor,
) -> Result<Tensor, OjasError> {
    match act {
        DecisionActivation::Relu => backend.relu_forward(x),
        DecisionActivation::Gelu => backend.gelu_erf_forward(x),
        DecisionActivation::Tanh => backend.tanh_forward(x),
    }
}

fn apply_activation_backward<B: Backend>(
    backend: &B,
    act: DecisionActivation,
    x: &Tensor,
    grad: &Tensor,
) -> Result<Tensor, OjasError> {
    match act {
        DecisionActivation::Relu => backend.relu_backward(x, grad),
        DecisionActivation::Gelu => backend.gelu_erf_backward(x, grad),
        DecisionActivation::Tanh => backend.tanh_backward(x, grad),
    }
}

fn check_all_finite(op: &'static str, values: &[f32]) -> Result<(), OjasError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(OjasError::NonFinite { op })
    }
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Deterministic f64 weighted BCE-with-logits loss and gradient with optional `pos_weight`.
fn weighted_bce_with_logits(
    logits: &[f32],
    labels: &[f32],
    sample_weights: Option<&[f32]>,
    pos_weight: f32,
) -> Result<(f32, Vec<f32>), OjasError> {
    let n = logits.len();
    if n == 0 || labels.len() != n {
        return Err(OjasError::Shape {
            op: "decision_train_step",
            detail: "logits and labels length mismatch".into(),
        });
    }
    let pw = f64::from(pos_weight);
    let mut weight_sum = 0.0f64;
    if let Some(ws) = sample_weights {
        if ws.len() != n {
            return Err(OjasError::Shape {
                op: "decision_train_step",
                detail: "sample_weights length mismatch".into(),
            });
        }
        for &w in ws {
            if !w.is_finite() || w < 0.0 {
                return Err(OjasError::OutOfRange {
                    op: "decision_train_step",
                    detail: "sample_weights must be finite and >= 0".into(),
                });
            }
            weight_sum += f64::from(w);
        }
        if weight_sum <= 0.0 || !weight_sum.is_finite() {
            return Err(OjasError::OutOfRange {
                op: "decision_train_step",
                detail: "sum of sample_weights must be positive and finite".into(),
            });
        }
    } else {
        weight_sum = n as f64;
    }

    let mut loss_sum = 0.0f64;
    let mut grad = Vec::with_capacity(n);
    for i in 0..n {
        let x = f64::from(logits[i]);
        let y = f64::from(labels[i]);
        let w = sample_weights.map_or(1.0, |ws| f64::from(ws[i]));
        let max_val = (-x).max(0.0);
        let log_1_plus_exp_neg_x = max_val + ((-max_val).exp() + (-x - max_val).exp()).ln();
        // PyTorch BCEWithLogitsLoss with pos_weight:
        // l = (1 - y) * x + (1 + (pw - 1) * y) * log(1 + exp(-x))
        let coeff = 1.0 + (pw - 1.0) * y;
        let sample_loss = (1.0 - y) * x + coeff * log_1_plus_exp_neg_x;
        loss_sum += w * sample_loss;

        let p = sigmoid_f64(x);
        // dl/dx = (1 - y) - coeff * (1 - p) = p * coeff - y * pw
        let sample_grad = (p * coeff - y * pw) * (w / weight_sum);
        let g32 = sample_grad as f32;
        if !g32.is_finite() {
            return Err(OjasError::NonFinite {
                op: "decision_train_step",
            });
        }
        grad.push(g32);
    }
    let mean_loss = (loss_sum / weight_sum) as f32;
    if !mean_loss.is_finite() {
        return Err(OjasError::NonFinite {
            op: "decision_train_step",
        });
    }
    Ok((mean_loss, grad))
}

// --- Checkpoint metadata codec (strict key=value lines, zero extra dependencies) ---

fn encode_decision_meta(
    spec: &DecisionSpec,
    trainer: Option<&DecisionTrainerState>,
    calibrator: Option<&Calibrator>,
) -> String {
    let hidden: Vec<String> = spec.hidden_dims.iter().map(|d| d.to_string()).collect();
    let mut lines = vec![
        "v=1".to_string(),
        format!("input_dim={}", spec.input_dim),
        format!("hidden_dims={}", hidden.join(",")),
        format!("activation={}", spec.activation.code()),
        format!("use_layer_norm={}", u32::from(spec.use_layer_norm)),
    ];
    if let Some(t) = trainer {
        lines.push("has_trainer=1".to_string());
        lines.push(format!("optimizer={}", t.cfg.optimizer.code()));
        lines.push(format!("lr={:x}", t.cfg.lr.to_bits()));
        lines.push(format!("weight_decay={:x}", t.cfg.weight_decay.to_bits()));
        lines.push(format!("beta1={:x}", t.cfg.beta1.to_bits()));
        lines.push(format!("beta2={:x}", t.cfg.beta2.to_bits()));
        lines.push(format!("eps={:x}", t.cfg.eps.to_bits()));
        lines.push(format!("momentum={:x}", t.cfg.momentum.to_bits()));
        lines.push(format!("grad_clip={:x}", t.cfg.grad_clip.to_bits()));
        lines.push(format!("pos_weight={:x}", t.cfg.pos_weight.to_bits()));
        lines.push(format!("on_nonfinite={}", t.cfg.on_nonfinite));
        lines.push(format!("step={}", t.step));
        lines.push(format!("samples_seen={}", t.samples_seen));
    } else {
        lines.push("has_trainer=0".to_string());
    }
    if let Some(cal) = calibrator {
        let params: Vec<String> = cal
            .to_params()
            .into_iter()
            .map(|p| format!("{:x}", p.to_bits()))
            .collect();
        lines.push(format!("cal_method={}", cal.method_code()));
        lines.push(format!("cal_params={}", params.join(",")));
    }
    lines.join("\n")
}

struct ParsedMeta {
    spec: DecisionSpec,
    trainer: Option<(DecisionTrainConfig, u64, u64)>,
    calibrator: Option<Calibrator>,
}

fn decode_decision_meta(raw: &str) -> Result<ParsedMeta, String> {
    let mut kv = std::collections::BTreeMap::new();
    for line in raw.lines() {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| "decision_resume: malformed metadata line".to_string())?;
        kv.insert(k, v);
    }
    let get = |k: &str| -> Result<&str, String> {
        kv.get(k)
            .copied()
            .ok_or_else(|| format!("decision_resume: missing metadata key {k}"))
    };
    if get("v")? != "1" {
        return Err("decision_resume: unsupported checkpoint metadata version".into());
    }
    let input_dim: usize = get("input_dim")?
        .parse()
        .map_err(|_| "decision_resume: invalid input_dim".to_string())?;
    let hidden_raw = get("hidden_dims")?;
    let hidden_dims = if hidden_raw.is_empty() {
        Vec::new()
    } else {
        hidden_raw
            .split(',')
            .map(|s| {
                s.parse::<usize>()
                    .map_err(|_| "decision_resume: invalid hidden_dims".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let act_code: u32 = get("activation")?
        .parse()
        .map_err(|_| "decision_resume: invalid activation".to_string())?;
    let ln_code: u32 = get("use_layer_norm")?
        .parse()
        .map_err(|_| "decision_resume: invalid use_layer_norm".to_string())?;
    let spec = DecisionSpec {
        input_dim,
        hidden_dims,
        activation: DecisionActivation::from_code(act_code)?,
        use_layer_norm: ln_code != 0,
    };
    spec.validate()?;

    let parse_f64_hex = |k: &str| -> Result<f64, String> {
        let bits = u64::from_str_radix(get(k)?, 16)
            .map_err(|_| format!("decision_resume: invalid {k}"))?;
        Ok(f64::from_bits(bits))
    };
    let parse_f32_hex = |k: &str| -> Result<f32, String> {
        let bits = u32::from_str_radix(get(k)?, 16)
            .map_err(|_| format!("decision_resume: invalid {k}"))?;
        Ok(f32::from_bits(bits))
    };

    let trainer = if get("has_trainer")? == "1" {
        let opt_code: u32 = get("optimizer")?
            .parse()
            .map_err(|_| "decision_resume: invalid optimizer".to_string())?;
        let cfg = DecisionTrainConfig {
            optimizer: DecisionOptimizer::from_code(opt_code)?,
            lr: parse_f64_hex("lr")?,
            weight_decay: parse_f64_hex("weight_decay")?,
            beta1: parse_f64_hex("beta1")?,
            beta2: parse_f64_hex("beta2")?,
            eps: parse_f64_hex("eps")?,
            momentum: parse_f64_hex("momentum")?,
            grad_clip: parse_f32_hex("grad_clip")?,
            pos_weight: parse_f32_hex("pos_weight")?,
            on_nonfinite: get("on_nonfinite")?
                .parse()
                .map_err(|_| "decision_resume: invalid on_nonfinite".to_string())?,
        };
        cfg.validate()?;
        let step: u64 = get("step")?
            .parse()
            .map_err(|_| "decision_resume: invalid step".to_string())?;
        let samples_seen: u64 = get("samples_seen")?
            .parse()
            .map_err(|_| "decision_resume: invalid samples_seen".to_string())?;
        Some((cfg, step, samples_seen))
    } else {
        None
    };

    let calibrator = if let Some(m_str) = kv.get("cal_method") {
        let method: u32 = m_str
            .parse()
            .map_err(|_| "decision_resume: invalid cal_method".to_string())?;
        let params_raw = get("cal_params")?;
        let params = if params_raw.is_empty() {
            Vec::new()
        } else {
            params_raw
                .split(',')
                .map(|s| {
                    u32::from_str_radix(s, 16)
                        .map(f32::from_bits)
                        .map_err(|_| "decision_resume: invalid cal_params".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        Some(Calibrator::from_params(method, &params)?)
    } else {
        None
    };

    Ok(ParsedMeta {
        spec,
        trainer,
        calibrator,
    })
}

fn load_tensor_f32(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    let info = st.info(name).map_err(|e| OjasError::Shape {
        op: "decision_resume",
        detail: format!("missing tensor {name}: {}", e.detail()),
    })?;
    if info.dtype != StDtype::F32 {
        return Err(OjasError::Shape {
            op: "decision_resume",
            detail: format!("tensor {name} is not F32 (got {:?})", info.dtype),
        });
    }
    let got_shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    if got_shape != expected_shape {
        return Err(OjasError::Shape {
            op: "decision_resume",
            detail: format!("tensor {name} shape {got_shape:?} != {expected_shape:?}"),
        });
    }
    let bytes = st.read_bytes(name).map_err(|e| OjasError::Shape {
        op: "decision_resume",
        detail: format!("read tensor {name}: {}", e.detail()),
    })?;
    let (chunks, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(OjasError::Shape {
            op: "decision_resume",
            detail: format!("tensor {name} byte length not multiple of 4"),
        });
    }
    let vals: Vec<f32> = chunks.iter().copied().map(f32::from_le_bytes).collect();
    check_all_finite("decision_resume", &vals)?;
    Tensor::from_f32(&vals, expected_shape, budget)
}

fn load_model_from_st<B: Backend + Clone>(
    backend: B,
    st: &SafeTensors<'_>,
    parsed: ParsedMeta,
) -> Result<DecisionModel<B>, OjasError> {
    let budget = backend.budget();
    let mut layers = Vec::new();
    let mut param_shapes: Vec<Vec<usize>> = Vec::new();
    for (i, (in_d, out_d, is_hidden)) in parsed.spec.layer_shapes().into_iter().enumerate() {
        let w = backend.upload(&load_tensor_f32(
            st,
            &format!("layer.{i}.weight"),
            &[out_d, in_d],
            budget,
        )?)?;
        let b = backend.upload(&load_tensor_f32(
            st,
            &format!("layer.{i}.bias"),
            &[out_d],
            budget,
        )?)?;
        param_shapes.push(vec![out_d, in_d]);
        param_shapes.push(vec![out_d]);
        let (ln_weight, ln_bias) = if is_hidden && parsed.spec.use_layer_norm {
            let lw = backend.upload(&load_tensor_f32(
                st,
                &format!("layer.{i}.ln_weight"),
                &[out_d],
                budget,
            )?)?;
            let lb = backend.upload(&load_tensor_f32(
                st,
                &format!("layer.{i}.ln_bias"),
                &[out_d],
                budget,
            )?)?;
            param_shapes.push(vec![out_d]);
            param_shapes.push(vec![out_d]);
            (Some(lw), Some(lb))
        } else {
            (None, None)
        };
        layers.push(DecisionLayer {
            weight: w,
            bias: b,
            ln_weight,
            ln_bias,
        });
    }

    let trainer = if let Some((cfg, step, samples_seen)) = parsed.trainer {
        let mut moment1 = Vec::with_capacity(param_shapes.len());
        let mut moment2 = Vec::new();
        for (idx, shape) in param_shapes.iter().enumerate() {
            let m1 = backend.upload(&load_tensor_f32(
                st,
                &format!("opt.m1.{idx}"),
                shape,
                budget,
            )?)?;
            moment1.push(m1);
            if matches!(
                cfg.optimizer,
                DecisionOptimizer::AdamW | DecisionOptimizer::Adam
            ) {
                let m2 = backend.upload(&load_tensor_f32(
                    st,
                    &format!("opt.m2.{idx}"),
                    shape,
                    budget,
                )?)?;
                moment2.push(m2);
            }
        }
        Some(DecisionTrainerState {
            cfg,
            step,
            samples_seen,
            poisoned: false,
            moment1,
            moment2,
        })
    } else {
        None
    };

    Ok(DecisionModel {
        backend,
        spec: parsed.spec,
        layers,
        trainer,
        calibrator: parsed.calibrator,
    })
}

// --- Session creation helper ---

trait DecisionBuild {
    fn param_bytes(&self) -> Option<u64>;
    fn build<B: Backend + Clone>(self, backend: B) -> Result<DecisionModel<B>, OjasError>;
}

struct FreshDecision {
    spec: DecisionSpec,
    seed: u64,
}

impl DecisionBuild for FreshDecision {
    fn param_bytes(&self) -> Option<u64> {
        self.spec.param_bytes().ok()
    }

    fn build<B: Backend + Clone>(self, backend: B) -> Result<DecisionModel<B>, OjasError> {
        DecisionModel::init_fresh(backend, self.spec, self.seed)
    }
}

struct ResumeDecision {
    st: SafeTensors<'static>,
    parsed: ParsedMeta,
}

impl DecisionBuild for ResumeDecision {
    fn param_bytes(&self) -> Option<u64> {
        self.parsed.spec.param_bytes().ok()
    }

    fn build<B: Backend + Clone>(self, backend: B) -> Result<DecisionModel<B>, OjasError> {
        load_model_from_st(backend, &self.st, self.parsed)
    }
}

fn create_decision_session(
    path: Option<std::path::PathBuf>,
    placement: &Placement,
    mut check: Check,
    tensors: u32,
    build: impl DecisionBuild,
) -> Result<session::Session, String> {
    let (opened, lease, budget) = model::open(placement, &mut check)?;
    if let Some(bytes) = build.param_bytes().filter(|&b| b > budget) {
        return Err(crate::kinded(
            crate::ErrorKind::Capacity,
            format!(
                "capacity exceeded: decision: parameters take {bytes} bytes, more than the \
                 {budget}-byte session budget"
            ),
        ));
    }
    let slot = Arc::new(CancelSlot::default());
    let armed = slot.arm(check);
    let engine = match opened {
        Opened::Cpu(b) => build
            .build(Gated::new(b, Arc::clone(&slot)))
            .map(DecisionEngine::Cpu),
        #[cfg(target_os = "macos")]
        Opened::Metal(b) => {
            let backend = Gated::new(b, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(DecisionEngine::Metal);
            match sync.sync() {
                Ok(()) => built,
                Err(fault) => Err(fault),
            }
        }
        Opened::Wgpu(b) => {
            let backend = Gated::new(b, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(DecisionEngine::Wgpu);
            match sync.sync() {
                Ok(()) => built,
                Err(fault) => Err(fault),
            }
        }
        Opened::External { backend, .. } => {
            let backend = Gated::new(backend, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(DecisionEngine::External);
            match sync.sync() {
                Ok(()) => built,
                Err(fault) => Err(fault),
            }
        }
        Opened::CudaPlugin(b) => {
            let backend: Arc<dyn Backend + Send + Sync> = Arc::new(b);
            let backend = Gated::new(backend, Arc::clone(&slot));
            let sync = backend.clone();
            let built = build.build(backend).map(DecisionEngine::External);
            match sync.sync() {
                Ok(()) => built,
                Err(fault) => Err(fault),
            }
        }
    };
    let engine = engine.map_err(|e| armed.report("decision", &e))?;
    drop(armed);
    let state = DecisionState {
        engine,
        slot,
        lease,
    };
    session::insert_decision(path, tensors, placement.device, budget, state)
}

// --- Opcode handlers ---

/// `OP_DECISION_NEW`: `{input_dim, hidden_dims?, activation?, use_layer_norm?, seed, placement fields}`.
pub fn new_request(bytes: &[u8], mut check: Check) -> Result<session::Session, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let mut allowed = PLACEMENT_FIELDS.to_vec();
    allowed.extend([
        field(tag::INPUT_DIM, Kind::U32),
        field(tag::HIDDEN_DIMS, Kind::U32s),
        field(tag::ACTIVATION, Kind::U32),
        field(tag::USE_LAYER_NORM, Kind::U32),
        field(tag::SEED, Kind::U64),
    ]);
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let placement = load::placement(&f)?;
    let input_dim = usize::try_from(required(f.u32(tag::INPUT_DIM), tag::INPUT_DIM)?)
        .map_err(|_| "decision_new: input_dim exceeds usize".to_string())?;
    let hidden_dims = f
        .u32s(tag::HIDDEN_DIMS)
        .unwrap_or_default()
        .into_iter()
        .map(|h| usize::try_from(h).map_err(|_| "decision_new: hidden dim exceeds usize".into()))
        .collect::<Result<Vec<_>, String>>()?;
    let activation =
        DecisionActivation::from_code(f.u32(tag::ACTIVATION).unwrap_or(ACTIVATION_RELU))?;
    let use_layer_norm = match f.u32(tag::USE_LAYER_NORM).unwrap_or(0) {
        0 => false,
        1 => true,
        other => return Err(format!("decision_new: unknown use_layer_norm {other}")),
    };
    let seed = required(f.u64(tag::SEED), tag::SEED)?;
    let spec = DecisionSpec {
        input_dim,
        hidden_dims,
        activation,
        use_layer_norm,
    };
    spec.validate()?;
    let param_bytes = spec.param_bytes()?;
    if param_bytes > placement.budget_bytes {
        return Err(crate::kinded(
            crate::ErrorKind::Capacity,
            format!(
                "capacity exceeded: decision_new: parameters take {param_bytes} bytes, more than \
                 the session budget of {} bytes",
                placement.budget_bytes
            ),
        ));
    }
    let tensors = spec.tensor_count()?;
    session::check_room()?;
    create_decision_session(
        None,
        &placement,
        check,
        tensors,
        FreshDecision { spec, seed },
    )
}

/// `OP_DECISION_TRAIN_OPEN`: `id: u64, {optimizer?, lr, weight_decay?, beta1?, beta2?, eps?, momentum?, grad_clip?, pos_weight?, on_nonfinite?}`.
pub fn train_open_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let allowed = [
        field(tag::OPTIMIZER, Kind::U32),
        field(tag::LR, Kind::F64),
        field(tag::WEIGHT_DECAY, Kind::F64),
        field(tag::BETA1, Kind::F64),
        field(tag::BETA2, Kind::F64),
        field(tag::EPS, Kind::F64),
        field(tag::MOMENTUM, Kind::F64),
        field(tag::GRAD_CLIP, Kind::F32),
        field(tag::POS_WEIGHT, Kind::F32),
        field(tag::ON_NONFINITE, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let cfg = DecisionTrainConfig {
        optimizer: DecisionOptimizer::from_code(f.u32(tag::OPTIMIZER).unwrap_or(OPTIMIZER_ADAMW))?,
        lr: required(f.f64(tag::LR), tag::LR)?,
        weight_decay: f.f64(tag::WEIGHT_DECAY).unwrap_or(0.0),
        beta1: f.f64(tag::BETA1).unwrap_or(0.9),
        beta2: f.f64(tag::BETA2).unwrap_or(0.999),
        eps: f.f64(tag::EPS).unwrap_or(1e-8),
        momentum: f.f64(tag::MOMENTUM).unwrap_or(0.0),
        grad_clip: f.f32(tag::GRAD_CLIP).unwrap_or(1.0),
        pos_weight: f.f32(tag::POS_WEIGHT).unwrap_or(1.0),
        on_nonfinite: f.u32(tag::ON_NONFINITE).unwrap_or(0),
    };
    cfg.validate()?;
    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let armed = state.slot.arm(check);
    on_decision!(&mut state.engine, m => {
        let opened = m.open_trainer(cfg).map_err(|e| armed.report("decision_train_open", &e));
        m.finished("decision_train_open", opened)
    })
}

/// `OP_DECISION_TRAIN_STEP`: `id: u64, {samples, features, labels, sample_weights?}`.
pub fn train_step_request(bytes: &[u8], mut check: Check) -> Result<DecisionStepOut, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let allowed = [
        field(tag::SAMPLES, Kind::U32),
        field(tag::FEATURES, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::SAMPLE_WEIGHTS, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let samples = usize::try_from(required(f.u32(tag::SAMPLES), tag::SAMPLES)?)
        .map_err(|_| "decision_train_step: samples exceeds usize".to_string())?;
    if samples == 0 {
        return Err("decision_train_step: shape: samples must be > 0".into());
    }
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;
    let labels = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let weights = f.f32s(tag::SAMPLE_WEIGHTS);
    if labels.len() != samples {
        return Err(format!(
            "decision_train_step: shape: got {} labels for {samples} samples",
            labels.len()
        ));
    }
    if let Some(ws) = &weights {
        if ws.len() != samples {
            return Err(format!(
                "decision_train_step: shape: got {} sample_weights for {samples} samples",
                ws.len()
            ));
        }
    }
    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let input_dim = on_decision!(&state.engine, m => m.spec.input_dim);
    let expected_feat = samples
        .checked_mul(input_dim)
        .ok_or_else(|| "decision_train_step: shape: samples * input_dim overflows".to_string())?;
    if features.len() != expected_feat {
        return Err(format!(
            "decision_train_step: shape: got {} features, expected {expected_feat} ({samples} x {input_dim})",
            features.len()
        ));
    }
    let armed = state.slot.arm(check);
    on_decision!(&mut state.engine, m => {
        let stepped = m
            .train_step(&features, &labels, weights.as_deref(), samples)
            .map_err(|e| armed.report("decision_train_step", &e));
        m.finished("decision_train_step", stepped)
    })
}

/// `OP_DECISION_SCORE`: `id: u64, {samples, features}`. Returns `[f32; samples]` raw logits.
pub fn score_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let allowed = [
        field(tag::SAMPLES, Kind::U32),
        field(tag::FEATURES, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let samples = usize::try_from(required(f.u32(tag::SAMPLES), tag::SAMPLES)?)
        .map_err(|_| "decision_score: samples exceeds usize".to_string())?;
    if samples == 0 {
        return Err("decision_score: shape: samples must be > 0".into());
    }
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;
    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let input_dim = on_decision!(&state.engine, m => m.spec.input_dim);
    let expected_feat = samples
        .checked_mul(input_dim)
        .ok_or_else(|| "decision_score: shape: samples * input_dim overflows".to_string())?;
    if features.len() != expected_feat {
        return Err(format!(
            "decision_score: shape: got {} features, expected {expected_feat} ({samples} x {input_dim})",
            features.len()
        ));
    }
    let armed = state.slot.arm(check);
    let logits = on_decision!(&mut state.engine, m => {
        let res = m
            .score_logits(&features, samples)
            .map_err(|e| armed.report("decision_score", &e));
        m.finished("decision_score", res)
    })?;
    Ok(logits.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// `OP_DECISION_SAVE`: `id: u64`, then relative checkpoint directory UTF-8 bytes.
pub fn save_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let raw = r.rest_str()?;
    let dir = load::resolve_dir_under_root(&session::root()?, raw, false)?;
    let session = session::require(id)?;
    let mut guard = session.lock_decision()?;
    let state = &mut *guard;
    let check = Arc::new(std::sync::Mutex::new(check));
    let _armed = state.slot.arm({
        let check = Arc::clone(&check);
        Box::new(move || (check.lock().unwrap_or_else(|e| e.into_inner()))())
    });
    let mut poll = move || (check.lock().unwrap_or_else(|e| e.into_inner()))();
    on_decision!(&mut state.engine, m => {
        let saved = m.save_polled(&dir, &mut poll);
        m.finished("decision_save", saved)
    })
}

/// `OP_DECISION_RESUME`: `{path, placement fields}`.
pub fn resume_request(bytes: &[u8], mut check: Check) -> Result<session::Session, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let mut allowed = PLACEMENT_FIELDS.to_vec();
    allowed.push(field(tag::PATH, Kind::Str));
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let placement = load::placement(&f)?;
    let raw = required(f.str(tag::PATH), tag::PATH)?;
    let root = session::root()?;
    let dir = load::resolve_dir_under_root(&root, raw, true)?;
    session::check_room()?;
    let ckpt_path = dir.join(DECISION_CKPT_FILE);
    let file = open_nofollow(&ckpt_path)
        .map_err(|e| format!("decision_resume: {}: {}", ckpt_path.display(), e.detail()))?;
    confirm_open_identity(&file, &ckpt_path, &root)?;
    let st = SafeTensors::from_file(file)
        .map_err(|e| format!("decision_resume: {}: {}", ckpt_path.display(), e.detail()))?;
    let meta_str = st
        .metadata()
        .get(DECISION_META_KEY)
        .ok_or_else(|| "decision_resume: missing ojas.decision metadata".to_string())?;
    let parsed = decode_decision_meta(meta_str)?;
    let param_bytes = parsed.spec.param_bytes()?;
    if param_bytes > placement.budget_bytes {
        return Err(crate::kinded(
            crate::ErrorKind::Capacity,
            format!(
                "capacity exceeded: decision_resume: parameters take {param_bytes} bytes, more \
                 than the session budget of {} bytes",
                placement.budget_bytes
            ),
        ));
    }
    let tensors = parsed.spec.tensor_count()?;
    create_decision_session(
        Some(dir),
        &placement,
        check,
        tensors,
        ResumeDecision { st, parsed },
    )
}

// --- Post-hoc calibration ---

fn compute_cal_metrics(probs: &[f64], labels: &[f32], weights: Option<&[f32]>) -> (f32, f32, f32) {
    let n = probs.len();
    let mut w_sum = 0.0f64;
    let mut nll = 0.0f64;
    let mut brier = 0.0f64;
    let mut bin_w = [0.0f64; 10];
    let mut bin_p = [0.0f64; 10];
    let mut bin_y = [0.0f64; 10];

    for i in 0..n {
        let w = weights.map_or(1.0, |ws| f64::from(ws[i]));
        let p = probs[i].clamp(1e-12, 1.0 - 1e-12);
        let y = f64::from(labels[i]);
        w_sum += w;
        nll += w * (-(y * p.ln() + (1.0 - y) * (1.0 - p).ln()));
        let diff = p - y;
        brier += w * diff * diff;
        let b = ((p * 10.0).floor() as usize).min(9);
        bin_w[b] += w;
        bin_p[b] += w * p;
        bin_y[b] += w * y;
    }
    let mut ece = 0.0f64;
    for b in 0..10 {
        if bin_w[b] > 0.0 {
            let avg_p = bin_p[b] / bin_w[b];
            let avg_y = bin_y[b] / bin_w[b];
            ece += (bin_w[b] / w_sum) * (avg_p - avg_y).abs();
        }
    }
    ((nll / w_sum) as f32, (brier / w_sum) as f32, ece as f32)
}

fn validate_cal_inputs(
    logits: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
) -> Result<f64, String> {
    if logits.is_empty() {
        return Err("calibrate: logits must be non-empty".into());
    }
    if logits.len() != labels.len() {
        return Err(format!(
            "calibrate: {} logits vs {} labels",
            logits.len(),
            labels.len()
        ));
    }
    if !logits.iter().all(|v| v.is_finite()) || !labels.iter().all(|v| v.is_finite()) {
        return Err(crate::kinded(
            crate::ErrorKind::NonFinite,
            "calibrate: non-finite logit or label",
        ));
    }
    for &y in labels {
        if !(0.0..=1.0).contains(&y) {
            return Err("calibrate: labels must lie in [0, 1]".into());
        }
    }
    let mut w_sum = 0.0f64;
    if let Some(ws) = weights {
        if ws.len() != logits.len() {
            return Err(format!(
                "calibrate: {} sample_weights vs {} logits",
                ws.len(),
                logits.len()
            ));
        }
        for &w in ws {
            if !w.is_finite() {
                return Err(crate::kinded(
                    crate::ErrorKind::NonFinite,
                    "calibrate: non-finite sample weight",
                ));
            }
            if w < 0.0 {
                return Err("calibrate: sample weights must be >= 0".into());
            }
            w_sum += f64::from(w);
        }
        if w_sum <= 0.0 || !w_sum.is_finite() {
            return Err("calibrate: sum of sample weights must be positive".into());
        }
    } else {
        w_sum = logits.len() as f64;
    }
    Ok(w_sum)
}

#[allow(clippy::too_many_arguments)]
fn fit_temperature(
    logits: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    w_sum: f64,
    max_iter: u32,
    lr: f64,
    tol: f64,
    l2_reg: f64,
    check: &mut Check,
) -> Result<(Calibrator, u32, bool), String> {
    // Optimize log_temp = ln(T) via damped Newton steps in f64.
    let mut log_t = 0.0f64;
    let mut converged = false;
    let mut iters = 0u32;

    for iter in 0..max_iter {
        check()?;
        iters = iter + 1;
        let inv_t = (-log_t).exp();
        let mut grad = l2_reg * log_t;
        let mut hess = l2_reg + 1e-6;
        for i in 0..logits.len() {
            let z = f64::from(logits[i]);
            let y = f64::from(labels[i]);
            let w = weights.map_or(1.0, |ws| f64::from(ws[i])) / w_sum;
            let s = z * inv_t;
            let p = sigmoid_f64(s);
            // d/d(log_t) [ -y*s + ln(1+e^s) ] = (p - y) * (-s)
            grad += w * (p - y) * (-s);
            hess += w * (p * (1.0 - p) * s * s + (p - y) * s).max(0.0);
        }
        let step = (lr * grad / hess).clamp(-2.0, 2.0);
        log_t = (log_t - step).clamp(-6.0, 6.0);
        if step.abs() < tol {
            converged = true;
            break;
        }
    }
    let temp = log_t.exp() as f32;
    if !temp.is_finite() || temp <= 0.0 {
        return Err(crate::kinded(
            crate::ErrorKind::NonFinite,
            "calibrate: temperature diverged",
        ));
    }
    Ok((
        Calibrator::Temperature { temperature: temp },
        iters,
        converged,
    ))
}

#[allow(clippy::too_many_arguments)]
fn fit_platt(
    logits: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    w_sum: f64,
    max_iter: u32,
    lr: f64,
    tol: f64,
    l2_reg: f64,
    check: &mut Check,
) -> Result<(Calibrator, u32, bool), String> {
    let mut a = 1.0f64;
    let mut b = 0.0f64;
    let mut converged = false;
    let mut iters = 0u32;

    for iter in 0..max_iter {
        check()?;
        iters = iter + 1;
        let mut g_a = l2_reg * a;
        let mut g_b = l2_reg * b;
        let mut h_aa = l2_reg + 1e-6;
        let mut h_ab = 0.0f64;
        let mut h_bb = l2_reg + 1e-6;

        for i in 0..logits.len() {
            let z = f64::from(logits[i]);
            let y = f64::from(labels[i]);
            let w = weights.map_or(1.0, |ws| f64::from(ws[i])) / w_sum;
            let p = sigmoid_f64(a * z + b);
            let r = p - y;
            let v = p * (1.0 - p);
            g_a += w * r * z;
            g_b += w * r;
            h_aa += w * v * z * z;
            h_ab += w * v * z;
            h_bb += w * v;
        }
        let det = h_aa * h_bb - h_ab * h_ab;
        if !det.is_finite() || det.abs() < 1e-18 {
            break;
        }
        let da = (h_bb * g_a - h_ab * g_b) / det;
        let db = (-h_ab * g_a + h_aa * g_b) / det;
        let step_a = (lr * da).clamp(-5.0, 5.0);
        let step_b = (lr * db).clamp(-5.0, 5.0);
        a -= step_a;
        b -= step_b;
        if step_a.abs().max(step_b.abs()) < tol {
            converged = true;
            break;
        }
    }
    let (scale, bias) = (a as f32, b as f32);
    if !scale.is_finite() || !bias.is_finite() {
        return Err(crate::kinded(
            crate::ErrorKind::NonFinite,
            "calibrate: platt parameters diverged",
        ));
    }
    Ok((Calibrator::Platt { scale, bias }, iters, converged))
}

fn fit_isotonic(
    logits: &[f32],
    labels: &[f32],
    weights: Option<&[f32]>,
    check: &mut Check,
) -> Result<(Calibrator, u32, bool), String> {
    check()?;
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&i, &j| logits[i].total_cmp(&logits[j]).then_with(|| i.cmp(&j)));

    // Pool Adjacent Violators Algorithm (PAVA).
    struct Block {
        x_sum: f64,
        y_sum: f64,
        w_sum: f64,
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(order.len());
    for (step, &idx) in order.iter().enumerate() {
        if step % 1024 == 0 {
            check()?;
        }
        let w = weights.map_or(1.0, |ws| f64::from(ws[idx]));
        if w == 0.0 {
            continue;
        }
        let x = f64::from(logits[idx]);
        let y = f64::from(labels[idx]);
        blocks.push(Block {
            x_sum: w * x,
            y_sum: w * y,
            w_sum: w,
        });
        while blocks.len() >= 2 {
            let n = blocks.len();
            let prev_val = blocks[n - 2].y_sum / blocks[n - 2].w_sum;
            let curr_val = blocks[n - 1].y_sum / blocks[n - 1].w_sum;
            if prev_val > curr_val {
                let last = blocks.pop().unwrap();
                let prev = blocks.last_mut().unwrap();
                prev.x_sum += last.x_sum;
                prev.y_sum += last.y_sum;
                prev.w_sum += last.w_sum;
            } else {
                break;
            }
        }
    }
    if blocks.is_empty() {
        return Err("calibrate: no positive-weight samples for isotonic fit".into());
    }
    let mut x_knots = Vec::with_capacity(blocks.len());
    let mut y_knots = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        let x = (blk.x_sum / blk.w_sum) as f32;
        let y = (blk.y_sum / blk.w_sum).clamp(0.0, 1.0) as f32;
        x_knots.push(x);
        y_knots.push(y);
    }
    Ok((Calibrator::Isotonic { x_knots, y_knots }, 1, true))
}

/// `OP_CALIBRATE_FIT`: `{cal_method, logits, labels, sample_weights?, cal_max_iter?, cal_lr?, cal_tol?, cal_l2_reg?, session_id?}`.
///
/// Pre-commit optimization polls `check()` between iterations; if `session_id`
/// is non-zero, the fitted calibrator is committed atomically to the session
/// without polling mid-commit.
pub fn calibrate_fit_request(bytes: &[u8], mut check: Check) -> Result<CalibrateFitOut, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let allowed = [
        field(tag::CAL_METHOD, Kind::U32),
        field(tag::LOGITS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::SAMPLE_WEIGHTS, Kind::F32s),
        field(tag::CAL_MAX_ITER, Kind::U32),
        field(tag::CAL_LR, Kind::F64),
        field(tag::CAL_TOL, Kind::F64),
        field(tag::CAL_L2_REG, Kind::F64),
        field(tag::SESSION_ID, Kind::U64),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let method = required(f.u32(tag::CAL_METHOD), tag::CAL_METHOD)?;
    let logits = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    let labels = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let weights = f.f32s(tag::SAMPLE_WEIGHTS);
    let max_iter = f.u32(tag::CAL_MAX_ITER).unwrap_or(200);
    if max_iter == 0 {
        return Err("calibrate_fit: max_iter must be > 0".into());
    }
    let lr = f.f64(tag::CAL_LR).unwrap_or(1.0);
    let tol = f.f64(tag::CAL_TOL).unwrap_or(1e-7);
    let l2_reg = f.f64(tag::CAL_L2_REG).unwrap_or(1e-4);
    if !lr.is_finite() || lr <= 0.0 {
        return Err("calibrate_fit: lr must be finite and > 0".into());
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err("calibrate_fit: tol must be finite and >= 0".into());
    }
    if !l2_reg.is_finite() || l2_reg < 0.0 {
        return Err("calibrate_fit: l2_reg must be finite and >= 0".into());
    }
    let session_id = f.u64(tag::SESSION_ID).unwrap_or(0);
    let w_sum = validate_cal_inputs(&logits, &labels, weights.as_deref())?;

    let raw_probs: Vec<f64> = logits.iter().map(|&z| sigmoid_f64(f64::from(z))).collect();
    let (nll_before, _, _) = compute_cal_metrics(&raw_probs, &labels, weights.as_deref());

    // Pre-commit fit on local candidate (polls `check` inside optimization).
    let (calibrator, iterations, converged) = match method {
        CAL_TEMPERATURE => fit_temperature(
            &logits,
            &labels,
            weights.as_deref(),
            w_sum,
            max_iter,
            lr,
            tol,
            l2_reg,
            &mut check,
        )?,
        CAL_PLATT => fit_platt(
            &logits,
            &labels,
            weights.as_deref(),
            w_sum,
            max_iter,
            lr,
            tol,
            l2_reg,
            &mut check,
        )?,
        CAL_ISOTONIC => fit_isotonic(&logits, &labels, weights.as_deref(), &mut check)?,
        other => return Err(format!("calibrate_fit: unknown method {other}")),
    };

    // Final pre-commit cancellation check before mutating any session state.
    check()?;

    let cal_probs: Vec<f64> = logits
        .iter()
        .map(|&z| f64::from(calibrator.score_one(z)))
        .collect();
    let (nll_after, brier_after, ece_after) =
        compute_cal_metrics(&cal_probs, &labels, weights.as_deref());

    // Commit phase (atomic, non-polling): attach calibrator to session if requested.
    if session_id != 0 {
        let session = session::require(session_id)?;
        let mut guard = session.lock_decision()?;
        on_decision!(&mut guard.engine, m => {
            if m.trainer.as_ref().is_some_and(|t| t.poisoned) {
                return Err(crate::kinded(
                    crate::ErrorKind::Poisoned,
                    "calibrate_fit: decision session is poisoned",
                ));
            }
            m.calibrator = Some(calibrator.clone());
        });
    }

    Ok(CalibrateFitOut {
        calibrator,
        nll_before,
        nll_after,
        brier_after,
        ece_after,
        iterations,
        converged,
    })
}

/// `OP_CALIBRATE_SCORE`: `{logits, session_id?, cal_method?, cal_params?}`.
/// Returns calibrated probabilities `[f32; N]`.
pub fn calibrate_score_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let allowed = [
        field(tag::LOGITS, Kind::F32s),
        field(tag::SESSION_ID, Kind::U64),
        field(tag::CAL_METHOD, Kind::U32),
        field(tag::CAL_PARAMS, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;
    let logits = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    if logits.is_empty() {
        return Err("calibrate_score: logits must be non-empty".into());
    }
    if !logits.iter().all(|v| v.is_finite()) {
        return Err(crate::kinded(
            crate::ErrorKind::NonFinite,
            "calibrate_score: non-finite logit",
        ));
    }
    let session_id = f.u64(tag::SESSION_ID).unwrap_or(0);
    let calibrator = if session_id != 0 {
        let session = session::require(session_id)?;
        let guard = session.lock_decision()?;
        on_decision!(&guard.engine, m => {
            m.calibrator.clone().ok_or_else(|| {
                "calibrate_score: session has no fitted calibrator; call FitCalibrator first"
                    .to_string()
            })?
        })
    } else {
        let method = required(f.u32(tag::CAL_METHOD), tag::CAL_METHOD)?;
        let params = required(f.f32s(tag::CAL_PARAMS), tag::CAL_PARAMS)?;
        Calibrator::from_params(method, &params)?
    };
    let mut out = Vec::with_capacity(logits.len() * 4);
    for (idx, &z) in logits.iter().enumerate() {
        if idx % 4096 == 0 {
            check()?;
        }
        out.extend_from_slice(&calibrator.score_one(z).to_le_bytes());
    }
    Ok(out)
}

// --- Dual-threshold solver ---

/// `OP_THRESHOLD_SOLVE`: `{probs, labels, sample_weights?, fp_cost?, fn_cost?, abstain_cost?, min_coverage?, max_abstain?, grid_steps?}`.
pub fn threshold_solve_request(bytes: &[u8], mut check: Check) -> Result<DualThresholdOut, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let allowed = [
        field(tag::PROBS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::SAMPLE_WEIGHTS, Kind::F32s),
        field(tag::FP_COST, Kind::F32),
        field(tag::FN_COST, Kind::F32),
        field(tag::ABSTAIN_COST, Kind::F32),
        field(tag::MIN_COVERAGE, Kind::F32),
        field(tag::MAX_ABSTAIN, Kind::F32),
        field(tag::GRID_STEPS, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let probs = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let labels = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let weights = f.f32s(tag::SAMPLE_WEIGHTS);
    let w_sum = validate_cal_inputs(&probs, &labels, weights.as_deref())?;
    for &p in &probs {
        if !(0.0..=1.0).contains(&p) {
            return Err("threshold_solve: probs must lie in [0, 1]".into());
        }
    }

    let fp_cost = f64::from(f.f32(tag::FP_COST).unwrap_or(1.0));
    let fn_cost = f64::from(f.f32(tag::FN_COST).unwrap_or(1.0));
    let abstain_cost = f64::from(f.f32(tag::ABSTAIN_COST).unwrap_or(0.25));
    let min_coverage = f64::from(f.f32(tag::MIN_COVERAGE).unwrap_or(0.0));
    let max_abstain = f64::from(f.f32(tag::MAX_ABSTAIN).unwrap_or(1.0));
    let grid_steps = f.u32(tag::GRID_STEPS).unwrap_or(100);

    if !fp_cost.is_finite() || fp_cost < 0.0 || !fn_cost.is_finite() || fn_cost < 0.0 {
        return Err("threshold_solve: fp_cost and fn_cost must be finite and >= 0".into());
    }
    if !abstain_cost.is_finite() || abstain_cost < 0.0 {
        return Err("threshold_solve: abstain_cost must be finite and >= 0".into());
    }
    if !min_coverage.is_finite() || !(0.0..=1.0).contains(&min_coverage) {
        return Err("threshold_solve: min_coverage must lie in [0, 1]".into());
    }
    if !max_abstain.is_finite() || !(0.0..=1.0).contains(&max_abstain) {
        return Err("threshold_solve: max_abstain must lie in [0, 1]".into());
    }
    if grid_steps == 0 || grid_steps > 2000 {
        return Err("threshold_solve: grid_steps must be in 1..=2000".into());
    }

    // Build sorted candidate threshold grid in [0, 1].
    let mut grid = Vec::with_capacity(grid_steps as usize + 1);
    for i in 0..=grid_steps {
        grid.push(f64::from(i) / f64::from(grid_steps));
    }
    let total_pos: f64 = labels
        .iter()
        .enumerate()
        .filter(|&(_, &y)| y >= 0.5)
        .map(|(idx, _)| weights.as_deref().map_or(1.0, |ws| f64::from(ws[idx])))
        .sum();

    let mut best: Option<DualThresholdOut> = None;
    for (li, &low) in grid.iter().enumerate() {
        check()?;
        for &high in &grid[li..] {
            let mut tp = 0u64;
            let mut fp = 0u64;
            let mut tn = 0u64;
            let mut fn_c = 0u64;
            let mut abstained = 0u64;

            let mut w_tp = 0.0f64;
            let mut w_fp = 0.0f64;
            let mut w_tn = 0.0f64;
            let mut w_fn = 0.0f64;
            let mut w_abs = 0.0f64;

            for i in 0..probs.len() {
                let p = f64::from(probs[i]);
                let pos = labels[i] >= 0.5;
                let w = weights.as_deref().map_or(1.0, |ws| f64::from(ws[i]));
                if p >= high {
                    if pos {
                        tp += 1;
                        w_tp += w;
                    } else {
                        fp += 1;
                        w_fp += w;
                    }
                } else if p <= low {
                    if pos {
                        fn_c += 1;
                        w_fn += w;
                    } else {
                        tn += 1;
                        w_tn += w;
                    }
                } else {
                    abstained += 1;
                    w_abs += w;
                }
            }

            let abstain_rate = w_abs / w_sum;
            let coverage = 1.0 - abstain_rate;
            if coverage + 1e-9 < min_coverage || abstain_rate - 1e-9 > max_abstain {
                continue;
            }
            let expected_cost = (w_fp * fp_cost + w_fn * fn_cost + w_abs * abstain_cost) / w_sum;
            let pred_pos = w_tp + w_fp;
            let precision = if pred_pos > 0.0 { w_tp / pred_pos } else { 1.0 };
            let recall = if total_pos > 0.0 {
                w_tp / total_pos
            } else {
                1.0
            };
            let covered_w = w_tp + w_fp + w_tn + w_fn;
            let accuracy_covered = if covered_w > 0.0 {
                (w_tp + w_tn) / covered_w
            } else {
                1.0
            };

            let cand = DualThresholdOut {
                low_threshold: low as f32,
                high_threshold: high as f32,
                expected_cost: expected_cost as f32,
                coverage: coverage as f32,
                abstain_rate: abstain_rate as f32,
                precision: precision as f32,
                recall: recall as f32,
                accuracy_covered: accuracy_covered as f32,
                tp,
                fp,
                tn,
                fn_count: fn_c,
                abstained,
            };

            let better = match best {
                None => true,
                Some(prev) => {
                    cand.expected_cost < prev.expected_cost
                        || (cand.expected_cost == prev.expected_cost
                            && cand.coverage > prev.coverage)
                }
            };
            if better {
                best = Some(cand);
            }
        }
    }

    best.ok_or_else(|| {
        "threshold_solve: no (low, high) threshold pair satisfies min_coverage and max_abstain"
            .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use ojas_device::MemoryPressure;

    use crate::engine::{
        self, OP_CALIBRATE_FIT, OP_CALIBRATE_SCORE, OP_DECISION_NEW, OP_DECISION_RESUME,
        OP_DECISION_SAVE, OP_DECISION_SCORE, OP_DECISION_TRAIN_OPEN, OP_DECISION_TRAIN_STEP,
        OP_FREE, OP_THRESHOLD_SOLVE,
    };
    use crate::load::{DEVICE_CPU, DEVICE_CUDA, DEVICE_WGPU};
    use crate::wire::Writer;

    const NUMERICS_FAST: u32 = 0;
    const NUMERICS_EXACT: u32 = 1;

    fn never() -> Check {
        Box::new(|| Ok(()))
    }

    fn with_id(id: u64, tlv: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + tlv.len());
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(tlv);
        out
    }

    fn parse_f32_slice(bytes: &[u8]) -> Vec<f32> {
        assert_eq!(bytes.len() % 4, 0);
        Reader::new(bytes).f32s(bytes.len() / 4).expect("f32 slice")
    }

    fn make_synthetic_dataset(n: usize, in_dim: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = Vec::with_capacity(n * in_dim);
        let mut y = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            let pos = i % 2 == 0;
            let sign = if pos { 1.0f32 } else { -1.0f32 };
            for d in 0..in_dim {
                let jitter = ((i * 31 + d * 17) % 13) as f32 * 0.05 - 0.3;
                x.push(sign * (1.2 + 0.1 * d as f32) + jitter);
            }
            y.push(if pos { 1.0 } else { 0.0 });
            w.push(if pos { 1.2 } else { 1.0 });
        }
        (x, y, w)
    }

    fn free_session(id: u64) {
        let _ = session::try_free(id);
    }

    #[test]
    fn decision_end_to_end_training_scoring_calibration_and_thresholds() {
        let tmp = std::env::temp_dir().join(format!(
            "ojas_decision_e2e_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        session::set_model_root(tmp.to_str().unwrap()).expect("set root");

        let new_req = Writer::default()
            .u32(tag::INPUT_DIM, 4)
            .u32s(tag::HIDDEN_DIMS, &[8])
            .u32(tag::ACTIVATION, ACTIVATION_RELU)
            .u32(tag::USE_LAYER_NORM, 1)
            .u64(tag::SEED, 42)
            .u32(tag::DEVICE, DEVICE_CPU)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 64 << 20)
            .finish();
        let sess = new_request(&new_req, never()).expect("decision new");
        let id = sess.id;

        let open_tlv = Writer::default()
            .u32(tag::OPTIMIZER, OPTIMIZER_ADAMW)
            .f64(tag::LR, 0.05)
            .f64(tag::WEIGHT_DECAY, 0.001)
            .f64(tag::BETA1, 0.9)
            .f64(tag::BETA2, 0.999)
            .f64(tag::EPS, 1e-8)
            .f32(tag::GRAD_CLIP, 1.0)
            .f32(tag::POS_WEIGHT, 1.0)
            .finish();
        train_open_request(&with_id(id, &open_tlv), never()).expect("train open");

        let (x, y, w) = make_synthetic_dataset(32, 4);
        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step_idx in 0..15 {
            let step_tlv = Writer::default()
                .u32(tag::SAMPLES, 32)
                .f32s(tag::FEATURES, &x)
                .f32s(tag::LABELS, &y)
                .f32s(tag::SAMPLE_WEIGHTS, &w)
                .finish();
            let out = train_step_request(&with_id(id, &step_tlv), never()).expect("step");
            assert!(out.loss.is_finite());
            assert!(out.grad_norm.is_finite());
            assert_eq!(out.step, (step_idx + 1) as u64);
            assert_eq!(out.samples, 32);
            if step_idx == 0 {
                first_loss = out.loss;
            }
            last_loss = out.loss;
        }
        assert!(
            last_loss < first_loss,
            "expected loss to decrease: first={first_loss}, last={last_loss}"
        );

        let score_tlv = Writer::default()
            .u32(tag::SAMPLES, 32)
            .f32s(tag::FEATURES, &x)
            .finish();
        let score_reply = score_request(&with_id(id, &score_tlv), never()).expect("score");
        let logits = parse_f32_slice(&score_reply);
        assert_eq!(logits.len(), 32);
        let pos_mean: f32 = logits.iter().step_by(2).sum::<f32>() / 16.0;
        let neg_mean: f32 = logits.iter().skip(1).step_by(2).sum::<f32>() / 16.0;
        assert!(
            pos_mean > neg_mean,
            "expected positive logits > negative logits: pos={pos_mean}, neg={neg_mean}"
        );

        // Fit and score all three calibration methods.
        for method in [CAL_TEMPERATURE, CAL_PLATT, CAL_ISOTONIC] {
            let fit_req = Writer::default()
                .u64(tag::SESSION_ID, id)
                .u32(tag::CAL_METHOD, method)
                .f32s(tag::LOGITS, &logits)
                .f32s(tag::LABELS, &y)
                .f32s(tag::SAMPLE_WEIGHTS, &w)
                .u32(tag::CAL_MAX_ITER, 200)
                .f64(tag::CAL_LR, 0.05)
                .f64(tag::CAL_TOL, 1e-6)
                .f64(tag::CAL_L2_REG, 1e-4)
                .finish();
            let fit_out = calibrate_fit_request(&fit_req, never()).expect("cal fit");
            assert_eq!(fit_out.calibrator.method_code(), method);
            assert!(fit_out.nll_before.is_finite() && fit_out.nll_after.is_finite());
            assert!(
                fit_out.nll_after <= fit_out.nll_before + 1e-4,
                "method {method}: nll_after={} > nll_before={}",
                fit_out.nll_after,
                fit_out.nll_before
            );
            let params = fit_out.calibrator.to_params();
            assert!(!params.is_empty());

            // Score using session's attached calibrator.
            let cscore_req = Writer::default()
                .u64(tag::SESSION_ID, id)
                .f32s(tag::LOGITS, &logits)
                .finish();
            let probs = parse_f32_slice(&calibrate_score_request(&cscore_req, never()).unwrap());
            assert_eq!(probs.len(), 32);
            assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));

            // Score statelessly with explicit params and verify exact match.
            let stateless_req = Writer::default()
                .u32(tag::CAL_METHOD, method)
                .f32s(tag::CAL_PARAMS, &params)
                .f32s(tag::LOGITS, &logits)
                .finish();
            let stateless_probs =
                parse_f32_slice(&calibrate_score_request(&stateless_req, never()).unwrap());
            assert_eq!(probs, stateless_probs);
        }

        // Solve dual thresholds on calibrated probabilities.
        let cscore_req = Writer::default()
            .u64(tag::SESSION_ID, id)
            .f32s(tag::LOGITS, &logits)
            .finish();
        let probs = parse_f32_slice(&calibrate_score_request(&cscore_req, never()).unwrap());
        let thr_req = Writer::default()
            .f32s(tag::PROBS, &probs)
            .f32s(tag::LABELS, &y)
            .f32s(tag::SAMPLE_WEIGHTS, &w)
            .f32(tag::FP_COST, 2.0)
            .f32(tag::FN_COST, 3.0)
            .f32(tag::ABSTAIN_COST, 0.25)
            .f32(tag::MIN_COVERAGE, 0.6)
            .f32(tag::MAX_ABSTAIN, 0.4)
            .u32(tag::GRID_STEPS, 50)
            .finish();
        let thr = threshold_solve_request(&thr_req, never()).expect("threshold solve");
        assert!(
            thr.low_threshold <= thr.high_threshold,
            "low={} > high={}",
            thr.low_threshold,
            thr.high_threshold
        );
        assert!(thr.expected_cost.is_finite());
        assert!(thr.coverage >= 0.6 - 1e-6, "coverage={}", thr.coverage);
        assert!(
            thr.abstain_rate <= 0.4 + 1e-6,
            "abstain_rate={}",
            thr.abstain_rate
        );

        // Save checkpoint, free session, resume, and verify bit-identical logits and probs.
        let save_req = with_id(id, b"ckpt1");
        save_request(&save_req, never()).expect("save");
        free_session(id);

        let resume_req = Writer::default()
            .str(tag::PATH, "ckpt1")
            .u32(tag::DEVICE, DEVICE_CPU)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 64 << 20)
            .finish();
        let resumed = resume_request(&resume_req, never()).expect("resume");
        let resumed_id = resumed.id;

        let logits2 =
            parse_f32_slice(&score_request(&with_id(resumed_id, &score_tlv), never()).unwrap());
        assert_eq!(logits, logits2, "resumed logits must match bit-for-bit");

        let cscore_req2 = Writer::default()
            .u64(tag::SESSION_ID, resumed_id)
            .f32s(tag::LOGITS, &logits2)
            .finish();
        let probs2 = parse_f32_slice(&calibrate_score_request(&cscore_req2, never()).unwrap());
        assert_eq!(probs, probs2, "resumed calibrator must match bit-for-bit");

        free_session(resumed_id);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn decision_exact_numerics_is_bit_identical_and_gpu_fails_closed() {
        let make_model = |seed: u64| {
            let req = Writer::default()
                .u32(tag::INPUT_DIM, 4)
                .u32s(tag::HIDDEN_DIMS, &[6])
                .u32(tag::ACTIVATION, ACTIVATION_GELU)
                .u64(tag::SEED, seed)
                .u32(tag::DEVICE, DEVICE_CPU)
                .u32(tag::NUMERICS, NUMERICS_EXACT)
                .u64(tag::BUDGET, 32 << 20)
                .finish();
            new_request(&req, never()).unwrap().id
        };
        let a = make_model(777);
        let b = make_model(777);
        let (x, y, w) = make_synthetic_dataset(16, 4);
        for id in [a, b] {
            let open_tlv = Writer::default()
                .u32(tag::OPTIMIZER, OPTIMIZER_SGD)
                .f64(tag::LR, 0.05)
                .f64(tag::MOMENTUM, 0.9)
                .finish();
            train_open_request(&with_id(id, &open_tlv), never()).unwrap();
            let step_tlv = Writer::default()
                .u32(tag::SAMPLES, 16)
                .f32s(tag::FEATURES, &x)
                .f32s(tag::LABELS, &y)
                .f32s(tag::SAMPLE_WEIGHTS, &w)
                .finish();
            train_step_request(&with_id(id, &step_tlv), never()).unwrap();
        }
        let score = |id| {
            let tlv = Writer::default()
                .u32(tag::SAMPLES, 16)
                .f32s(tag::FEATURES, &x)
                .finish();
            parse_f32_slice(&score_request(&with_id(id, &tlv), never()).unwrap())
        };
        assert_eq!(score(a), score(b), "Numerics::Exact must be bit-identical");
        free_session(a);
        free_session(b);

        // GPU (wgpu) + Numerics::Exact must fail closed with unsupported_numerics.
        let req = Writer::default()
            .u32(tag::INPUT_DIM, 4)
            .u32(tag::DEVICE, DEVICE_WGPU)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 32 << 20)
            .finish();
        let err = new_request(&req, never()).unwrap_err();
        assert!(
            err.contains("REFUSAL[") && err.contains("reason=unsupported_numerics"),
            "wgpu with Numerics::Exact must fail closed, got: {err}"
        );

        // CUDA + Numerics::Fast must fail closed without a registered provider.
        let _ = crate::external::unregister_external_device_provider(DEVICE_CUDA);
        let req = Writer::default()
            .u32(tag::INPUT_DIM, 4)
            .u32(tag::DEVICE, DEVICE_CUDA)
            .u32(tag::NUMERICS, NUMERICS_FAST)
            .u64(tag::BUDGET, 32 << 20)
            .finish();
        let err = new_request(&req, never()).unwrap_err();
        assert!(
            err.contains("REFUSAL[") && err.contains("device=cuda"),
            "CUDA without provider must fail closed, got: {err}"
        );

        // CUDA + Numerics::Exact with a registered provider must also fail closed
        // with unsupported_numerics.
        struct DummyCuda;
        impl crate::external::ExternalDeviceProvider for DummyCuda {
            fn open(
                &self,
                budget: Budget,
            ) -> Result<Arc<dyn Backend + Send + Sync>, ojas_device::DeviceError> {
                Ok(Arc::new(CpuBackend::new(budget)))
            }
        }
        crate::external::register_external_device_provider(DEVICE_CUDA, Arc::new(DummyCuda))
            .expect("register dummy cuda");
        let req = Writer::default()
            .u32(tag::INPUT_DIM, 4)
            .u32(tag::DEVICE, DEVICE_CUDA)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 32 << 20)
            .finish();
        let cuda_exact_err = new_request(&req, never()).unwrap_err();
        let _ = crate::external::unregister_external_device_provider(DEVICE_CUDA);
        assert!(
            cuda_exact_err.contains("REFUSAL[")
                && cuda_exact_err.contains("reason=unsupported_numerics"),
            "CUDA with Numerics::Exact must fail closed with unsupported_numerics, got: {cuda_exact_err}"
        );
    }

    #[test]
    fn decision_allocating_ops_refused_under_critical_pressure() {
        let allocating = [
            OP_DECISION_NEW,
            OP_DECISION_TRAIN_OPEN,
            OP_DECISION_TRAIN_STEP,
            OP_DECISION_SCORE,
            OP_DECISION_RESUME,
            OP_CALIBRATE_FIT,
            OP_CALIBRATE_SCORE,
            OP_THRESHOLD_SOLVE,
        ];
        for op in allocating {
            assert!(
                engine::admit(op, MemoryPressure::Critical).is_err(),
                "allocating op {op} must be refused under critical memory pressure"
            );
        }
        assert!(
            engine::admit(OP_DECISION_SAVE, MemoryPressure::Critical).is_ok(),
            "OP_DECISION_SAVE must remain admitted under critical memory pressure"
        );
        assert!(
            engine::admit(OP_FREE, MemoryPressure::Critical).is_ok(),
            "OP_FREE must remain admitted under critical memory pressure"
        );
    }

    #[test]
    fn decision_step_cancelled_pre_commit_leaves_model_unchanged() {
        let new_req = Writer::default()
            .u32(tag::INPUT_DIM, 4)
            .u32s(tag::HIDDEN_DIMS, &[6])
            .u64(tag::SEED, 99)
            .u32(tag::DEVICE, DEVICE_CPU)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 32 << 20)
            .finish();
        let id = new_request(&new_req, never()).unwrap().id;
        let open_tlv = Writer::default()
            .u32(tag::OPTIMIZER, OPTIMIZER_ADAM)
            .f64(tag::LR, 0.05)
            .finish();
        train_open_request(&with_id(id, &open_tlv), never()).unwrap();

        let (x, y, w) = make_synthetic_dataset(16, 4);
        let score_tlv = Writer::default()
            .u32(tag::SAMPLES, 16)
            .f32s(tag::FEATURES, &x)
            .finish();
        let baseline_logits =
            parse_f32_slice(&score_request(&with_id(id, &score_tlv), never()).unwrap());

        // Cancel on the 3rd check call (during pre-commit forward/backward).
        let fired = Arc::new(AtomicBool::new(false));
        let counter = Arc::new(AtomicUsize::new(0));
        let fired_c = Arc::clone(&fired);
        let counter_c = Arc::clone(&counter);
        let check: Check = Box::new(move || {
            let n = counter_c.fetch_add(1, Ordering::SeqCst);
            if n >= 2 {
                fired_c.store(true, Ordering::SeqCst);
                Err("cancelled: test".to_string())
            } else {
                Ok(())
            }
        });
        let step_tlv = Writer::default()
            .u32(tag::SAMPLES, 16)
            .f32s(tag::FEATURES, &x)
            .f32s(tag::LABELS, &y)
            .f32s(tag::SAMPLE_WEIGHTS, &w)
            .finish();
        let err = train_step_request(&with_id(id, &step_tlv), check).unwrap_err();
        assert!(err.contains("cancelled"), "expected cancelled, got: {err}");
        assert!(fired.load(Ordering::SeqCst));

        // Weights must be untouched and model must not be poisoned.
        let after_cancel_logits =
            parse_f32_slice(&score_request(&with_id(id, &score_tlv), never()).unwrap());
        assert_eq!(baseline_logits, after_cancel_logits);

        // Subsequent uncancelled step must succeed as step 1 (not poisoned).
        let step_out = train_step_request(&with_id(id, &step_tlv), never()).unwrap();
        assert_eq!(step_out.step, 1);
        assert_eq!(step_out.samples, 16);

        // Pre-commit cancel during calibration fit must not attach a calibrator.
        let cal_req = Writer::default()
            .u64(tag::SESSION_ID, id)
            .u32(tag::CAL_METHOD, CAL_PLATT)
            .f32s(tag::LOGITS, &after_cancel_logits)
            .f32s(tag::LABELS, &y)
            .finish();
        let cal_err = calibrate_fit_request(&cal_req, Box::new(|| Err("cancelled: test".into())))
            .unwrap_err();
        assert!(cal_err.contains("cancelled"), "{cal_err}");
        let score_cal_req = Writer::default()
            .u64(tag::SESSION_ID, id)
            .f32s(tag::LOGITS, &after_cancel_logits)
            .finish();
        let no_cal = calibrate_score_request(&score_cal_req, never()).unwrap_err();
        assert!(
            no_cal.contains("no fitted calibrator"),
            "cancelled fit must not commit calibrator: {no_cal}"
        );

        free_session(id);
    }

    #[test]
    fn decision_large_batch_over_4096_bytes_transfers_cleanly() {
        let new_req = Writer::default()
            .u32(tag::INPUT_DIM, 8)
            .u32s(tag::HIDDEN_DIMS, &[16])
            .u64(tag::SEED, 123)
            .u32(tag::DEVICE, DEVICE_CPU)
            .u32(tag::NUMERICS, NUMERICS_EXACT)
            .u64(tag::BUDGET, 64 << 20)
            .finish();
        let id = new_request(&new_req, never()).unwrap().id;

        // 1200 samples x 8 features = 38,400 bytes input; 1200 logits = 4,800 bytes reply (> 4096).
        let (x, _, _) = make_synthetic_dataset(1200, 8);
        let score_tlv = Writer::default()
            .u32(tag::SAMPLES, 1200)
            .f32s(tag::FEATURES, &x)
            .finish();
        let score_req = with_id(id, &score_tlv);
        assert!(score_req.len() > 4096);
        let score_reply = score_request(&score_req, never()).expect("large score");
        assert!(score_reply.len() > 4096);
        let logits = parse_f32_slice(&score_reply);
        assert_eq!(logits.len(), 1200);
        assert!(logits.iter().all(|v| v.is_finite()));

        free_session(id);
    }
}
