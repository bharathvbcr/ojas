//! Binary decision scoring, BCE-with-logits training, post-hoc probability
//! calibration, and dual-threshold selective classification over the Gusset
//! TLV boundary.
//!
//! - Uses [`ojas_nn::BinaryDecisionHead`] for the binary readout layer and
//!   [`ojas_core::BackendModule::bce_with_logits_with_opts_forward`] /
//!   [`ojas_core::BackendModule::bce_with_logits_with_opts_backward`] for
//!   device-backed BCE loss and gradients under [`crate::gate::Gated`]
//!   phase-aware cancellation.
//! - Delegates calibration fitting, scoring, diagnostics, and dual-threshold
//!   solving/evaluation directly to [`ojas_calibrate`].
//! - Enforces CPU-only `Numerics::Exact` and fail-closed `DeviceCUDA` placement
//!   via [`crate::load::placement`].

use std::path::Path;
use std::sync::Arc;

use ojas_calibrate::{
    BinningStrategy, CalibrationReport, Calibrator, DecisionOutcome, DualThresholdObjective,
    DualThresholdPolicy, DualThresholdSolver, IsotonicCalibrator, PlattConfig, PlattScaler,
    RiskCoveragePoint, TemperatureConfig, TemperatureScaler,
};
use ojas_core::{
    AdamWConfig, Backend, BceOpts, Budget, DType, LossReduction, OjasError, SgdConfig, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_infer::SplitMix64;
use ojas_io::{
    encode_safetensors, open_nofollow, parse_json, replace_dir_with_if, IoError, JsonObj,
    JsonValue, SafeTensors, StDtype, TensorOut,
};
use ojas_nn::{BinaryDecisionHead, Eval, Module, ParamStore};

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
/// Optimizer code: coupled Adam (`weight_decay = 0.0` via `adamw_step`).
pub const OPTIMIZER_ADAM: u32 = 1;
/// Optimizer code: SGD (with optional momentum).
pub const OPTIMIZER_SGD: u32 = 2;

/// Calibration method code: single-parameter temperature scaling.
pub const CAL_TEMPERATURE: u32 = 0;
/// Calibration method code: affine Platt scaling (`sigmoid(slope * z + intercept)`).
pub const CAL_PLATT: u32 = 1;
/// Calibration method code: non-parametric isotonic regression (PAVA).
pub const CAL_ISOTONIC: u32 = 2;

/// Reliability diagram binning strategy: uniform-width bins.
pub const BIN_FIXED_WIDTH: u32 = 0;
/// Reliability diagram binning strategy: equal-mass quantile bins.
pub const BIN_EQUAL_MASS: u32 = 1;

/// Wire code for [`DecisionOutcome::Negative`].
pub const OUTCOME_NEGATIVE: u8 = 0;
/// Wire code for [`DecisionOutcome::Abstain`].
pub const OUTCOME_ABSTAIN: u8 = 1;
/// Wire code for [`DecisionOutcome::Positive`].
pub const OUTCOME_POSITIVE: u8 = 2;

/// Bytes of a `DECISION_TRAIN_STEP` reply (`loss: f32, grad_norm: f32, lr: f64, step: u64, samples: u64`).
pub const DECISION_STEP_RESULT_BYTES: usize = 32;

/// Bytes of an encoded [`RiskCoveragePoint`] (6 `f64` + 4 `u64`).
pub const RISK_COVERAGE_POINT_BYTES: usize = 80;

const DECISION_CKPT_FILE: &str = "decision.safetensors";
const DECISION_META_KEY: &str = "ojas.decision";
const LAYER_NORM_EPS: f32 = 1e-5;
const MAX_INPUT_DIM: usize = 65_536;
const MAX_HIDDEN_LAYERS: usize = 16;
const MAX_HIDDEN_DIM: usize = 65_536;
const DEFAULT_CALIBRATE_BUDGET_BYTES: u64 = 64 << 20;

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
    /// Decoupled AdamW (`BackendOptim::adamw_step`).
    AdamW,
    /// Adam (`BackendOptim::adamw_step` with `weight_decay = 0.0`).
    Adam,
    /// SGD (`BackendOptim::sgd_step`).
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
}

/// Architecture specification for a binary decision MLP / linear model whose
/// readout layer is an [`ojas_nn::BinaryDecisionHead`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionSpec {
    /// Number of input features per sample.
    pub input_dim: usize,
    /// Hidden layer widths (empty = linear [`BinaryDecisionHead`] `[input_dim -> 1]`).
    pub hidden_dims: Vec<usize>,
    /// Activation applied after each hidden layer.
    pub activation: DecisionActivation,
    /// Whether to apply LayerNorm before activation on each hidden layer.
    pub use_layer_norm: bool,
    /// Whether linear projections include a bias term (default `true`).
    pub use_bias: bool,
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

    fn hidden_shapes(&self) -> Vec<(usize, usize)> {
        let mut shapes = Vec::with_capacity(self.hidden_dims.len());
        let mut prev = self.input_dim;
        for &h in &self.hidden_dims {
            shapes.push((prev, h));
            prev = h;
        }
        shapes
    }

    fn readout_in_dim(&self) -> usize {
        self.hidden_dims.last().copied().unwrap_or(self.input_dim)
    }

    fn tensor_count(&self) -> Result<u32, String> {
        let mut count = 0usize;
        for _ in &self.hidden_dims {
            count += 1; // weight
            if self.use_bias {
                count += 1;
            }
            if self.use_layer_norm {
                count += 2; // ln_weight + ln_bias
            }
        }
        // BinaryDecisionHead readout
        count += 1;
        if self.use_bias {
            count += 1;
        }
        u32::try_from(count).map_err(|_| "decision: parameter tensor count overflows u32".into())
    }

    fn param_bytes(&self) -> Result<u64, String> {
        let mut elems = 0u64;
        for (in_d, out_d) in self.hidden_shapes() {
            let w = (out_d as u64)
                .checked_mul(in_d as u64)
                .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            elems = elems
                .checked_add(w)
                .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            if self.use_bias {
                elems = elems
                    .checked_add(out_d as u64)
                    .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            }
            if self.use_layer_norm {
                elems = elems
                    .checked_add(2u64.saturating_mul(out_d as u64))
                    .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
            }
        }
        let head_in = self.readout_in_dim() as u64;
        elems = elems
            .checked_add(head_in)
            .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
        if self.use_bias {
            elems = elems
                .checked_add(1)
                .ok_or_else(|| "decision: parameter element count overflows".to_string())?;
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

struct HiddenLayer {
    weight: Tensor,
    bias: Option<Tensor>,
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

/// Device-resident binary decision model (hidden layers + [`BinaryDecisionHead`])
/// with optional BCE trainer and attached [`ojas_calibrate::Calibrator`].
pub struct DecisionModel<B: Backend> {
    backend: B,
    spec: DecisionSpec,
    hidden: Vec<HiddenLayer>,
    head: BinaryDecisionHead,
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

/// Output of one binary BCE training step.
#[derive(Clone, Copy, Debug)]
pub struct DecisionStepOut {
    /// Mean BCE-with-logits loss.
    pub loss: f32,
    /// Pre-clip global L2 gradient norm.
    pub grad_norm: f32,
    /// Learning rate used for the step.
    pub lr: f64,
    /// Completed step count.
    pub step: u64,
    /// Number of samples in this step.
    pub samples: u64,
}

impl DecisionStepOut {
    /// Encode into the 32-byte wire representation.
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

fn init_linear_weight(
    out_dim: usize,
    in_dim: usize,
    rng: &mut SplitMix64,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    let scale = (2.0 / (in_dim as f64)).sqrt() as f32;
    let n = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| OjasError::Shape {
            op: "decision_init",
            detail: "weight element count overflows".into(),
        })?;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (rng.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        vals.push(((u * 2.0 - 1.0) as f32) * scale);
    }
    Tensor::from_f32(&vals, &[out_dim, in_dim], budget)
}

impl<B: Backend + Clone> DecisionModel<B> {
    fn build_fresh(backend: B, spec: DecisionSpec, seed: u64) -> Result<Self, OjasError> {
        let budget = backend.budget().clone();
        let mut rng = SplitMix64::new(seed);
        let mut hidden = Vec::with_capacity(spec.hidden_dims.len());
        for (in_d, out_d) in spec.hidden_shapes() {
            let w_host = init_linear_weight(out_d, in_d, &mut rng, &budget)?;
            let weight = backend.upload(&w_host)?;
            let bias = if spec.use_bias {
                Some(backend.upload(&Tensor::zeros(&[out_d], DType::F32, &budget)?)?)
            } else {
                None
            };
            let (ln_weight, ln_bias) = if spec.use_layer_norm {
                let lw = Tensor::from_f32(&vec![1.0f32; out_d], &[out_d], &budget)?;
                let lb = Tensor::zeros(&[out_d], DType::F32, &budget)?;
                (Some(backend.upload(&lw)?), Some(backend.upload(&lb)?))
            } else {
                (None, None)
            };
            hidden.push(HiddenLayer {
                weight,
                bias,
                ln_weight,
                ln_bias,
            });
        }

        let mut store = ParamStore::new();
        let head = BinaryDecisionHead::new(
            "decision.head",
            spec.readout_in_dim(),
            spec.use_bias,
            None,
            seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            &budget,
            &mut store,
        )?;
        store.to_device(&backend)?;

        Ok(Self {
            backend,
            spec,
            hidden,
            head,
            trainer: None,
            calibrator: None,
        })
    }

    fn param_count(&self) -> usize {
        let mut n = 0;
        for l in &self.hidden {
            n += 1;
            if l.bias.is_some() {
                n += 1;
            }
            if l.ln_weight.is_some() {
                n += 2;
            }
        }
        n += 1;
        if self.head.projection.bias.is_some() {
            n += 1;
        }
        n
    }

    fn apply_optimizer_step(
        &mut self,
        idx: usize,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: Option<&mut Tensor>,
        next_step: u64,
        cfg: DecisionTrainConfig,
    ) -> Result<(), OjasError> {
        let backend = self.backend.clone();
        let run = |param: &mut Tensor| -> Result<(), OjasError> {
            match cfg.optimizer {
                DecisionOptimizer::AdamW | DecisionOptimizer::Adam => {
                    let wd = if matches!(cfg.optimizer, DecisionOptimizer::AdamW) {
                        cfg.weight_decay
                    } else {
                        0.0
                    };
                    let adam_cfg = AdamWConfig {
                        lr: cfg.lr,
                        beta1: cfg.beta1,
                        beta2: cfg.beta2,
                        eps: cfg.eps,
                        weight_decay: wd,
                        grad_scale: 1.0,
                    };
                    backend.adamw_step(
                        param,
                        grad,
                        moment1,
                        moment2.expect("adam/adamw has moment2"),
                        next_step,
                        adam_cfg,
                    )
                }
                DecisionOptimizer::Sgd => {
                    let sgd_cfg = SgdConfig {
                        lr: cfg.lr,
                        momentum: cfg.momentum,
                        weight_decay: cfg.weight_decay,
                        nesterov: false,
                        dampening: 0.0,
                    };
                    let mom = if cfg.momentum > 0.0 {
                        Some(moment1)
                    } else {
                        None
                    };
                    backend.sgd_step(param, grad, mom, next_step, sgd_cfg)
                }
            }
        };

        let mut cursor = 0usize;
        for l in &mut self.hidden {
            if cursor == idx {
                return run(&mut l.weight);
            }
            cursor += 1;
            if let Some(ref mut b) = l.bias {
                if cursor == idx {
                    return run(b);
                }
                cursor += 1;
            }
            if let Some(ref mut lw) = l.ln_weight {
                if cursor == idx {
                    return run(lw);
                }
                cursor += 1;
            }
            if let Some(ref mut lb) = l.ln_bias {
                if cursor == idx {
                    return run(lb);
                }
                cursor += 1;
            }
        }
        if cursor == idx {
            return self.head.projection.weight.with_tensor_mut(run);
        }
        cursor += 1;
        if let Some(ref b) = self.head.projection.bias {
            if cursor == idx {
                return b.with_tensor_mut(run);
            }
        }
        unreachable!("parameter index {idx} out of range")
    }

    fn open_trainer(&mut self, cfg: DecisionTrainConfig) -> Result<(), OjasError> {
        let budget = self.backend.budget().clone();
        let n_params = self.param_count();
        let mut moment1 = Vec::with_capacity(n_params);
        let mut moment2 = Vec::with_capacity(n_params);
        let shapes: Vec<Vec<usize>> = {
            let mut s = Vec::with_capacity(n_params);
            for l in &self.hidden {
                s.push(l.weight.shape().to_vec());
                if let Some(ref b) = l.bias {
                    s.push(b.shape().to_vec());
                }
                if let Some(ref lw) = l.ln_weight {
                    s.push(lw.shape().to_vec());
                }
                if let Some(ref lb) = l.ln_bias {
                    s.push(lb.shape().to_vec());
                }
            }
            s.push(self.head.projection.weight.shape().to_vec());
            if let Some(ref b) = self.head.projection.bias {
                s.push(b.shape().to_vec());
            }
            s
        };
        for sh in shapes {
            let z1 = self
                .backend
                .upload(&Tensor::zeros(&sh, DType::F32, &budget)?)?;
            moment1.push(z1);
            if !matches!(cfg.optimizer, DecisionOptimizer::Sgd) {
                let z2 = self
                    .backend
                    .upload(&Tensor::zeros(&sh, DType::F32, &budget)?)?;
                moment2.push(z2);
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

    fn forward_hidden_eval(&self, x: Tensor) -> Result<Tensor, OjasError> {
        let mut h = x;
        for layer in &self.hidden {
            h = if let Some(ref b) = layer.bias {
                self.backend.linear_bias_forward(&h, &layer.weight, b)?
            } else {
                self.backend.linear_forward(&h, &layer.weight)?
            };
            if let (Some(ref lw), Some(ref lb)) = (&layer.ln_weight, &layer.ln_bias) {
                h = self
                    .backend
                    .layer_norm_forward(&h, lw, lb, LAYER_NORM_EPS)?;
            }
            h = match self.spec.activation {
                DecisionActivation::Relu => self.backend.relu_forward(&h)?,
                DecisionActivation::Gelu => self.backend.gelu_erf_forward(&h)?,
                DecisionActivation::Tanh => self.backend.tanh_forward(&h)?,
            };
        }
        Ok(h)
    }

    fn score_logits(&self, samples: usize, features: &[f32]) -> Result<Vec<f32>, OjasError> {
        let budget = self.backend.budget().clone();
        let x_host = Tensor::from_f32(features, &[samples, self.spec.input_dim], &budget)?;
        let x = self.backend.upload(&x_host)?;
        let h = self.forward_hidden_eval(x)?;
        let mut eval = Eval::new(self.backend.clone());
        let logits_dev = self.head.forward(&mut eval, h)?;
        let logits_host = self.backend.download(&logits_dev)?;
        logits_host.to_f32_vec()
    }

    fn train_step(
        &mut self,
        samples: usize,
        features: &[f32],
        labels: &[f32],
        sample_weights: Option<&[f32]>,
    ) -> Result<DecisionStepOut, OjasError> {
        let cfg = match self.trainer.as_ref() {
            None => {
                return Err(OjasError::Unsupported {
                    op: "decision_train_step",
                    detail: "trainer is not open on this decision session".into(),
                })
            }
            Some(t) if t.poisoned => return Err(OjasError::Poisoned),
            Some(t) => t.cfg,
        };

        let budget = self.backend.budget().clone();
        let x_host = Tensor::from_f32(features, &[samples, self.spec.input_dim], &budget)?;
        let y_host = Tensor::from_f32(labels, &[samples, 1], &budget)?;
        let x_dev = self.backend.upload(&x_host)?;
        let y_dev = self.backend.upload(&y_host)?;
        let w_dev = match sample_weights {
            Some(sw) => {
                let sw_host = Tensor::from_f32(sw, &[samples, 1], &budget)?;
                Some(self.backend.upload(&sw_host)?)
            }
            None => None,
        };
        let pos_w_dev = if (cfg.pos_weight - 1.0).abs() > f32::EPSILON {
            let pw_host = Tensor::from_f32(&[cfg.pos_weight], &[1], &budget)?;
            Some(self.backend.upload(&pw_host)?)
        } else {
            None
        };

        // Forward pass saving activations for backprop.
        struct HiddenCache {
            input: Tensor,
            pre_ln: Tensor,
            pre_act: Tensor,
            post_act: Tensor,
        }
        let mut caches = Vec::with_capacity(self.hidden.len());
        let mut h = x_dev;
        for layer in &self.hidden {
            let input = h;
            let pre_ln = if let Some(ref b) = layer.bias {
                self.backend.linear_bias_forward(&input, &layer.weight, b)?
            } else {
                self.backend.linear_forward(&input, &layer.weight)?
            };
            let pre_act = if let (Some(ref lw), Some(ref lb)) = (&layer.ln_weight, &layer.ln_bias) {
                self.backend
                    .layer_norm_forward(&pre_ln, lw, lb, LAYER_NORM_EPS)?
            } else {
                pre_ln.clone()
            };
            let post_act = match self.spec.activation {
                DecisionActivation::Relu => self.backend.relu_forward(&pre_act)?,
                DecisionActivation::Gelu => self.backend.gelu_erf_forward(&pre_act)?,
                DecisionActivation::Tanh => self.backend.tanh_forward(&pre_act)?,
            };
            h = post_act.clone();
            caches.push(HiddenCache {
                input,
                pre_ln,
                pre_act,
                post_act,
            });
        }

        let head_in = h;
        let mut eval = Eval::new(self.backend.clone());
        let logits = self.head.forward(&mut eval, head_in.clone())?;

        // Binary cross-entropy with logits via BackendModule.
        let bce_opts = BceOpts {
            reduction: LossReduction::Mean,
            pos_weight: pos_w_dev.as_ref(),
            weight: w_dev.as_ref(),
            mask: None,
        };
        let loss_dev = self
            .backend
            .bce_with_logits_with_opts_forward(&logits, &y_dev, bce_opts)?;
        let loss_host = self.backend.download(&loss_dev)?;
        let loss_val = loss_host.to_f32_vec()?[0];
        if !loss_val.is_finite() {
            if cfg.on_nonfinite == 1 {
                let t = self.trainer.as_ref().unwrap();
                return Ok(DecisionStepOut {
                    loss: loss_val,
                    grad_norm: f32::NAN,
                    lr: cfg.lr,
                    step: t.step,
                    samples: samples as u64,
                });
            }
            return Err(OjasError::NonFinite {
                op: "bce_with_logits_with_opts_forward",
            });
        }

        let mut d_out = self
            .backend
            .bce_with_logits_with_opts_backward(&logits, &y_dev, None, bce_opts)?;

        // Backward through BinaryDecisionHead.
        let mut head_grads = Vec::with_capacity(2);
        let mut d_h = {
            let head_w = self.head.projection.weight.tensor();
            if let Some(ref b) = self.head.projection.bias {
                let head_b = b.tensor();
                let ag = self
                    .backend
                    .linear_bias_backward(&head_in, &head_w, &head_b, &d_out)?;
                head_grads.push(ag.weight);
                head_grads.push(ag.bias);
                ag.input
            } else {
                let (di, dw) = self.backend.linear_backward(&head_in, &head_w, &d_out)?;
                head_grads.push(dw);
                di
            }
        };

        // Backward through hidden layers in reverse order.
        let mut hidden_grads_rev: Vec<Vec<Tensor>> = Vec::with_capacity(self.hidden.len());
        for (layer, cache) in self.hidden.iter().rev().zip(caches.into_iter().rev()) {
            let d_pre_act = match self.spec.activation {
                DecisionActivation::Relu => self.backend.relu_backward(&cache.pre_act, &d_h)?,
                DecisionActivation::Gelu => self.backend.gelu_erf_backward(&cache.pre_act, &d_h)?,
                DecisionActivation::Tanh => self.backend.tanh_backward(&cache.post_act, &d_h)?,
            };
            let mut layer_grads = Vec::with_capacity(4);
            let (d_pre_ln, ln_grads) =
                if let (Some(ref lw), Some(ref lb)) = (&layer.ln_weight, &layer.ln_bias) {
                    let ag = self.backend.layer_norm_backward(
                        &cache.pre_ln,
                        lw,
                        lb,
                        &d_pre_act,
                        LAYER_NORM_EPS,
                    )?;
                    (ag.input, Some((ag.weight, ag.bias)))
                } else {
                    (d_pre_act, None)
                };
            d_out = if let Some(ref b) = layer.bias {
                let ag =
                    self.backend
                        .linear_bias_backward(&cache.input, &layer.weight, b, &d_pre_ln)?;
                layer_grads.push(ag.weight);
                layer_grads.push(ag.bias);
                ag.input
            } else {
                let (di, dw) =
                    self.backend
                        .linear_backward(&cache.input, &layer.weight, &d_pre_ln)?;
                layer_grads.push(dw);
                di
            };
            if let Some((glw, glb)) = ln_grads {
                layer_grads.push(glw);
                layer_grads.push(glb);
            }
            hidden_grads_rev.push(layer_grads);
            d_h = d_out;
        }

        // Flatten grads in parameter order (hidden 0..L-1, then head).
        let mut grads = Vec::with_capacity(self.param_count());
        for lg in hidden_grads_rev.into_iter().rev() {
            grads.extend(lg);
        }
        grads.extend(head_grads);

        // Global gradient norm clipping (also checks finite gradients).
        let grad_norm = self.backend.clip_grad_norm(&mut grads, cfg.grad_clip)?;
        if !grad_norm.is_finite() {
            if cfg.on_nonfinite == 1 {
                let t = self.trainer.as_ref().unwrap();
                return Ok(DecisionStepOut {
                    loss: loss_val,
                    grad_norm,
                    lr: cfg.lr,
                    step: t.step,
                    samples: samples as u64,
                });
            }
            return Err(OjasError::NonFinite {
                op: "clip_grad_norm",
            });
        }

        // Optimizer commit phase.
        let next_step = self.trainer.as_ref().unwrap().step + 1;
        let mut trainer = self.trainer.take().unwrap();
        let n_params = self.param_count();
        let mut commit_err: Option<OjasError> = None;

        for idx in 0..n_params {
            let m2 = if matches!(cfg.optimizer, DecisionOptimizer::Sgd) {
                None
            } else {
                Some(&mut trainer.moment2[idx])
            };
            let res = self.apply_optimizer_step(
                idx,
                &grads[idx],
                &mut trainer.moment1[idx],
                m2,
                next_step,
                cfg,
            );
            if let Err(e) = res {
                if idx > 0 {
                    trainer.poisoned = true;
                }
                commit_err = Some(e);
                break;
            }
        }

        if let Some(err) = commit_err {
            self.trainer = Some(trainer);
            return Err(err);
        }

        trainer.step = next_step;
        trainer.samples_seen = trainer.samples_seen.saturating_add(samples as u64);
        self.trainer = Some(trainer);

        Ok(DecisionStepOut {
            loss: loss_val,
            grad_norm,
            lr: cfg.lr,
            step: next_step,
            samples: samples as u64,
        })
    }

    fn save_checkpoint(&self, dir: &Path) -> Result<(), String> {
        let mut named: Vec<(String, Tensor)> = Vec::new();
        for (i, l) in self.hidden.iter().enumerate() {
            named.push((
                format!("hidden.{i}.weight"),
                self.backend
                    .download(&l.weight)
                    .map_err(|e| crate::ojas_error("decision save", &e))?,
            ));
            if let Some(ref b) = l.bias {
                named.push((
                    format!("hidden.{i}.bias"),
                    self.backend
                        .download(b)
                        .map_err(|e| crate::ojas_error("decision save", &e))?,
                ));
            }
            if let Some(ref lw) = l.ln_weight {
                named.push((
                    format!("hidden.{i}.ln_weight"),
                    self.backend
                        .download(lw)
                        .map_err(|e| crate::ojas_error("decision save", &e))?,
                ));
            }
            if let Some(ref lb) = l.ln_bias {
                named.push((
                    format!("hidden.{i}.ln_bias"),
                    self.backend
                        .download(lb)
                        .map_err(|e| crate::ojas_error("decision save", &e))?,
                ));
            }
        }
        named.push((
            "head.weight".to_string(),
            self.backend
                .download(&self.head.projection.weight.tensor())
                .map_err(|e| crate::ojas_error("decision save", &e))?,
        ));
        if let Some(ref b) = self.head.projection.bias {
            named.push((
                "head.bias".to_string(),
                self.backend
                    .download(&b.tensor())
                    .map_err(|e| crate::ojas_error("decision save", &e))?,
            ));
        }

        let mut meta = JsonObj::new()
            .with("version", 1u64)
            .with("input_dim", self.spec.input_dim as u64)
            .with(
                "hidden_dims",
                JsonValue::Array(
                    self.spec
                        .hidden_dims
                        .iter()
                        .map(|&d| JsonValue::from(d as u64))
                        .collect(),
                ),
            )
            .with("activation", u64::from(self.spec.activation.code()))
            .with("use_layer_norm", self.spec.use_layer_norm)
            .with("use_bias", self.spec.use_bias);

        if let Some(ref cal) = self.calibrator {
            meta = meta.with("calibrator", cal.to_json_value());
        }

        let mut raw_bytes: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(named.len());
        for (name, t) in named {
            let vals = t
                .to_f32_vec()
                .map_err(|e| crate::ojas_error("decision save", &e))?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let shape_u64: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
            raw_bytes.push((name, shape_u64, bytes));
        }

        let outs: Vec<TensorOut<'_>> = raw_bytes
            .iter()
            .map(|(name, shape, bytes)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();

        let meta_json = JsonValue::from(meta).render();
        let metadata = [(DECISION_META_KEY, meta_json.as_str())];
        let encoded = encode_safetensors(&outs, &metadata)
            .map_err(|e| format!("decision save: encode safetensors: {e}"))?;

        replace_dir_with_if(
            dir,
            |existing| {
                let entries: Vec<_> = std::fs::read_dir(existing)
                    .map_err(|err| IoError::io("decision save: read dir", err))?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|err| IoError::io("decision save: read dir", err))?;
                if entries.is_empty() || existing.join(DECISION_CKPT_FILE).is_file() {
                    Ok(())
                } else {
                    Err(IoError::new(
                        "decision save: target directory is neither empty nor a decision checkpoint",
                    ))
                }
            },
            |staging| {
                std::fs::write(staging.join(DECISION_CKPT_FILE), &encoded)
                    .map_err(|err| IoError::io("decision save: write", err))
            },
        )
        .map_err(|e| format!("decision save: {e}"))
    }

    fn load_checkpoint(
        backend: B,
        spec: DecisionSpec,
        st: &SafeTensors,
        calibrator: Option<Calibrator>,
    ) -> Result<Self, OjasError> {
        let budget = backend.budget().clone();
        let read_t = |name: &str| -> Result<Tensor, OjasError> {
            let (shape_u64, vals) = st.read_f32(name).map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("decision resume: tensor {name}: {e}"),
            })?;
            let shape: Vec<usize> = shape_u64.into_iter().map(|d| d as usize).collect();
            let t = Tensor::from_f32(&vals, &shape, &budget)?;
            backend.upload(&t)
        };

        let mut hidden = Vec::with_capacity(spec.hidden_dims.len());
        for i in 0..spec.hidden_dims.len() {
            let weight = read_t(&format!("hidden.{i}.weight"))?;
            let bias = if spec.use_bias {
                Some(read_t(&format!("hidden.{i}.bias"))?)
            } else {
                None
            };
            let (ln_weight, ln_bias) = if spec.use_layer_norm {
                (
                    Some(read_t(&format!("hidden.{i}.ln_weight"))?),
                    Some(read_t(&format!("hidden.{i}.ln_bias"))?),
                )
            } else {
                (None, None)
            };
            hidden.push(HiddenLayer {
                weight,
                bias,
                ln_weight,
                ln_bias,
            });
        }

        let mut store = ParamStore::new();
        let head = BinaryDecisionHead::new(
            "decision.head",
            spec.readout_in_dim(),
            spec.use_bias,
            None,
            0,
            &budget,
            &mut store,
        )?;
        head.projection.weight.set_tensor(read_t("head.weight")?);
        if let Some(ref b) = head.projection.bias {
            b.set_tensor(read_t("head.bias")?);
        }

        Ok(Self {
            backend,
            spec,
            hidden,
            head,
            trainer: None,
            calibrator,
        })
    }
}

fn state_on_decision(
    opened: Opened,
    lease: Lease,
    check: Check,
    build: impl FnOnce(&Arc<CancelSlot>, Opened) -> Result<DecisionEngine, OjasError>,
) -> Result<DecisionState, String> {
    let slot = Arc::new(CancelSlot::default());
    let armed = slot.arm(check);
    let engine = build(&slot, opened).map_err(|e| armed.report("decision", &e))?;
    drop(armed);
    Ok(DecisionState {
        engine,
        slot,
        lease,
    })
}

fn open_decision_session(
    placement: &Placement,
    path: Option<std::path::PathBuf>,
    tensors: u32,
    param_bytes: u64,
    check: Check,
    build_fresh: impl FnOnce(&Arc<CancelSlot>, Opened) -> Result<DecisionEngine, OjasError>,
) -> Result<session::Session, String> {
    session::check_room()?;
    let mut open_check = check;
    let (opened, lease, budget_bytes) = model::open(placement, &mut open_check)?;
    if param_bytes > budget_bytes {
        return Err(crate::kinded(
            crate::ErrorKind::Capacity,
            format!(
                "capacity exceeded: decision model parameters ({param_bytes} bytes) exceed \
                 session budget ({budget_bytes} bytes)"
            ),
        ));
    }
    let state = state_on_decision(opened, lease, open_check, build_fresh)?;
    session::insert_decision(path, tensors, placement.device, budget_bytes, state)
}

/// Handle `OP_DECISION_NEW`.
pub fn new_request(input: &[u8], check: Check) -> Result<session::Session, String> {
    let mut r = Reader::new(input);
    let mut allowed = PLACEMENT_FIELDS.to_vec();
    allowed.extend([
        field(tag::INPUT_DIM, Kind::U32),
        field(tag::HIDDEN_DIMS, Kind::U32s),
        field(tag::ACTIVATION, Kind::U32),
        field(tag::USE_LAYER_NORM, Kind::U32),
        field(tag::USE_BIAS, Kind::U32),
        field(tag::SEED, Kind::U64),
    ]);
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let input_dim = required(f.u32(tag::INPUT_DIM), tag::INPUT_DIM)? as usize;
    let hidden_dims: Vec<usize> = f
        .u32s(tag::HIDDEN_DIMS)
        .unwrap_or_default()
        .into_iter()
        .map(|d| d as usize)
        .collect();
    let activation = DecisionActivation::from_code(f.u32(tag::ACTIVATION).unwrap_or(0))?;
    let use_layer_norm = match f.u32(tag::USE_LAYER_NORM).unwrap_or(0) {
        0 => false,
        1 => true,
        other => return Err(format!("decision: invalid use_layer_norm {other}")),
    };
    let use_bias = match f.u32(tag::USE_BIAS).unwrap_or(1) {
        0 => false,
        1 => true,
        other => return Err(format!("decision: invalid use_bias {other}")),
    };
    let seed = f.u64(tag::SEED).unwrap_or(0);
    let placement = load::placement(&f)?;

    let spec = DecisionSpec {
        input_dim,
        hidden_dims,
        activation,
        use_layer_norm,
        use_bias,
    };
    spec.validate()?;
    let tensors = spec.tensor_count()?;
    let param_bytes = spec.param_bytes()?;

    open_decision_session(
        &placement,
        None,
        tensors,
        param_bytes,
        check,
        move |slot, opened| match opened {
            Opened::Cpu(b) => Ok(DecisionEngine::Cpu(DecisionModel::build_fresh(
                Gated::new(b, Arc::clone(slot)),
                spec,
                seed,
            )?)),
            #[cfg(target_os = "macos")]
            Opened::Metal(b) => Ok(DecisionEngine::Metal(DecisionModel::build_fresh(
                Gated::new(b, Arc::clone(slot)),
                spec,
                seed,
            )?)),
            Opened::Wgpu(b) => Ok(DecisionEngine::Wgpu(DecisionModel::build_fresh(
                Gated::new(b, Arc::clone(slot)),
                spec,
                seed,
            )?)),
            Opened::External { backend, .. } => Ok(DecisionEngine::External(
                DecisionModel::build_fresh(Gated::new(backend, Arc::clone(slot)), spec, seed)?,
            )),
            Opened::CudaPlugin(b) => {
                let backend: Arc<dyn Backend + Send + Sync> = Arc::new(b);
                Ok(DecisionEngine::External(DecisionModel::build_fresh(
                    Gated::new(backend, Arc::clone(slot)),
                    spec,
                    seed,
                )?))
            }
        },
    )
}

/// Handle `OP_DECISION_TRAIN_OPEN`.
pub fn train_open_request(input: &[u8], check: Check) -> Result<(), String> {
    let mut r = Reader::new(input);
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
        optimizer: DecisionOptimizer::from_code(f.u32(tag::OPTIMIZER).unwrap_or(0))?,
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
    let mut state = session.lock_decision()?;
    let armed = state.slot.arm(check);
    on_decision!(&mut state.engine, m => m.open_trainer(cfg))
        .map_err(|e| armed.report("decision train open", &e))
}

/// Handle `OP_DECISION_TRAIN_STEP`.
pub fn train_step_request(input: &[u8], check: Check) -> Result<DecisionStepOut, String> {
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let allowed = [
        field(tag::SAMPLES, Kind::U32),
        field(tag::FEATURES, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::SAMPLE_WEIGHTS, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let samples = required(f.u32(tag::SAMPLES), tag::SAMPLES)? as usize;
    if samples == 0 {
        return Err("decision train step: samples must be > 0".into());
    }
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;
    let labels = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let weights = f.f32s(tag::SAMPLE_WEIGHTS);

    if labels.len() != samples {
        return Err(format!(
            "decision train step: labels length {} != samples {samples}",
            labels.len()
        ));
    }
    if let Some(ref sw) = weights {
        if sw.len() != samples {
            return Err(format!(
                "decision train step: sample_weights length {} != samples {samples}",
                sw.len()
            ));
        }
    }

    let session = session::require(id)?;
    let mut state = session.lock_decision()?;
    let in_dim = on_decision!(&state.engine, m => m.spec.input_dim);
    let want_feat = samples
        .checked_mul(in_dim)
        .ok_or_else(|| "decision train step: feature count overflows".to_string())?;
    if features.len() != want_feat {
        return Err(format!(
            "decision train step: features length {} != samples*input_dim ({want_feat})",
            features.len()
        ));
    }

    let armed = state.slot.arm(check);
    on_decision!(&mut state.engine, m => m.train_step(samples, &features, &labels, weights.as_deref()))
        .map_err(|e| armed.report("decision train step", &e))
}

/// Handle `OP_DECISION_SCORE`.
pub fn score_request(input: &[u8], check: Check) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let allowed = [
        field(tag::SAMPLES, Kind::U32),
        field(tag::FEATURES, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let samples = required(f.u32(tag::SAMPLES), tag::SAMPLES)? as usize;
    if samples == 0 {
        return Err("decision score: samples must be > 0".into());
    }
    let features = required(f.f32s(tag::FEATURES), tag::FEATURES)?;

    let session = session::require(id)?;
    let state = session.lock_decision()?;
    let in_dim = on_decision!(&state.engine, m => m.spec.input_dim);
    let want_feat = samples
        .checked_mul(in_dim)
        .ok_or_else(|| "decision score: feature count overflows".to_string())?;
    if features.len() != want_feat {
        return Err(format!(
            "decision score: features length {} != samples*input_dim ({want_feat})",
            features.len()
        ));
    }

    let armed = state.slot.arm(check);
    let logits = on_decision!(&state.engine, m => m.score_logits(samples, &features))
        .map_err(|e| armed.report("decision score", &e))?;
    Ok(logits.into_iter().flat_map(f32::to_le_bytes).collect())
}

/// Handle `OP_DECISION_SAVE`.
pub fn save_request(input: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let rel = r.rest_str()?;
    let root = session::root()?;
    let dir = load::resolve_dir_under_root(&root, rel, false)?;

    let session = session::require(id)?;
    let state = session.lock_decision()?;
    let armed = state.slot.arm(check);
    let res = on_decision!(&state.engine, m => m.save_checkpoint(&dir));
    drop(armed);
    res
}

/// Handle `OP_DECISION_RESUME`.
pub fn resume_request(input: &[u8], mut check: Check) -> Result<session::Session, String> {
    check()?;
    let mut r = Reader::new(input);
    let mut allowed = PLACEMENT_FIELDS.to_vec();
    allowed.push(field(tag::PATH, Kind::Str));
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let rel = required(f.str(tag::PATH), tag::PATH)?;
    let placement = load::placement(&f)?;

    let root = session::root()?;
    let dir = load::resolve_dir_under_root(&root, rel, true)?;
    let ckpt_path = dir.join(DECISION_CKPT_FILE);
    let file = open_nofollow(&ckpt_path)
        .map_err(|e| format!("decision resume: open {}: {}", ckpt_path.display(), e))?;
    confirm_open_identity(&file, &ckpt_path, &root)?;
    let st = SafeTensors::from_file(file).map_err(|e| format!("decision resume: {e}"))?;

    let meta_str = st
        .metadata()
        .get(DECISION_META_KEY)
        .ok_or_else(|| "decision resume: missing ojas.decision metadata".to_string())?;
    let meta = parse_json(meta_str).map_err(|e| format!("decision resume: metadata json: {e}"))?;
    let input_dim = meta
        .get_u64("input_dim")
        .map_err(|e| format!("decision resume: input_dim: {e}"))? as usize;
    let hidden_arr = meta
        .get("hidden_dims")
        .ok_or_else(|| "decision resume: missing hidden_dims".to_string())?
        .as_array()
        .map_err(|e| format!("decision resume: hidden_dims: {e}"))?;
    let mut hidden_dims = Vec::with_capacity(hidden_arr.len());
    for v in hidden_arr {
        let d = v
            .as_u64()
            .map_err(|e| format!("decision resume: hidden_dims element: {e}"))?;
        hidden_dims.push(d as usize);
    }
    let act_code = meta
        .get_u64("activation")
        .map_err(|e| format!("decision resume: activation: {e}"))? as u32;
    let use_layer_norm = meta
        .get_bool("use_layer_norm")
        .map_err(|e| format!("decision resume: use_layer_norm: {e}"))?;
    let use_bias = meta
        .get_bool("use_bias")
        .map_err(|e| format!("decision resume: use_bias: {e}"))?;

    let calibrator = match meta.get("calibrator") {
        Some(v) => Some(
            Calibrator::from_json_value(v)
                .map_err(|e| crate::ojas_error("decision resume calibrator", &e))?,
        ),
        None => None,
    };

    let spec = DecisionSpec {
        input_dim,
        hidden_dims,
        activation: DecisionActivation::from_code(act_code)?,
        use_layer_norm,
        use_bias,
    };
    spec.validate()?;
    let tensors = spec.tensor_count()?;
    let param_bytes = spec.param_bytes()?;

    open_decision_session(
        &placement,
        Some(dir),
        tensors,
        param_bytes,
        check,
        move |slot, opened| match opened {
            Opened::Cpu(b) => Ok(DecisionEngine::Cpu(DecisionModel::load_checkpoint(
                Gated::new(b, Arc::clone(slot)),
                spec,
                &st,
                calibrator,
            )?)),
            #[cfg(target_os = "macos")]
            Opened::Metal(b) => Ok(DecisionEngine::Metal(DecisionModel::load_checkpoint(
                Gated::new(b, Arc::clone(slot)),
                spec,
                &st,
                calibrator,
            )?)),
            Opened::Wgpu(b) => Ok(DecisionEngine::Wgpu(DecisionModel::load_checkpoint(
                Gated::new(b, Arc::clone(slot)),
                spec,
                &st,
                calibrator,
            )?)),
            Opened::External { backend, .. } => {
                Ok(DecisionEngine::External(DecisionModel::load_checkpoint(
                    Gated::new(backend, Arc::clone(slot)),
                    spec,
                    &st,
                    calibrator,
                )?))
            }
            Opened::CudaPlugin(b) => {
                let backend: Arc<dyn Backend + Send + Sync> = Arc::new(b);
                Ok(DecisionEngine::External(DecisionModel::load_checkpoint(
                    Gated::new(backend, Arc::clone(slot)),
                    spec,
                    &st,
                    calibrator,
                )?))
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Calibration & Dual-Threshold Opcodes (backed by `ojas-calibrate`)
// ---------------------------------------------------------------------------

fn calibration_budget() -> Result<(Budget, Lease), String> {
    let (cap, _) = session::memory_ceiling()?;
    let bytes = cap.min(DEFAULT_CALIBRATE_BUDGET_BYTES);
    session::session_budget(bytes)
}

fn labels_f32_to_bool(op: &str, labels: &[f32]) -> Result<Vec<bool>, String> {
    let mut out = Vec::with_capacity(labels.len());
    for (i, &y) in labels.iter().enumerate() {
        if !y.is_finite() {
            return Err(crate::kinded(
                crate::ErrorKind::NonFinite,
                format!("{op}: non-finite label at index {i}"),
            ));
        }
        if y == 0.0 {
            out.push(false);
        } else if y == 1.0 {
            out.push(true);
        } else {
            return Err(format!("{op}: label[{i}] = {y} must be 0.0 or 1.0"));
        }
    }
    Ok(out)
}

fn binning_strategy_from_code(code: u32) -> Result<BinningStrategy, String> {
    match code {
        BIN_FIXED_WIDTH => Ok(BinningStrategy::FixedWidth),
        BIN_EQUAL_MASS => Ok(BinningStrategy::EqualMass),
        other => Err(format!("calibrate: unknown binning strategy {other}")),
    }
}

fn calibrator_method_code(cal: &Calibrator) -> u32 {
    match cal {
        Calibrator::Temperature(_) => CAL_TEMPERATURE,
        Calibrator::Platt(_) => CAL_PLATT,
        Calibrator::Isotonic(_) => CAL_ISOTONIC,
    }
}

fn calibrator_to_params(cal: &Calibrator) -> Vec<f32> {
    match cal {
        Calibrator::Temperature(t) => vec![t.temperature() as f32],
        Calibrator::Platt(p) => vec![p.slope() as f32, p.intercept() as f32],
        Calibrator::Isotonic(iso) => {
            let mut out = Vec::with_capacity(iso.x_knots().len() + iso.y_knots().len());
            out.extend(iso.x_knots().iter().map(|&x| x as f32));
            out.extend(iso.y_knots().iter().map(|&y| y as f32));
            out
        }
    }
}

fn calibrator_from_params(method: u32, params: &[f32]) -> Result<Calibrator, String> {
    match method {
        CAL_TEMPERATURE => {
            if params.len() != 1 {
                return Err("calibrate: temperature requires 1 parameter [temperature]".into());
            }
            let s = TemperatureScaler::new(f64::from(params[0]))
                .map_err(|e| crate::ojas_error("calibrate", &e))?;
            Ok(Calibrator::Temperature(s))
        }
        CAL_PLATT => {
            if params.len() != 2 {
                return Err("calibrate: platt requires 2 parameters [slope, intercept]".into());
            }
            let s = PlattScaler::new(f64::from(params[0]), f64::from(params[1]))
                .map_err(|e| crate::ojas_error("calibrate", &e))?;
            Ok(Calibrator::Platt(s))
        }
        CAL_ISOTONIC => {
            if params.is_empty() || !params.len().is_multiple_of(2) {
                return Err(
                    "calibrate: isotonic requires non-empty even [x_knots..., y_knots...]".into(),
                );
            }
            let k = params.len() / 2;
            let xs: Vec<f64> = params[..k].iter().map(|&v| f64::from(v)).collect();
            let ys: Vec<f64> = params[k..].iter().map(|&v| f64::from(v)).collect();
            let s =
                IsotonicCalibrator::new(xs, ys).map_err(|e| crate::ojas_error("calibrate", &e))?;
            Ok(Calibrator::Isotonic(s))
        }
        other => Err(format!("calibrate: unknown method {other}")),
    }
}

fn encode_risk_coverage_point(out: &mut Vec<u8>, pt: &RiskCoveragePoint) {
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

/// Handle `OP_CALIBRATE_FIT`.
pub fn calibrate_fit_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let allowed = [
        field(tag::CAL_METHOD, Kind::U32),
        field(tag::LOGITS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::SAMPLE_WEIGHTS, Kind::F32s),
        field(tag::SESSION_ID, Kind::U64),
        field(tag::CAL_MAX_ITER, Kind::U32),
        field(tag::CAL_TOL, Kind::F64),
        field(tag::CAL_L2_REG, Kind::F64),
        field(tag::CAL_DAMPING, Kind::F64),
        field(tag::CAL_TARGET_SMOOTHING, Kind::U32),
        field(tag::CAL_MIN_TEMP, Kind::F64),
        field(tag::CAL_MAX_TEMP, Kind::F64),
        field(tag::CAL_NUM_BINS, Kind::U32),
        field(tag::CAL_BIN_STRATEGY, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let method = required(f.u32(tag::CAL_METHOD), tag::CAL_METHOD)?;
    let logits = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    let labels_f32 = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let labels = labels_f32_to_bool("calibrate fit", &labels_f32)?;
    let weights = f.f32s(tag::SAMPLE_WEIGHTS);
    let session_id = f.u64(tag::SESSION_ID).unwrap_or(0);
    let num_bins = f.u32(tag::CAL_NUM_BINS).unwrap_or(10) as usize;
    let strategy = binning_strategy_from_code(f.u32(tag::CAL_BIN_STRATEGY).unwrap_or(0))?;

    let (budget, _lease) = calibration_budget()?;

    // Baseline probabilities via T=1.0 temperature scaling for NLL-before.
    let identity =
        TemperatureScaler::new(1.0).map_err(|e| crate::ojas_error("calibrate fit", &e))?;
    let probs_before = identity
        .calibrate_binary_f32(&logits, &budget)
        .map_err(|e| crate::ojas_error("calibrate fit", &e))?;
    let report_before =
        CalibrationReport::binary_f32(&probs_before, &labels, num_bins, strategy, &budget)
            .map_err(|e| crate::ojas_error("calibrate fit", &e))?;

    check()?;

    let calibrator = match method {
        CAL_TEMPERATURE => {
            let mut cfg = TemperatureConfig::default();
            if let Some(m) = f.u32(tag::CAL_MAX_ITER) {
                cfg.max_iters = m as usize;
            }
            if let Some(t) = f.f64(tag::CAL_TOL) {
                cfg.tol = t;
            }
            if let Some(d) = f.f64(tag::CAL_DAMPING) {
                cfg.damping = d;
            }
            if let Some(mn) = f.f64(tag::CAL_MIN_TEMP) {
                cfg.min_temperature = mn;
            }
            if let Some(mx) = f.f64(tag::CAL_MAX_TEMP) {
                cfg.max_temperature = mx;
            }
            let s = TemperatureScaler::fit_binary_f32(&logits, &labels, &cfg, &budget)
                .map_err(|e| crate::ojas_error("calibrate fit", &e))?;
            Calibrator::Temperature(s)
        }
        CAL_PLATT => {
            let mut cfg = PlattConfig::default();
            if let Some(m) = f.u32(tag::CAL_MAX_ITER) {
                cfg.max_iters = m as usize;
            }
            if let Some(t) = f.f64(tag::CAL_TOL) {
                cfg.tol = t;
            }
            if let Some(l2) = f.f64(tag::CAL_L2_REG) {
                cfg.l2_reg = l2;
            }
            if let Some(d) = f.f64(tag::CAL_DAMPING) {
                cfg.damping = d;
            }
            if let Some(ts) = f.u32(tag::CAL_TARGET_SMOOTHING) {
                cfg.use_target_smoothing = match ts {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(format!(
                            "calibrate fit: invalid cal_target_smoothing {other}"
                        ))
                    }
                };
            }
            let s = PlattScaler::fit_f32(&logits, &labels, &cfg, &budget)
                .map_err(|e| crate::ojas_error("calibrate fit", &e))?;
            Calibrator::Platt(s)
        }
        CAL_ISOTONIC => {
            let s = if let Some(ref sw) = weights {
                let logits_f64: Vec<f64> = logits.iter().map(|&v| f64::from(v)).collect();
                let weights_f64: Vec<f64> = sw.iter().map(|&v| f64::from(v)).collect();
                IsotonicCalibrator::fit_weighted(&logits_f64, &labels, &weights_f64, &budget)
            } else {
                IsotonicCalibrator::fit_f32(&logits, &labels, &budget)
            }
            .map_err(|e| crate::ojas_error("calibrate fit", &e))?;
            Calibrator::Isotonic(s)
        }
        other => return Err(format!("calibrate fit: unknown method {other}")),
    };

    let probs_after = calibrator
        .calibrate_binary_f32(&logits, &budget)
        .map_err(|e| crate::ojas_error("calibrate fit", &e))?;
    let report_after =
        CalibrationReport::binary_f32(&probs_after, &labels, num_bins, strategy, &budget)
            .map_err(|e| crate::ojas_error("calibrate fit", &e))?;

    // Check cancellation before committing the calibrator to a session.
    check()?;
    if session_id != 0 {
        let session = session::require(session_id)?;
        let mut state = session.lock_decision()?;
        on_decision!(&mut state.engine, m => {
            m.calibrator = Some(calibrator.clone());
        });
    }

    let params = calibrator_to_params(&calibrator);
    let mut out = Vec::with_capacity(28 + 4 * params.len());
    out.extend_from_slice(&calibrator_method_code(&calibrator).to_le_bytes());
    out.extend_from_slice(&(report_before.nll as f32).to_le_bytes());
    out.extend_from_slice(&(report_after.nll as f32).to_le_bytes());
    out.extend_from_slice(&(report_after.brier_score as f32).to_le_bytes());
    out.extend_from_slice(&(report_after.ece as f32).to_le_bytes());
    out.extend_from_slice(&(report_after.mce as f32).to_le_bytes());
    out.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for p in params {
        out.extend_from_slice(&p.to_le_bytes());
    }
    Ok(out)
}

/// Handle `OP_CALIBRATE_SCORE`.
pub fn calibrate_score_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let allowed = [
        field(tag::LOGITS, Kind::F32s),
        field(tag::SESSION_ID, Kind::U64),
        field(tag::CAL_METHOD, Kind::U32),
        field(tag::CAL_PARAMS, Kind::F32s),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let logits = required(f.f32s(tag::LOGITS), tag::LOGITS)?;
    let session_id = f.u64(tag::SESSION_ID).unwrap_or(0);

    let calibrator = if session_id != 0 {
        let session = session::require(session_id)?;
        let state = session.lock_decision()?;
        on_decision!(&state.engine, m => m.calibrator.clone()).ok_or_else(|| {
            format!("calibrate score: session {session_id} has no fitted calibrator")
        })?
    } else {
        let method = required(f.u32(tag::CAL_METHOD), tag::CAL_METHOD)?;
        let params = required(f.f32s(tag::CAL_PARAMS), tag::CAL_PARAMS)?;
        calibrator_from_params(method, &params)?
    };

    let (budget, _lease) = calibration_budget()?;
    let probs = calibrator
        .calibrate_binary_f32(&logits, &budget)
        .map_err(|e| crate::ojas_error("calibrate score", &e))?;
    Ok(probs.into_iter().flat_map(f32::to_le_bytes).collect())
}

/// Handle `OP_CALIBRATE_REPORT`.
pub fn calibrate_report_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let allowed = [
        field(tag::PROBS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::CAL_NUM_BINS, Kind::U32),
        field(tag::CAL_BIN_STRATEGY, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let probs = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let labels_f32 = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let labels = labels_f32_to_bool("calibrate report", &labels_f32)?;
    let num_bins = f.u32(tag::CAL_NUM_BINS).unwrap_or(10) as usize;
    let strategy = binning_strategy_from_code(f.u32(tag::CAL_BIN_STRATEGY).unwrap_or(0))?;

    let (budget, _lease) = calibration_budget()?;
    let report = CalibrationReport::binary_f32(&probs, &labels, num_bins, strategy, &budget)
        .map_err(|e| crate::ojas_error("calibrate report", &e))?;

    let mut out = Vec::with_capacity(44 + 48 * report.bins.len());
    out.extend_from_slice(&(report.sample_count as u64).to_le_bytes());
    out.extend_from_slice(&report.ece.to_le_bytes());
    out.extend_from_slice(&report.mce.to_le_bytes());
    out.extend_from_slice(&report.brier_score.to_le_bytes());
    out.extend_from_slice(&report.nll.to_le_bytes());
    out.extend_from_slice(&(report.bins.len() as u32).to_le_bytes());
    for b in &report.bins {
        out.extend_from_slice(&b.lower.to_le_bytes());
        out.extend_from_slice(&b.upper.to_le_bytes());
        out.extend_from_slice(&(b.count as u64).to_le_bytes());
        out.extend_from_slice(&b.mean_confidence.to_le_bytes());
        out.extend_from_slice(&b.empirical_accuracy.to_le_bytes());
        out.extend_from_slice(&b.calibration_gap.to_le_bytes());
    }
    Ok(out)
}

/// Handle `OP_THRESHOLD_SOLVE`.
pub fn threshold_solve_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let allowed = [
        field(tag::PROBS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::FP_COST, Kind::F32),
        field(tag::FN_COST, Kind::F32),
        field(tag::ABSTAIN_COST, Kind::F32),
        field(tag::MIN_COVERAGE, Kind::F32),
        field(tag::MAX_SELECTIVE_RISK, Kind::F32),
        field(tag::MAX_CANDIDATES, Kind::U32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let probs = required(f.f32s(tag::PROBS), tag::PROBS)?;
    let labels_f32 = required(f.f32s(tag::LABELS), tag::LABELS)?;
    let labels = labels_f32_to_bool("threshold solve", &labels_f32)?;

    let mut obj = DualThresholdObjective::default();
    if let Some(v) = f.f32(tag::FP_COST) {
        obj.false_positive_cost = f64::from(v);
    }
    if let Some(v) = f.f32(tag::FN_COST) {
        obj.false_negative_cost = f64::from(v);
    }
    if let Some(v) = f.f32(tag::ABSTAIN_COST) {
        obj.abstain_cost = f64::from(v);
    }
    if let Some(v) = f.f32(tag::MIN_COVERAGE) {
        obj.min_coverage = Some(f64::from(v));
    }
    if let Some(v) = f.f32(tag::MAX_SELECTIVE_RISK) {
        obj.max_selective_risk = Some(f64::from(v));
    }
    if let Some(v) = f.u32(tag::MAX_CANDIDATES) {
        obj.max_candidates = v as usize;
    }

    let (budget, _lease) = calibration_budget()?;
    let solution = DualThresholdSolver::solve_f32(&probs, &labels, &obj, &budget)
        .map_err(|e| crate::ojas_error("threshold solve", &e))?;

    let mut out = Vec::with_capacity(
        RISK_COVERAGE_POINT_BYTES + 4 + RISK_COVERAGE_POINT_BYTES * solution.pareto_frontier.len(),
    );
    encode_risk_coverage_point(&mut out, &solution.selected);
    out.extend_from_slice(&(solution.pareto_frontier.len() as u32).to_le_bytes());
    for pt in &solution.pareto_frontier {
        encode_risk_coverage_point(&mut out, pt);
    }
    Ok(out)
}

/// Handle `OP_THRESHOLD_EVAL`.
pub fn threshold_eval_request(input: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(input);
    let allowed = [
        field(tag::T_LOW, Kind::F32),
        field(tag::T_HIGH, Kind::F32),
        field(tag::PROBS, Kind::F32s),
        field(tag::LABELS, Kind::F32s),
        field(tag::FP_COST, Kind::F32),
        field(tag::FN_COST, Kind::F32),
        field(tag::ABSTAIN_COST, Kind::F32),
    ];
    let f = Fields::read(&mut r, &allowed)?;
    r.finish()?;

    let t_low = f64::from(required(f.f32(tag::T_LOW), tag::T_LOW)?);
    let t_high = f64::from(required(f.f32(tag::T_HIGH), tag::T_HIGH)?);
    let probs = required(f.f32s(tag::PROBS), tag::PROBS)?;

    let policy = DualThresholdPolicy::new(t_low, t_high)
        .map_err(|e| crate::ojas_error("threshold eval", &e))?;
    let (budget, _lease) = calibration_budget()?;
    let outcomes = policy
        .decide_batch_f32(&probs, &budget)
        .map_err(|e| crate::ojas_error("threshold eval", &e))?;

    let metrics = if let Some(labels_f32) = f.f32s(tag::LABELS) {
        let labels = labels_f32_to_bool("threshold eval", &labels_f32)?;
        let probs_f64: Vec<f64> = probs.iter().map(|&p| f64::from(p)).collect();
        let fp_cost = f64::from(f.f32(tag::FP_COST).unwrap_or(1.0));
        let fn_cost = f64::from(f.f32(tag::FN_COST).unwrap_or(1.0));
        let abstain_cost = f64::from(f.f32(tag::ABSTAIN_COST).unwrap_or(0.0));
        Some(
            policy
                .evaluate_with_costs(&probs_f64, &labels, fp_cost, fn_cost, abstain_cost)
                .map_err(|e| crate::ojas_error("threshold eval", &e))?,
        )
    } else {
        None
    };

    let mut out = Vec::with_capacity(
        1 + if metrics.is_some() {
            RISK_COVERAGE_POINT_BYTES
        } else {
            0
        } + 4
            + outcomes.len(),
    );
    if let Some(ref pt) = metrics {
        out.push(1);
        encode_risk_coverage_point(&mut out, pt);
    } else {
        out.push(0);
    }
    out.extend_from_slice(&(outcomes.len() as u32).to_le_bytes());
    for o in outcomes {
        out.push(match o {
            DecisionOutcome::Negative => OUTCOME_NEGATIVE,
            DecisionOutcome::Abstain => OUTCOME_ABSTAIN,
            DecisionOutcome::Positive => OUTCOME_POSITIVE,
        });
    }
    Ok(out)
}
