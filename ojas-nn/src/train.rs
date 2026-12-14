//! Lightweight generic training helper for arbitrary tensor batches with
//! gradient accumulation, gradient clipping, LR schedules, and safetensors
//! checkpoint export.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use ojas_autograd::{Tape, Var};
use ojas_core::{AutocastMode, Backend, OjasError, Tensor};

use crate::optim::{extract_grads_and_clear, GradScaler, GradScalerConfig, Optimizer};
use crate::param::ParamStore;

/// Learning-rate schedule evaluated at each optimizer step (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedule {
    Constant(f32),
    LinearWarmupCosine {
        base_lr: f32,
        min_lr: f32,
        warmup_steps: u64,
        total_steps: u64,
    },
    StepDecay {
        base_lr: f32,
        gamma: f32,
        step_size: u64,
    },
}

impl LrSchedule {
    /// Evaluate the learning rate at `step`.
    pub fn lr_at(&self, step: u64) -> f32 {
        match *self {
            Self::Constant(lr) => lr,
            Self::LinearWarmupCosine {
                base_lr,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if warmup_steps > 0 && step < warmup_steps {
                    let frac = (step + 1) as f64 / warmup_steps as f64;
                    (f64::from(base_lr) * frac) as f32
                } else if total_steps <= warmup_steps || step >= total_steps {
                    min_lr
                } else {
                    let progress =
                        (step - warmup_steps) as f64 / (total_steps - warmup_steps) as f64;
                    let cosine = 0.5 * (1.0 + (PI * progress).cos());
                    (f64::from(min_lr) + (f64::from(base_lr) - f64::from(min_lr)) * cosine) as f32
                }
            }
            Self::StepDecay {
                base_lr,
                gamma,
                step_size,
            } => {
                if step_size == 0 {
                    return base_lr;
                }
                let k = step / step_size;
                let factor = f64::from(gamma).powi(k.min(i32::MAX as u64) as i32);
                (f64::from(base_lr) * factor) as f32
            }
        }
    }
}

/// Configuration for [`Trainer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainerConfig {
    /// Number of micro-batches accumulated per optimizer step (must be >= 1).
    pub grad_accum_steps: usize,
    /// Optional global L2 norm clip threshold (`clip_grad_norm`).
    pub max_grad_norm: Option<f32>,
    /// Learning-rate schedule.
    pub lr_schedule: LrSchedule,
}

impl TrainerConfig {
    pub fn new(lr: f32) -> Self {
        Self {
            grad_accum_steps: 1,
            max_grad_norm: None,
            lr_schedule: LrSchedule::Constant(lr),
        }
    }

    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "TrainerConfig::validate";
        if self.grad_accum_steps == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "grad_accum_steps must be >= 1".to_string(),
            });
        }
        if let Some(norm) = self.max_grad_norm {
            if !norm.is_finite() {
                return Err(OjasError::NonFinite { op: OP });
            }
            if norm <= 0.0 {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("max_grad_norm {norm} must be > 0"),
                });
            }
        }
        Ok(())
    }
}

/// Summary returned by [`Trainer::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Optimizer step index after this update.
    pub step: u64,
    /// Mean loss across the accumulated micro-batches.
    pub loss: f32,
    /// Learning rate used for this step.
    pub lr: f32,
    /// Global gradient L2 norm before clipping, if `max_grad_norm` was set.
    pub grad_norm: Option<f32>,
}

/// Generic training loop helper over any [`Backend`] and [`Optimizer`].
pub struct Trainer<B: Backend, O: Optimizer<B>> {
    tape: Tape<B>,
    optimizer: O,
    config: TrainerConfig,
    autocast: AutocastMode,
    grad_scaler: Option<GradScaler>,
    last_step_skipped: bool,
}

impl<B: Backend, O: Optimizer<B>> Trainer<B, O> {
    pub fn new(backend: B, optimizer: O, config: TrainerConfig) -> Result<Self, OjasError> {
        config.validate()?;
        Ok(Self {
            tape: Tape::new(backend),
            optimizer,
            config,
            autocast: AutocastMode::Off,
            grad_scaler: None,
            last_step_skipped: false,
        })
    }

    /// Enable an [`AutocastMode`] region around each forward/backward micro-batch.
    pub fn with_autocast(mut self, mode: AutocastMode) -> Self {
        self.autocast = mode;
        self
    }

    /// Enable dynamic loss scaling via [`GradScaler`] around backward and optimizer updates.
    pub fn with_grad_scaler(mut self, config: GradScalerConfig) -> Result<Self, OjasError> {
        self.grad_scaler = Some(GradScaler::new(config)?);
        Ok(self)
    }

    pub fn autocast_mode(&self) -> AutocastMode {
        self.autocast
    }

    pub fn grad_scaler(&self) -> Option<&GradScaler> {
        self.grad_scaler.as_ref()
    }

    pub fn last_step_skipped(&self) -> bool {
        self.last_step_skipped
    }

    pub fn backend(&self) -> &B {
        self.tape.backend()
    }

    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }

    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }

    /// Run one optimizer step over `batches` (length must equal
    /// `config.grad_accum_steps`). `loss_fn` builds the forward graph on
    /// `Tape<B>` and returns the scalar loss [`Var`].
    pub fn step<Batch>(
        &mut self,
        batches: &[Batch],
        mut loss_fn: impl FnMut(&mut Tape<B>, &Batch) -> Result<Var, OjasError>,
    ) -> Result<StepReport, OjasError> {
        const OP: &str = "Trainer::step";
        if batches.len() != self.config.grad_accum_steps {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "expected {} micro-batches, got {}",
                    self.config.grad_accum_steps,
                    batches.len()
                ),
            });
        }
        let base_seed = (1.0f64 / batches.len() as f64) as f32;
        let seed = match &self.grad_scaler {
            Some(scaler) => scaler.scale_seed(base_seed),
            None => base_seed,
        };
        let num_params = self.optimizer.params().len();
        let mut accum_grads: Vec<Option<Tensor>> = vec![None; num_params];
        let mut loss_sum = 0.0f64;

        for batch in batches {
            let _ac_guard = if self.autocast != AutocastMode::Off {
                Some(self.tape.backend().autocast_region(self.autocast)?)
            } else {
                None
            };
            let loss_var = loss_fn(&mut self.tape, batch)?;
            let loss_host = self.tape.backend().download(self.tape.value(loss_var)?)?;
            let loss_vals = loss_host.to_f32_vec()?;
            if loss_vals.len() != 1 || !loss_vals[0].is_finite() {
                self.tape.clear();
                return Err(OjasError::NonFinite { op: OP });
            }
            loss_sum += f64::from(loss_vals[0]);
            self.tape.backward_seeded(loss_var, seed)?;
            drop(_ac_guard);
            let micro_grads = extract_grads_and_clear(&mut self.tape, self.optimizer.params())?;
            for (slot, g_opt) in accum_grads.iter_mut().zip(micro_grads) {
                if let Some(g) = g_opt {
                    match slot.as_mut() {
                        Some(existing) => self.tape.backend().accumulate_grad(existing, &g)?,
                        None => *slot = Some(g),
                    }
                }
            }
        }

        if let Some(scaler) = self.grad_scaler.as_mut() {
            let all_finite = scaler.unscale_and_check(self.tape.backend(), &mut accum_grads)?;
            if !all_finite {
                scaler.update(false);
                self.last_step_skipped = true;
                return Ok(StepReport {
                    step: self.optimizer.step_count(),
                    loss: (loss_sum / batches.len() as f64) as f32,
                    lr: self.optimizer.lr(),
                    grad_norm: None,
                });
            }
        }
        self.last_step_skipped = false;

        let grad_norm = if let Some(max_norm) = self.config.max_grad_norm {
            let mut present_indices = Vec::new();
            let mut present_grads = Vec::new();
            for (i, slot) in accum_grads.iter_mut().enumerate() {
                if let Some(g) = slot.take() {
                    present_indices.push(i);
                    present_grads.push(g);
                }
            }
            let norm = if present_grads.is_empty() {
                0.0
            } else {
                self.tape
                    .backend()
                    .clip_grad_norm(&mut present_grads, max_norm)?
            };
            for (i, g) in present_indices.into_iter().zip(present_grads) {
                accum_grads[i] = Some(g);
            }
            Some(norm)
        } else {
            None
        };

        let lr = self.config.lr_schedule.lr_at(self.optimizer.step_count());
        self.optimizer.set_lr(lr);
        self.optimizer
            .step_with_grads(self.tape.backend(), &accum_grads)?;
        if let Some(scaler) = self.grad_scaler.as_mut() {
            scaler.update(true);
        }

        Ok(StepReport {
            step: self.optimizer.step_count(),
            loss: (loss_sum / batches.len() as f64) as f32,
            lr,
            grad_norm,
        })
    }

    /// Export all parameters in `store` to a safetensors checkpoint file with
    /// the current training step recorded in metadata.
    pub fn save_checkpoint(&self, store: &ParamStore, path: &Path) -> Result<(), OjasError> {
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "ojas-nn".to_string());
        meta.insert("step".to_string(), self.optimizer.step_count().to_string());
        store.save_safetensors(self.tape.backend(), path, &meta)
    }
}
