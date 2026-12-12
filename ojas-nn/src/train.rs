//! Lightweight generic training helper for arbitrary tensor batches with
//! gradient accumulation, gradient clipping, LR schedules, and safetensors
//! checkpoint export.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, Budget, OjasError, Tensor};
use ojas_io::SafeTensors;

use crate::optim::{extract_grads_and_clear, Optimizer};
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
}

impl<B: Backend, O: Optimizer<B>> Trainer<B, O> {
    pub fn new(backend: B, optimizer: O, config: TrainerConfig) -> Result<Self, OjasError> {
        config.validate()?;
        Ok(Self {
            tape: Tape::new(backend),
            optimizer,
            config,
        })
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
        let seed = (1.0f64 / batches.len() as f64) as f32;
        let num_params = self.optimizer.params().len();
        let mut accum_grads: Vec<Option<Tensor>> = vec![None; num_params];
        let mut loss_sum = 0.0f64;

        for batch in batches {
            let loss_var = loss_fn(&mut self.tape, batch)?;
            let loss_host = self.tape.backend().download(self.tape.value(loss_var)?)?;
            let loss_vals = loss_host.to_f32_vec()?;
            if loss_vals.len() != 1 || !loss_vals[0].is_finite() {
                self.tape.clear();
                return Err(OjasError::NonFinite { op: OP });
            }
            loss_sum += f64::from(loss_vals[0]);
            self.tape.backward_seeded(loss_var, seed)?;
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

    /// Save model weights (`model.safetensors`) and optimizer state
    /// (`optim.safetensors`) into `dir`, creating `dir` if needed.
    ///
    /// Both files carry matching `step` metadata. Callers should write to
    /// versioned step directories rather than overwriting a live checkpoint.
    pub fn save_checkpoint_dir(&self, store: &ParamStore, dir: &Path) -> Result<(), OjasError> {
        std::fs::create_dir_all(dir).map_err(|e| OjasError::Backend {
            id: self.tape.backend().id(),
            detail: format!("Trainer::save_checkpoint_dir {}: {e}", dir.display()),
        })?;
        self.save_checkpoint(store, &dir.join("model.safetensors"))?;
        self.optimizer
            .save_state(self.tape.backend(), &dir.join("optim.safetensors"))
    }

    /// Restore model weights (`model.safetensors`) and optimizer state
    /// (`optim.safetensors`) from `dir`, verifying matching `step` metadata
    /// across both files before mutating any in-memory state.
    ///
    /// Returns the restored step count.
    pub fn load_checkpoint_dir(
        &mut self,
        store: &ParamStore,
        dir: &Path,
        budget: &Budget,
    ) -> Result<u64, OjasError> {
        const OP: &str = "Trainer::load_checkpoint_dir";
        let backend_id = self.tape.backend().id();
        let model_path = dir.join("model.safetensors");
        let optim_path = dir.join("optim.safetensors");

        let model_st = SafeTensors::open(&model_path).map_err(|e| OjasError::Backend {
            id: backend_id,
            detail: format!("{OP} {}: {e}", model_path.display()),
        })?;
        let optim_st = SafeTensors::open(&optim_path).map_err(|e| OjasError::Backend {
            id: backend_id,
            detail: format!("{OP} {}: {e}", optim_path.display()),
        })?;

        let model_step = model_st
            .metadata()
            .get("step")
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "missing or invalid 'step' metadata in model.safetensors".to_string(),
            })?;
        let optim_step = optim_st
            .metadata()
            .get("step")
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "missing or invalid 'step' metadata in optim.safetensors".to_string(),
            })?;
        if model_step != optim_step {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "step mismatch: model.safetensors has step {model_step}, optim.safetensors has step {optim_step}"
                ),
            });
        }

        // Stage parameters first without mutating `store`, then load optimizer
        // state (which mutates only after full validation), then commit params.
        let staged = store.stage_safetensors(self.tape.backend(), &model_path, budget)?;
        self.optimizer
            .load_state(self.tape.backend(), &optim_path, budget)?;
        store.apply_staged(staged);
        Ok(model_step)
    }
}
