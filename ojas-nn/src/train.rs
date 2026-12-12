//! Lightweight generic training helper for arbitrary tensor batches with
//! gradient accumulation, gradient clipping, LR schedules, and safetensors
//! checkpoint export.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use ojas_autograd::{Tape, Var};
use ojas_core::{
    AutocastGuard, AutocastMode, Backend, Budget, CheckpointV1, DataCursor, OjasError,
    OptimizerCheckpoint, Tensor,
};
use ojas_io::{
    open_nofollow, quote, read_checkpoint_from, recover_checkpoint_dir, save_checkpoint_dir,
    write_checkpoint, CheckpointDirError, StDtype, MODEL_FILE, OPTIM_FILE, STATE_FILE,
    STEP_METADATA_KEY,
};

use crate::optim::{extract_grads_and_clear, Optimizer};
use crate::param::ParamStore;

const NN_STATE_FORMAT: &str = "ojas-nn-v1";
const MAX_STATE_BYTES: u64 = 1 << 20;

fn enter_autocast<B: Backend>(
    backend: &B,
    mode: AutocastMode,
) -> Result<Option<AutocastGuard>, OjasError> {
    match mode {
        AutocastMode::Off => Ok(None),
        AutocastMode::Bf16 => Ok(Some(backend.autocast_region(mode)?)),
    }
}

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
    /// Automatic mixed-precision policy managed around each micro-batch
    /// forward/backward pass. Defaults to [`AutocastMode::Off`].
    pub autocast: AutocastMode,
}

impl TrainerConfig {
    pub fn new(lr: f32) -> Self {
        Self {
            grad_accum_steps: 1,
            max_grad_norm: None,
            lr_schedule: LrSchedule::Constant(lr),
            autocast: AutocastMode::Off,
        }
    }

    /// Set the automatic mixed-precision policy (`AutocastMode::Off` or `AutocastMode::Bf16`).
    pub fn with_autocast(mut self, mode: AutocastMode) -> Self {
        self.autocast = mode;
        self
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
        // Fail fast if Bf16 autocast is requested on a backend that is not
        // wrapped in `ojas_core::Autocast`.
        let _probe = enter_autocast(&backend, config.autocast)?;
        drop(_probe);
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
            // The autocast scope covers forward, loss readback, backward, and
            // gradient extraction; it drops before gradient accumulation,
            // clipping, and the optimizer step so master weights and optimizer
            // moments remain F32.
            let (loss_val, micro_grads) = {
                let _autocast = enter_autocast(self.tape.backend(), self.config.autocast)?;
                let loss_var = loss_fn(&mut self.tape, batch)?;
                let loss_host = self.tape.backend().download(self.tape.value(loss_var)?)?;
                let loss_vals = loss_host.to_f32_vec()?;
                if loss_vals.len() != 1 || !loss_vals[0].is_finite() {
                    self.tape.clear();
                    return Err(OjasError::NonFinite { op: OP });
                }
                self.tape.backward_seeded(loss_var, seed)?;
                let micro_grads = extract_grads_and_clear(&mut self.tape, self.optimizer.params())?;
                (loss_vals[0], micro_grads)
            };
            loss_sum += f64::from(loss_val);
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

    /// Export all parameters in `store` to a single safetensors checkpoint file
    /// with the current training step recorded in metadata.
    pub fn save_checkpoint(&self, store: &ParamStore, path: &Path) -> Result<(), OjasError> {
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "ojas-nn".to_string());
        meta.insert("step".to_string(), self.optimizer.step_count().to_string());
        store.save_safetensors(self.tape.backend(), path, &meta)
    }

    /// Atomically write a three-file checkpoint directory (`model.safetensors`,
    /// `optim.safetensors`, `state.ojck`) using the shared `ojas-io` directory
    /// staging and swap engine.
    pub fn save_checkpoint_dir(&self, store: &ParamStore, dir: &Path) -> Result<(), OjasError> {
        self.save_checkpoint_dir_with_dtype(store, dir, StDtype::F32)
    }

    /// Atomically write a three-file checkpoint directory with `model.safetensors`
    /// encoded in `model_dtype` (`StDtype::F32` or `StDtype::BF16`). Optimizer
    /// state in `optim.safetensors` always remains `F32`.
    pub fn save_checkpoint_dir_with_dtype(
        &self,
        store: &ParamStore,
        dir: &Path,
        model_dtype: StDtype,
    ) -> Result<(), OjasError> {
        let step = self.optimizer.step_count();
        let autocast_str = match self.config.autocast {
            AutocastMode::Off => "off",
            AutocastMode::Bf16 => "bf16",
        };
        let state_cfg = format!(
            "{{\"format\":{},\"grad_accum_steps\":{},\"autocast\":{}}}",
            quote(NN_STATE_FORMAT),
            self.config.grad_accum_steps,
            quote(autocast_str)
        );
        let state = CheckpointV1 {
            config: state_cfg.into_bytes(),
            tokenizer_hash: [0u8; 32],
            git_sha: [0u8; 20],
            weights: Vec::new(),
            optimizer: OptimizerCheckpoint::default(),
            step,
            rng_state: Vec::new(),
            data_cursor: DataCursor::default(),
        };
        let mut model_meta = BTreeMap::new();
        model_meta.insert("format".to_string(), NN_STATE_FORMAT.to_string());
        model_meta.insert(STEP_METADATA_KEY.to_string(), step.to_string());

        let backend = self.tape.backend();
        save_checkpoint_dir(
            dir,
            &[MODEL_FILE, OPTIM_FILE, STATE_FILE],
            STATE_FILE,
            |stage| -> Result<(), OjasError> {
                store.save_safetensors_with_dtype(
                    backend,
                    &stage.join(MODEL_FILE),
                    &model_meta,
                    model_dtype,
                )?;
                self.optimizer
                    .save_state(backend, &stage.join(OPTIM_FILE))?;
                write_checkpoint(&stage.join(STATE_FILE), &state).map_err(|e| {
                    OjasError::OutOfRange {
                        op: "Trainer::save_checkpoint_dir",
                        detail: format!("{STATE_FILE}: {}", e.detail()),
                    }
                })?;
                Ok(())
            },
        )
        .map_err(|err| match err {
            CheckpointDirError::TargetRefused(detail) => OjasError::OutOfRange {
                op: "Trainer::save_checkpoint_dir",
                detail,
            },
            CheckpointDirError::Fill(e) => e,
            CheckpointDirError::Io(e) => OjasError::OutOfRange {
                op: "Trainer::save_checkpoint_dir",
                detail: e.detail().to_string(),
            },
        })
    }

    /// Recover and resume parameters, optimizer state, and step count from a
    /// three-file checkpoint directory written by [`Self::save_checkpoint_dir`].
    pub fn resume_from_dir(
        &mut self,
        store: &ParamStore,
        dir: &Path,
        budget: &Budget,
    ) -> Result<u64, OjasError> {
        const OP: &str = "Trainer::resume_from_dir";
        recover_checkpoint_dir(dir).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: e.detail().to_string(),
        })?;
        let state_path = dir.join(STATE_FILE);
        let state_file = open_nofollow(&state_path).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: e.detail().to_string(),
        })?;
        let state_len = state_file
            .metadata()
            .map_err(|e| OjasError::OutOfRange {
                op: OP,
                detail: format!("{}: {e}", state_path.display()),
            })?
            .len();
        if state_len > MAX_STATE_BYTES {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "{}: larger than the {MAX_STATE_BYTES}-byte state cap",
                    state_path.display()
                ),
            });
        }
        let state = read_checkpoint_from(state_file).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("{}: {}", state_path.display(), e.detail()),
        })?;
        let cfg_text = std::str::from_utf8(&state.config).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("state config is not UTF-8: {e}"),
        })?;
        if !cfg_text.contains(&format!("\"format\":{}", quote(NN_STATE_FORMAT))) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("unexpected checkpoint state format in {cfg_text:?}"),
            });
        }
        let backend = self.tape.backend();
        store.load_safetensors(backend, &dir.join(MODEL_FILE), budget)?;
        self.optimizer
            .load_state(backend, &dir.join(OPTIM_FILE), budget)?;
        if self.optimizer.step_count() != state.step {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "step mismatch: {OPTIM_FILE} has step {}, {STATE_FILE} has step {}",
                    self.optimizer.step_count(),
                    state.step
                ),
            });
        }
        Ok(state.step)
    }
}
