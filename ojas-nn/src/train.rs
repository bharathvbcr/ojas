//! Lightweight generic training helper for arbitrary tensor batches with
//! gradient accumulation, gradient clipping, LR schedules, and safetensors
//! checkpoint export.
//!
//! # Example
//!
//! ```
//! use ojas_nn::LrSchedule;
//!
//! let sched = LrSchedule::LinearWarmupCosine {
//!     base_lr: 1e-2,
//!     min_lr: 1e-4,
//!     warmup_steps: 4,
//!     total_steps: 20,
//! };
//! assert!(sched.lr_at(0) < sched.lr_at(3));
//! assert!((sched.lr_at(3) - 1e-2).abs() < 1e-6);
//! assert!((sched.lr_at(20) - 1e-4).abs() < 1e-6);
//! ```

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ffi::OsStr;
use std::fs;
use std::path::Path;

use ojas_autograd::{Tape, Var};
use ojas_core::{
    AutocastMode, Backend, Budget, CheckpointV1, DataCursor, OjasError, OptimizerCheckpoint, Tensor,
};
use ojas_io::{
    open_nofollow, parse_json, quote, read_checkpoint_from, recover_replaced_dir,
    replace_dir_with_if, write_checkpoint, IoError, JsonValue, SafeTensors,
};

use crate::exec::Eval;
use crate::optim::{extract_grads, GradScaler, GradScalerConfig, Optimizer, GRAD_ABS_LIMIT};
use crate::param::{ParamStore, StagingTransaction};

/// Weights file inside an atomic checkpoint directory.
pub const MODEL_FILE: &str = "model.safetensors";
/// Optimizer state file inside an atomic checkpoint directory.
pub const OPTIM_FILE: &str = "optim.safetensors";
/// Checkpoint metadata file inside an atomic checkpoint directory.
pub const STATE_FILE: &str = "state.ojck";
/// Format identifier recorded in `state.ojck` and `model.safetensors` for `ojas-nn` checkpoints.
pub const STATE_FORMAT: &str = "ojas-nn-v1";

const FINDER_FILE: &str = ".DS_Store";
const MAX_STATE_BYTES: u64 = 1 << 20;

/// Learning-rate schedule evaluated at each optimizer step (0-indexed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedule {
    /// `Constant` variant (constant).
    Constant(f32),
    /// `LinearWarmupCosine` variant (linear warmup cosine).
    LinearWarmupCosine {
        /// Base lr (`base_lr`).
        base_lr: f32,
        /// Min lr (`min_lr`).
        min_lr: f32,
        /// Warmup steps (`warmup_steps`).
        warmup_steps: u64,
        /// Total steps (`total_steps`).
        total_steps: u64,
    },
    /// `StepDecay` variant (step decay).
    StepDecay {
        /// Base lr (`base_lr`).
        base_lr: f32,
        /// Gamma (`gamma`).
        gamma: f32,
        /// Step size (`step_size`).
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
    /// Creates a new instance.
    pub fn new(lr: f32) -> Self {
        Self {
            grad_accum_steps: 1,
            max_grad_norm: None,
            lr_schedule: LrSchedule::Constant(lr),
        }
    }

    /// Executes or returns validate.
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
    /// Creates a new instance.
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

    /// Returns the configured [`AutocastMode`] for training steps.
    pub fn autocast_mode(&self) -> AutocastMode {
        self.autocast
    }

    /// Returns the active [`GradScaler`], if dynamic loss scaling is enabled.
    pub fn grad_scaler(&self) -> Option<&GradScaler> {
        self.grad_scaler.as_ref()
    }

    /// Returns whether the most recent optimizer step was skipped due to non-finite gradients.
    pub fn last_step_skipped(&self) -> bool {
        self.last_step_skipped
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        self.tape.backend()
    }

    /// Consume the trainer and return its underlying backend.
    pub fn into_backend(self) -> B {
        self.tape.into_backend()
    }

    /// Run an evaluation closure against a borrowed [`Eval<&B>`] sharing this
    /// trainer's backend without cloning it or recording gradients.
    pub fn with_eval<R>(
        &self,
        f: impl FnOnce(&mut Eval<&B>) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        let mut eval = Eval::new(self.tape.backend());
        f(&mut eval)
    }

    /// Executes or returns optimizer.
    pub fn optimizer(&self) -> &O {
        &self.optimizer
    }

    /// Executes or returns optimizer mut.
    pub fn optimizer_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }

    /// Run `f` against the owned [`Tape<B>`] in evaluation mode with gradients
    /// disabled (`with_no_grad` + `with_eval_mode`), clearing the tape
    /// afterward so temporary activations are freed and no parameter handles
    /// remain retained.
    pub fn eval<R>(
        &mut self,
        f: impl FnOnce(&mut Tape<B>) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        let result = self.tape.with_no_grad(|tape| tape.with_eval_mode(f));
        self.tape.discard_staged();
        self.tape.clear();
        result
    }

    fn abort_step(&mut self) {
        for p in self.optimizer.params() {
            p.clear_bound_vars();
        }
        self.tape.clear();
        self.tape.discard_staged();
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
        let tx = StagingTransaction::begin();
        self.tape.discard_staged();
        let base_seed = (1.0f64 / batches.len() as f64) as f32;
        let seed = match &self.grad_scaler {
            Some(scaler) => scaler.scale_seed(base_seed),
            None => base_seed,
        };
        let num_params = self.optimizer.params().len();
        let mut accum_grads: Vec<Option<Tensor>> = vec![None; num_params];
        let mut loss_sum = 0.0f64;

        for batch in batches {
            let micro_res: Result<(f64, Vec<Option<Tensor>>), OjasError> = (|| {
                let _ac_guard = if self.autocast != AutocastMode::Off {
                    Some(self.tape.backend().autocast_region(self.autocast)?)
                } else {
                    None
                };
                let loss_var = loss_fn(&mut self.tape, batch)?;
                let loss_tensor = self.tape.value(loss_var)?;
                let loss_shape = loss_tensor.shape().to_vec();
                let loss_host = self.tape.backend().download(loss_tensor)?;
                let loss_vals = loss_host.to_f32_vec()?;
                if loss_vals.len() != 1 {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "expected scalar loss (1 element), got shape {loss_shape:?} ({} elements)",
                            loss_vals.len()
                        ),
                    });
                }
                if !loss_vals[0].is_finite() {
                    return Err(OjasError::NonFinite { op: OP });
                }
                self.tape.backward_seeded(loss_var, seed)?;
                drop(_ac_guard);
                let micro_grads = extract_grads(&mut self.tape, self.optimizer.params())?;
                Ok((f64::from(loss_vals[0]), micro_grads))
            })();
            let (loss_val, micro_grads) = match micro_res {
                Ok(v) => {
                    self.tape.clear();
                    v
                }
                Err(e) => {
                    self.abort_step();
                    return Err(e);
                }
            };
            loss_sum += loss_val;
            for (slot, g_opt) in accum_grads.iter_mut().zip(micro_grads) {
                if let Some(g) = g_opt {
                    match slot.as_mut() {
                        Some(existing) => {
                            if let Err(err) = self.tape.backend().accumulate_grad(existing, &g) {
                                self.abort_step();
                                return Err(err);
                            }
                        }
                        None => *slot = Some(g),
                    }
                }
            }
        }

        if let Some(scaler) = self.grad_scaler.as_mut() {
            let all_finite = match scaler.unscale_and_check(self.tape.backend(), &mut accum_grads) {
                Ok(v) => v,
                Err(err) => {
                    self.tape.discard_staged();
                    return Err(err);
                }
            };
            if !all_finite {
                self.tape.discard_staged();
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
                match self
                    .tape
                    .backend()
                    .clip_grad_norm(&mut present_grads, max_norm)
                {
                    Ok(n) => n,
                    Err(err) => {
                        self.tape.discard_staged();
                        return Err(err);
                    }
                }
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
        let step_res = match self.config.max_grad_norm {
            Some(max_norm) if max_norm <= GRAD_ABS_LIMIT => {
                self.optimizer
                    .step_with_checked_grads(self.tape.backend(), &accum_grads, max_norm)
            }
            _ => self
                .optimizer
                .step_with_grads(self.tape.backend(), &accum_grads),
        };
        if let Err(err) = step_res {
            self.tape.discard_staged();
            return Err(err);
        }
        tx.commit();
        self.tape.commit_staged();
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

    /// Atomically write a 3-file checkpoint directory (`model.safetensors`,
    /// `optim.safetensors`, `state.ojck`) via a staging directory and atomic
    /// swap ([`ojas_io::replace_dir_with_if`]).
    ///
    /// Refuses to overwrite an existing non-empty directory unless it is a
    /// prior `ojas-nn` checkpoint directory, leaving unrelated directories
    /// untouched.
    pub fn save_checkpoint_dir(&self, store: &ParamStore, dir: &Path) -> Result<(), OjasError> {
        const OP: &str = "Trainer::save_checkpoint_dir";
        let backend = self.tape.backend();
        let step = self.optimizer.step_count();
        let mut model_meta = BTreeMap::new();
        model_meta.insert("format".to_string(), STATE_FORMAT.to_string());
        model_meta.insert("step".to_string(), step.to_string());

        let state = CheckpointV1 {
            config: format!("{{\"format\":{}}}", quote(STATE_FORMAT)).into_bytes(),
            tokenizer_hash: [0; 32],
            git_sha: [0; 20],
            weights: Vec::new(),
            optimizer: OptimizerCheckpoint::default(),
            step,
            rng_state: Vec::new(),
            data_cursor: DataCursor::default(),
            shard_digest: None,
        };

        let failed: RefCell<Option<OjasError>> = RefCell::new(None);
        let keep = |e: OjasError| {
            let detail = e.to_string();
            *failed.borrow_mut() = Some(e);
            IoError::new(detail)
        };

        let swapped = replace_dir_with_if(
            dir,
            |existing| {
                check_save_target(existing)
                    .map_err(|detail| keep(OjasError::OutOfRange { op: OP, detail }))
            },
            |stage| {
                store
                    .save_safetensors(backend, &stage.join(MODEL_FILE), &model_meta)
                    .and_then(|()| self.optimizer.save_state(backend, &stage.join(OPTIM_FILE)))
                    .and_then(|()| {
                        write_checkpoint(&stage.join(STATE_FILE), &state).map_err(|e| {
                            OjasError::OutOfRange {
                                op: OP,
                                detail: format!("{STATE_FILE}: {}", e.detail()),
                            }
                        })
                    })
                    .map_err(keep)
            },
        );

        match (swapped, failed.into_inner()) {
            (Ok(()), _) => Ok(()),
            (Err(_), Some(err)) => Err(err),
            (Err(e), None) => Err(OjasError::OutOfRange {
                op: OP,
                detail: e.detail().to_string(),
            }),
        }
    }

    /// Recover any interrupted directory swap at `dir`, validate all three
    /// checkpoint files (`state.ojck`, `model.safetensors`, `optim.safetensors`),
    /// and restore parameters, optimizer state, step count, and learning rate
    /// all-or-nothing.
    ///
    /// On any error, existing parameters in `store` and optimizer state remain
    /// untouched.
    pub fn resume_checkpoint_dir(
        &mut self,
        store: &ParamStore,
        dir: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        const OP: &str = "Trainer::resume_checkpoint_dir";
        recover_replaced_dir(dir).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: e.detail().to_string(),
        })?;

        let state = read_nn_state(&dir.join(STATE_FILE), OP)?;
        let expected_step = state.step;
        let step_str = expected_step.to_string();

        let model_path = dir.join(MODEL_FILE);
        let model_file = open_nofollow(&model_path).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("{}: {}", model_path.display(), e.detail()),
        })?;
        let model_st = SafeTensors::from_file(model_file).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("{}: {}", model_path.display(), e.detail()),
        })?;
        match model_st.metadata().get("format").map(String::as_str) {
            Some(fmt) if fmt == STATE_FORMAT => {}
            other => {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!(
                        "{MODEL_FILE}: format metadata is {other:?}, expected {STATE_FORMAT:?}"
                    ),
                });
            }
        }
        match model_st.metadata().get("step").map(String::as_str) {
            Some(s) if s == step_str => {}
            other => {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!(
                        "{MODEL_FILE}: step metadata is {other:?}, expected {step_str:?}"
                    ),
                });
            }
        }

        let optim_path = dir.join(OPTIM_FILE);
        let optim_file = open_nofollow(&optim_path).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("{}: {}", optim_path.display(), e.detail()),
        })?;
        let optim_st = SafeTensors::from_file(optim_file).map_err(|e| OjasError::OutOfRange {
            op: OP,
            detail: format!("{}: {}", optim_path.display(), e.detail()),
        })?;
        match optim_st.metadata().get("step").map(String::as_str) {
            Some(s) if s == step_str => {}
            other => {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!(
                        "{OPTIM_FILE}: step metadata is {other:?}, expected {step_str:?}"
                    ),
                });
            }
        }
        drop(optim_st);

        // Stage parameter loads without mutating `store`, then load optimizer
        // state (which is itself all-or-nothing). Only after both succeed do we
        // commit parameters into `store` and sync the learning rate.
        let staged_params = store.prepare_load_safetensors_from(
            self.tape.backend(),
            &model_st,
            &model_path,
            budget,
            OP,
        )?;
        self.optimizer
            .load_state(self.tape.backend(), &optim_path, budget)?;
        store.apply_loaded(staged_params);
        let next_lr = self.config.lr_schedule.lr_at(expected_step);
        self.optimizer.set_lr(next_lr);
        Ok(())
    }
}

/// Check whether an existing directory may be atomically replaced by an
/// `ojas-nn` checkpoint. Only an empty directory (modulo a regular `.DS_Store`)
/// or a prior `ojas-nn-v1` checkpoint holding `state.ojck` and no unrelated
/// files is allowed.
fn check_save_target(dir: &Path) -> Result<(), String> {
    let what = dir.display();
    let files = [MODEL_FILE, OPTIM_FILE, STATE_FILE];
    let listed = files.join(", ");
    let refuse = |why: String| {
        Err(format!(
            "{what}: {why}; save_checkpoint_dir replaces only an absent path, an empty directory, \
             or a prior ojas-nn checkpoint ({listed}) and left it untouched"
        ))
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
    };
    let mut held = 0usize;
    let mut has_state = false;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
        };
        let name = entry.file_name();
        if name == OsStr::new(FINDER_FILE) {
            match entry.file_type() {
                Ok(kind) if kind.is_file() => continue,
                _ => return refuse(format!("{FINDER_FILE} is not a regular file")),
            }
        }
        if !files.iter().any(|f| name == OsStr::new(f)) {
            return refuse(format!(
                "not a checkpoint directory: contains {:?}",
                name.to_string_lossy()
            ));
        }
        match entry.file_type() {
            Ok(kind) if kind.is_file() => {}
            Ok(_) => {
                return refuse(format!(
                    "{:?} is not a regular file",
                    name.to_string_lossy()
                ));
            }
            Err(e) => return refuse(format!("{:?} cannot be inspected ({e})", name)),
        }
        has_state |= name == OsStr::new(STATE_FILE);
        held += 1;
    }
    if held > 0 {
        if !has_state {
            return refuse(format!("not a checkpoint directory: missing {STATE_FILE}"));
        }
        if let Err(e) = read_nn_state(&dir.join(STATE_FILE), "Trainer::save_checkpoint_dir") {
            return refuse(format!(
                "existing {STATE_FILE} is not an ojas-nn checkpoint ({e})"
            ));
        }
    }
    Ok(())
}

/// Read and validate `state.ojck` for an `ojas-nn-v1` checkpoint directory.
fn read_nn_state(path: &Path, op: &'static str) -> Result<CheckpointV1, OjasError> {
    let what = path.display();
    let refuse = |detail: String| OjasError::OutOfRange { op, detail };
    let file = open_nofollow(path).map_err(|e| refuse(format!("{what}: {}", e.detail())))?;
    let len = file
        .metadata()
        .map_err(|e| refuse(format!("{what}: {e}")))?
        .len();
    if len > MAX_STATE_BYTES {
        return Err(refuse(format!(
            "{what}: larger than the {MAX_STATE_BYTES}-byte state cap"
        )));
    }
    let state =
        read_checkpoint_from(file).map_err(|e| refuse(format!("{what}: {}", e.detail())))?;
    let opt = &state.optimizer;
    let sections = [
        ("weights", state.weights.len()),
        ("muon_momentum", opt.muon_momentum.len()),
        ("adamw_first_moment", opt.adamw_first_moment.len()),
        ("adamw_second_moment", opt.adamw_second_moment.len()),
    ];
    if let Some((name, n)) = sections.iter().find(|(_, n)| *n != 0) {
        return Err(refuse(format!(
            "{what}: {name} has {n} entries; directory checkpoints keep tensor sections empty"
        )));
    }
    let text = std::str::from_utf8(&state.config)
        .map_err(|e| refuse(format!("{what}: state config is not UTF-8: {e}")))?;
    let parsed = parse_json(text)
        .map_err(|e| refuse(format!("{what}: invalid state config JSON: {}", e.detail())))?;
    let obj = parsed.as_object().map_err(|e| {
        refuse(format!(
            "{what}: state config must be a JSON object: {}",
            e.detail()
        ))
    })?;
    let format = obj
        .iter()
        .find(|(k, _)| k == "format")
        .and_then(|(_, v)| match v {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        });
    if format != Some(STATE_FORMAT) {
        return Err(refuse(format!(
            "{what}: state format is {format:?}, expected {STATE_FORMAT:?}"
        )));
    }
    Ok(state)
}
