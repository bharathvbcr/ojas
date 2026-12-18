//! Ergonomic [`Tape`] model adapter for [`BatchStepProvider`].
//!
//! Custom models implement [`ModelStep<Batch>`] — just a forward pass over
//! `&mut Tape<&B>` returning a scalar loss [`Var`] — and register their
//! parameters in a [`ParamRegistry`]. [`TapeModelAdapter<B, M>`] then
//! implements [`BatchStepProvider<Batch>`] automatically, handling:
//!
//! - Leaf binding (trainable vs frozen) and explicit [`Tape::clear()`] before
//!   any parameter mutation.
//! - Gradient bank accumulation (`Overwrite` / `Add`) and `grad_sq_norm`.
//! - All-or-nothing device AdamW updates via [`DeviceAdamW`].
//! - Host parameter readbacks (`read_parameters`) and moment inspection.
//! - Atomic safetensors checkpointing (`save_state_with` / `load_state_with`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use ojas_autograd::{Tape, Var};
use ojas_core::{
    step::{
        check_per_entry, BankMode, BatchStepProvider, CheckpointContext, ParamSpec, StepError,
        StorageDtype,
    },
    AdamWConfig, Backend, BackendId, DType, OjasError, Tensor,
};
use ojas_io::{encode_f32_as, write_safetensors, IoError, SafeTensors, StDtype, TensorOut};

use crate::optim::{DeviceAdamW, OptimError};

/// Format tag written into safetensors metadata by [`TapeModelAdapter`].
const CHECKPOINT_FORMAT: &str = "ojas-tape-model-v1";

fn contract(detail: impl Into<String>) -> StepError {
    StepError::Contract(detail.into())
}

fn io_err(e: IoError) -> StepError {
    StepError::Io(e.to_string())
}

fn core_err(e: OjasError) -> StepError {
    match e {
        OjasError::Unsupported { op, detail } => StepError::Unsupported(format!("{op}: {detail}")),
        other => StepError::Backend(other.to_string()),
    }
}

fn optim_err(e: OptimError) -> StepError {
    match e {
        OptimError::NonFiniteGrad { .. } => StepError::Backend(e.to_string()),
        OptimError::Refused { source, .. } => core_err(source),
        OptimError::Sync(source) | OptimError::SyncAfterApply(source) => core_err(source),
        OptimError::Applied { source, .. } => core_err(source),
    }
}

fn place<B: Backend>(backend: &B, tensor: Tensor) -> Result<Tensor, StepError> {
    if backend.id() == BackendId::Cpu {
        Ok(tensor)
    } else {
        backend.upload(&tensor).map_err(core_err)
    }
}

fn zero_tensor<B: Backend>(backend: &B, shape: &[usize]) -> Result<Tensor, StepError> {
    let z = Tensor::zeros(shape, DType::F32, backend.budget()).map_err(core_err)?;
    place(backend, z)
}

fn download_f32<B: Backend>(backend: &B, tensor: &Tensor) -> Result<Vec<f32>, StepError> {
    backend.sync().map_err(core_err)?;
    backend
        .download(tensor)
        .and_then(|t| t.to_f32_vec())
        .map_err(core_err)
}

fn read_scalar_loss<B: Backend>(backend: &B, tensor: &Tensor) -> Result<f64, StepError> {
    let n = tensor.num_elements().map_err(core_err)?;
    if n != 1 {
        return Err(contract(format!(
            "ModelStep::forward must return a scalar loss (1 element), got shape {:?}",
            tensor.shape()
        )));
    }
    let vals = download_f32(backend, tensor)?;
    let loss = vals[0];
    if !loss.is_finite() {
        return Err(StepError::Backend(format!(
            "ModelStep::forward produced non-finite loss {loss}"
        )));
    }
    Ok(f64::from(loss))
}

/// Ordered registry of named model parameters (trainable and frozen).
#[derive(Default)]
pub struct ParamRegistry {
    specs: Vec<ParamSpec>,
    tensors: Vec<Tensor>,
    names: BTreeSet<String>,
}

impl ParamRegistry {
    /// Create an empty parameter registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a trainable `F32` parameter tensor and return its index into
    /// the `params: &[Var]` slice passed to [`ModelStep::forward`].
    pub fn add(&mut self, name: impl Into<String>, tensor: Tensor) -> Result<usize, StepError> {
        self.insert(name.into(), tensor, true)
    }

    /// Register a frozen parameter tensor (not updated by AdamW, bound via
    /// [`Tape::frozen_leaf`]) and return its index into `params: &[Var]`.
    pub fn add_frozen(
        &mut self,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<usize, StepError> {
        self.insert(name.into(), tensor, false)
    }

    fn insert(
        &mut self,
        name: String,
        tensor: Tensor,
        trainable: bool,
    ) -> Result<usize, StepError> {
        if name.is_empty() {
            return Err(contract("parameter name must not be empty"));
        }
        if !self.names.insert(name.clone()) {
            return Err(contract(format!("duplicate parameter name {name:?}")));
        }
        let storage = match tensor.dtype() {
            DType::F32 => StorageDtype::F32,
            DType::Bf16 => {
                if trainable {
                    return Err(contract(format!(
                        "trainable parameter {name:?} must be F32, got BF16"
                    )));
                }
                StorageDtype::Bf16
            }
            other => {
                return Err(contract(format!(
                    "parameter {name:?} has unsupported dtype {other:?}"
                )));
            }
        };
        let idx = self.specs.len();
        self.specs.push(ParamSpec {
            name,
            shape: tensor.shape().to_vec(),
            trainable,
            storage,
        });
        self.tensors.push(tensor);
        Ok(idx)
    }

    /// Slice of registered parameter specifications in registration order.
    pub fn specs(&self) -> &[ParamSpec] {
        &self.specs
    }

    /// Number of registered parameters (trainable and frozen).
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Whether no parameters have been registered.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }
}

/// Minimal contract for a custom differentiable model trained via
/// [`TapeModelAdapter`].
pub trait ModelStep<Batch: ?Sized> {
    /// Run one forward pass on `tape` using `params` (in [`ParamRegistry`]
    /// order) and `batch`, returning a scalar loss [`Var`].
    fn forward<B: Backend>(
        &mut self,
        tape: &mut Tape<&B>,
        params: &[Var],
        batch: &Batch,
    ) -> Result<Var, OjasError>;

    /// Human-readable description for trainer diagnostics.
    fn describe(&self) -> String {
        std::any::type_name::<Self>().to_string()
    }

    /// Extra metadata key-value pairs stored in safetensors checkpoints and
    /// verified on resume (e.g., architecture dimensions or format tags).
    fn checkpoint_metadata(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Safetensors file name written inside the checkpoint's `provider/`
    /// directory.
    fn state_file(&self) -> &str {
        "model_state.safetensors"
    }
}

/// Generic [`BatchStepProvider`] adapter wrapping any [`Backend`] and
/// [`ModelStep<Batch>`].
///
/// Manages parameter placement, tape execution and [`Tape::clear()`], gradient
/// accumulation, all-or-nothing [`DeviceAdamW`] steps, and atomic safetensors
/// checkpoints.
pub struct TapeModelAdapter<B: Backend, M> {
    backend: B,
    model: M,
    specs: Vec<ParamSpec>,
    trainable_indices: Vec<usize>,
    params: Vec<Tensor>,
    grads: Vec<Option<Tensor>>,
    optim: DeviceAdamW,
}

impl<B: Backend, M> TapeModelAdapter<B, M> {
    /// Construct an adapter from a backend, model, and registered parameters.
    ///
    /// Uploads parameters to `backend` if it is a device backend and allocates
    /// zeroed `DeviceAdamW` moment buffers on `backend.budget()`.
    pub fn new(backend: B, model: M, registry: ParamRegistry) -> Result<Self, StepError> {
        let trainable_indices: Vec<usize> = registry
            .specs
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.trainable.then_some(i))
            .collect();
        if trainable_indices.is_empty() {
            return Err(contract(
                "TapeModelAdapter requires at least one trainable parameter",
            ));
        }
        let trainable_specs: Vec<ParamSpec> = trainable_indices
            .iter()
            .map(|&i| registry.specs[i].clone())
            .collect();
        let mut params = Vec::with_capacity(registry.tensors.len());
        for t in registry.tensors {
            params.push(place(&backend, t)?);
        }
        let optim = DeviceAdamW::new(&backend, &trainable_specs).map_err(core_err)?;
        let grads = vec![None; trainable_indices.len()];
        Ok(Self {
            backend,
            model,
            specs: registry.specs,
            trainable_indices,
            params,
            grads,
            optim,
        })
    }

    /// Shared reference to the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Shared reference to the wrapped model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Mutable reference to the wrapped model.
    pub fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// Download each trainable parameter's `(first, second)` AdamW moments to
    /// the host.
    pub fn read_moments(&self) -> Result<crate::optim::MomentSnapshot, StepError> {
        self.optim.read_moments(&self.backend).map_err(core_err)
    }

    fn checkpoint_meta<Batch: ?Sized>(
        &self,
        ctx: &CheckpointContext,
    ) -> Result<Vec<(String, String)>, StepError>
    where
        M: ModelStep<Batch>,
    {
        let mut meta = vec![
            ("format".to_string(), CHECKPOINT_FORMAT.to_string()),
            ("optimizer_step".to_string(), ctx.optimizer_step.to_string()),
            ("seed".to_string(), ctx.seed.to_string()),
            ("epoch".to_string(), ctx.epoch.to_string()),
            ("consumed_digest".to_string(), ctx.consumed_digest.clone()),
        ];
        for (k, v) in self.model.checkpoint_metadata() {
            if meta.iter().any(|(ek, _)| ek == &k) {
                return Err(contract(format!(
                    "model checkpoint_metadata key {k:?} collides with reserved key"
                )));
            }
            meta.push((k, v));
        }
        Ok(meta)
    }
}

impl<B, M, Batch> BatchStepProvider<Batch> for TapeModelAdapter<B, M>
where
    B: Backend,
    M: ModelStep<Batch>,
    Batch: ?Sized,
{
    fn parameters(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn supports_lr_scale(&self) -> bool {
        true
    }

    fn describe(&self) -> String {
        self.model.describe()
    }

    fn step_count(&self) -> u64 {
        self.optim.step_count()
    }

    fn accumulate(&mut self, batch: &Batch, mode: BankMode) -> Result<f64, StepError> {
        let mut tape = Tape::new(&self.backend);
        let mut param_vars = Vec::with_capacity(self.params.len());
        for (spec, tensor) in self.specs.iter().zip(&self.params) {
            let var = if spec.trainable {
                tape.leaf(tensor.clone()).map_err(core_err)?
            } else {
                tape.frozen_leaf(tensor.clone()).map_err(core_err)?
            };
            param_vars.push(var);
        }

        let loss_var = self
            .model
            .forward(&mut tape, &param_vars, batch)
            .map_err(core_err)?;
        let loss = {
            let loss_tensor = tape.value(loss_var).map_err(core_err)?;
            read_scalar_loss(&self.backend, loss_tensor)?
        };

        tape.backward(loss_var).map_err(core_err)?;
        let mut extracted: Vec<Option<Tensor>> = Vec::with_capacity(self.trainable_indices.len());
        for &idx in &self.trainable_indices {
            extracted.push(tape.take_grad(param_vars[idx]).map_err(core_err)?.present());
        }
        // Release every handle the tape holds on `self.params` before returning.
        tape.clear();
        drop(tape);

        for (slot, (&idx, grad_opt)) in self
            .grads
            .iter_mut()
            .zip(self.trainable_indices.iter().zip(extracted))
        {
            let g = match grad_opt {
                Some(g) => g,
                None => zero_tensor(&self.backend, &self.specs[idx].shape)?,
            };
            match mode {
                BankMode::Overwrite => *slot = Some(g),
                BankMode::Add => {
                    let acc = slot.as_mut().ok_or_else(|| {
                        contract("BankMode::Add called before BankMode::Overwrite")
                    })?;
                    self.backend.accumulate_grad(acc, &g).map_err(core_err)?;
                }
            }
        }

        Ok(loss)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        let mut sq = 0.0f64;
        for (k, slot) in self.grads.iter().enumerate() {
            let Some(g) = slot else {
                return Err(contract(format!(
                    "grad_sq_norm called before accumulate populated gradient {k}"
                )));
            };
            let vals = download_f32(&self.backend, g)?;
            for &x in &vals {
                if !x.is_finite() {
                    return Ok(f64::NAN);
                }
                sq += f64::from(x) * f64::from(x);
            }
        }
        Ok(sq)
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        let n = self.trainable_indices.len();
        check_per_entry(n, lr_scale, weight_decay)?;
        let expected_step = self.optim.step_count().saturating_add(1);
        if step != expected_step {
            return Err(contract(format!(
                "adamw_step expected step {expected_step}, got {step}"
            )));
        }
        if self.grads.iter().any(Option::is_none) {
            return Err(contract(
                "adamw_step called before accumulate populated every gradient",
            ));
        }

        let names: Vec<&str> = self
            .trainable_indices
            .iter()
            .map(|&idx| self.specs[idx].name.as_str())
            .collect();
        let configs: Vec<AdamWConfig> = (0..n)
            .map(|k| AdamWConfig {
                lr: hyper.lr * lr_scale[k],
                beta1: hyper.beta1,
                beta2: hyper.beta2,
                eps: hyper.eps,
                weight_decay: weight_decay[k],
                grad_scale: 1.0,
            })
            .collect();

        // Take grads out into a contiguous Vec so DeviceAdamW::step can mutate
        // them if grad_scale != 1.0, and restore on error so the bank is intact.
        let mut grads: Vec<Tensor> = self
            .grads
            .iter_mut()
            .map(|slot| slot.take().expect("checked non-None above"))
            .collect();

        // Extract trainable parameters into a contiguous Vec (moving the handle,
        // no clone so refcount stays 1 for in-place update).
        let placeholder =
            Tensor::zeros(&[1], DType::F32, self.backend.budget()).map_err(core_err)?;
        let mut trainable_params: Vec<Tensor> = self
            .trainable_indices
            .iter()
            .map(|&idx| std::mem::replace(&mut self.params[idx], placeholder.clone()))
            .collect();

        let step_res = self.optim.step(
            &self.backend,
            &names,
            &mut trainable_params,
            &mut grads,
            &configs,
            hyper.grad_scale as f32,
            None,
        );

        // Always put trainable parameters back in place.
        for (&idx, param) in self.trainable_indices.iter().zip(trainable_params) {
            self.params[idx] = param;
        }

        match step_res {
            Ok(()) => Ok(()),
            Err(e) => {
                // Restore gradients on refusal so nothing is lost.
                for (slot, g) in self.grads.iter_mut().zip(grads) {
                    *slot = Some(g);
                }
                Err(optim_err(e))
            }
        }
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        let mut out = Vec::with_capacity(self.trainable_indices.len());
        for &idx in &self.trainable_indices {
            out.push(download_f32(&self.backend, &self.params[idx])?);
        }
        Ok(out)
    }

    fn save_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        if self.optim.step_count() != context.optimizer_step {
            return Err(contract(format!(
                "the provider is at step {} but the checkpoint context says {}",
                self.optim.step_count(),
                context.optimizer_step
            )));
        }
        let n = self.trainable_indices.len();
        let mut names = Vec::with_capacity(3 * n);
        let mut data = Vec::with_capacity(3 * n);
        let mut shapes = Vec::with_capacity(n);
        for (&idx, (m1, m2)) in self.trainable_indices.iter().zip(self.optim.moments()) {
            let spec = &self.specs[idx];
            shapes.push(spec.shape.iter().map(|&d| d as u64).collect::<Vec<u64>>());
            for (suffix, t) in [("", &self.params[idx]), (".adam_m", m1), (".adam_v", m2)] {
                names.push(format!("{}{suffix}", spec.name));
                let host = download_f32(&self.backend, t)?;
                data.push(encode_f32_as(StDtype::F32, &host).map_err(io_err)?);
            }
        }
        let items: Vec<TensorOut<'_>> = names
            .iter()
            .zip(&data)
            .enumerate()
            .map(|(i, (name, bytes))| TensorOut {
                name,
                dtype: StDtype::F32,
                shape: &shapes[i / 3],
                data: bytes,
            })
            .collect();
        let meta = self.checkpoint_meta(context)?;
        let meta_refs: Vec<(&str, &str)> =
            meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let path = dir.join(self.model.state_file());
        write_safetensors(&path, &items, &meta_refs).map_err(io_err)?;
        Ok(vec![path])
    }

    fn load_state_with(
        &mut self,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), StepError> {
        let path = dir.join(self.model.state_file());
        let file = SafeTensors::open(&path).map_err(io_err)?;
        let want_meta = self.checkpoint_meta(context)?;
        let got_meta = file.metadata();
        if got_meta.len() != want_meta.len() {
            return Err(contract(format!(
                "the checkpoint has {} metadata keys, expected {}",
                got_meta.len(),
                want_meta.len()
            )));
        }
        for (key, value) in &want_meta {
            match got_meta.get(key.as_str()) {
                Some(v) if v == value => {}
                other => {
                    return Err(contract(format!(
                        "the checkpoint's {key} is {other:?}, expected {value:?}"
                    )));
                }
            }
        }
        let expected: BTreeSet<String> = self
            .trainable_indices
            .iter()
            .flat_map(|&idx| {
                let name = &self.specs[idx].name;
                [
                    name.clone(),
                    format!("{name}.adam_m"),
                    format!("{name}.adam_v"),
                ]
            })
            .collect();
        let found: BTreeSet<String> = file.names().map(str::to_owned).collect();
        if found != expected {
            return Err(contract(format!(
                "the checkpoint holds tensors {found:?}, expected {expected:?}"
            )));
        }
        let read_tensor = |name: &str, shape: &[usize]| -> Result<Tensor, StepError> {
            let (got_shape, values) = file.read_f32(name).map_err(io_err)?;
            let want_shape: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            if got_shape != want_shape {
                return Err(contract(format!(
                    "{name} has shape {got_shape:?}, expected {want_shape:?}"
                )));
            }
            if values.iter().any(|x| !x.is_finite()) {
                return Err(contract(format!("{name} holds a non-finite value")));
            }
            let host = Tensor::from_f32(&values, shape, self.backend.budget()).map_err(core_err)?;
            place(&self.backend, host)
        };

        let mut restored_params = Vec::with_capacity(self.trainable_indices.len());
        let mut restored_moments = Vec::with_capacity(self.trainable_indices.len());
        for &idx in &self.trainable_indices {
            let spec = &self.specs[idx];
            restored_params.push(read_tensor(&spec.name, &spec.shape)?);
            restored_moments.push((
                read_tensor(&format!("{}.adam_m", spec.name), &spec.shape)?,
                read_tensor(&format!("{}.adam_v", spec.name), &spec.shape)?,
            ));
        }

        // Atomic commit: everything has been validated and uploaded.
        self.optim
            .restore(&self.backend, restored_moments, context.optimizer_step)
            .map_err(core_err)?;
        for (&idx, param) in self.trainable_indices.iter().zip(restored_params) {
            self.params[idx] = param;
        }
        for slot in &mut self.grads {
            *slot = None;
        }
        Ok(())
    }
}
