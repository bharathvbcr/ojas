//! Stateful, device-resident, lifecycle-safe optimizers (`AdamW`, `Sgd`, `Muon`).
//!
//! Every optimizer:
//! 1. Allocates and owns its moment/velocity tensors against an explicit [`Budget`].
//! 2. Extracts gradients via [`Tape::take_grad`] and calls [`Tape::clear`] before
//!    mutating any parameter, preventing shared-ownership refusal.
//! 3. Applies an all-or-nothing finite check across all gradients before any
//!    parameter or moment tensor is mutated.

use std::collections::HashSet;
use std::path::Path;

use ojas_autograd::{Grad, Tape};
use ojas_core::{
    adamw_step_dims, check_adamw, muon_ns5_step_dims, AdamWBatchEntry, AdamWConfig, Backend,
    BackendId, Budget, DType, MuonNs5Config, OjasError, Tensor,
};
use ojas_io::{encode_f32_as, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

use crate::param::Parameter;

/// Largest f32 whose square is finite (`2^64 - 2^40`), matching `ojas-model`'s
/// all-or-nothing AdamW finite guard.
pub const GRAD_ABS_LIMIT: f32 = 1.844_674_3e19;

/// Extract gradients for `params` from `tape` via [`Tape::take_grad`], then
/// call [`Tape::clear`] so all tape clones of parameters are released.
///
/// If a parameter was bound multiple times during the forward pass (e.g. tied
/// weights), its gradients are summed via [`Backend::accumulate_grad`].
pub fn extract_grads_and_clear<B: Backend>(
    tape: &mut Tape<B>,
    params: &[Parameter],
) -> Result<Vec<Option<Tensor>>, OjasError> {
    let mut grads = Vec::with_capacity(params.len());
    for p in params {
        let vars = p.drain_vars();
        let mut acc: Option<Tensor> = None;
        for v in vars {
            if let Grad::Present(g) = tape.take_grad(v)? {
                match acc.as_mut() {
                    Some(existing) => tape.backend().accumulate_grad(existing, &g)?,
                    None => acc = Some(g),
                }
            }
        }
        grads.push(acc);
    }
    tape.clear();
    Ok(grads)
}

/// Verify that every parameter in `params` is already resident on `backend`
/// (host for `CpuBackend`, `Some(backend.id())` for device backends).
fn check_param_placement<B: Backend>(
    op: &'static str,
    backend: &B,
    params: &[Parameter],
) -> Result<(), OjasError> {
    let expected = (backend.id() != BackendId::Cpu).then_some(backend.id());
    for p in params {
        let found = p.device();
        if found != expected {
            return Err(OjasError::Placement {
                op,
                expected,
                found,
            });
        }
    }
    Ok(())
}

/// Check that every present gradient is resident on `backend` and finite (and
/// bounded by `max_abs` if specified) on-device via [`Backend::clip_grad_norm`]
/// with `max_norm = f32::INFINITY`, without downloading full gradients to host.
fn check_grads_finite<B: Backend>(
    op: &'static str,
    backend: &B,
    grads: &[Option<Tensor>],
    max_abs: Option<f32>,
) -> Result<(), OjasError> {
    let expected = (backend.id() != BackendId::Cpu).then_some(backend.id());
    let mut present: Vec<Tensor> = Vec::with_capacity(grads.len());
    for g in grads.iter().flatten() {
        let found = g.device();
        if found != expected {
            return Err(OjasError::Placement {
                op,
                expected,
                found,
            });
        }
        present.push(g.clone());
    }
    if present.is_empty() {
        return Ok(());
    }
    let norm = backend.clip_grad_norm(&mut present, f32::INFINITY)?;
    if !norm.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if let Some(limit) = max_abs {
        if norm > limit {
            return Err(OjasError::NonFinite { op });
        }
    }
    Ok(())
}

/// Common optimizer interface used by [`crate::Trainer`].
pub trait Optimizer<B: Backend> {
    /// Extract gradients from `tape`, clear `tape`, validate finiteness
    /// all-or-nothing, and step all tracked parameters.
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError>;

    /// Step all tracked parameters using pre-extracted (or accumulated)
    /// gradients, validating finiteness all-or-nothing before mutating.
    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError>;

    /// Tracked parameters in optimizer order.
    fn params(&self) -> &[Parameter];

    /// Update the active learning rate (e.g. from an [`crate::LrSchedule`]).
    fn set_lr(&mut self, lr: f32);

    /// Current learning rate.
    fn lr(&self) -> f32;

    /// Completed optimizer step count.
    fn step_count(&self) -> u64;
}

/// Stateful device-resident AdamW optimizer wrapping [`ojas_core::BackendModule::adamw_step`].
pub struct AdamW<B: Backend> {
    params: Vec<Parameter>,
    moment1: Vec<Tensor>,
    moment2: Vec<Tensor>,
    config: AdamWConfig,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> AdamW<B> {
    /// Allocate device-resident `moment1` and `moment2` tensors for each
    /// parameter against `budget`.
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: AdamWConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        check_adamw(config, 0)?;
        check_param_placement("AdamW::new", backend, &params)?;
        let mut moment1 = Vec::with_capacity(params.len());
        let mut moment2 = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            let m1_host = Tensor::zeros(&shape, DType::F32, budget)?;
            let m2_host = Tensor::zeros(&shape, DType::F32, budget)?;
            if backend.id() == BackendId::Cpu {
                moment1.push(m1_host);
                moment2.push(m2_host);
            } else {
                moment1.push(backend.upload(&m1_host)?);
                moment2.push(backend.upload(&m2_host)?);
            }
        }
        Ok(Self {
            params,
            moment1,
            moment2,
            config,
            step: 0,
            _backend: std::marker::PhantomData,
        })
    }

    /// Save optimizer moments and step metadata to a safetensors file.
    pub fn save_state(&self, backend: &B, path: &Path) -> Result<(), OjasError> {
        let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(self.params.len() * 2);
        for ((p, m1), m2) in self.params.iter().zip(&self.moment1).zip(&self.moment2) {
            let name = p.name();
            for (suffix, t) in [("adam_m", m1), ("adam_v", m2)] {
                let host = backend.download(t)?;
                let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
                let key = format!("{name}.{suffix}");
                let bytes = encode_f32_as(StDtype::F32, &host.to_f32_vec()?).map_err(|e| {
                    OjasError::Backend {
                        id: backend.id(),
                        detail: format!("AdamW::save_state encode '{key}': {e}"),
                    }
                })?;
                owned.push((key, shape, bytes));
            }
        }
        let entries: Vec<TensorOut<'_>> = owned
            .iter()
            .map(|(name, shape, bytes)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        let step_str = self.step.to_string();
        let meta = [("optimizer", "adamw"), ("step", step_str.as_str())];
        write_safetensors(path, &entries, &meta).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("AdamW::save_state {}: {e}", path.display()),
        })
    }

    /// Load optimizer moments and step count from a safetensors file,
    /// validating shapes and finiteness before mutating state.
    pub fn load_state(
        &mut self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        let st = SafeTensors::open(path).map_err(|e| OjasError::Backend {
            id: backend.id(),
            detail: format!("AdamW::load_state {}: {e}", path.display()),
        })?;
        let step = st
            .metadata()
            .get("step")
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| OjasError::OutOfRange {
                op: "AdamW::load_state",
                detail: "missing or invalid 'step' metadata".to_string(),
            })?;
        let mut new_m1 = Vec::with_capacity(self.params.len());
        let mut new_m2 = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let name = p.name();
            let shape = p.shape();
            let expected_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            for (suffix, dst) in [("adam_m", &mut new_m1), ("adam_v", &mut new_m2)] {
                let key = format!("{name}.{suffix}");
                let info = st.tensor_info(&key).map_err(|e| OjasError::Shape {
                    op: "AdamW::load_state",
                    detail: format!("missing moment tensor '{key}': {e}"),
                })?;
                if info.shape != expected_u64 {
                    return Err(OjasError::Shape {
                        op: "AdamW::load_state",
                        detail: format!("'{key}': expected {shape:?}, got {:?}", info.shape),
                    });
                }
                let (_shape, vals) = st.read_f32(&key).map_err(|e| OjasError::Backend {
                    id: backend.id(),
                    detail: format!("AdamW::load_state '{key}': {e}"),
                })?;
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err(OjasError::NonFinite {
                        op: "AdamW::load_state",
                    });
                }
                let host = Tensor::from_f32(&vals, &shape, budget)?;
                dst.push(backend.upload(&host)?);
            }
        }
        self.moment1 = new_m1;
        self.moment2 = new_m2;
        self.step = step;
        Ok(())
    }
}

impl<B: Backend> Optimizer<B> for AdamW<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "AdamW::step";
        if grads.len() != self.params.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} gradients, got {}",
                    self.params.len(),
                    grads.len()
                ),
            });
        }
        // Pass 1: validate config, placement, shapes, and all-or-nothing gradient finiteness.
        check_adamw(self.config, self.step)?;
        check_param_placement(OP, backend, &self.params)?;
        for (((p, g_opt), m1), m2) in self
            .params
            .iter()
            .zip(grads)
            .zip(&self.moment1)
            .zip(&self.moment2)
        {
            if let Some(g) = g_opt {
                p.with_tensor(|pt| adamw_step_dims(pt, g, m1, m2))?;
            }
        }
        check_grads_finite(OP, backend, grads, Some(GRAD_ABS_LIMIT))?;

        // Pass 2: mutate parameters and moments in place via adamw_step_batch.
        let step_before = self.step;
        let mut seen = HashSet::with_capacity(self.params.len());
        let mut has_duplicate = false;
        for (p, g_opt) in self.params.iter().zip(grads) {
            if g_opt.is_some() && !seen.insert(p.ptr_id()) {
                has_duplicate = true;
                break;
            }
        }
        if !has_duplicate {
            let mut active_guards = Vec::with_capacity(self.params.len());
            let mut active_grads = Vec::with_capacity(self.params.len());
            let mut active_m1 = Vec::with_capacity(self.params.len());
            let mut active_m2 = Vec::with_capacity(self.params.len());
            for (((p, g_opt), m1), m2) in self
                .params
                .iter()
                .zip(grads)
                .zip(&mut self.moment1)
                .zip(&mut self.moment2)
            {
                if let Some(g) = g_opt {
                    active_guards.push(p.lock_inner());
                    active_grads.push(g);
                    active_m1.push(m1);
                    active_m2.push(m2);
                }
            }
            if !active_guards.is_empty() {
                let mut entries: Vec<AdamWBatchEntry<'_>> = active_guards
                    .iter_mut()
                    .zip(active_grads)
                    .zip(active_m1)
                    .zip(active_m2)
                    .map(|(((guard, grad), moment1), moment2)| AdamWBatchEntry {
                        param: &mut guard.tensor,
                        grad,
                        moment1,
                        moment2,
                        config: self.config,
                    })
                    .collect();
                backend.adamw_step_batch(&mut entries, step_before, 1.0)?;
            }
        } else {
            for (((p, g_opt), m1), m2) in self
                .params
                .iter()
                .zip(grads)
                .zip(&mut self.moment1)
                .zip(&mut self.moment2)
            {
                if let Some(g) = g_opt {
                    p.with_tensor_mut(|pt| {
                        let mut entry = [AdamWBatchEntry {
                            param: pt,
                            grad: g,
                            moment1: m1,
                            moment2: m2,
                            config: self.config,
                        }];
                        backend.adamw_step_batch(&mut entry, step_before, 1.0)
                    })?;
                }
            }
        }
        backend.sync()?;
        self.step = self
            .step
            .checked_add(1)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "step counter overflow".to_string(),
            })?;
        Ok(())
    }

    fn params(&self) -> &[Parameter] {
        &self.params
    }

    fn set_lr(&mut self, lr: f32) {
        self.config.lr = f64::from(lr);
    }

    fn lr(&self) -> f32 {
        self.config.lr as f32
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

/// Configuration for [`Sgd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SgdConfig {
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
}

impl SgdConfig {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            momentum: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        }
    }

    fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "SgdConfig::validate";
        if !self.lr.is_finite() || !self.momentum.is_finite() || !self.weight_decay.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        if self.lr < 0.0 || self.momentum < 0.0 || self.weight_decay < 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "lr, momentum, and weight_decay must be non-negative".to_string(),
            });
        }
        if self.nesterov && self.momentum == 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "nesterov momentum requires momentum > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Stateful device-resident SGD optimizer (with optional momentum, Nesterov,
/// and weight decay) implemented purely via [`Backend`] ops.
pub struct Sgd<B: Backend> {
    params: Vec<Parameter>,
    velocities: Vec<Option<Tensor>>,
    config: SgdConfig,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> Sgd<B> {
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: SgdConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        config.validate()?;
        check_param_placement("Sgd::new", backend, &params)?;
        let mut velocities = Vec::with_capacity(params.len());
        for p in &params {
            if config.momentum > 0.0 {
                let v_host = Tensor::zeros(&p.shape(), DType::F32, budget)?;
                if backend.id() == BackendId::Cpu {
                    velocities.push(Some(v_host));
                } else {
                    velocities.push(Some(backend.upload(&v_host)?));
                }
            } else {
                velocities.push(None);
            }
        }
        Ok(Self {
            params,
            velocities,
            config,
            step: 0,
            _backend: std::marker::PhantomData,
        })
    }
}

impl<B: Backend> Optimizer<B> for Sgd<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Sgd::step";
        if grads.len() != self.params.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} gradients, got {}",
                    self.params.len(),
                    grads.len()
                ),
            });
        }
        // Pass 1: validate config, placement, and all-or-nothing gradient finiteness.
        self.config.validate()?;
        check_param_placement(OP, backend, &self.params)?;
        check_grads_finite(OP, backend, grads, None)?;

        // Pass 2: device-resident parameter updates.
        for ((p, g_opt), v_opt) in self.params.iter().zip(grads).zip(&mut self.velocities) {
            let Some(g) = g_opt else { continue };
            p.with_tensor_mut(|pt| -> Result<(), OjasError> {
                let mut d = if self.config.weight_decay != 0.0 {
                    let wd_p = backend.scale_forward(pt, self.config.weight_decay)?;
                    backend.residual_add_forward(g, &wd_p)?
                } else {
                    g.clone()
                };
                if let Some(v) = v_opt.as_mut() {
                    if self.step == 0 {
                        *v = d.clone();
                    } else {
                        backend.scale_grad(v, self.config.momentum)?;
                        backend.accumulate_grad(v, &d)?;
                    }
                    if self.config.nesterov {
                        let mv = backend.scale_forward(v, self.config.momentum)?;
                        d = backend.residual_add_forward(&d, &mv)?;
                    } else {
                        d = v.clone();
                    }
                }
                let delta = backend.scale_forward(&d, -self.config.lr)?;
                backend.accumulate_grad(pt, &delta)?;
                Ok(())
            })?;
        }
        backend.sync()?;
        self.step = self
            .step
            .checked_add(1)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "step counter overflow".to_string(),
            })?;
        Ok(())
    }

    fn params(&self) -> &[Parameter] {
        &self.params
    }

    fn set_lr(&mut self, lr: f32) {
        self.config.lr = lr;
    }

    fn lr(&self) -> f32 {
        self.config.lr
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

/// Stateful device-resident Muon optimizer wrapping
/// [`ojas_core::BackendModule::muon_ns5_step`] for 2D matrix parameters.
pub struct Muon<B: Backend> {
    params: Vec<Parameter>,
    momentum: Vec<Tensor>,
    config: MuonNs5Config,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> Muon<B> {
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: MuonNs5Config,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        check_param_placement("Muon::new", backend, &params)?;
        let mut momentum = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            if shape.len() != 2 {
                return Err(OjasError::Shape {
                    op: "Muon::new",
                    detail: format!(
                        "parameter '{}' has rank {}, Muon requires 2D matrices",
                        p.name(),
                        shape.len()
                    ),
                });
            }
            let m_host = Tensor::zeros(&shape, DType::F32, budget)?;
            if backend.id() == BackendId::Cpu {
                momentum.push(m_host);
            } else {
                momentum.push(backend.upload(&m_host)?);
            }
        }
        Ok(Self {
            params,
            momentum,
            config,
            step: 0,
            _backend: std::marker::PhantomData,
        })
    }
}

impl<B: Backend> Optimizer<B> for Muon<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Muon::step";
        if grads.len() != self.params.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "expected {} gradients, got {}",
                    self.params.len(),
                    grads.len()
                ),
            });
        }
        // Pass 1: validate placement, shapes, and all-or-nothing gradient finiteness.
        check_param_placement(OP, backend, &self.params)?;
        for ((p, g_opt), m) in self.params.iter().zip(grads).zip(&self.momentum) {
            if let Some(g) = g_opt {
                p.with_tensor(|pt| muon_ns5_step_dims(pt, g, m))?;
            }
        }
        check_grads_finite(OP, backend, grads, None)?;

        // Pass 2: apply muon_ns5_step in place.
        for ((p, g_opt), m) in self.params.iter().zip(grads).zip(&mut self.momentum) {
            if let Some(g) = g_opt {
                p.with_tensor_mut(|pt| backend.muon_ns5_step(pt, g, m, self.config))?;
            }
        }
        backend.sync()?;
        self.step = self
            .step
            .checked_add(1)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "step counter overflow".to_string(),
            })?;
        Ok(())
    }

    fn params(&self) -> &[Parameter] {
        &self.params
    }

    fn set_lr(&mut self, lr: f32) {
        self.config.lr = f64::from(lr);
    }

    fn lr(&self) -> f32 {
        self.config.lr as f32
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}
