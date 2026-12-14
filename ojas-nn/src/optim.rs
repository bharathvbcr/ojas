//! Stateful, device-resident, lifecycle-safe optimizers (`AdamW`, `Sgd`, `Muon`).
//!
//! Every optimizer:
//! 1. Allocates and owns its moment/velocity tensors against an explicit [`Budget`].
//! 2. Extracts gradients via [`Tape::take_grad`] and calls [`Tape::clear`] before
//!    mutating any parameter, preventing shared-ownership refusal.
//! 3. Applies an all-or-nothing finite check across all gradients before any
//!    parameter or moment tensor is mutated.

use std::path::Path;

use ojas_autograd::{Grad, Tape};
use ojas_core::{
    adagrad_step_dims, adam_step_dims, adamw_step_dims, check_adagrad, check_adam, check_adamw,
    check_rmsprop, muon_ns5_step_dims, rmsprop_step_dims, AdagradConfig, AdamConfig, AdamWConfig,
    Backend, Budget, DType, MuonNs5Config, OjasError, RMSpropConfig, Tensor,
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

/// Check that every present gradient is finite (and bounded by `max_abs` if
/// specified) without mutating any parameter or moment.
fn check_grads_finite<B: Backend>(
    op: &'static str,
    backend: &B,
    grads: &[Option<Tensor>],
    max_abs: Option<f32>,
) -> Result<(), OjasError> {
    backend.sync()?;
    for g in grads.iter().flatten() {
        let host = backend.download(g)?;
        let vals = host.to_f32_vec()?;
        for &v in &vals {
            if !v.is_finite() {
                return Err(OjasError::NonFinite { op });
            }
            if let Some(limit) = max_abs {
                if v.abs() > limit {
                    return Err(OjasError::NonFinite { op });
                }
            }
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
        let mut moment1 = Vec::with_capacity(params.len());
        let mut moment2 = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            let m1_host = Tensor::zeros(&shape, DType::F32, budget)?;
            let m2_host = Tensor::zeros(&shape, DType::F32, budget)?;
            moment1.push(backend.upload(&m1_host)?);
            moment2.push(backend.upload(&m2_host)?);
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
        // Pass 1: validate config, shapes, and all-or-nothing gradient finiteness.
        check_adamw(self.config, self.step)?;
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

        // Pass 2: mutate parameters and moments in place.
        let step_before = self.step;
        for (((p, g_opt), m1), m2) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.moment1)
            .zip(&mut self.moment2)
        {
            if let Some(g) = g_opt {
                p.with_tensor_mut(|pt| {
                    backend.adamw_step(pt, g, m1, m2, step_before, self.config)
                })?;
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
        let mut velocities = Vec::with_capacity(params.len());
        for p in &params {
            if config.momentum > 0.0 {
                let v_host = Tensor::zeros(&p.shape(), DType::F32, budget)?;
                velocities.push(Some(backend.upload(&v_host)?));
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
        // Pass 1: validate config and all-or-nothing gradient finiteness.
        self.config.validate()?;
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
            momentum.push(backend.upload(&m_host)?);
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
        // Pass 1: validate shapes and all-or-nothing gradient finiteness.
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

/// Stateful device-resident coupled-L2 Adam optimizer wrapping
/// [`ojas_core::BackendModule::adam_step`].
pub struct Adam<B: Backend> {
    params: Vec<Parameter>,
    moment1: Vec<Tensor>,
    moment2: Vec<Tensor>,
    config: AdamConfig,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> Adam<B> {
    /// Allocate device-resident `moment1` and `moment2` tensors for each
    /// parameter against `budget`.
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: AdamConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        check_adam(config, 0)?;
        let mut moment1 = Vec::with_capacity(params.len());
        let mut moment2 = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            let m1_host = Tensor::zeros(&shape, DType::F32, budget)?;
            let m2_host = Tensor::zeros(&shape, DType::F32, budget)?;
            moment1.push(backend.upload(&m1_host)?);
            moment2.push(backend.upload(&m2_host)?);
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

    pub fn config(&self) -> AdamConfig {
        self.config
    }
}

impl<B: Backend> Optimizer<B> for Adam<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Adam::step";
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
        check_adam(self.config, self.step)?;
        for (((p, g_opt), m1), m2) in self
            .params
            .iter()
            .zip(grads)
            .zip(&self.moment1)
            .zip(&self.moment2)
        {
            if let Some(g) = g_opt {
                p.with_tensor(|pt| adam_step_dims(pt, g, m1, m2))?;
            }
        }
        let step_before = self.step;
        for (((p, g_opt), m1), m2) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.moment1)
            .zip(&mut self.moment2)
        {
            if let Some(g) = g_opt {
                p.with_tensor_mut(|pt| backend.adam_step(pt, g, m1, m2, step_before, self.config))?;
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

/// Stateful device-resident RMSprop optimizer wrapping
/// [`ojas_core::BackendModule::rmsprop_step`].
pub struct RMSprop<B: Backend> {
    params: Vec<Parameter>,
    square_avg: Vec<Tensor>,
    momentum_buf: Option<Vec<Tensor>>,
    grad_avg: Option<Vec<Tensor>>,
    config: RMSpropConfig,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> RMSprop<B> {
    /// Allocate device-resident RMSprop state tensors against `budget`.
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: RMSpropConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        check_rmsprop(config)?;
        let mut square_avg = Vec::with_capacity(params.len());
        let mut momentum_buf = (config.momentum > 0.0).then(|| Vec::with_capacity(params.len()));
        let mut grad_avg = config.centered.then(|| Vec::with_capacity(params.len()));
        for p in &params {
            let shape = p.shape();
            square_avg.push(backend.upload(&Tensor::zeros(&shape, DType::F32, budget)?)?);
            if let Some(bufs) = momentum_buf.as_mut() {
                bufs.push(backend.upload(&Tensor::zeros(&shape, DType::F32, budget)?)?);
            }
            if let Some(avgs) = grad_avg.as_mut() {
                avgs.push(backend.upload(&Tensor::zeros(&shape, DType::F32, budget)?)?);
            }
        }
        Ok(Self {
            params,
            square_avg,
            momentum_buf,
            grad_avg,
            config,
            step: 0,
            _backend: std::marker::PhantomData,
        })
    }

    pub fn config(&self) -> RMSpropConfig {
        self.config
    }
}

impl<B: Backend> Optimizer<B> for RMSprop<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "RMSprop::step";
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
        check_rmsprop(self.config)?;
        for (i, ((p, g_opt), sq)) in self
            .params
            .iter()
            .zip(grads)
            .zip(&self.square_avg)
            .enumerate()
        {
            if let Some(g) = g_opt {
                let mb = self.momentum_buf.as_ref().map(|v| &v[i]);
                let ga = self.grad_avg.as_ref().map(|v| &v[i]);
                p.with_tensor(|pt| rmsprop_step_dims(pt, g, sq, mb, ga))?;
            }
        }
        for (i, ((p, g_opt), sq)) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.square_avg)
            .enumerate()
        {
            if let Some(g) = g_opt {
                let mb = self.momentum_buf.as_mut().map(|v| &mut v[i]);
                let ga = self.grad_avg.as_mut().map(|v| &mut v[i]);
                p.with_tensor_mut(|pt| backend.rmsprop_step(pt, g, sq, mb, ga, self.config))?;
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

/// Stateful device-resident Adagrad optimizer wrapping
/// [`ojas_core::BackendModule::adagrad_step`].
pub struct Adagrad<B: Backend> {
    params: Vec<Parameter>,
    state_sum: Vec<Tensor>,
    config: AdagradConfig,
    step: u64,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> Adagrad<B> {
    /// Allocate device-resident `state_sum` accumulators against `budget`.
    pub fn new(
        backend: &B,
        params: Vec<Parameter>,
        config: AdagradConfig,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        check_adagrad(config, 0)?;
        let mut state_sum = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            state_sum.push(backend.upload(&Tensor::zeros(&shape, DType::F32, budget)?)?);
        }
        Ok(Self {
            params,
            state_sum,
            config,
            step: 0,
            _backend: std::marker::PhantomData,
        })
    }

    pub fn config(&self) -> AdagradConfig {
        self.config
    }
}

impl<B: Backend> Optimizer<B> for Adagrad<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads_and_clear(tape, &self.params)?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Adagrad::step";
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
        check_adagrad(self.config, self.step)?;
        for ((p, g_opt), s) in self.params.iter().zip(grads).zip(&self.state_sum) {
            if let Some(g) = g_opt {
                p.with_tensor(|pt| adagrad_step_dims(pt, g, s))?;
            }
        }
        let step_before = self.step;
        for ((p, g_opt), s) in self.params.iter().zip(grads).zip(&mut self.state_sum) {
            if let Some(g) = g_opt {
                p.with_tensor_mut(|pt| backend.adagrad_step(pt, g, s, step_before, self.config))?;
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

/// Configuration for dynamic loss scaling in [`GradScaler`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScalerConfig {
    /// Initial loss scale factor (must be finite and > 0).
    pub init_scale: f32,
    /// Factor by which the scale grows after `growth_interval` consecutive finite steps (> 1.0).
    pub growth_factor: f32,
    /// Factor by which the scale shrinks on overflow (in `(0.0, 1.0)`).
    pub backoff_factor: f32,
    /// Consecutive finite steps required before multiplying by `growth_factor` (>= 1).
    pub growth_interval: u64,
    /// Minimum loss scale floor (> 0.0).
    pub min_scale: f32,
    /// Maximum loss scale ceiling (>= `min_scale`).
    pub max_scale: f32,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65_536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2_000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
        }
    }
}

impl GradScalerConfig {
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "GradScalerConfig::validate";
        if !self.init_scale.is_finite()
            || !self.growth_factor.is_finite()
            || !self.backoff_factor.is_finite()
            || !self.min_scale.is_finite()
            || !self.max_scale.is_finite()
        {
            return Err(OjasError::NonFinite { op: OP });
        }
        if self.init_scale <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("init_scale {} must be > 0", self.init_scale),
            });
        }
        if self.growth_factor <= 1.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("growth_factor {} must be > 1", self.growth_factor),
            });
        }
        if !(self.backoff_factor > 0.0 && self.backoff_factor < 1.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("backoff_factor {} must be in (0, 1)", self.backoff_factor),
            });
        }
        if self.growth_interval == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "growth_interval must be >= 1".to_string(),
            });
        }
        if self.min_scale <= 0.0 || self.max_scale < self.min_scale {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "min_scale {} and max_scale {} must satisfy 0 < min_scale <= max_scale",
                    self.min_scale, self.max_scale
                ),
            });
        }
        Ok(())
    }
}

/// Dynamic loss scaler for F16/FP8 mixed-precision training.
///
/// Unscaling and inf/NaN detection dispatch directly to
/// [`ojas_core::BackendModule::grad_scaler_unscale_check`] with zero host
/// tensor readbacks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScaler {
    config: GradScalerConfig,
    scale: f32,
    growth_tracker: u64,
    skipped_steps: u64,
}

impl GradScaler {
    pub fn new(config: GradScalerConfig) -> Result<Self, OjasError> {
        config.validate()?;
        let scale = config.init_scale.clamp(config.min_scale, config.max_scale);
        Ok(Self {
            config,
            scale,
            growth_tracker: 0,
            skipped_steps: 0,
        })
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn growth_tracker(&self) -> u64 {
        self.growth_tracker
    }

    pub fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Seed value for [`ojas_autograd::Tape::backward_seeded`].
    pub fn scale_seed(&self, base_seed: f32) -> f32 {
        base_seed * self.scale
    }

    /// Unscale all present gradients in place by `1.0 / self.scale` and return
    /// `Ok(true)` iff every unscaled gradient element is finite.
    pub fn unscale_and_check<B: Backend>(
        &self,
        backend: &B,
        grads: &mut [Option<Tensor>],
    ) -> Result<bool, OjasError> {
        let mut present_indices = Vec::new();
        let mut present_grads = Vec::new();
        for (i, slot) in grads.iter_mut().enumerate() {
            if let Some(g) = slot.take() {
                present_indices.push(i);
                present_grads.push(g);
            }
        }
        let all_finite = if present_grads.is_empty() {
            true
        } else {
            backend.grad_scaler_unscale_check(&mut present_grads, 1.0 / self.scale)?
        };
        for (i, g) in present_indices.into_iter().zip(present_grads) {
            grads[i] = Some(g);
        }
        Ok(all_finite)
    }

    /// Update the dynamic loss scale after a step (`all_finite == false` backs
    /// off the scale and resets the growth counter).
    pub fn update(&mut self, all_finite: bool) {
        if !all_finite {
            self.scale = (self.scale * self.config.backoff_factor).max(self.config.min_scale);
            self.growth_tracker = 0;
            self.skipped_steps = self.skipped_steps.saturating_add(1);
        } else {
            self.growth_tracker = self.growth_tracker.saturating_add(1);
            if self.growth_tracker >= self.config.growth_interval {
                let next = self.scale * self.config.growth_factor;
                self.scale = if next.is_finite() {
                    next.min(self.config.max_scale)
                } else {
                    self.config.max_scale
                };
                self.growth_tracker = 0;
            }
        }
    }

    /// Unscale gradients, step `optimizer` iff all gradients are finite, and
    /// update the loss scale. Returns `Ok(true)` if the optimizer stepped, or
    /// `Ok(false)` if the step was skipped due to non-finite gradients.
    pub fn step_optimizer<B: Backend, O: Optimizer<B>>(
        &mut self,
        backend: &B,
        optimizer: &mut O,
        grads: &mut [Option<Tensor>],
    ) -> Result<bool, OjasError> {
        let all_finite = self.unscale_and_check(backend, grads)?;
        if all_finite {
            optimizer.step_with_grads(backend, grads)?;
        }
        self.update(all_finite);
        Ok(all_finite)
    }
}
