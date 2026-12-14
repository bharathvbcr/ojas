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
    adamw_step_dims, check_adamw, muon_ns5_step_dims, AdamWConfig, Backend, Budget, DType,
    MuonNs5Config, OjasError, Tensor,
};
use ojas_io::{encode_f32_as, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

use crate::param::Parameter;

/// Largest f32 whose square is finite (`2^64 - 2^40`), matching `ojas-model`'s
/// all-or-nothing AdamW finite guard.
pub const GRAD_ABS_LIMIT: f32 = 1.844_674_3e19;

/// Extract gradients for `params` from `tape` via [`Tape::take_grad`] without
/// clearing `tape`.
///
/// Any drained `Var` handle whose `(tape_id, generation)` does not match
/// `tape` (e.g. stale handles left over from a cleared tape) is skipped rather
/// than failing. If a parameter was bound multiple times during the active
/// forward pass (e.g. tied weights), its gradients are summed via
/// [`Backend::accumulate_grad`].
pub fn extract_grads<B: Backend>(
    tape: &mut Tape<B>,
    params: &[Parameter],
) -> Result<Vec<Option<Tensor>>, OjasError> {
    let tape_key = (tape.id(), tape.generation());
    let mut grads = Vec::with_capacity(params.len());
    for p in params {
        let vars = p.drain_vars();
        let mut acc: Option<Tensor> = None;
        for v in vars {
            if (v.tape_id(), v.generation()) != tape_key {
                continue;
            }
            if let Grad::Present(g) = tape.take_grad(v)? {
                match acc.as_mut() {
                    Some(existing) => tape.backend().accumulate_grad(existing, &g)?,
                    None => acc = Some(g),
                }
            }
        }
        grads.push(acc);
    }
    Ok(grads)
}

/// Extract gradients for `params` from `tape` via [`extract_grads`], then
/// call [`Tape::clear`] so all tape clones of parameters are released.
///
/// If a parameter was bound multiple times during the forward pass (e.g. tied
/// weights), its gradients are summed via [`Backend::accumulate_grad`].
pub fn extract_grads_and_clear<B: Backend>(
    tape: &mut Tape<B>,
    params: &[Parameter],
) -> Result<Vec<Option<Tensor>>, OjasError> {
    let res = extract_grads(tape, params);
    tape.clear();
    res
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

/// A group of parameters sharing an optimizer configuration and learning-rate
/// multiplier.
#[derive(Clone, Debug)]
pub struct ParamGroup<C> {
    pub params: Vec<Parameter>,
    pub config: C,
    /// Multiplier applied to the base learning rate in [`Optimizer::set_lr`].
    /// Defaults to `1.0`.
    pub lr_scale: f32,
}

impl<C> ParamGroup<C> {
    /// Create a parameter group with `lr_scale = 1.0`.
    pub fn new(params: Vec<Parameter>, config: C) -> Self {
        Self {
            params,
            config,
            lr_scale: 1.0,
        }
    }

    /// Set the learning-rate multiplier for this group.
    pub fn with_lr_scale(mut self, lr_scale: f32) -> Self {
        self.lr_scale = lr_scale;
        self
    }
}

#[derive(Clone, Copy, Debug)]
struct GroupEntry<C> {
    config: C,
    lr_scale: f32,
}

/// Validate `ParamGroup`s: reject non-finite or negative `lr_scale` and reject
/// duplicate parameters within or across groups.
fn validate_param_groups<C>(
    op: &'static str,
    groups: &[ParamGroup<C>],
) -> Result<(Vec<Parameter>, Vec<usize>), OjasError> {
    let total: usize = groups.iter().map(|g| g.params.len()).sum();
    let mut flat_params = Vec::with_capacity(total);
    let mut param_groups = Vec::with_capacity(total);
    let mut seen = HashSet::with_capacity(total);

    for (group_idx, group) in groups.iter().enumerate() {
        if !group.lr_scale.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
        if group.lr_scale < 0.0 {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "group {group_idx} lr_scale {} must be non-negative",
                    group.lr_scale
                ),
            });
        }
        for p in &group.params {
            if !seen.insert(p.ptr_id()) {
                return Err(OjasError::OutOfRange {
                    op,
                    detail: format!("duplicate parameter '{}' in parameter groups", p.name()),
                });
            }
            flat_params.push(p.clone());
            param_groups.push(group_idx);
        }
    }

    Ok((flat_params, param_groups))
}

/// Common optimizer interface used by [`crate::Trainer`].
pub trait Optimizer<B: Backend> {
    /// Extract gradients from `tape`, clear `tape`, validate finiteness
    /// all-or-nothing, and step all tracked parameters.
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError>;

    /// Validate pre-extracted gradients and optimizer configuration without
    /// mutating any parameter or optimizer state.
    ///
    /// Used by [`MultiOptimizer`] to enforce all-or-nothing validation across
    /// all child optimizers before any child mutates state.
    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        check_grads_finite("Optimizer::validate_step", backend, grads, None)
    }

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
    param_groups: Vec<usize>,
    groups: Vec<GroupEntry<AdamWConfig>>,
    moment1: Vec<Tensor>,
    moment2: Vec<Tensor>,
    base_lr: f32,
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
        Self::from_groups(backend, vec![ParamGroup::new(params, config)], budget)
    }

    /// Construct an AdamW optimizer from multiple [`ParamGroup`]s, each with
    /// its own [`AdamWConfig`] and `lr_scale`.
    pub fn from_groups(
        backend: &B,
        groups: Vec<ParamGroup<AdamWConfig>>,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let (params, param_groups) = validate_param_groups("AdamW::from_groups", &groups)?;
        for g in &groups {
            check_adamw(g.config, 0)?;
        }
        let mut moment1 = Vec::with_capacity(params.len());
        let mut moment2 = Vec::with_capacity(params.len());
        for p in &params {
            let shape = p.shape();
            let m1_host = Tensor::zeros(&shape, DType::F32, budget)?;
            let m2_host = Tensor::zeros(&shape, DType::F32, budget)?;
            moment1.push(backend.upload(&m1_host)?);
            moment2.push(backend.upload(&m2_host)?);
        }
        let base_lr = groups.first().map(|g| g.config.lr as f32).unwrap_or(0.0);
        let group_entries = groups
            .into_iter()
            .map(|g| GroupEntry {
                config: g.config,
                lr_scale: g.lr_scale,
            })
            .collect();
        Ok(Self {
            params,
            param_groups,
            groups: group_entries,
            moment1,
            moment2,
            base_lr,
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

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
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
        for group in &self.groups {
            check_adamw(group.config, self.step)?;
        }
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
        check_grads_finite(OP, backend, grads, Some(GRAD_ABS_LIMIT))
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "AdamW::step";
        // Pass 1: validate configs, shapes, and all-or-nothing gradient finiteness.
        self.validate_step(backend, grads)?;

        // Pass 2: mutate parameters and moments in place using each group's config.
        let step_before = self.step;
        for (i, (((p, g_opt), m1), m2)) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.moment1)
            .zip(&mut self.moment2)
            .enumerate()
        {
            if let Some(g) = g_opt {
                let cfg = self.groups[self.param_groups[i]].config;
                p.with_tensor_mut(|pt| backend.adamw_step(pt, g, m1, m2, step_before, cfg))?;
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
        self.base_lr = lr;
        for group in &mut self.groups {
            group.config.lr = f64::from(lr) * f64::from(group.lr_scale);
        }
    }

    fn lr(&self) -> f32 {
        self.base_lr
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
    param_groups: Vec<usize>,
    groups: Vec<GroupEntry<SgdConfig>>,
    velocities: Vec<Option<Tensor>>,
    base_lr: f32,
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
        Self::from_groups(backend, vec![ParamGroup::new(params, config)], budget)
    }

    /// Construct an SGD optimizer from multiple [`ParamGroup`]s, each with its
    /// own [`SgdConfig`] and `lr_scale`.
    pub fn from_groups(
        backend: &B,
        groups: Vec<ParamGroup<SgdConfig>>,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let (params, param_groups) = validate_param_groups("Sgd::from_groups", &groups)?;
        for g in &groups {
            g.config.validate()?;
        }
        let mut velocities = Vec::with_capacity(params.len());
        for (p, &group_idx) in params.iter().zip(&param_groups) {
            if groups[group_idx].config.momentum > 0.0 {
                let v_host = Tensor::zeros(&p.shape(), DType::F32, budget)?;
                velocities.push(Some(backend.upload(&v_host)?));
            } else {
                velocities.push(None);
            }
        }
        let base_lr = groups.first().map(|g| g.config.lr).unwrap_or(0.0);
        let group_entries = groups
            .into_iter()
            .map(|g| GroupEntry {
                config: g.config,
                lr_scale: g.lr_scale,
            })
            .collect();
        Ok(Self {
            params,
            param_groups,
            groups: group_entries,
            velocities,
            base_lr,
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

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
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
        for group in &self.groups {
            group.config.validate()?;
        }
        check_grads_finite(OP, backend, grads, None)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Sgd::step";
        // Pass 1: validate configs and all-or-nothing gradient finiteness.
        self.validate_step(backend, grads)?;

        // Pass 2: device-resident parameter updates using each group's config.
        for (i, ((p, g_opt), v_opt)) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.velocities)
            .enumerate()
        {
            let Some(g) = g_opt else { continue };
            let cfg = self.groups[self.param_groups[i]].config;
            p.with_tensor_mut(|pt| -> Result<(), OjasError> {
                let mut d = if cfg.weight_decay != 0.0 {
                    let wd_p = backend.scale_forward(pt, cfg.weight_decay)?;
                    backend.residual_add_forward(g, &wd_p)?
                } else {
                    g.clone()
                };
                if let Some(v) = v_opt.as_mut() {
                    if self.step == 0 {
                        *v = d.clone();
                    } else {
                        backend.scale_grad(v, cfg.momentum)?;
                        backend.accumulate_grad(v, &d)?;
                    }
                    if cfg.nesterov {
                        let mv = backend.scale_forward(v, cfg.momentum)?;
                        d = backend.residual_add_forward(&d, &mv)?;
                    } else {
                        d = v.clone();
                    }
                }
                let delta = backend.scale_forward(&d, -cfg.lr)?;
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
        self.base_lr = lr;
        for group in &mut self.groups {
            group.config.lr = (f64::from(lr) * f64::from(group.lr_scale)) as f32;
        }
    }

    fn lr(&self) -> f32 {
        self.base_lr
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

/// Stateful device-resident Muon optimizer wrapping
/// [`ojas_core::BackendModule::muon_ns5_step`] for 2D matrix parameters.
pub struct Muon<B: Backend> {
    params: Vec<Parameter>,
    param_groups: Vec<usize>,
    groups: Vec<GroupEntry<MuonNs5Config>>,
    momentum: Vec<Tensor>,
    base_lr: f32,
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
        Self::from_groups(backend, vec![ParamGroup::new(params, config)], budget)
    }

    /// Construct a Muon optimizer from multiple [`ParamGroup`]s, each with its
    /// own [`MuonNs5Config`] and `lr_scale`. Every parameter must be 2D.
    pub fn from_groups(
        backend: &B,
        groups: Vec<ParamGroup<MuonNs5Config>>,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let (params, param_groups) = validate_param_groups("Muon::from_groups", &groups)?;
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
        let base_lr = groups.first().map(|g| g.config.lr as f32).unwrap_or(0.0);
        let group_entries = groups
            .into_iter()
            .map(|g| GroupEntry {
                config: g.config,
                lr_scale: g.lr_scale,
            })
            .collect();
        Ok(Self {
            params,
            param_groups,
            groups: group_entries,
            momentum,
            base_lr,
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

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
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
        for group in &self.groups {
            if !group.config.lr.is_finite()
                || !group.config.momentum.is_finite()
                || !group.config.weight_decay.is_finite()
            {
                return Err(OjasError::NonFinite { op: OP });
            }
        }
        for ((p, g_opt), m) in self.params.iter().zip(grads).zip(&self.momentum) {
            if let Some(g) = g_opt {
                p.with_tensor(|pt| muon_ns5_step_dims(pt, g, m))?;
            }
        }
        check_grads_finite(OP, backend, grads, None)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "Muon::step";
        // Pass 1: validate configs, shapes, and all-or-nothing gradient finiteness.
        self.validate_step(backend, grads)?;

        // Pass 2: apply muon_ns5_step in place using each group's config.
        for (i, ((p, g_opt), m)) in self
            .params
            .iter()
            .zip(grads)
            .zip(&mut self.momentum)
            .enumerate()
        {
            if let Some(g) = g_opt {
                let cfg = self.groups[self.param_groups[i]].config;
                p.with_tensor_mut(|pt| backend.muon_ns5_step(pt, g, m, cfg))?;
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
        self.base_lr = lr;
        for group in &mut self.groups {
            group.config.lr = f64::from(lr) * f64::from(group.lr_scale);
        }
    }

    fn lr(&self) -> f32 {
        self.base_lr
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}

/// Composite optimizer coordinating multiple child [`Optimizer`]s over a
/// shared [`Tape`].
///
/// Extracts gradients across all children without clearing between them,
/// performs a single shared [`Tape::clear`], enforces unified all-or-nothing
/// finiteness and shape validation across all children before any parameter is
/// mutated, and exposes the combined `params()` slice for global gradient
/// clipping in [`crate::Trainer`].
pub struct MultiOptimizer<B: Backend> {
    optimizers: Vec<Box<dyn Optimizer<B>>>,
    params: Vec<Parameter>,
    lr: f32,
    step: u64,
}

impl<B: Backend> MultiOptimizer<B> {
    /// Combine multiple child optimizers, rejecting duplicate parameters across
    /// children.
    pub fn new(optimizers: Vec<Box<dyn Optimizer<B>>>) -> Result<Self, OjasError> {
        const OP: &str = "MultiOptimizer::new";
        let total: usize = optimizers.iter().map(|o| o.params().len()).sum();
        let mut params = Vec::with_capacity(total);
        let mut seen = HashSet::with_capacity(total);
        for opt in &optimizers {
            for p in opt.params() {
                if !seen.insert(p.ptr_id()) {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "duplicate parameter '{}' across child optimizers",
                            p.name()
                        ),
                    });
                }
                params.push(p.clone());
            }
        }
        let lr = optimizers.first().map(|o| o.lr()).unwrap_or(0.0);
        Ok(Self {
            optimizers,
            params,
            lr,
            step: 0,
        })
    }

    /// Borrow the child optimizers.
    pub fn optimizers(&self) -> &[Box<dyn Optimizer<B>>] {
        &self.optimizers
    }

    /// Mutably borrow the child optimizers.
    pub fn optimizers_mut(&mut self) -> &mut [Box<dyn Optimizer<B>>] {
        &mut self.optimizers
    }
}

impl<B: Backend> Optimizer<B> for MultiOptimizer<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = extract_grads(tape, &self.params);
        tape.clear();
        let grads = grads?;
        let backend = tape.backend();
        self.step_with_grads(backend, &grads)
    }

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "MultiOptimizer::step";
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
        let mut offset = 0;
        for opt in &self.optimizers {
            let n = opt.params().len();
            opt.validate_step(backend, &grads[offset..offset + n])?;
            offset += n;
        }
        Ok(())
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        const OP: &str = "MultiOptimizer::step";
        // Pass 1: unified all-or-nothing validation across every child optimizer.
        self.validate_step(backend, grads)?;

        // Pass 2: step each child optimizer with its slice of gradients.
        let mut offset = 0;
        for opt in &mut self.optimizers {
            let n = opt.params().len();
            opt.step_with_grads(backend, &grads[offset..offset + n])?;
            offset += n;
        }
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
        self.lr = lr;
        for opt in &mut self.optimizers {
            opt.set_lr(lr);
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn step_count(&self) -> u64 {
        self.step
    }
}
