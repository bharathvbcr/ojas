//! Stateful, device-resident, lifecycle-safe optimizers (`AdamW`, `Sgd`, `Muon`).
//!
//! Every optimizer:
//! 1. Allocates and owns its moment/velocity tensors against an explicit [`Budget`].
//! 2. Extracts gradients via [`Tape::take_grad`] and calls [`Tape::clear`] before
//!    mutating any parameter, preventing shared-ownership refusal.
//! 3. Applies an all-or-nothing finite check across all gradients before any
//!    parameter or moment tensor is mutated.
//!
//! # Example
//!
//! ```
//! use ojas_autograd::Tape;
//! use ojas_core::{AdamWConfig, Budget, Tensor};
//! use ojas_cpu::CpuBackend;
//! use ojas_nn::{AdamW, Linear, Module, Optimizer, ParamStore};
//!
//! let budget = Budget::new(8 * 1024 * 1024);
//! let backend = CpuBackend::new(budget.clone());
//! let mut store = ParamStore::new();
//! let layer = Linear::new("fc", 3, 2, true, 1, &budget, &mut store)?;
//! let mut opt = AdamW::new(
//!     &backend,
//!     store.trainable(),
//!     AdamWConfig::nanolab(1e-2, 0.0),
//!     &budget,
//! )?;
//!
//! let mut tape = Tape::new(backend.clone());
//! let x = tape.frozen_leaf(Tensor::randn_seeded(&[2, 3], 10, 0, &budget)?)?;
//! let y = tape.frozen_leaf(Tensor::randn_seeded(&[2, 2], 11, 0, &budget)?)?;
//! let pred = layer.forward(&mut tape, x)?;
//! let loss = tape.mse_loss(pred, y)?;
//! tape.backward(loss)?;
//!
//! opt.step(&mut tape)?;
//! # Ok::<(), ojas_core::OjasError>(())
//! ```

use std::collections::HashSet;
use std::path::Path;
use std::sync::MutexGuard;

use ojas_autograd::{Grad, Tape};
use ojas_core::{
    adamw_step_dims, check_adamw, muon_ns5_step_dims, AdamWBatchEntry, AdamWConfig, Backend,
    BackendId, Budget, DType, MuonNs5Config, OjasError, Tensor,
};
use ojas_io::{open_nofollow, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

use crate::param::{ParamInner, Parameter};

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
/// [`ojas_core::BackendFloat::accumulate_grad`].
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
/// weights), its gradients are summed via [`ojas_core::BackendFloat::accumulate_grad`].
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
///
/// Runs a device-side global L2 norm check via
/// [`ojas_core::BackendFloat::clip_grad_norm`] with `max_norm = f32::INFINITY` (which never mutates gradients). When `max_abs`
/// is `Some(limit)` and `norm <= limit`, every element satisfies `|v| <= limit`
/// with zero full-gradient host readbacks; only when `norm > limit` are
/// individual tensors inspected on the host.
fn check_grads_finite<B: Backend>(
    op: &'static str,
    backend: &B,
    grads: &[Option<Tensor>],
    max_abs: Option<f32>,
) -> Result<(), OjasError> {
    let mut present: Vec<Tensor> = grads.iter().flatten().cloned().collect();
    if present.is_empty() {
        return Ok(());
    }
    let norm = backend.clip_grad_norm(&mut present, f32::INFINITY)?;
    if !norm.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if let Some(limit) = max_abs {
        if norm > limit {
            for g in &present {
                let host = backend.download(g)?;
                let vals = host.to_f32_vec()?;
                if vals.iter().any(|&v| !v.is_finite() || v.abs() > limit) {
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
            if !seen.insert(p.identity_ptr()) {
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

/// Upload any parameter whose device does not match a non-CPU `backend.id()`.
fn auto_place_params<B: Backend>(backend: &B, params: &[Parameter]) -> Result<(), OjasError> {
    if backend.id() != BackendId::Cpu {
        for p in params {
            p.to_device(backend)?;
        }
    }
    Ok(())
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

    /// Validate pre-extracted gradients whose global L2 norm has already been
    /// checked on device to at most `checked_norm_bound`, skipping duplicate
    /// finiteness checks when `checked_norm_bound` is finite and at or below
    /// [`GRAD_ABS_LIMIT`].
    fn validate_checked_step(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        if checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT {
            Ok(())
        } else {
            self.validate_step(backend, grads)
        }
    }

    /// Step all tracked parameters using pre-extracted (or accumulated)
    /// gradients, validating finiteness all-or-nothing before mutating.
    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError>;

    /// Step all tracked parameters using pre-extracted gradients whose global
    /// L2 norm has already been validated (and, if needed, clipped) on device
    /// to at most `checked_norm_bound`.
    ///
    /// Built-in optimizers override this to skip the duplicate finiteness pass
    /// when `checked_norm_bound` is finite and at or below [`GRAD_ABS_LIMIT`].
    fn step_with_checked_grads(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        _checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        self.step_with_grads(backend, grads)
    }

    /// Tracked parameters in optimizer order.
    fn params(&self) -> &[Parameter];

    /// Update the active learning rate (e.g. from an [`crate::LrSchedule`]).
    fn set_lr(&mut self, lr: f32);

    /// Current learning rate.
    fn lr(&self) -> f32;

    /// Completed optimizer step count.
    fn step_count(&self) -> u64;

    /// Save optimizer state tensors, optimizer kind, and step count to a
    /// safetensors file.
    fn save_state(&self, backend: &B, path: &Path) -> Result<(), OjasError>;

    /// Load optimizer state tensors and step count from a safetensors file,
    /// validating optimizer kind, keys, shapes, and finiteness all-or-nothing
    /// before mutating any in-memory tensor or step counter.
    fn load_state(&mut self, backend: &B, path: &Path, budget: &Budget) -> Result<(), OjasError>;
}

/// Write optimizer state tensors to `path`, charging temporary host staging
/// buffers to `backend.budget()`.
fn save_optim_tensors<B: Backend>(
    backend: &B,
    path: &Path,
    tensors: &[(String, &Tensor)],
    metadata: &[(&str, &str)],
    op: &'static str,
) -> Result<(), OjasError> {
    let mut owned: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    let mut reservations = Vec::with_capacity(tensors.len());
    for (key, t) in tensors {
        let host = backend.download(t)?;
        let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
        let values = host.f32_slice()?;
        let byte_len = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| OjasError::OutOfRange {
                op,
                detail: format!("tensor '{key}' byte size overflows usize"),
            })?;
        let res = backend.budget().try_reserve(byte_len as u64)?;
        let mut bytes = Vec::with_capacity(byte_len);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        reservations.push(res);
        owned.push((key.clone(), shape, bytes));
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
    let result = write_safetensors(path, &entries, metadata).map_err(|e| OjasError::Backend {
        id: backend.id(),
        detail: format!("{op} {}: {e}", path.display()),
    });
    drop(owned);
    drop(reservations);
    result
}

/// Open an optimizer state safetensors file without following symlinks and
/// validate the `"optimizer"` kind and `"step"` metadata.
fn open_optim_state<B: Backend>(
    backend: &B,
    path: &Path,
    expected_kind: &str,
    op: &'static str,
) -> Result<(SafeTensors<'static>, u64), OjasError> {
    let file = open_nofollow(path).map_err(|e| OjasError::Backend {
        id: backend.id(),
        detail: format!("{op} {}: {e}", path.display()),
    })?;
    let st = SafeTensors::from_file(file).map_err(|e| OjasError::Backend {
        id: backend.id(),
        detail: format!("{op} {}: {e}", path.display()),
    })?;
    match st.metadata().get("optimizer").map(String::as_str) {
        Some(kind) if kind == expected_kind => {}
        Some(other) => {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!(
                    "optimizer kind mismatch: expected '{expected_kind}', got '{other}'"
                ),
            });
        }
        None => {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("missing 'optimizer' metadata (expected '{expected_kind}')"),
            });
        }
    }
    let step = st
        .metadata()
        .get("step")
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "missing or invalid 'step' metadata".to_string(),
        })?;
    Ok((st, step))
}

/// Read one `F32` optimizer state tensor from `st` directly into a
/// `budget`-charged [`Tensor`], validating dtype, shape, and finiteness before
/// uploading to `backend`.
fn read_optim_f32_tensor<B: Backend>(
    backend: &B,
    st: &SafeTensors<'_>,
    key: &str,
    expected_shape: &[usize],
    budget: &Budget,
    op: &'static str,
) -> Result<Tensor, OjasError> {
    let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
    let info = st.tensor_info(key).map_err(|e| OjasError::Shape {
        op,
        detail: format!("missing optimizer state tensor '{key}': {e}"),
    })?;
    if info.dtype != StDtype::F32 {
        return Err(OjasError::Shape {
            op,
            detail: format!("'{key}': expected F32, got {:?}", info.dtype),
        });
    }
    if info.shape != expected_u64 {
        return Err(OjasError::Shape {
            op,
            detail: format!("'{key}': expected {expected_shape:?}, got {:?}", info.shape),
        });
    }
    let host = Tensor::from_le_reader(expected_shape, DType::F32, budget, |offset, chunk| {
        st.read_into(key, offset, chunk)
            .map_err(|e| OjasError::Backend {
                id: backend.id(),
                detail: format!("{op} '{key}': {e}"),
            })
    })?;
    if !host.f32_slice()?.iter().all(|v| v.is_finite()) {
        return Err(OjasError::NonFinite { op });
    }
    backend.upload(&host)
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
    /// Upload any host-resident parameters onto a non-CPU `backend` and
    /// allocate device-resident `moment1` and `moment2` tensors for each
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
        auto_place_params(backend, &params)?;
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
        <Self as Optimizer<B>>::save_state(self, backend, path)
    }

    /// Load optimizer moments and step count from a safetensors file,
    /// validating optimizer kind, keys, shapes, and finiteness before mutating state.
    pub fn load_state(
        &mut self,
        backend: &B,
        path: &Path,
        budget: &Budget,
    ) -> Result<(), OjasError> {
        <Self as Optimizer<B>>::load_state(self, backend, path, budget)
    }
}

impl<B: Backend> AdamW<B> {
    fn validate_step_inner(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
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
        if !skip_finite_check {
            check_grads_finite(OP, backend, grads, Some(GRAD_ABS_LIMIT))?;
        }
        Ok(())
    }

    fn step_with_grads_inner(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
        const OP: &str = "AdamW::step";
        // Pass 1: validate configs, shapes, and all-or-nothing gradient finiteness.
        self.validate_step_inner(backend, grads, skip_finite_check)?;

        // Pass 2: mutate parameters and moments in place via batched AdamW.
        let step_before = self.step;
        let mut seen_ptrs = HashSet::with_capacity(self.params.len());
        let mut guards: Vec<Option<MutexGuard<'_, ParamInner>>> =
            Vec::with_capacity(self.params.len());
        for (p, g_opt) in self.params.iter().zip(grads) {
            if g_opt.is_some() {
                if !seen_ptrs.insert(p.identity_ptr()) {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("duplicate Parameter handle '{}' in AdamW batch", p.name()),
                    });
                }
                guards.push(Some(p.lock_inner()));
            } else {
                guards.push(None);
            }
        }
        let mut entries: Vec<AdamWBatchEntry<'_>> = Vec::with_capacity(seen_ptrs.len());
        for (i, (((guard_opt, g_opt), m1), m2)) in guards
            .iter_mut()
            .zip(grads)
            .zip(&mut self.moment1)
            .zip(&mut self.moment2)
            .enumerate()
        {
            if let (Some(guard), Some(g)) = (guard_opt.as_mut(), g_opt.as_ref()) {
                entries.push(AdamWBatchEntry {
                    param: guard.tensor_mut(),
                    grad: g,
                    moment1: m1,
                    moment2: m2,
                    config: self.groups[self.param_groups[i]].config,
                });
            }
        }
        if !entries.is_empty() {
            backend.adamw_step_batch(&mut entries, step_before, 1.0)?;
        }
        drop(entries);
        drop(guards);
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
}

impl<B: Backend> Optimizer<B> for AdamW<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = match extract_grads_and_clear(tape, &self.params) {
            Ok(g) => g,
            Err(err) => {
                tape.discard_staged();
                return Err(err);
            }
        };
        let res = self.step_with_grads(tape.backend(), &grads);
        if res.is_ok() {
            tape.commit_staged();
        } else {
            tape.discard_staged();
        }
        res
    }

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.validate_step_inner(backend, grads, false)
    }

    fn validate_checked_step(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.validate_step_inner(backend, grads, skip)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.step_with_grads_inner(backend, grads, false)
    }

    fn step_with_checked_grads(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.step_with_grads_inner(backend, grads, skip)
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

    fn save_state(&self, backend: &B, path: &Path) -> Result<(), OjasError> {
        let mut tensors: Vec<(String, &Tensor)> = Vec::with_capacity(self.params.len() * 2);
        for ((p, m1), m2) in self.params.iter().zip(&self.moment1).zip(&self.moment2) {
            let name = p.name();
            tensors.push((format!("{name}.adam_m"), m1));
            tensors.push((format!("{name}.adam_v"), m2));
        }
        let step_str = self.step.to_string();
        let meta = [("optimizer", "adamw"), ("step", step_str.as_str())];
        save_optim_tensors(backend, path, &tensors, &meta, "AdamW::save_state")
    }

    fn load_state(&mut self, backend: &B, path: &Path, budget: &Budget) -> Result<(), OjasError> {
        const OP: &str = "AdamW::load_state";
        let (st, step) = open_optim_state(backend, path, "adamw", OP)?;
        let expected_count = self.params.len() * 2;
        let actual_count = st.names().count();
        if actual_count != expected_count {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected {expected_count} moment tensors, got {actual_count}"),
            });
        }
        let mut new_m1 = Vec::with_capacity(self.params.len());
        let mut new_m2 = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let name = p.name();
            let shape = p.shape();
            let m1 =
                read_optim_f32_tensor(backend, &st, &format!("{name}.adam_m"), &shape, budget, OP)?;
            let m2 =
                read_optim_f32_tensor(backend, &st, &format!("{name}.adam_v"), &shape, budget, OP)?;
            new_m1.push(m1);
            new_m2.push(m2);
        }
        self.moment1 = new_m1;
        self.moment2 = new_m2;
        self.step = step;
        Ok(())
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
        auto_place_params(backend, &params)?;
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

    fn validate_step_inner(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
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
        if !skip_finite_check {
            check_grads_finite(OP, backend, grads, None)?;
        }
        Ok(())
    }

    fn step_with_grads_inner(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
        const OP: &str = "Sgd::step";
        // Pass 1: validate configs and all-or-nothing gradient finiteness.
        self.validate_step_inner(backend, grads, skip_finite_check)?;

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
}

impl<B: Backend> Optimizer<B> for Sgd<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = match extract_grads_and_clear(tape, &self.params) {
            Ok(g) => g,
            Err(err) => {
                tape.discard_staged();
                return Err(err);
            }
        };
        let res = self.step_with_grads(tape.backend(), &grads);
        if res.is_ok() {
            tape.commit_staged();
        } else {
            tape.discard_staged();
        }
        res
    }

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.validate_step_inner(backend, grads, false)
    }

    fn validate_checked_step(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.validate_step_inner(backend, grads, skip)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.step_with_grads_inner(backend, grads, false)
    }

    fn step_with_checked_grads(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.step_with_grads_inner(backend, grads, skip)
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

    fn save_state(&self, backend: &B, path: &Path) -> Result<(), OjasError> {
        let has_momentum = self.groups.iter().any(|g| g.config.momentum > 0.0);
        let mut tensors: Vec<(String, &Tensor)> = Vec::new();
        if has_momentum {
            for ((p, v_opt), &group_idx) in self
                .params
                .iter()
                .zip(&self.velocities)
                .zip(&self.param_groups)
            {
                if self.groups[group_idx].config.momentum > 0.0 {
                    let Some(v) = v_opt.as_ref() else {
                        return Err(OjasError::OutOfRange {
                            op: "Sgd::save_state",
                            detail: format!(
                                "parameter '{}' missing momentum velocity buffer",
                                p.name()
                            ),
                        });
                    };
                    tensors.push((format!("{}.sgd_v", p.name()), v));
                }
            }
        }
        let step_str = self.step.to_string();
        let mom_str = if has_momentum { "true" } else { "false" };
        let meta = [
            ("optimizer", "sgd"),
            ("step", step_str.as_str()),
            ("has_momentum", mom_str),
        ];
        save_optim_tensors(backend, path, &tensors, &meta, "Sgd::save_state")
    }

    fn load_state(&mut self, backend: &B, path: &Path, budget: &Budget) -> Result<(), OjasError> {
        const OP: &str = "Sgd::load_state";
        let (st, step) = open_optim_state(backend, path, "sgd", OP)?;
        let expected_momentum = self.groups.iter().any(|g| g.config.momentum > 0.0);
        let saved_momentum = match st.metadata().get("has_momentum").map(String::as_str) {
            Some("true") => true,
            Some("false") => false,
            Some(other) => {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: format!("invalid 'has_momentum' metadata '{other}'"),
                });
            }
            None => {
                return Err(OjasError::OutOfRange {
                    op: OP,
                    detail: "missing 'has_momentum' metadata".to_string(),
                });
            }
        };
        if saved_momentum != expected_momentum {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "momentum mode mismatch: checkpoint has_momentum={saved_momentum}, optimizer expects {expected_momentum}"
                ),
            });
        }
        let expected_count = self
            .param_groups
            .iter()
            .filter(|&&gi| self.groups[gi].config.momentum > 0.0)
            .count();
        let actual_count = st.names().count();
        if actual_count != expected_count {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected {expected_count} velocity tensors, got {actual_count}"),
            });
        }
        let mut new_velocities = Vec::with_capacity(self.params.len());
        for (p, &group_idx) in self.params.iter().zip(&self.param_groups) {
            if self.groups[group_idx].config.momentum > 0.0 {
                let key = format!("{}.sgd_v", p.name());
                let shape = p.shape();
                let v = read_optim_f32_tensor(backend, &st, &key, &shape, budget, OP)?;
                new_velocities.push(Some(v));
            } else {
                new_velocities.push(None);
            }
        }
        self.velocities = new_velocities;
        self.step = step;
        Ok(())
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
        }
        auto_place_params(backend, &params)?;
        let mut momentum = Vec::with_capacity(params.len());
        for p in &params {
            let m_host = Tensor::zeros(&p.shape(), DType::F32, budget)?;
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

    fn validate_step_inner(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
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
        if !skip_finite_check {
            check_grads_finite(OP, backend, grads, None)?;
        }
        Ok(())
    }

    fn step_with_grads_inner(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        skip_finite_check: bool,
    ) -> Result<(), OjasError> {
        const OP: &str = "Muon::step";
        // Pass 1: validate configs, shapes, and all-or-nothing gradient finiteness.
        self.validate_step_inner(backend, grads, skip_finite_check)?;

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
}

impl<B: Backend> Optimizer<B> for Muon<B> {
    fn step(&mut self, tape: &mut Tape<B>) -> Result<(), OjasError> {
        let grads = match extract_grads_and_clear(tape, &self.params) {
            Ok(g) => g,
            Err(err) => {
                tape.discard_staged();
                return Err(err);
            }
        };
        let res = self.step_with_grads(tape.backend(), &grads);
        if res.is_ok() {
            tape.commit_staged();
        } else {
            tape.discard_staged();
        }
        res
    }

    fn validate_step(&self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.validate_step_inner(backend, grads, false)
    }

    fn validate_checked_step(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.validate_step_inner(backend, grads, skip)
    }

    fn step_with_grads(&mut self, backend: &B, grads: &[Option<Tensor>]) -> Result<(), OjasError> {
        self.step_with_grads_inner(backend, grads, false)
    }

    fn step_with_checked_grads(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        let skip = checked_norm_bound.is_finite() && checked_norm_bound <= GRAD_ABS_LIMIT;
        self.step_with_grads_inner(backend, grads, skip)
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

    fn save_state(&self, backend: &B, path: &Path) -> Result<(), OjasError> {
        let mut tensors: Vec<(String, &Tensor)> = Vec::with_capacity(self.params.len());
        for (p, m) in self.params.iter().zip(&self.momentum) {
            tensors.push((format!("{}.muon_m", p.name()), m));
        }
        let step_str = self.step.to_string();
        let meta = [("optimizer", "muon"), ("step", step_str.as_str())];
        save_optim_tensors(backend, path, &tensors, &meta, "Muon::save_state")
    }

    fn load_state(&mut self, backend: &B, path: &Path, budget: &Budget) -> Result<(), OjasError> {
        const OP: &str = "Muon::load_state";
        let (st, step) = open_optim_state(backend, path, "muon", OP)?;
        let expected_count = self.params.len();
        let actual_count = st.names().count();
        if actual_count != expected_count {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("expected {expected_count} momentum tensors, got {actual_count}"),
            });
        }
        let mut new_momentum = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let key = format!("{}.muon_m", p.name());
            let shape = p.shape();
            let m = read_optim_f32_tensor(backend, &st, &key, &shape, budget, OP)?;
            new_momentum.push(m);
        }
        self.momentum = new_momentum;
        self.step = step;
        Ok(())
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
                if !seen.insert(p.identity_ptr()) {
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
        let grads = match grads {
            Ok(g) => g,
            Err(err) => {
                tape.discard_staged();
                return Err(err);
            }
        };
        let res = self.step_with_grads(tape.backend(), &grads);
        if res.is_ok() {
            tape.commit_staged();
        } else {
            tape.discard_staged();
        }
        res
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

    fn validate_checked_step(
        &self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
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
            opt.validate_checked_step(backend, &grads[offset..offset + n], checked_norm_bound)?;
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
            opt.step_with_checked_grads(backend, &grads[offset..offset + n], 0.0)?;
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

    fn step_with_checked_grads(
        &mut self,
        backend: &B,
        grads: &[Option<Tensor>],
        checked_norm_bound: f32,
    ) -> Result<(), OjasError> {
        const OP: &str = "MultiOptimizer::step";
        // Pass 1: unified all-or-nothing validation across every child optimizer.
        self.validate_checked_step(backend, grads, checked_norm_bound)?;

        // Pass 2: step each child optimizer with its slice of gradients.
        let mut offset = 0;
        for opt in &mut self.optimizers {
            let n = opt.params().len();
            opt.step_with_checked_grads(backend, &grads[offset..offset + n], checked_norm_bound)?;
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

    fn save_state(&self, _backend: &B, _path: &Path) -> Result<(), OjasError> {
        Err(OjasError::Unsupported {
            op: "MultiOptimizer::save_state",
            detail: "MultiOptimizer does not support single-file save_state; save each child optimizer via optimizers()".to_string(),
        })
    }

    fn load_state(
        &mut self,
        _backend: &B,
        _path: &Path,
        _budget: &Budget,
    ) -> Result<(), OjasError> {
        Err(OjasError::Unsupported {
            op: "MultiOptimizer::load_state",
            detail: "MultiOptimizer does not support single-file load_state; load each child optimizer via optimizers_mut()".to_string(),
        })
    }
}
